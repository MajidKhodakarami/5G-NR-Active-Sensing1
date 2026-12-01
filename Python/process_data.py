"""Continuous dual-channel PSS acquisition, CP-preserving matrices, and sensing DSP."""

# Coordinate continuous synchronization and selected CPI processing.
# The acquisition queue feeds PSS tracking, which dispatches aligned frames to the radar queue.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
from dataclasses import replace                                      # Declare structured data containers and settings with generated methods.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
from collections import deque                                        # Efficient queue and collection helpers.
import time                                                          # Monotonic clocks and playback timing.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dsp import PSSDetector                                          # Import dsp helpers for this module.
from dsp.matlab_pipeline import process_cpi                          # Run the complete numerical pipeline for one aligned CPI.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.frame_sync import FrameSync, pss_peak_indices               # Track PSS timing and assemble aligned paired CPIs.


# Load scheduling and profiling settings from configuration.
# The two workers use these limits for queue waits and diagnostic reporting.
DSP_QUEUE_TIMEOUT = 0.1                                              # Maximum seconds to wait on a worker queue before checking shutdown.
CPI_DURATION_MS = 20.0                                               # One coherent processing interval spans 20 ms of RF samples.
PRINT_CPI_TIMING = bool(config.PRINT_CPI_TIMING)                     # Read the switch for detailed numerical CPI timing reports.
CPI_TIMING_SUMMARY_EVERY = 10                                        # Print a timing summary after this many measured radar jobs when timing is enabled.
PROCESS_EVERY_N_CPI = int(config.PROCESS_EVERY_N_CPI)                # Set the startup stride for selecting aligned CPIs for radar processing.
if PROCESS_EVERY_N_CPI < 1:
    raise ValueError('PROCESS_EVERY_N_CPI must be >= 1')
PRINT_SKIPPED_CPI = bool(config.PRINT_SKIPPED_CPI)                   # Choose whether deliberately skipped CPIs are logged.
PRINT_PSS_TIMING = bool(config.PRINT_PSS_TIMING)                     # Read the switch for per-stage synchronization timing.
PSS_TIMING_EVERY_BLOCKS = max(1, int(config.PSS_TIMING_EVERY_BLOCKS))                    # Clamp the PSS profiling report interval to at least one processed block.
PSS_QUEUE_RESET_DIVISOR = max(1, int(config.PSS_QUEUE_RESET_DIVISOR))                    # Configure the online stale-backlog recovery threshold as a positive queue divisor.
PSS_TIMING_STAGES = ('config_reset', 'append', 'correlation', 'scope', 'publish_pss',    # Ordered names matching the synchronization-stage timing counters.
                     'observe_lock', 'cpi_pop_dispatch', 'publish_sync')

PRINT_TARGET_REPORT = bool(config.PRINT_TARGET_REPORT)               # Choose whether ranked candidate targets are printed to the terminal.
TARGET_REPORT_EVERY_N_CPI = int(config.TARGET_REPORT_EVERY_N_CPI)    # Number of completed radar jobs between optional target reports.
if TARGET_REPORT_EVERY_N_CPI < 1:
    raise ValueError('TARGET_REPORT_EVERY_N_CPI must be >= 1')


# Own synchronization, radar settings and worker timing counters.
# The main application shares this object with the PSS and radar threads.
class ProcessData:

    # Prepare the detector, frame synchronizer and worker counters.
    # The main application passes in shared state before launching any worker.
    def __init__(self, refs, sample_rate, state, offline=None):
        self.offline = (str(config.MODE).strip().lower() == 'offline' if offline is None
                        else bool(offline))
        offline_decimation = (int(config.OFFLINE_PSS_DECIMATION_30M)
                              if self.offline and get_nr_profile(sample_rate).sample_factor == 2 else None)
        self.pss = PSSDetector(refs, sample_rate=sample_rate, decimation=offline_decimation)                 # Higher-fidelity PSS only for 30.72-MS/s offline replay.
        self.sync = FrameSync(pss_id=None, threshold=config.PSS_THRESHOLD, sample_rate=sample_rate)          # Initialize the frame synchronizer with the configured reference offset.
        self.sensing_config = SensingConfig(sample_rate=sample_rate,                     # Capture the sensing parameters in an immutable per-CPI settings object.
                                                   zero_leading_samples=0,
                                                   occupied_bandwidth_hz=get_nr_profile(sample_rate).occupied_bandwidth_hz)      # Maintain immutable numerical settings for the next radar CPI.
        self.process_every_n_cpi = PROCESS_EVERY_N_CPI               # Retain the interval used to select aligned radar frames.
        self.state = state                                           # Preserve the shared state object for publishing results and counters.
        self.pss_channel = 0                                         # Select channel zero initially for PSS acquisition.
        self.threshold = float(config.PSS_THRESHOLD)                 # Load the default normalized correlation threshold from config.py.
        self.last_peak = [-10**12] * 3                               # Use a very old sample index for each identity before the first event.
        self.config_lock = threading.Lock()                          # Serialize configuration reads and writes between GUI and workers.
        self.reset_requested = False                                 # Begin with no pending synchronization reset from a GUI setting change.

        # Prepare lifetime processing and recovery counters.
        # The health thread and GUI monitor skipped, dropped and processed work.
        self.cpi_seen_count = 0                                      # Count every aligned CPI, including intentional skips.
        self.cpi_skipped_count = 0                                   # Count aligned frames deliberately omitted from radar DSP.
        self.cpi_dsp_dropped = 0                                     # Count selected frames lost because the online DSP queue is full.
        self.pss_resets = 0                                          # Count synchronization-state resets over the worker lifetime.
        self.pss_discontinuities = 0                                 # Count detected input-stream gaps in the PSS worker.
        self.pss_processing_errors = 0                               # Count exceptions raised while processing IQ blocks.
        self._pss_timing_count = 0                                   # Count blocks contributing to cumulative PSS timing.
        self._pss_timing_sum = np.zeros(len(PSS_TIMING_STAGES), dtype=np.float64)        # Accumulate elapsed time per synchronization stage.
        self._pss_timing_max = np.zeros(len(PSS_TIMING_STAGES), dtype=np.float64)        # Monitor the longest observed time per synchronization stage.
        self._pss_timing_total_sum = 0.0                             # Accumulate complete PSS block processing times.
        self._pss_timing_total_max = 0.0                             # Monitor the slowest complete PSS block.

        self._gui_pss_recent_ms = deque(maxlen=10)                   # Preserve at most ten recent synchronization time measurements.
        self._gui_radar_recent_ms = deque(maxlen=10)                 # Preserve at most ten recent radar time measurements.
        self.cpi_timing_count = 0                                    # Count radar jobs completed for timing statistics.
        self.cpi_timing_sum_ms = 0.0                                 # Accumulate radar DSP milliseconds.
        self.cpi_timing_min_ms = float('inf')                        # Prepare the running minimum to positive infinity.
        self.cpi_timing_max_ms = 0.0                                 # Prepare the running maximum to zero.

    # Refresh the MTI enable flag under the configuration lock.
    # A complete new CPI receives the updated immutable settings.
    def set_mti_enabled(self, enabled):
        """Apply an MTI toggle atomically at the next CPI boundary."""
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.sensing_config = replace(self.sensing_config, enable_mti=bool(enabled))                     # Maintain immutable numerical settings for the next radar CPI.

    # Refresh the DPC and CLEAN switches under the same configuration lock as MTI.
    # The next radar job receives the new settings without modifying the current CPI.
    def set_dpc_enabled(self, enabled):
        with self.config_lock:                                       # Guard the settings shared by the GUI and radar worker.
            self.sensing_config = replace(self.sensing_config, cancel_direct_path=bool(enabled))             # Replace the immutable DPC setting.

    # Change whether the waveform-aware estimator runs.
    # The GUI replaces the immutable sensing settings under the config lock for the next CPI.
    def set_clean_enabled(self, enabled):
        with self.config_lock:                                       # Guard the settings shared by the GUI and radar worker.
            self.sensing_config = replace(self.sensing_config, enable_doppler_clean=bool(enabled))           # Replace the immutable CLEAN setting.

    # Validate and set the maximum number of CLEAN fits per range bin.
    # The next selected radar CPI receives the new immutable settings; an active job is unchanged.
    def set_clean_iterations(self, iterations):
        if not 0 <= int(iterations) <= 100:
            raise ValueError('CLEAN iterations must be 0..100')
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.sensing_config = replace(self.sensing_config, doppler_clean_iterations=int(iterations))     # Create a new immutable settings object with the specified fields changed.

    # Verify and change the number of processed OFDM columns.
    # The new column count applies at a later CPI boundary.
    def set_columns_per_slot(self, columns):
        """Apply the number of OFDM columns per slot at the next CPI boundary."""
        columns = int(columns)                                       # Convert the input to an integer.
        if not 1 <= columns <= 14:
            raise ValueError("PROCESS_COLUMNS_PER_SLOT must be between 1 and 14")
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.sensing_config = replace(self.sensing_config, columns_per_slot=columns)                     # Maintain immutable numerical settings for the next radar CPI.

    # Verify the CPI selection interval.
    # The PSS worker keeps synchronizing every frame while scheduling fewer radar jobs.
    def set_max_detection_range(self, meters):
        """Update CFAR, range cropping and the linked target limit atomically."""
        meters = float(meters)                                       # Convert the input to a floating-point number.
        if not np.isfinite(meters) or not 0 < meters <= 299792458 * 555 / (2 * self.pss.sample_rate):
            raise ValueError('Detection range outside the supported range bins')
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            target_cap = self.sensing_config.target_max_range_m
            if float(config.TARGET_MAX_RANGE_M) == float(config.MAX_DETECTION_RANGE_M):
                target_cap = meters                                  # The original target cap is linked to the detection range.
            self.sensing_config = replace(self.sensing_config, max_detection_range_m=meters,                 # Create a new immutable settings object with the specified fields changed.
                                          target_max_range_m=target_cap)

    # Change the CPI workload without restarting the receiver.
    # The PSS worker reads this interval when dispatching each aligned frame.
    def set_process_every_n_cpi(self, interval):
        """Change the radar DSP CPI skip interval without restarting acquisition."""
        interval = int(interval)                                     # Convert the input to an integer.
        if interval < 1:
            raise ValueError('PROCESS_EVERY_N_CPI must be >= 1')
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.process_every_n_cpi = interval                      # Retain the interval used to select aligned radar frames.

    # Load the current CPI selection interval safely.
    # The GUI uses this value to calculate scheduled processing demand.
    def get_process_every_n_cpi(self):
        """Thread-safe snapshot for the GUI workload estimate."""
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            return self.process_every_n_cpi                          # Provide the stored process every n cpi to the next stage.

    # Select the IQ channel used for PSS correlation.
    # The worker resets synchronization after a channel change.
    def set_pss_channel(self, channel):
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.pss_channel = int(channel)                          # Select channel zero initially for PSS acquisition.
            self.reset_requested = True                              # Request a fresh synchronization attempt at the next IQ block.

    # Retain the requested normalized correlation threshold.
    # The PSS worker reads the setting under the configuration lock.
    def set_threshold(self, value):
        with self.config_lock:                                       # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.threshold = float(value)                            # Prepare the normalized correlation threshold.

    # Reset detector overlap and frame-alignment state after a disruption.
    # The next continuous IQ block starts a new synchronization attempt.
    def _reset(self):
        self.pss_resets += 1                                         # Advance pss resets by one.
        self.pss.reset()                                             # Reset synchronization or trigger history before reacquisition.
        self.sync.reset()                                            # Reset synchronization or trigger history before reacquisition.
        self.last_peak = [-10**12] * 3                               # Use a very old sample index for each identity before the first event.
        self.state.reset_pss_history()
        self.state.publish_sync('SEARCH_PSS', 0, 0, 0)               # Share current synchronization state and counters.

    # Consume aligned CPI jobs and execute the radar pipeline.
    # Results and elapsed times are published for the GUI independently of PSS acquisition.
    def run_dsp(self, cpi_queue, stop_event, pss_done=None, pause=None):
        """Slow sensing worker: never holds up PSS acquisition or tracking."""
        while not (pss_done.is_set() if pss_done is not None else stop_event.is_set()) or not cpi_queue.empty():                 # Continue until shutdown, then drain any remaining queued jobs.
            stepped = False
            if pause is not None:
                job = pause.take_job(cpi_queue, stop_event, pss_done)
                if job is None:
                    break
                (cpi_number, aligned), stepped = job
            else:
                try:
                    cpi_number, aligned = cpi_queue.get(timeout=DSP_QUEUE_TIMEOUT)       # Read the requested dictionary entry, with a fallback if it is absent.
                except queue.Empty:                                  # An empty queue is expected while waiting for the producer.
                    continue
            try:

                # Determine the numerical processing of one aligned CPI.
                # The following lock captures a consistent configuration for that job.
                t0 = time.perf_counter()                             # Read a high-resolution monotonic timestamp for elapsed-time measurement.
                with self.config_lock:                               # Acquire the shared-state lock; the with block releases it even on exceptions.
                    cpi_config = self.sensing_config                 # Load the immutable settings once for the whole CPI under lock.
                result = process_cpi(aligned[0], aligned[1], cpi_config)                 # Execute all radar DSP stages on the aligned reference and echo channels.
                elapsed_ms = (time.perf_counter() - t0) * 1000.0     # Transform elapsed high-resolution timer seconds to milliseconds.
                self._gui_radar_recent_ms.append(elapsed_ms)         # Append this item to the collection in chronological order.
                self.state.publish_processing_timing(                # Send current elapsed times and the rolling average to shared GUI state.
                    radar_last_ms=elapsed_ms,
                    radar_avg_ms=sum(self._gui_radar_recent_ms) / len(self._gui_radar_recent_ms))

                self.cpi_timing_count += 1                           # Advance cpi timing count by one.
                self.cpi_timing_sum_ms += elapsed_ms
                self.cpi_timing_min_ms = min(self.cpi_timing_min_ms, elapsed_ms)         # Preserve the smallest elapsed radar time observed so far.
                self.cpi_timing_max_ms = max(self.cpi_timing_max_ms, elapsed_ms)         # Preserve the largest elapsed radar time observed so far.
                if PRINT_CPI_TIMING:
                    avg_ms = self.cpi_timing_sum_ms / self.cpi_timing_count              # Compute mean elapsed time per processed CPI.
                    peak_bin = int(np.argmax(result.profile))        # Locate the maximum integrated range-profile bin.
                    print(                                           # Emit this status or diagnostic message to the terminal.
                        f'[DSP] CPI {cpi_number:03d} (processed {self.cpi_timing_count:03d}) | '
                        f'processing {elapsed_ms:.2f} ms | '
                        f'real-time ratio {elapsed_ms / CPI_DURATION_MS:.2f}x | '
                        f'avg {avg_ms:.2f} ms | '
                        f'DL {int(result.mask.sum())}/560 | '
                        f'peak delay {peak_bin} '
                        f'({result.range.range_axis_m[peak_bin]:.1f} m) | ' +
                        (f'DPC coherence {result.dpc.global_coherence:.4f} '
                         f'gate={result.dpc.gate_passed}' if cpi_config.cancel_direct_path else 'DPC off'),
                        flush=True,                                  # Flush diagnostic output immediately rather than waiting for buffering.
                    )
                    if self.cpi_timing_count % CPI_TIMING_SUMMARY_EVERY == 0:
                        print(                                       # Emit this status or diagnostic message to the terminal.
                            f'[DSP TIMING] {self.cpi_timing_count} CPIs | '
                            f'mean {avg_ms:.2f} ms | '
                            f'min {self.cpi_timing_min_ms:.2f} ms | '
                            f'max {self.cpi_timing_max_ms:.2f} ms | '
                            f'budget {CPI_DURATION_MS:.1f} ms/CPI',
                            flush=True,                              # Flush diagnostic output immediately rather than waiting for buffering.
                        )
                if PRINT_TARGET_REPORT and (self.cpi_timing_count == 1 or
                        self.cpi_timing_count % TARGET_REPORT_EVERY_N_CPI == 0):
                    if result.targets:
                        items = [                                    # Collect the matching items using a list comprehension.
                            f'T{i}: bin {t.delay_bin}, {t.range_m:.1f} m, '
                            f'{t.doppler_hz:+.1f} Hz, {t.relative_db:.1f} dB, CFAR={int(t.cfar_passed)}'
                            for i, t in enumerate(result.targets, 1)
                        ]
                        print(f'[TARGETS] CPI {cpi_number:03d} (processed {self.cpi_timing_count:03d}) | '   # Emit this status or diagnostic message to the terminal.
                              + ' | '.join(items), flush=True)
                    else:
                        print(f'[TARGETS] CPI {cpi_number:03d} (processed {self.cpi_timing_count:03d}) | '   # Emit this status or diagnostic message to the terminal.
                              'no peaks above configured prominence', flush=True)
                self.state.publish_sensing(result, cpi_number=cpi_number)                # Share the latest complete numerical CPI result.
            except Exception as exc:
                self.state.record_dsp_error(exc)                     # Save the failure for status and health reporting.
                print(f'[DSP] CPI {cpi_number} error: {exc!r}', flush=True)              # Emit this status or diagnostic message to the terminal.
            finally:
                if pause is not None:
                    pause.finish_job(stepped)

    # Consume indexed IQ, detect PSS and dispatch aligned CPIs.
    # Continuity checks protect synchronization while queue policy controls radar workload.
    def run(self, data_queue, stop_event, cpi_queue, producer_done=None, pause=None):

        # Prepare the expected sample index and continuity token.
        # Incoming blocks must be consecutive to retain valid PSS overlap.
        expected = None                                              # Monitor the next absolute receive sample index.
        last_token = None                                            # Remember the previous stream continuity marker.
        replay_phase = 0
        replay_start_count = 0

        while not stop_event.is_set():                               # Keep the worker running until its shared shutdown event is set.
            if pause is not None and not pause.wait_input(stop_event):
                break
            if producer_done is not None and producer_done.is_set() and data_queue.empty():
                break                                                # Offline EOF: all queued IQ has been consumed. # Continue while the shared shutdown event remains unset.
            try:
                start, frame, gap_token = data_queue.get(timeout=DSP_QUEUE_TIMEOUT)      # Take the next queued item, waiting up to the input timeout.
            except queue.Empty:                                      # An empty queue after the timeout is not a processing failure.
                continue

            if pause is not None and not pause.wait_input(stop_event):
                break

            # Validate the online acquisition backlog before correlation.
            # Searching can discard old IQ to resume real-time processing; offline retains it.
            threshold_blocks = max(1, data_queue.maxsize // PSS_QUEUE_RESET_DIVISOR) if data_queue.maxsize > 0 else 16           # Calculate the online SEARCH backlog limit in blocks.
            if not self.offline and not self.sync.locked and data_queue.qsize() >= threshold_blocks:         # Drop stale online SEARCH backlog only; offline playback must wait.
                discarded = [(start, frame, gap_token)]              # Initialize a list of values.
                newest = None                                        # Use None to indicate that newest is not available yet.
                while True:                                          # Loop over until an explicit break or return ends the loop.
                    try:
                        item = data_queue.get_nowait()               # Dequeue without blocking; an empty queue raises queue.Empty.
                    except queue.Empty:                              # An empty queue after the timeout is not a processing failure.
                        break
                    if newest is not None:
                        discarded.append(newest)                     # Append this item to the collection in chronological order.
                    newest = item
                for _, old_frame, _ in discarded:
                    self.state.dropped_samples(old_frame.shape[1])   # Account for discarded full-rate samples per channel.
                if newest is not None:
                    start, frame, gap_token = newest
                else:
                    expected = None                                  # Monitor the next absolute receive sample index.
                    last_token = None                                # Remember the previous stream continuity marker.
                    self._reset()                                    # Flush PSS overlap and alignment after a discontinuity or failure.
                    continue
                self.pss_discontinuities += 1                        # Advance pss discontinuities by one.
                self._reset()                                        # Flush PSS overlap and alignment after a discontinuity or failure.
                expected = None                                      # Monitor the next absolute receive sample index.
                last_token = None                                    # Remember the previous stream continuity marker.
                if bool(config.PRINT_PSS_EVENTS):
                    print(f'[PSS] SEARCH backlog >= {threshold_blocks}: discarded '      # Emit this status or diagnostic message to the terminal.
                          f'{len(discarded)} stale blocks; processing newest IQ', flush=True)

            # Load live settings and validate receive continuity.
            # A reset invalidates retained samples before the detector sees the new block.
            timing_start = time.perf_counter()                       # Read a high-resolution monotonic timestamp for elapsed-time measurement.
            with self.config_lock:                                   # Acquire the shared-state lock; the with block releases it even on exceptions.
                channel = self.pss_channel
                threshold = self.threshold                           # Load the current threshold while the configuration lock is held.
                reset = self.reset_requested
                self.reset_requested = False                         # Begin with no pending synchronization reset from a GUI setting change.
            # A loop containing an integer multiple of N CPIs otherwise always selects the same file positions. Rotate by one CPI per such wrap.
            # Online and single-pass scheduling retain the original fixed stride.
            if self.offline and last_token is not None and gap_token != last_token:
                pass_count = self.cpi_seen_count - replay_start_count
                with self.config_lock:                               # Acquire the shared-state lock; the with block releases it even on exceptions.
                    interval = self.process_every_n_cpi
                if (config.OFFLINE_ROTATE_CPI_PHASE
                        and pass_count >= interval and pass_count % interval == 0):
                    replay_phase = (replay_phase + 1) % interval     # Use the remainder to wrap the index within the repeating interval.
                replay_start_count = self.cpi_seen_count
            if reset or (expected is not None and start != expected) or (last_token is not None and gap_token != last_token):    # Clear when settings change, sample indices jump or the gap token changes.
                if (expected is not None and start != expected) or (last_token is not None and gap_token != last_token):
                    self.pss_discontinuities += 1                    # Advance pss discontinuities by one.
                self._reset()                                        # Flush PSS overlap and alignment after a discontinuity or failure.
            expected = start + frame.shape[1]                        # Monitor the next absolute receive sample index.
            last_token = gap_token                                   # Remember the previous stream continuity marker.

            timing_marks = [time.perf_counter()]                     # Gather timestamps delimiting PSS worker stages.
            try:
                if frame.dtype != np.dtype('complex64'):
                    raise TypeError(f'PSS worker requires complex64 IQ, got {frame.dtype}')
                self.sync.append(start, frame)                       # Keep the continuous dual-channel IQ block for frame extraction.
                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.

                # Choose the PSS channel and obtain correlation scores.
                # The other channel remains buffered in its original reference/echo order.
                pss_iq = frame[channel]                              # Choose the active receiver channel for synchronization.
                # Offline rechecks five CFO hypotheses only for a block near the next expected PSS.
                # The synchronization worker queues complete CPIs for a separate numerical radar worker.
                predicted = self.sync.expected_pss
                frequency_recheck = (self.offline and self.pss.tracking and self.sync.locked
                                     and bool(config.OFFLINE_PSS_TRACK_FREQUENCY_SEARCH)
                                     and predicted is not None
                                     and start <= predicted + self.sync.tolerance
                                     and start + frame.shape[1] >= predicted - self.sync.tolerance)
                self.pss.process(pss_iq, start=start,                # Evaluate the selected channel against the current PSS hypotheses.
                                 acquisition_id=(self.sync.pss_id if self.sync.locked and not self.pss.tracking else None),
                                 search_all=self.offline and not self.sync.locked,
                                 search_tracking_frequencies=frequency_recheck)
                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.
                scores = self.pss.scope_output()                     # Load normalized detector traces on the decimated score grid.
                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.
                score_phase = self.pss.score_phase + self.pss.decimation - 1             # Transform compact match positions to full-rate sample end positions.
                active_id = self.pss.locked_pss_id if self.pss.tracking else self.pss.search_id              # Choose the active evaluated PSS identity.
                empty_peaks = np.empty(0, dtype=np.intp)             # Prepare an empty candidate list for unevaluated identities.
                peaks_by_id = tuple(pss_peak_indices(row, threshold) if active_id is None or k == active_id  # Share peak indices between scope monitoring and FrameSync.
                                    else empty_peaks for k, row in enumerate(scores))
                self.state.publish_pss(start, scores, threshold, self.last_peak,         # Share PSS event and history information to shared state.
                                       stride=self.pss.decimation, phase=score_phase,
                                       full_samples=frame.shape[1], peaks_by_id=peaks_by_id,
                                       active_id=active_id)
                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.
                # In offline SEARCH, reconsider all identities until a valid anchor is found.
                # An unusable peak near the file start must not pin the wrong identity.
                if self.offline and not self.sync.locked:
                    self.sync.pss_id = self.sync._configured_id
                previous_confirmations = self.sync.confirmations
                previous_misses = self.sync.misses
                previous_expected_pss = self.sync.expected_pss
                previous_locked = self.sync.locked
                self.sync.observe(start, scores, threshold,          # Transform accepted score positions to full-rate timing and update lock state.
                                  stride=self.pss.decimation, phase=score_phase,
                                  full_samples=frame.shape[1], peaks_by_id=peaks_by_id)
                if (self.offline and previous_locked
                        and bool(config.OFFLINE_PSS_LOG_MISSES)
                        and (self.sync.misses > previous_misses
                             or (previous_misses and not self.sync.locked))):
                    strongest_score = float(np.max(scores)) if scores.size else 0.0
                    print(f'[PSS OFFLINE MISS] expected_end={previous_expected_pss} '    # Emit this status or diagnostic message to the terminal.
                          f'block_start={start} max_score={strongest_score:.3f} '
                          f'threshold={threshold:.3f} '
                          f'consecutive_misses={self.sync.misses} '
                          f'locked={self.sync.locked}; check RefFiles template, sample rate, '
                          f'PSS power and center-frequency offset.', flush=True)
                if (frequency_recheck and self.sync.locked
                        and self.sync.confirmations > previous_confirmations
                        and self.sync.last_peak is not None):
                    peak_offset_full = int(self.sync.last_peak) - int(start) - score_phase
                    if peak_offset_full % self.pss.decimation == 0:
                        peak_offset = peak_offset_full // self.pss.decimation            # Use floor division to calculate a whole-number index or count.
                        if 0 <= peak_offset < scores.shape[1]:
                            frequency = self.pss.frequency_index_at(self.sync.pss_id, peak_offset)
                            if frequency != self.pss.locked_freq_index:
                                self.pss.lock(self.sync.pss_id, frequency)
                                if bool(config.PRINT_PSS_EVENTS):
                                    print(f'[PSS OFFLINE] Tracking frequency updated to hypothesis {frequency}', flush=True)     # Emit this status or diagnostic message to the terminal.
                if not self.sync.locked:
                    if self.pss.tracking:
                        self.pss.unlock()
                        if bool(config.PRINT_PSS_EVENTS):
                            print('[PSS] Synchronization lost; ' + ('searching all IDs' if self.offline else 'rotating PSS IDs') + ' (5 frequencies per ID)', flush=True)                    # Emit this status or diagnostic message to the terminal.
                elif (not self.pss.tracking and self.sync.confirmations >= 1
                      and self.sync.last_peak is not None):
                    peak_offset_full = int(self.sync.last_peak) - int(start) - score_phase
                    peak_offset = peak_offset_full // self.pss.decimation                # Use floor division to calculate a whole-number index or count.
                    if (peak_offset_full % self.pss.decimation == 0
                            and 0 <= peak_offset < scores.shape[1]):
                        pss_id = int(self.sync.pss_id)               # Convert the input to an integer.
                        freq_index = self.pss.frequency_index_at(pss_id, peak_offset)
                        self.pss.lock(pss_id, freq_index)
                        if bool(config.PRINT_PSS_EVENTS):
                            from dsp.pss_detector import PSS_FREQUENCIES_HZ              # Correlate reference samples with PSS templates.
                            print(f'[PSS] Locked ID={pss_id} frequency_index={freq_index} '                  # Emit this status or diagnostic message to the terminal.
                                  f'frequency={PSS_FREQUENCIES_HZ[freq_index]:+.0f} Hz; '
                                  'tracking one hypothesis', flush=True)
                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.

                # Consume complete aligned frames and apply CPI selection.
                # Online can drop busy selected jobs; offline waits for radar queue capacity.
                while self.sync.frame_ready():                       # Consume each complete aligned CPI, even when radar DSP is skipped.
                    if pause is not None and not pause.wait_input(stop_event):
                        break
                    self.cpi_seen_count += 1                         # Advance cpi seen count by one.
                    with self.config_lock:                           # Acquire the shared-state lock; the with block releases it even on exceptions.
                        process_interval = self.process_every_n_cpi  # Load the current CPI selection interval.
                    if (self.cpi_seen_count - 1 - replay_phase) % process_interval != 0:
                        self.sync.pop_frame(copy=False)
                        self.cpi_skipped_count += 1                  # Advance cpi skipped count by one.
                        if PRINT_SKIPPED_CPI:
                            print(f'[DSP SKIP] aligned CPI {self.cpi_seen_count:03d} | '                     # Emit this status or diagnostic message to the terminal.
                                  f'processed {self.cpi_timing_count} | '
                                  f'skipped {self.cpi_skipped_count} | '
                                  f'interval {process_interval}', flush=True)
                        continue
                    aligned = self.sync.pop_frame()                  # Consume or copy the next complete aligned frame according to queue policy.
                    if self.offline:
                        while not stop_event.is_set():               # Keep the worker running until its shared shutdown event is set.
                            if pause is not None and not pause.wait_input(stop_event):
                                break
                            try:
                                cpi_queue.put((self.cpi_seen_count, aligned), timeout=DSP_QUEUE_TIMEOUT)     # Enqueue an item, waiting for space subject to the timeout.
                                break
                            except queue.Full:                       # Manage a full bounded queue using the configured loss or wait policy.
                                continue
                        continue
                    try:
                        if pause is not None:
                            if not pause.submit_online(cpi_queue, (self.cpi_seen_count, aligned)):
                                self.cpi_skipped_count += 1          # Advance the CPI skipped count counter by one.
                                continue
                        else:
                            cpi_queue.put_nowait((self.cpi_seen_count, aligned))         # Enqueue without blocking; a full queue raises queue.Full.
                    except queue.Full:                               # Manage a full bounded queue using the configured loss or wait policy.
                        self.cpi_dsp_dropped += 1                    # Advance cpi dsp dropped by one.
                        if PRINT_SKIPPED_CPI:
                            print(f'[DSP BUSY] dropped selected CPI {self.cpi_seen_count} '                  # Emit this status or diagnostic message to the terminal.
                                  f'| busy drops {self.cpi_dsp_dropped}', flush=True)

                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.
                self.state.publish_sync('TRACK_PSS' if self.sync.locked else 'SEARCH_PSS',                   # Share current synchronization state and counters.
                                        self.sync.frames, self.sync.confirmations, self.sync.misses)
                timing_marks.append(time.perf_counter())             # Save the end timestamp of the current synchronization stage.

                # Share PSS workload statistics and optional stage profiling.
                # The GUI estimates processing demand using the measured block duration.
                pss_total_ms = (timing_marks[-1] - timing_start) * 1000.0
                pss_budget_ms = 1000.0 * frame.shape[1] / self.pss.sample_rate           # Transform the block's sample count to its RF duration in milliseconds.
                self._gui_pss_recent_ms.append(pss_total_ms)         # Append this item to the collection in chronological order.
                self.state.publish_processing_timing(                # Send current elapsed times and the rolling average to shared GUI state.
                    pss_last_ms=pss_total_ms,
                    pss_avg_ms=sum(self._gui_pss_recent_ms) / len(self._gui_pss_recent_ms),
                    pss_budget_ms=pss_budget_ms)
                if PRINT_PSS_TIMING:
                    boundaries = [timing_start] + timing_marks
                    durations = np.diff(boundaries) * 1000.0         # Transform adjacent stage timestamp differences to milliseconds.
                    self._pss_timing_sum += durations
                    self._pss_timing_max = np.maximum(self._pss_timing_max, durations)   # Monitor the longest observed time per synchronization stage.
                    total_ms = (timing_marks[-1] - timing_start) * 1000.0
                    self._pss_timing_total_sum += total_ms
                    self._pss_timing_total_max = max(self._pss_timing_total_max, total_ms)                   # Monitor the slowest complete PSS block.
                    self._pss_timing_count += 1                      # Advance pss timing count by one.
                    if self._pss_timing_count % PSS_TIMING_EVERY_BLOCKS == 0:
                        count = self._pss_timing_count
                        avg = self._pss_timing_sum / count           # Divide cumulative stage times by the number of measured blocks.
                        shares = 100.0 * self._pss_timing_sum / max(self._pss_timing_total_sum, 1e-9)        # Express each stage's elapsed time as a percentage of total measured time.
                        stages = ' | '.join(                         # Join the formatted per-stage timing fields with separators.
                            f'{name}={avg[i]:.2f}ms ({shares[i]:.1f}%, max={self._pss_timing_max[i]:.1f}ms)'
                            for i, name in enumerate(PSS_TIMING_STAGES)
                        )
                        budget_ms = 1000.0 * frame.shape[1] / self.pss.sample_rate       # Compute the real RF duration of one input block in milliseconds.
                        print(                                       # Emit this status or diagnostic message to the terminal.
                            f'[PSS TIMING] blocks={count} | {stages} | '
                            f'total_avg={self._pss_timing_total_sum/count:.2f}ms '
                            f'total_max={self._pss_timing_total_max:.1f}ms '
                            f'block_budget={budget_ms:.2f}ms | '
                            f'load={100.0 * (self._pss_timing_total_sum/count)/budget_ms:.1f}%',
                            flush=True,                              # Flush diagnostic output immediately rather than waiting for buffering.
                        )
            except Exception as exc:
                self.pss_processing_errors += 1                      # Advance pss processing errors by one.
                self.state.record_dsp_error(exc)                     # Save the failure for status and health reporting.
                print(f'[PSS ERROR] {exc!r}', flush=True)            # Emit this status or diagnostic message to the terminal.
                self._reset()                                        # Flush PSS overlap and alignment after a discontinuity or failure.
                expected = None                                      # Monitor the next absolute receive sample index.
