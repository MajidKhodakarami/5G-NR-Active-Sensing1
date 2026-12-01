"""Thread-safe shared state for the dual-channel RF sensing system."""

# Track shared snapshots, counters and synchronization state.
# Worker threads publish under a lock; the Qt thread reads consistent snapshots.
from frame_player import DisplayFrame, FrameHistory                  # Manage completed-frame history and display navigation.
from dsp.ca_cfar import ca_cfar_2d                                   # Estimate adaptive CFAR thresholds and detection masks.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dsp.frame_sync import pss_peak_indices                          # Track PSS timing and assemble aligned paired CPIs.

# Configure history duration, displayed bins and event spacing.
# The PSS ring retains recent score data at a reduced display rate.
PSS_HISTORY_SECONDS = 0.080                                          # Keep a displayed PSS history spanning 80 milliseconds.
PSS_HISTORY_BINS = 2000                                              # Aggregate the history into 2,000 displayed time bins.
PSS_REFRACTORY_SAMPLES = 512                                         # Baseline full-rate refractory interval at 15.36 MS/s.

# Own thread-safe snapshots of receiver, PSS and radar data.
# Workers publish values that the GUI can read without modifying DSP state.
class SensingState:
    """Thread-safe display snapshots, PSS 80-ms peak-preserving history, stats."""

    # Reserve the history ring, snapshots, locks and counters.
    # Receiver, PSS, radar and GUI threads use this common state.
    def __init__(self, sample_rate):
        self._lock = threading.Lock()                                # Guard shared values from simultaneous access by worker and GUI threads.
        self.rate = float(sample_rate)                               # Retain the full-rate sampling frequency for time conversions.
        self.bin_size = int(np.ceil(self.rate * PSS_HISTORY_SECONDS / PSS_HISTORY_BINS))                     # Number of full-rate samples aggregated into one history bin.
        self.bins = PSS_HISTORY_BINS                                 # Number of history bins in the displayed trace.
        self.ring_capacity = self.bins + 1                           # Allocated circular history length including retention margin.
        self.ring = np.zeros((3, self.ring_capacity), np.float32)    # Retain peak correlation scores by PSS identity and circular bin.
        self.tags = np.full(self.ring_capacity, -1, np.int64)        # Absolute bin tags distinguish current history from overwritten entries.
        self.completed_bin = -1                                      # Absolute index of the latest fully populated history bin.
        self.pss_revision = 0                                        # Version number for new PSS history or a reset.
        self.rx_revision = 0                                         # Version number for each published receiver trace.
        self.sensing_revision = 0                                    # Version number for each completed radar result.
        self._frame_history = FrameHistory(config.DISPLAY_HISTORY_FRAMES,
                                           int(config.DISPLAY_HISTORY_MIB)*1024**2)




        self._display_cache = {}                                     # Initialize an empty dictionary for keyed results.
        self.sensing_data = None                                     # Latest immutable numerical radar snapshot.
        self.gaps = 0                                                # Number of PSS history resets after discontinuities.
        self.gap_token = 0                                           # Monotonic stream-discontinuity marker shared with acquisition.
        self.pss_queue_drop_blocks = 0                               # Number of IQ blocks rejected by the input queue.
        self.uhd_gap_events = 0                                      # Count hardware receive disruptions separately from queue loss.
        self.dropped = 0                                             # Accumulate discarded samples per channel.
        self.rx_stats = {'samples': 0, 'overflows': 0, 'errors': 0}  # Track receiver sample and error counters.
        self.rx_data = None                                          # Latest published receiver IQ history.
        self.processed = 0                                           # Number of full-rate sample positions processed for PSS.
        self.maxima = (0., 0., 0.)                                   # Maximum current normalized score for each PSS identity.
        self.counts = [0, 0, 0]                                      # Lifetime accepted PSS events by identity.
        self.event = None                                            # Most recent accepted identity, score and time.
        self.errors = None                                           # Readable description of the last processing error.
        self._timing = {'pss_last_ms': None, 'pss_avg_ms': None,     # Dictionary holding worker timing and budget values.
                        'pss_budget_ms': None,
                        'radar_last_ms': None, 'radar_avg_ms': None}

    # Retain the latest processing timing measurements.
    # The GUI reads these values for rolling timing and workload labels.
    def publish_processing_timing(self, **values):
        """Update scalar timing statistics without holding the GUI thread."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self._timing.update(values)

    # Duplicate the current processing timing dictionary under the lock.
    # The GUI reads a consistent set of timing values.
    def processing_timing_snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return dict(self._timing)                                # Build a mapping from keys to values.


    # Share synchronization status and frame counters.
    # The main window displays the current state of the PSS worker.
    def publish_sync(self, status, frames, confirmations, misses):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.sync_info = (str(status), int(frames), int(confirmations), int(misses))                     # Group related values in an immutable tuple.

    # Load the current frame synchronization tuple.
    # The GUI and health logger can inspect it without touching FrameSync.
    def sync_snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return getattr(self, 'sync_info', ('SEARCH_PSS', 0, 0, 0))

    # Share the complete latest numerical CPI result.
    # Show data is prepared lazily when the GUI asks for a visible view.
    def publish_sensing(self, result, cpi_number=None):
        """Publish the newest CPI without doing display-only transformations.

        These arrays belong to this CPI; the producer never mutates or reuses
        them after publication. Do not retain the unused DPC/steering arrays.
        """
        display_cfar = getattr(result, "display_cfar", None) or result.cfar
        baseline_cfar = getattr(result, "cfar_tapered", None)
        snapshot = {                                                 # Gather references to the current numerical arrays and related fields.
            'ref': result.reference.reshape(560, result.reference.shape[-1]),
            'echo': result.echo.reshape(560, result.echo.shape[-1]),
            'corr': result.range.main.reshape(560, -1),
            'profile': result.profile,
            'rd': result.rd_clean,
            'clean_iterations': result.clean_iterations,
            'frequencies': result.doppler.frequencies_hz,
            'range_axis_m': result.range.range_axis_m,
            'rd_tapered': result.doppler.tapered,
            'mask': result.mask,
            'profile_pre_mti': result.profile_pre_mti,
            'mti_enabled': bool(result.mti_enabled),
            'cfar_detection_mask': (display_cfar.detections if display_cfar is not None else None),
            'cfar_plot_detections': (display_cfar.plot_detections if display_cfar is not None else None),
            'cfar_tapered_mask': baseline_cfar.detections if baseline_cfar is not None else None,
            'cfar_tapered_points': baseline_cfar.plot_detections if baseline_cfar is not None else None,
            'targets': result.targets,
            'cfar_config': getattr(result, 'cfar_config', None),
        }
        for value in snapshot.values():                              # Visit the dictionary values without needing their keys.
            if isinstance(value, np.ndarray):
                value.flags.writeable = False                        # Make cached or published arrays read-only before sharing them.
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.sensing_data = snapshot                             # Latest immutable numerical radar snapshot.
            self._display_cache = {}                                 # Reuse display-only conversions for the latest radar revision.
            self.sensing_revision += 1                               # Advance sensing revision by one.

            self._frame_history.append(DisplayFrame(self.sensing_revision, cpi_number, snapshot))            # Append this item to the collection in chronological order.


    # Atomically capture retained immutable numerical frames.
    # A shared lock protects published counters and immutable snapshots read by the GUI.
    def display_frames(self):
        """Atomically capture retained immutable numerical frames."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return self._frame_history.snapshot()

    # Prepare display-only fields from the selected latest or historical CPI.
    # Reuse cached conversions for the latest frame and calculate missing CFAR only when requested.
    def sensing_snapshot(self, visible_view=None, *, frame=None, include_cfar=True):
        """Prepare only the selected view, outside the lock, from one CPI.

        Cache conversions for tab switching until the next CPI is published.
        With no view specified, return the complete legacy display snapshot.
        """
        keys_by_view = {                                             # Choose which numerical fields each visible GUI tab requires.
            'Reference symbols': ('ref',), 'Echo symbols': ('echo',),
            'Correlation': ('corr', 'range_axis_m'),
            'Range–Doppler (D-CLEAN)': ('rd', 'frequencies', 'range_axis_m',
                              'cfar_detection_mask', 'cfar_plot_detections', 'clean_iterations'),
            'Range–Doppler (FFT)': ('rd_tapered', 'frequencies', 'range_axis_m', 'cfar_tapered_mask', 'cfar_tapered_points'),
            'RD pair': ('rd', 'rd_tapered', 'frequencies', 'range_axis_m',
                        'cfar_detection_mask', 'cfar_plot_detections', 'cfar_tapered_mask', 'cfar_tapered_points', 'clean_iterations'),
            'TDD active mask': ('mask',),
            'Delay profile': ('profile', 'range_axis_m', 'profile_pre_mti', 'mti_enabled', 'targets'),
            'Targets report': ('targets',),
        }
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            raw = self.sensing_data if frame is None else frame.data                     # Choose the latest published result or the explicitly selected historical frame.
            if raw is None:
                return None                                          # Expose None to indicate that no result is available.
            cache = dict(self._display_cache) if raw is self.sensing_data else {}        # Copy cached latest-frame conversions; older frames are converted independently.
        keys = tuple(k for k in raw if k != 'cfar_config') if visible_view is None else keys_by_view[visible_view]               # Choose all fields or only those needed by the current tab.
        lazy = {}                                                    # Reuse any CFAR computation for the same complex map within this snapshot request.
        cfar_keys = {'cfar_detection_mask': ('rd', 'detections'),    # Map display-only detection fields to their source complex RD map and CFAR output.
                     'cfar_plot_detections': ('rd', 'plot_detections'),
                     'cfar_tapered_mask': ('rd_tapered', 'detections'),
                     'cfar_tapered_points': ('rd_tapered', 'plot_detections')}
        for key in keys:
            if key in cfar_keys and not include_cfar:                # Do not compute or return CFAR data when the display filter is disabled.
                continue
            if key in cache:
                continue
            value = raw[key]
            if key in cfar_keys and value is None and raw.get('cfar_config') is not None:                    # Calculate a missing CFAR result only when the requested view needs it.
                map_key, field = cfar_keys[key]                      # Identify which stored complex map and CFAR field are requested.
                identity = id(raw[map_key])                          # Use object identity to share the result if FFT and CLEAN are the very same map.
                if identity not in lazy:                             # Avoid a second CFAR calculation for another field of the same map.
                    lazy[identity] = ca_cfar_2d(raw[map_key], raw['cfar_config'], raw['range_axis_m'])       # Run CFAR using the historical CPI's own immutable settings and range grid.
                value = getattr(lazy[identity], field)               # Extract the requested mask or local-maximum field from that CFAR result.
            if key in ('ref', 'echo', 'corr', 'rd', 'rd_tapered'):
                alias = 'rd_tapered' if key == 'rd' else 'rd' if key == 'rd_tapered' else None               # Identify the other RD map when a display field could share the same underlying array.
                if alias is not None and raw[alias] is value and alias in cache:         # Reuse a dB conversion if the two map fields reference identical storage.
                    value = cache[alias]                             # Retrieve the already converted display array instead of repeating magnitude logarithms.
                else:
                    value = (20 * np.log10(np.maximum(np.abs(value), 1e-9))).astype(np.float32)              # Convert complex magnitude to float32 dB for visualization with a positive floor.
            elif key in ('range_axis_m', 'mask'):
                value = value.astype(np.float32)                     # Convert array values to np.float32.
            elif key in ('cfar_plot_detections', 'cfar_tapered_points'):
                value = (np.argwhere(value).astype(np.int32) if value is not None        # Convert a boolean detection map into Doppler/range index pairs for scatter markers.
                         else np.empty((0, 2), np.int32))
            elif key == 'targets':
                value = np.asarray([(t.delay_bin, t.range_m, t.doppler_hz,               # Reinterpret the array dimensions without changing sample order.
                                     t.relative_db, t.prominence_db, float(t.cfar_passed))
                                    for t in value], dtype=np.float32).reshape(-1, 6)
            if isinstance(value, np.ndarray):
                value.flags.writeable = False                        # Make cached or published arrays read-only before sharing them.
            cache[key] = value                                       # Retain the values at the selected cache positions.
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if self.sensing_data is raw:                             # Cache the conversions only if the latest snapshot did not change during processing.
                self._display_cache.update(cache)                    # Merge newly prepared display arrays under the lock.
        return {key: cache[key] for key in keys if key not in cfar_keys or include_cfar}                     # Return only the requested display fields, omitting unused CFAR arrays.

    # Retain the latest radar processing exception.
    # The GUI and health reporting expose the error without raising it in Qt.
    def record_dsp_error(self, exc):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.errors = repr(exc)                                  # Readable description of the last processing error.

    # Count a receive error by its reported category.
    # The acquisition thread updates the receiver health snapshot.
    def rx_error(self, kind):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.rx_stats[kind] += 1                                 # Advance the RX stats[kind] counter by one.

    # Accumulate the number of received samples per channel.
    # The health logger uses this counter to report acquisition progress.
    def rx_received(self, n):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.rx_stats['samples'] += n

    # Account for blocks rejected by the input queue.
    # The health status distinguishes software loss from hardware stream gaps.
    def dropped_samples(self, n):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.dropped += n
            self.pss_queue_drop_blocks += 1                          # Advance pss queue drop blocks by one.

    # Advance the sample continuity marker.
    # The PSS worker resets its history when the token changes.
    def mark_rx_gap(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.gap_token += 1                                      # Advance gap token by one.

    # Count a hardware reception gap and advance the marker.
    # The worker treats the affected IQ as discontinuous.
    def mark_uhd_gap(self):
        """Distinguish actual UHD receive errors from software PSS queue losses."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.uhd_gap_events += 1                                 # Advance uhd gap events by one.
            self.gap_token += 1                                      # Advance gap token by one.

    # Gather receiver and PSS monitoring counters consistently.
    # The health logger reads this snapshot without holding the state lock while printing.
    def health_snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return dict(rx=self.rx_stats.copy(), pss_queue_drop_blocks=self.pss_queue_drop_blocks,           # Build a mapping from keys to values.
                        dropped_samples=self.dropped, uhd_gap_events=self.uhd_gap_events,
                        pss_processed=self.processed,
                        pss_peaks=tuple(self.counts), last_error=self.errors)

    # Load the current stream continuity token.
    # The receiver attaches it to each indexed IQ block.
    def rx_gap_token(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return self.gap_token                                    # Provide the stored gap token to the next stage.

    # Retain an owned, read-only RX trace and advance its revision.
    # Qt can consume the array after the producer reuses its input buffer.
    def publish_rx(self, iq, *, owned=False):
        data = iq if owned else iq.copy()                            # Reuse transferred ownership or make an independent copy.
        data.flags.writeable = False                                 # Make cached or published arrays read-only before sharing them.
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.rx_data = data                                      # Latest published receiver IQ history.
            self.rx_revision += 1                                    # Advance rx revision by one.

    # Load the current IQ array, counters and revision.
    # The scope can skip unchanged input while retaining the latest trace.
    def rx_snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return self.rx_data, self.rx_stats.copy(), self.rx_revision

    # Invalidate the circular score history after a stream gap.
    # Scope triggering starts again rather than using scores across a discontinuity.
    def reset_pss_history(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.gaps += 1                                           # Advance gaps by one.
            self.tags.fill(-1)                                       # Overwrite every array entry with the requested value.
            self.completed_bin = -1                                  # Absolute index of the latest fully populated history bin.
            self.pss_revision += 1                                   # Advance pss revision by one.

    # Save PSS events and aggregate normalized scores into history bins.
    # The GUI consumes completed bins while frame synchronization uses full detector scores.
    def publish_pss(self, start, scores, threshold, last_peak, stride=1, phase=0, full_samples=None, peaks_by_id=None, active_id=None):
        n = scores.shape[1]
        stride = int(stride)                                         # Convert the input to an integer.
        phase = int(phase)                                           # Convert the input to an integer.
        full_samples = n * stride if full_samples is None else int(full_samples)
        if not n:
            return
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self.processed += full_samples

            # Refresh peak maxima for evaluated identities.
            # Only populated PSS rows need scanning for scope statistics.
            ids = range(3) if active_id is None else (int(active_id),)                   # Select the evaluated PSS rows rather than scanning zero rows.
            self.maxima = tuple(float(scores[k].max()) if k in ids else 0.0              # Maximum current normalized score for each PSS identity.
                                for k in range(3))

            # Count accepted PSS events with a minimum spacing.
            # The status display records identity, correlation score and absolute time.
            for k in ids:
                v = scores[k]
                peaks = (pss_peak_indices(v, threshold) if peaks_by_id is None
                         else peaks_by_id[k])
                for idx in peaks:
                    absolute = start + phase + int(idx) * stride
                    if absolute - last_peak[k] < int(PSS_REFRACTORY_SAMPLES * self.rate / 15.36e6):
                        continue
                    last_peak[k] = absolute                          # Retain the values at the selected last peak positions.
                    self.counts[k] += 1                              # Advance the counts[k] counter by one.
                    self.event = (k, float(v[idx]), absolute / self.rate)                # Most recent accepted identity, score and time.

            # Translate compact scores into absolute circular history bins.
            # Bin tags distinguish new history from old values at reused positions.
            newest = (start + full_samples - 1) // self.bin_size     # Use floor division to calculate a whole-number index or count.
            absolute_bins = np.arange(max(start // self.bin_size, newest - self.ring_capacity + 1), newest + 1)                  # Enumerate history bins in the retained absolute interval.
            slots = absolute_bins % self.ring_capacity               # Translate absolute bins onto physical ring positions with modulo.
            aa = np.clip((absolute_bins * self.bin_size - start - phase + stride - 1) // stride, 0, n)       # Compute each bin's first compact score index, clipped to the block.
            bb = np.clip(((absolute_bins + 1) * self.bin_size - start - phase + stride - 1) // stride, 0, n)                     # Compute exclusive compact score end indices for each bin.
            fresh = self.tags[slots] != absolute_bins                # Identify ring slots whose absolute tags no longer match.
            self.ring[:, slots[fresh]] = 0                           # Reset history entries whose absolute bin tags have changed.
            self.tags[slots] = absolute_bins                         # Label each circular position with its new absolute history bin.
            use = bb > aa                                            # Choose history intervals containing at least one score.
            if use.any():
                if active_id is None:
                    maxima = np.maximum.reduceat(scores[:, :bb[use][-1]], aa[use], axis=1)                   # Maximum current normalized score for each PSS identity.
                    self.ring[:, slots[use]] = np.maximum(self.ring[:, slots[use]], maxima)                  # Perform an elementwise lower limit or combine maxima.
                else:
                    row = self.ring[active_id]
                    maxima = np.maximum.reduceat(scores[active_id, :bb[use][-1]], aa[use])                   # Maximum current normalized score for each PSS identity.
                    row[slots[use]] = np.maximum(row[slots[use]], maxima)                # Perform an elementwise lower limit or combine maxima.

            # Share only completed history bins to the scope.
            # Later blocks can still strengthen a partially filled bin without losing a trigger.
            completed = (start + full_samples) // self.bin_size - 1  # Calculate the latest bin that cannot receive any further samples.
            if completed != self.completed_bin:
                self.completed_bin = completed                       # Absolute index of the latest fully populated history bin.
                self.pss_revision += 1                               # Advance pss revision by one.

    # Load the PSS history revision.
    # The scope timer uses it to avoid replaying unchanged bins.
    def pss_version(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return self.pss_revision                                 # Provide the stored pss revision to the next stage.

    # Reconstruct the recent ordered PSS history from the ring.
    # Invalid tags yield zeros; the trigger sees only completed bins.
    def pss_scope_snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            last = self.completed_bin
            bins = np.arange(last - self.bins + 1, last + 1, dtype=np.int64)             # Number of history bins in the displayed trace.
            slots = bins % self.ring_capacity                        # Translate absolute bins onto physical ring positions with modulo.
            plot = self.ring[:, slots]
            plot[:, self.tags[slots] != bins] = 0                    # Hide stale circular entries whose tags do not match requested history.
            return plot, last, self.bin_size, self.gaps

    # Gather PSS monitoring values under the shared lock.
    # The status display formats the counters and latest event.
    def stats_snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return dict(processed=self.processed, maxima=self.maxima,                    # Build a mapping from keys to values.
                        counts=tuple(self.counts), event=self.event,
                        dropped=self.dropped, gaps=self.gaps,
                        errors=self.errors)
