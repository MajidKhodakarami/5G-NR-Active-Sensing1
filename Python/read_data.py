"""Dual-channel FC32/SC16 offline playback and UHD B210 device setup; no DSP or Qt calls."""

# Acquire synchronized IQ from a B210 or two recording files.
# The receiver sends indexed sample blocks to the PSS worker and snapshots to the GUI.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import time                                                          # Monotonic clocks and playback timing.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from iq_formats import sc16_to_fc32, read_sc16                       # Convert and read the supported raw IQ encodings.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.



# Define the two offline IQ inputs and their playback settings.
# The receiver uses this object to select and configure file acquisition.
@dataclass(frozen=True)                                              # Generate container methods from the annotated fields; frozen=True blocks field reassignment.
class FileSource:
    reference: Path                                                  # Path to the reference-channel recording.
    echo: Path                                                       # Path to the synchronized echo-channel recording.
    block_samples: int = int(config.OFFLINE_BLOCK_SAMPLES)           # Number of input samples per channel in each offline read.
    loop: bool = False                                               # Loop over replay at the end of the recording when enabled.
    file_format: str = 'fc32'                                        # Select the stored offline IQ encoding.
    echo_file_format: str | None = None                              # Split CH1 encoding; None means the same as CH0.
    playback_speed: float = 1.0                                      # Replay speed relative to RF time; zero disables pacing.
    max_pending_blocks: int = 4
    sample_rate: float = float(config.SAMPLE_RATE)                   # Maximum queued offline IQ blocks before waiting.


# Resolve an input path relative to the project when necessary.
# The offline source constructor uses it for both IQ channels.
def _file_path(path_value):
    raw = Path(path_value).expanduser()
    return raw if raw.is_absolute() else Path(__file__).resolve().parent / raw


# Construct the configured offline file source or online radio.
# The receiver later chooses the matching acquisition loop.
def iq_file_format(path):
    """Identify the stored IQ encoding from the final file extension."""
    suffix = Path(path).suffix.lower().lstrip('.')
    if suffix not in ('fc32', 'sc16'):
        raise ValueError(f'Unsupported IQ extension: {path}. Select .fc32 or .sc16.')
    return suffix


# Translate the serial-number selection into UHD's device-address syntax.
# Auto removes only the serial filter; the B200-family and transport settings remain.
def selected_usrp_serial(auto, serial):
    return 'auto' if auto else str(serial).strip()

# Implement USRP device args for this module.
# Indexed paired IQ blocks flow to the PSS worker, with offline backpressure and continuity tracking.
def usrp_device_args(serial):
    serial = str(serial).strip()
    address = 'type=b200,num_recv_frames=2048,recv_frame_size=16360'
    if serial.lower() == 'auto':
        return address
    if not serial or not serial.isascii() or not serial.isalnum():
        raise ValueError('Enter a USRP serial number (letters/digits) or auto.')
    return address + ',serial=' + serial


# Verify the selected files or build a UHD device address.
# GUI selections are session-local; callers without overrides retain config defaults.
def create_source(sample_rate, center_frequency, gains, *, mode=None,
                  reference=None, echo=None, serial=None):
    mode = str(config.MODE if mode is None else mode).strip().lower()
    if mode == 'offline':
        geometry = get_nr_profile(sample_rate)                       # Retrieve the shared CP and symbol timing for the selected sample rate.
        defaults = config.default_offline_files(sample_rate)
        default_ref = config.OFFLINE_REF_FILE if np.isclose(sample_rate, config.SAMPLE_RATE) else defaults[0]
        default_echo = config.OFFLINE_ECHO_FILE if np.isclose(sample_rate, config.SAMPLE_RATE) else defaults[1]
        ref = _file_path(default_ref if reference is None else reference)
        echo = _file_path(default_echo if echo is None else echo)
        formats = (iq_file_format(ref), iq_file_format(echo))        # Infer each channel independently from its filename.
        counts = []                                                  # Start an empty list for the results collected below.
        for path, fmt in zip((ref, echo), formats):                  # Iterate over matching entries from the input sequences together.
            # Validate the bundled demonstration naming convention; custom filenames remain unrestricted.
            # The .fc32 and .sc16 extensions themselves do not encode a sample rate.
            if path.name.startswith(('ch0_nr_reference_200ms_', 'ch1_nr_multitarget_echo_200ms_')):
                suffix = path.stem.rsplit('_', 1)[-1]
                if suffix in ('512', '1024'):
                    expected_suffix = '512' if geometry.sample_factor == 1 else '1024'
                    if suffix != expected_suffix:
                        raise ValueError(
                            f'{path.name} is the {suffix}-sample NR profile, but acquisition uses '
                            f'{sample_rate/1e6:g} MS/s ({expected_suffix}-sample profile). '
                            'Choose the matching recordings or change the sample-rate dropdown.')
            if not path.is_file():
                raise FileNotFoundError(f'Offline IQ file not found: {path}')
            width = 8 if fmt == 'fc32' else 4
            size = path.stat().st_size
            if size % width:
                raise ValueError(f'Invalid {fmt} byte count: {path}')
            counts.append(size // width)                             # Append this item to the collection in chronological order.
        if counts[0] != counts[1]:
            raise ValueError(f'CH0 and CH1 recordings have different lengths: {counts[0]} vs {counts[1]} samples')
        if counts[0] < geometry.frame_samples:
            raise ValueError(f'Offline input at {sample_rate/1e6:g} MS/s needs at least {geometry.frame_samples} samples per channel')
        block_samples = int(round(config.OFFLINE_BLOCK_SAMPLES * sample_rate / config.SAMPLE_RATE))          # Keep the configured block duration.
        if block_samples <= 0:
            raise ValueError('OFFLINE_BLOCK_SAMPLES must be positive in config.py')
        speed = float(config.OFFLINE_PLAYBACK_SPEED)                 # Convert the input to a floating-point number.
        pending = int(config.OFFLINE_MAX_PENDING_BLOCKS)             # Convert the input to an integer.
        if not np.isfinite(speed) or speed < 0 or pending < 1:
            raise ValueError("Offline playback speed must be >= 0 and pending blocks >= 1")
        source = FileSource(ref, echo, block_samples=block_samples,
                            loop=bool(config.OFFLINE_LOOP), file_format=formats[0],
                            echo_file_format=formats[1], playback_speed=speed,
                            max_pending_blocks=pending, sample_rate=float(sample_rate))
        print(f'[OFFLINE] CH0: {ref} ({formats[0]}) | CH1: {echo} ({formats[1]}) | '     # Emit this status or diagnostic message to the terminal.
              f'samples/ch: {counts[0]:,} | loop: {source.loop} | '
              f'playback speed: {source.playback_speed:g}x (0=unpaced)', flush=True)
        return source
    if mode != 'online':
        raise ValueError(f'Unknown acquisition mode: {mode!r}')
    address = usrp_device_args(selected_usrp_serial(config.USRP_AUTO, config.USRP_SERIAL) if serial is None else serial)
    import uhd                                                       # USRP Hardware Driver Python bindings for native radio operation.
    print(f'[ONLINE] Opening UHD device: {address}', flush=True)     # Emit this status or diagnostic message to the terminal.
    sensor = uhd.usrp.MultiUSRP(address)
    for ch in range(2):                                              # Iterate over the requested ch indices.
        sensor.set_rx_rate(sample_rate, ch)
        sensor.set_rx_freq(center_frequency, ch)
        sensor.set_rx_antenna('RX2', ch)
        sensor.set_rx_gain(float(gains[ch]), ch)
    actual_rates = [sensor.get_rx_rate(ch) for ch in range(2)]       # Collect the matching items using a list comprehension.
    print('[ONLINE] Actual RX rates:', actual_rates, flush=True)     # Emit this status or diagnostic message to the terminal.
    if any(not np.isclose(rate, sample_rate, rtol=0, atol=1.0) for rate in actual_rates):
        raise RuntimeError(f'UHD rate mismatch: requested {sample_rate}, received {actual_rates}; NR timing would be invalid')
    return sensor                                                    # Expose the sensor to the next stage.


# Preserve a bounded full-rate IQ history with extra samples for trigger alignment.
# The producer owns this ring; only independent snapshots are shared with the GUI.
class RXScopeHistory:
    # Initialize the object and its session-local state.
    # Indexed paired IQ blocks flow to the PSS worker, with offline backpressure and continuity tracking.
    def __init__(self, state, dtype=np.complex64):
        self.state = state
        trace_samples = int(round(state.rate * config.RX_SCOPE_TIME_MS / 1000))          # Convert the input to an integer.
        self.capacity = trace_samples + max(1, trace_samples // 5)   # 50 ms trace plus 10 ms trigger margin.
        self.buffer = np.empty((2, self.capacity), dtype=dtype)      # Allocate uninitialized array storage to be filled before it is read.
        self.last_snapshot = time.monotonic()                        # Read a high-resolution monotonic timestamp for elapsed-time measurement.
        self.reset()

    # Reset.
    # Indexed paired IQ blocks flow to the PSS worker, with offline backpressure and continuity tracking.
    def reset(self):
        self.write = 0                                               # Next circular-buffer write position.
        self.count = 0                                               # Samples retained since the last RF gap.
        self.dirty = False

    # Implement append for this module.
    # Indexed paired IQ blocks flow to the PSS worker, with offline backpressure and continuity tracking.
    def append(self, frame):
        frame = frame[:, -self.capacity:]                            # Preserve only the newest samples if a block is large.
        n = frame.shape[1]
        if not n:
            return
        first = min(n, self.capacity - self.write)                   # Find the smallest value in the requested array region.
        self.buffer[:, self.write:self.write + first] = frame[:, :first]
        if first < n:
            self.buffer[:, :n - first] = frame[:, first:]
        self.write = (self.write + n) % self.capacity                # Use the remainder to wrap the index within the repeating interval.
        self.count = min(self.capacity, self.count + n)              # Find the smallest value in the requested array region.
        self.dirty = True
        self.publish()

    # Publish.
    # Indexed paired IQ blocks flow to the PSS worker, with offline backpressure and continuity tracking.
    def publish(self, force=False):
        now = time.monotonic()                                       # Read a high-resolution monotonic timestamp for elapsed-time measurement.
        if not self.dirty or (not force and now - self.last_snapshot < RX_SNAPSHOT_INTERVAL):
            return
        start = (self.write - self.count) % self.capacity            # Use the remainder to wrap the index within the repeating interval.
        if start + self.count <= self.capacity:
            data = self.buffer[:, start:start + self.count].copy()   # Create independent storage so later changes do not mutate the source.
        else:
            data = np.concatenate((self.buffer[:, start:], self.buffer[:, :self.write]), axis=1)             # Join arrays along an existing dimension.
        if data.dtype.kind in 'iu':
            data = sc16_to_fc32(data)                                # Transform raw SC16 only at display cadence.
        self.state.publish_rx(data, owned=True)                      # Transfer the independent snapshot without a second copy.
        self.last_snapshot = now
        self.dirty = False


# Replay paired recordings in indexed blocks with offline backpressure.
# The same PSS input queue used by UHD receives these samples.
def _read_file_source(source, data_queue, stop_event, state, pause=None):
    """Feed the original DSP queue contract without dropping offline samples.

    The producer optionally paces replay and waits for queue capacity.
    Consequently a slow DSP cannot silently discard part of a recorded frame.
    """

    # Prepare the sample index and scope refresh timer.
    # The PSS worker uses indices to detect stream discontinuities.
    next_index = 0                                                   # Absolute sample index of the next receive block.
    scope_history = RXScopeHistory(state)                            # Preserve contiguous offline IQ for the receiver scopes.
    next_due = time.monotonic()                                      # Schedule the next block on a monotonic clock.
    pending_limit = min(source.max_pending_blocks, data_queue.maxsize) if data_queue.maxsize > 0 else source.max_pending_blocks
    try:
        while not stop_event.is_set():                               # Keep the worker running until its shared shutdown event is set.
            with source.reference.open('rb') as fref, source.echo.open('rb') as fecho:   # Open the file for this block; with closes it automatically on exit.
                while not stop_event.is_set():                       # Keep the worker running until its shared shutdown event is set.
                    if pause is not None and not pause.wait_input(stop_event):
                        break
                    echo_format = source.echo_file_format or source.file_format
                    r = (read_sc16(fref, source.block_samples) if source.file_format == 'sc16'
                         else np.fromfile(fref, dtype='<c8', count=source.block_samples))
                    e = (read_sc16(fecho, source.block_samples) if echo_format == 'sc16'
                         else np.fromfile(fecho, dtype='<c8', count=source.block_samples))
                    if r.size != e.size:                             # Reject mismatched file lengths to preserve channel alignment.
                        raise RuntimeError('Reference/echo file lengths differ during playback')
                    if not r.size:                                   # An empty file read indicates the end of the current playback pass.
                        break
                    block = np.stack((r, e))                         # Stack synchronized reference and echo samples into a two-channel block.

                    # Pace replay and wait for a small queue backlog without dropping data.
                    # A slow consumer stretches playback time instead of causing catch-up bursts.
                    if source.playback_speed > 0:
                        if stop_event.wait(max(0.0, next_due - time.monotonic())):
                            break
                    while data_queue.qsize() >= pending_limit and not stop_event.is_set():                   # Keep the worker running until its shared shutdown event is set.
                        stop_event.wait(0.001)
                    if stop_event.is_set():
                        break

                    if pause is not None and not pause.wait_input(stop_event):
                        break
                    # Attach the current continuity token to the IQ block.
                    # The downstream worker can reset synchronization after a reported gap.
                    gap_token = state.rx_gap_token()                 # Load the continuity marker before dispatching the indexed block.
                    while not stop_event.is_set():                   # Keep the worker running until its shared shutdown event is set.
                        if pause is not None and not pause.wait_input(stop_event):
                            break
                        try:
                            data_queue.put((next_index, block, gap_token), timeout=0.1)  # Enqueue an item, waiting for space subject to the timeout.
                            break
                        except queue.Full:                           # Manage a full bounded queue using the configured loss or wait policy.
                            continue
                    if stop_event.is_set():                          # Validate the shared shutdown signal before continuing.
                        break
                    if source.playback_speed > 0:
                        period = r.size / (source.sample_rate * source.playback_speed)
                        now = time.monotonic()                       # Read a high-resolution monotonic timestamp for elapsed-time measurement.
                        next_due = (now if now - next_due > period else next_due) + period
                    next_index += r.size
                    state.rx_received(r.size)                        # Increase the successfully received sample count per channel.
                    scope_history.append(block)                      # Keep each received block for the 50 ms scope.
            if stop_event.is_set():
                break
            scope_history.publish(force=True)                        # Share the final contiguous trace before EOF or wrap.
            if source.loop:
                print(f'[OFFLINE] Replay wrap at {next_index:,} samples/channel; reacquiring PSS.', flush=True)                  # Emit this status or diagnostic message to the terminal.
            else:
                print(f'[OFFLINE] End of recording after {next_index:,} samples/channel; '                   # Emit this status or diagnostic message to the terminal.
                      'DSP queue will finish processing. GUI remains open.', flush=True)
                break
            scope_history.reset()                                    # Never join samples across recording wraps.
            state.mark_rx_gap()                                      # Advance the stream discontinuity marker.
    except Exception as exc:
        state.record_dsp_error(exc)                                  # Save the failure for status and health reporting.
        print(f'[OFFLINE] Input error: {exc!r}', flush=True)         # Emit this status or diagnostic message to the terminal.
        stop_event.set()                                             # Signal the shared event so workers can stop.


# Configure receiver timeout, buffer and display cadence constants.
# The live loop uses these settings for uninterrupted streaming and bounded plot snapshots.
RX_SNAPSHOT_INTERVAL = 0.1                                           # Minimum wall-clock interval between receiver display snapshots.
RX_TIMEOUT = 1.0                                                     # Maximum wait for an incoming radio receive operation.
RX_BUFFER_PACKETS = 512                                              # Number of packets used to size the receive buffer.
RX_START_DELAY = 0.5                                                 # Delay continuous stream start to allow UHD setup to complete.

# Choose the acquisition loop according to the source type.
# Both source implementations deliver indexed IQ in the same DSP format.
def read_data(source, data_queue, stop_event, state, pause=None):
    """Replay paired IQ files; live UHD streaming belongs to online_receiver."""
    if not isinstance(source, FileSource):
        raise TypeError('Live acquisition must use run_online_receiver')
    return _read_file_source(source, data_queue, stop_event, state, pause)
