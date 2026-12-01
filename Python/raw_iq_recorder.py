"""Nonblocking dual-channel raw USRP recorder: synchronized little-endian sc16 files.

Only online UHD IQ is recorded, before any DSP. The writer owns the file handles.
A queue overflow or UHD discontinuity terminates the recording rather than
silently concatenating samples that were not consecutive on the air.
"""

# Save paired raw IQ blocks in size-limited file segments.
# The receiver submits blocks without waiting for the disk writer thread.
import json                                                          # Serialize recording metadata as readable structured text.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
from datetime import datetime, timezone                              # Timestamp recording filenames and metadata.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.


# Manage a bounded recording queue and disk writer lifecycle.
# Acquisition submits raw IQ; the GUI starts, stops and monitors recording.
class RawIQRecorder:

    # Configure capture parameters, queue limits and recorder lifecycle state.
    # The writer thread uses these fields when a session is started.
    def __init__(self, sample_rate, center_frequency, gains, directory='recordings', queue_blocks=16, max_file_bytes=2_000_000_000, sample_format='sc16'):
        self.sample_format = str(sample_format).strip().lower()      # Retain the raw capture encoding selected for acquisition.
        if self.sample_format not in ('sc16', 'fc32'):
            raise ValueError('sample_format must be sc16 or fc32')
        self.bytes_per_sample = 4 if self.sample_format == 'sc16' else 8                 # Number of bytes required for one complex sample in this encoding.
        self.sample_dtype = np.dtype('<i4' if self.sample_format == 'sc16' else '<c8')   # NumPy dtype matching the configured stored IQ representation.
        self.sample_rate = float(sample_rate)                        # Convert the input to a floating-point number.
        self.center_frequency = float(center_frequency)              # Convert the input to a floating-point number.
        self.gains = [float(x) for x in gains]                       # Collect the matching items using a list comprehension.
        self.directory = Path(directory).expanduser()
        if not self.directory.is_absolute():
            self.directory = Path(__file__).resolve().parent / self.directory            # Resolve a relative recording directory from the project folder.
        self.queue_blocks = int(queue_blocks)                        # Maximum number of pending raw blocks in the recording queue.
        self.max_file_bytes = int(max_file_bytes)                    # Maximum size of each channel's file segment in bytes.
        if self.max_file_bytes < self.bytes_per_sample:
            raise ValueError('max_file_bytes must hold at least one complex sample')
        self.max_file_bytes -= self.max_file_bytes % self.bytes_per_sample               # Subtract the contribution from max file bytes in place.
        self._lock = threading.Lock()                                # Serialize access to recording state shared by RX, writer and GUI.
        self._queue = None                                           # Maintain raw IQ blocks awaiting a disk write.
        self._thread = None                                          # Monitor the background writer thread, or None before recording.
        self._active = False                                         # Indicate whether the recorder currently accepts raw IQ blocks.
        self._status = 'Idle'                                        # Human-readable lifecycle status for the recording controls.
        self._samples = 0                                            # Count samples successfully written per channel.
        self._queued_samples = 0                                     # Count samples accepted for writing per channel.
        self._start_index = None                                     # Remember the absolute index of the first captured sample.
        self._next_index = None                                      # Expected absolute start of the next contiguous recording block.
        self._started = None                                         # Retain recording start time information for metadata.
        self._prefix = None                                          # Shared filename prefix identifying this capture session.
        self._error = None                                           # Maintain the recording failure reason, if any.
        self._uhd_gaps = 0                                           # Count radio discontinuities seen during recording.

    # Prepare a new recording session and launch its disk writer.
    # The RX worker can then submit synchronized blocks to the bounded queue.
    def start(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError('Previous recording is still finalizing')
            self.directory.mkdir(parents=True, exist_ok=True)        # Initialize the requested directory and any configured parents.
            tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]   # Select the requested contiguous slice from the source sequence.
            prefix = 'Log_' + tag
            while any((self.directory / (prefix + suffix)).exists() for suffix in (f'_part0001_ch0.{self.sample_format}', f'_part0001_ch1.{self.sample_format}', '_metadata.json')):
                tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                prefix = 'Log_' + tag
            self._prefix = prefix                                    # Shared filename prefix identifying this capture session.
            self._queue = queue.Queue(maxsize=self.queue_blocks)     # Maintain raw IQ blocks awaiting a disk write.
            self._samples = 0                                        # Count samples successfully written per channel.
            self._queued_samples = 0                                 # Count samples accepted for writing per channel.
            self._start_index = None                                 # Remember the absolute index of the first captured sample.
            self._next_index = None                                  # Expected absolute start of the next contiguous recording block.
            self._started = datetime.now(timezone.utc).isoformat()   # Retain recording start time information for metadata.
            self._error = None                                       # Maintain the recording failure reason, if any.
            self._uhd_gaps = 0                                       # Count radio discontinuities seen during recording.
            self._status = 'Recording (waiting for IQ)'              # Human-readable lifecycle status for the recording controls.
            self._active = True                                      # Indicate whether the recorder currently accepts raw IQ blocks.
            self._thread = threading.Thread(target=self._write_loop, name=f'raw-{self.sample_format}-writer', daemon=False)      # Monitor the background writer thread, or None before recording.
            self._thread.start()                                     # Start the configured worker, timer or session operation.

    # Verify and enqueue an incoming raw IQ block.
    # The disk writer receives an independent block without blocking UHD acquisition.
    def accept(self, start_index, block):
        """Called by RX thread; never wait for disk I/O."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if not self._active:
                return
            n = int(block.shape[1])                                  # Convert the input to an integer.
            if self._next_index is not None and start_index != self._next_index:
                self._fail_locked('USRP sample-index discontinuity; recording stopped (no silent gaps)')
                return
            if self._queue.full():
                self._fail_locked('Disk writer queue full; recording stopped (incomplete)')
                return
            expected_kind = 'iu' if self.sample_format == 'sc16' else 'c'
            if block.dtype.kind not in expected_kind or block.dtype.itemsize != self.bytes_per_sample:       # Verify the raw block's integer or complex encoding and sample size.
                self._fail_locked(f'Unexpected RX dtype {block.dtype} for {self.sample_format} recording')
                return
            copied = np.array(block, dtype=self.sample_dtype, copy=True)                 # Initialize a NumPy array from the input values.
            try:
                self._queue.put_nowait(copied)                       # Enqueue without blocking; a full queue raises queue.Full.
            except queue.Full:                                       # Manage a full bounded queue using the configured loss or wait policy.
                self._fail_locked('Disk writer queue full; recording stopped (incomplete)')
                return
            if self._start_index is None:
                self._start_index = int(start_index)                 # Remember the absolute index of the first captured sample.
            self._next_index = int(start_index) + n                  # Expected absolute start of the next contiguous recording block.
            self._queued_samples += n
            self._status = 'Recording'                               # Human-readable lifecycle status for the recording controls.

    # Save a hardware stream discontinuity during recording.
    # The recorder stops accepting data rather than silently producing a broken capture.
    def on_uhd_gap(self, reason):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if self._active:
                self._uhd_gaps += 1                                  # Advance uhd gaps by one.
                self._fail_locked('UHD ' + str(reason) + '; recording stopped (incomplete)')

    # Flag the recorder as failed while its lock is held.
    # The writer drains accepted blocks and the GUI receives the failure reason.
    def _fail_locked(self, reason):
        self._error = reason                                         # Maintain the recording failure reason, if any.
        self._active = False                                         # Indicate whether the recorder currently accepts raw IQ blocks.
        self._status = reason                                        # Human-readable lifecycle status for the recording controls.

    # Halt accepting new raw samples.
    # The writer may still finish buffered data and finalize metadata.
    def stop(self):
        """Request stop immediately; queued blocks are drained by writer."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if self._active:
                self._active = False                                 # Indicate whether the recorder currently accepts raw IQ blocks.
                self._status = 'Finalizing (draining disk queue)'    # Human-readable lifecycle status for the recording controls.

    # Wait for the recorder thread to finish.
    # Shutdown can allow pending disk writes to complete.
    def join(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)                                  # Wait for the worker to terminate, optionally with a timeout.
            return not t.is_alive()
        return True                                                  # Confirm that the recording was stopped or joined successfully.

    # Load recorder status under its lock.
    # The GUI can display progress without modifying recording state.
    def snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            busy = self._thread is not None and self._thread.is_alive()
            return dict(active=self._active, busy=busy, status=self._status,             # Build a mapping from keys to values.
                        samples=self._samples, queued_samples=self._queued_samples,
                        filename=self._prefix, error=self._error)

    # Save queued IQ to synchronized channel files and rotate segments.
    # A final metadata file records the capture layout and completion status.
    def _write_loop(self):
        prefix = self._prefix

        # Prepare the recording metadata path and segment size.
        # The writer stores paired channel files with matching sample counts.
        meta_path = self.directory / (prefix + '_metadata.json')     # Select the JSON metadata output path for this capture.
        segment_samples_limit = self.max_file_bytes // self.bytes_per_sample             # Transform each channel file-size cap into a sample count.
        segments = []                                                # Gather metadata for the synchronized file segments.
        f0 = f1 = None                                               # Use None to indicate that f0 is not available yet.
        current = None                                               # Monitor metadata for the segment currently being written.
        try:
            while True:                                              # Loop over until an explicit break or return ends the loop.
                try:
                    block = self._queue.get(timeout=0.05)            # Take the next queued item, waiting up to the input timeout.
                except queue.Empty:                                  # An empty queue after the timeout is not a processing failure.
                    with self._lock:                                 # Acquire the shared-state lock; the with block releases it even on exceptions.
                        if not self._active and self._queue.empty():
                            break
                    continue
                try:
                    count = int(block.shape[1])                      # Convert the input to an integer.
                    offset = 0                                       # Prepare offset to 0.
                    while offset < count:
                        if current is None or current['samples_per_channel'] >= segment_samples_limit:
                            if f0 is not None:
                                f0.close()                           # Release the file or IPC handle when it is no longer needed.
                                f1.close()                           # Release the file or IPC handle when it is no longer needed.
                                f0 = f1 = None                       # Use None to indicate that f0 is not available yet.
                            part = len(segments) + 1
                            ch0_name = f'{prefix}_part{part:04d}_ch0.{self.sample_format}'
                            ch1_name = f'{prefix}_part{part:04d}_ch1.{self.sample_format}'
                            f0 = (self.directory / ch0_name).open('xb', buffering=1024*1024)
                            try:
                                f1 = (self.directory / ch1_name).open('xb', buffering=1024*1024)
                            except BaseException:
                                f0.close()                           # Release the file or IPC handle when it is no longer needed.
                                f0 = None                            # Use None to indicate that f0 is not available yet.
                                raise
                            current = {                              # Monitor metadata for the segment currently being written.
                                'part': part, 'channel_0': ch0_name, 'channel_1': ch1_name,
                                'first_sample_offset': sum(x['samples_per_channel'] for x in segments),
                                'samples_per_channel': 0,
                            }
                            segments.append(current)                 # Append this item to the collection in chronological order.
                        remaining = segment_samples_limit - current['samples_per_channel']
                        take = min(count - offset, remaining)        # Bound the next write to the remaining space in the current segment.
                        np.asarray(block[0, offset:offset+take], dtype=self.sample_dtype).tofile(f0)         # Save array storage directly to the binary output file.
                        np.asarray(block[1, offset:offset+take], dtype=self.sample_dtype).tofile(f1)         # Save array storage directly to the binary output file.
                        current['samples_per_channel'] += take
                        offset += take
                        with self._lock:                             # Acquire the shared-state lock; the with block releases it even on exceptions.
                            self._samples += take
                finally:
                    self._queue.task_done()                          # Flag one queued task as completed.
            if f0 is not None:
                f0.close()                                           # Release the file or IPC handle when it is no longer needed.
                f1.close()                                           # Release the file or IPC handle when it is no longer needed.
                f0 = f1 = None                                       # Use None to indicate that f0 is not available yet.
            with self._lock:                                         # Acquire the shared-state lock; the with block releases it even on exceptions.
                samples = self._samples
                error = self._error
                start_index = self._start_index
                gaps = self._uhd_gaps
            for segment in segments:
                segment['bytes_per_channel'] = segment['samples_per_channel'] * self.bytes_per_sample
            metadata = {                                             # Group the related named values in a dictionary.
                'format': self.sample_format,
                'dtype': ('little-endian packed signed int16 I/Q' if self.sample_format == 'sc16'
                          else 'little-endian complex float32 I/Q'),
                'normalization_divisor': (32768 if self.sample_format == 'sc16' else 1),
                'bytes_per_complex_sample': self.bytes_per_sample,
                'uhd_cpu_format': self.sample_format, 'uhd_wire_format': 'sc16',
                'channels': 2, 'file_size_limit_bytes_per_channel': self.max_file_bytes,
                'segments': segments, 'segment_count': len(segments),
                'sample_rate_hz': self.sample_rate, 'center_frequency_hz': self.center_frequency,
                'rx_gain_db': self.gains, 'start_time_utc': self._started,
                'end_time_utc': datetime.now(timezone.utc).isoformat(),
                'first_receiver_sample_index': start_index,
                'samples_per_channel': samples, 'duration_seconds': samples / self.sample_rate,
                'bytes_per_channel_total': samples * self.bytes_per_sample,
                'uhd_gap_events_during_recording': gaps,
                'complete': error is None, 'error': error,
                'note': 'Segments are consecutive and aligned across both channels. ' +
                        ('Read part0001, part0002, etc. in order. Raw UHD CPU ' + self.sample_format +
                         ' before DSP; I then Q. ' +
                         ('Scale 1/32768 for normalized complex64.' if self.sample_format == 'sc16'
                          else 'FC32 values already use UHD float scaling.'))
            }
            with meta_path.open('x', encoding='utf-8') as fm:        # Open the file for this block; with closes it automatically on exit.
                json.dump(metadata, fm, indent=2)                    # Serialize the recording metadata into the open JSON file.
            with self._lock:                                         # Acquire the shared-state lock; the with block releases it even on exceptions.
                self._status = ('Saved ' if error is None else 'Incomplete ') + prefix + f' ({samples:,} samples/ch, {len(segments)} parts)' + (f' | REASON: {error}' if error else '')      # Human-readable lifecycle status for the recording controls.
        except Exception as exc:
            with self._lock:                                         # Acquire the shared-state lock; the with block releases it even on exceptions.
                self._error = 'Writer error: ' + repr(exc)           # Maintain the recording failure reason, if any.
                self._status = self._error                           # Human-readable lifecycle status for the recording controls.
        finally:
            for handle in (f0, f1):
                if handle is not None:
                    try:
                        handle.close()                               # Release the file or IPC handle when it is no longer needed.
                    except Exception:
                        pass
            with self._lock:                                         # Acquire the shared-state lock; the with block releases it even on exceptions.
                self._active = False                                 # Indicate whether the recorder currently accepts raw IQ blocks.
