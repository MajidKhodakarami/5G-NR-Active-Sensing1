"""Isolate native UHD calls from the GUI interpreter, including device discovery."""
# Load the dependencies used by this module.
# The parent receiver hands indexed complex IQ to the same PSS queue used by offline replay.
import multiprocessing as mp                                         # Independent process and shared-memory support for native radio calls.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import time                                                          # Monotonic clocks and playback timing.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from read_data import create_source, RXScopeHistory, RX_TIMEOUT, RX_BUFFER_PACKETS, RX_START_DELAY           # Build input sources and transfer indexed IQ blocks.
from iq_formats import sc16_to_fc32                                  # Convert and read the supported raw IQ encodings.

# Bound the shared-memory transport between radio and application processes.
# Each slot holds a paired block; ownership is returned through a small pipe message.
SLOTS = 8                                                            # Number of bounded shared-memory IQ slots between the UHD child and parent.
CAPACITY = 1048576                                                   # Maximum samples per channel in one shared-memory slot.


# Discover, configure and stream the USRP in a separate process.
# Publish paired IQ in bounded shared-memory slots and send ownership/error messages over a pipe.
def radio_child(conn, memory, stop, rate, frequency, gains, serial, fmt):
    streamer = None                                                  # Track whether a native RX stream was created so cleanup can stop it safely.
    try:
        import uhd                                                   # Import UHD only in the radio child; offline mode needs no UHD binding.
        sensor = create_source(rate, frequency, gains, mode='online', serial=serial)     # Discover and configure the radio inside the isolated process.
        # Configure the dual-channel native receive stream.
        # The child writes host-format IQ into shared storage while UHD uses SC16 wire transport.
        args = uhd.usrp.StreamArgs(fmt, 'sc16')                      # Choose host encoding fmt while keeping SC16 transport over USB.
        args.channels = [0, 1]                                       # Stream both coherent receiver channels together.
        streamer = sensor.get_rx_stream(args)                        # Create the native dual-channel receive stream.
        n = min(CAPACITY, streamer.get_max_num_samps() * RX_BUFFER_PACKETS)              # Bound the receive buffer by both packet grouping and shared-slot capacity.
        dtype = np.int32 if fmt == 'sc16' else np.complex64          # Packed SC16 occupies four bytes per complex sample, or use FC32.
        slots = np.frombuffer(memory, dtype=dtype).reshape(SLOTS, 2, CAPACITY)           # View shared bytes as slots, two channels and sample positions without a copy.
        buf = np.empty((2, n), dtype=dtype)                          # Allocate reusable UHD receive storage for both channels.
        md = uhd.types.RXMetadata()                                  # UHD fills metadata with receive status and errors for each call.
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)   # Configure continuous receive streaming.
        cmd.stream_now = False                                       # Request a scheduled device-time start rather than an immediate start.
        cmd.time_spec = sensor.get_time_now() + uhd.types.TimeSpec(RX_START_DELAY)       # Give the device a short lead time before synchronous receive startup.
        if stop.is_set(): return                                     # Honor cancellation before issuing a native stream command.
        streamer.issue_stream_cmd(cmd)                               # Start continuous acquisition on the device.
        conn.send(('ready',))                                        # Notify the parent that native setup completed successfully.
        # Track free slot ownership and absolute input sample positions.
        # If the parent falls behind, report the gap instead of overwriting unread samples.
        free = list(range(SLOTS))                                    # Keep a pool of shared slots whose previous contents are no longer in use.
        index = 0                                                    # Monotonic receive sample index shared with synchronization and recording.
        dropped = 0                                                  # Accumulate samples lost when shared-memory slots are exhausted.
        while not stop.is_set():                                     # Receive continuously until the parent signals shutdown.
            while conn.poll(): free.append(conn.recv())              # Reclaim slots acknowledged by the parent before the next receive.
            got = streamer.recv(buf, md, RX_TIMEOUT)                 # Fill both channels and return the actual received sample count.
            if md.error_code == uhd.types.RXMetadataErrorCode.timeout: continue          # A receive timeout alone is not a valid data block.
            if md.error_code != uhd.types.RXMetadataErrorCode.none:  # Treat any other hardware receive error as a stream discontinuity.
                conn.send(('gap', 'overflow' if md.error_code == uhd.types.RXMetadataErrorCode.overflow else 'receive error'))   # Notify the parent to reset alignment and recorder continuity.
                continue
            if got <= 0: continue                                    # Ignore empty receive blocks.
            start = index                                            # Save the absolute index of the first sample in this block.
            index += got                                             # Advance the receive counter even if the block cannot be published.
            if not free:                                             # No shared slot is free; drop the entire paired block rather than overwrite unread data.
                dropped += got                                       # Accumulate the missing samples for the next successful message.
                continue
            slot = free.pop()                                        # Reserve one acknowledged slot from the free pool.
            slots[slot, :, :got] = buf[:, :got]                      # Copy both channels into the reserved shared-memory slot.
            conn.send(('data', slot, start, got, dropped))           # Publish only slot metadata through the pipe, not the full IQ array.
            dropped = 0                                              # Accumulate samples lost when shared-memory slots are exhausted.
    except Exception as exc:
        try: conn.send(('error', str(exc)))                          # Propagate the native setup or streaming failure to the parent.
        except (OSError, EOFError): pass                             # The parent may already have disconnected during shutdown.
    finally:
        if streamer is not None:
            try: streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))              # Best-effort stop of native streaming before process exit.
            except Exception: pass                                   # Cleanup must not hide an earlier hardware error.
        conn.close()                                                 # Release the child end of the IPC pipe.


# Bridge isolated UHD acquisition into the application receiver thread.
# The parent forwards owned IQ to recording, scope and PSS consumers, while enforcing timeout and cleanup.
def run_online_receiver(rate, frequency, gains, serial, data_queue, stop_event, state, recorder, ready, *, child_target=radio_child):
    fmt = str(config.ONLINE_B210_FILE_TYPE).lower()                  # Normalize the configured host IQ encoding name.
    if fmt not in ('sc16', 'fc32'): raise ValueError('Invalid UHD CPU format')           # Reject unsupported native CPU sample formats before allocating memory.
    dtype = np.int32 if fmt == 'sc16' else np.complex64              # Packed SC16 occupies four bytes per complex sample, or use FC32.
    # Launch an isolated radio process with bounded shared storage.
    # This keeps native UHD discovery and streaming out of the GUI interpreter.
    ctx = mp.get_context('spawn')                                    # Start a fresh interpreter to isolate UHD from Qt and existing threads.
    memory = ctx.RawArray('b', SLOTS * 2 * CAPACITY * np.dtype(dtype).itemsize)          # Allocate a bounded shared byte buffer large enough for both channels.
    slots = np.frombuffer(memory, dtype=dtype).reshape(SLOTS, 2, CAPACITY)               # View shared bytes as slots, two channels and sample positions without a copy.
    parent, child = ctx.Pipe()                                       # Create two connected pipe endpoints for slot ownership and status messages.
    stop = ctx.Event()                                               # A multiprocessing event lets the parent request native stream shutdown.
    proc = ctx.Process(target=child_target, args=(child, memory, stop, rate, frequency, gains, serial, fmt), daemon=True)        # Configure the isolated radio child with shared storage and device settings.
    scope = RXScopeHistory(state, dtype)                             # Maintain a bounded receiver trace in the original host sample format.
    started = False                                                  # Distinguish process creation from a successful start for cleanup.
    try:
        proc.start()                                                 # Launch UHD discovery asynchronously in the child process.
        started = True                                               # Remember that the child must be joined or terminated on exit.
        child.close()                                                # The parent does not need its duplicate of the child pipe endpoint.
        # Receive status and shared-buffer notifications until the session stops.
        # A setup deadline protects the GUI from a native connection call that never completes.
        deadline = time.monotonic() + float(config.USRP_CONNECT_TIMEOUT_S)               # Calculate a monotonic setup timeout independent of wall-clock changes.
        while not stop_event.is_set():                               # The parent receiver thread handles messages until the session stops.
            if not ready.is_set() and time.monotonic() >= deadline:  # Bound connection time only until native stream setup reports ready.
                raise TimeoutError('USRP connection timed out; check USB and power.')
            if not parent.poll(0.05):                                # Wait briefly for IPC rather than blocking indefinitely during Stop.
                if not proc.is_alive(): raise RuntimeError('USRP receiver exited unexpectedly')              # Treat an unexpected child exit as a session failure.
                continue
            try: msg = parent.recv()                                 # Read one control or shared-slot metadata message from the child.
            except EOFError: raise RuntimeError('USRP receiver disconnected') from None  # Convert unexpected pipe closure into a clear receiver error.
            kind = msg[0]                                            # The first tuple field identifies the message type.
            if kind == 'ready': ready.set()                          # Signal successful setup to the GUI session state.
            elif kind == 'error': raise RuntimeError(msg[1])         # Forward the child's readable failure reason to the receiver worker handler.
            elif kind == 'gap':                                      # A hardware error breaks sample continuity even if the process stays alive.
                state.rx_error('overflows' if msg[1] == 'overflow' else 'errors')        # Increment the corresponding health counter.
                if recorder is not None: recorder.on_uhd_gap(msg[1])                     # Mark the raw recording discontinuous if recording is active.
                state.mark_uhd_gap(); scope.reset()                  # Advance the continuity token and clear the live scope across the gap.
            # Transfer ownership of a complete paired IQ block.
            # The parent copies the slot before acknowledgment, then fans out to recording, scope and PSS consumers.
            elif kind == 'data':                                     # A valid message refers to one filled shared-memory slot.
                _, slot, start, got, dropped = msg                   # Unpack message type, slot index, absolute start, length and preceding loss.
                raw = slots[slot, :, :got].copy()                    # Own a private paired block before returning the shared slot to the child.
                parent.send(slot)                                    # Acknowledge the slot so the child may safely reuse it.
                if dropped:                                          # Report IPC backlog loss before handing the new block to consumers.
                    state.rx_received(dropped); state.dropped_samples(dropped); state.mark_rx_gap(); scope.reset()               # Update counters, invalidate alignment and reset trace continuity after dropped samples.
                    if recorder is not None: recorder.on_uhd_gap('receiver IPC backlog')                     # Record the shared-memory backlog gap in recording metadata.
                state.rx_received(got)                               # Count the newly received samples per channel.
                if recorder is not None: recorder.accept(start, raw)                     # Give the asynchronous recorder the original host-format paired block.
                try:
                    if data_queue.full(): raise queue.Full           # Do not wait on a saturated live PSS queue.
                    iq = sc16_to_fc32(raw) if fmt == 'sc16' else raw                     # Normalize packed integer IQ to complex64 for synchronization and radar DSP.
                    data_queue.put_nowait((start, iq, state.rx_gap_token()))             # Publish indexed complex samples with the continuity generation to PSS.
                except queue.Full:                                   # Apply the queue backpressure or drop policy instead of blocking unexpectedly.
                    state.dropped_samples(got); state.mark_rx_gap()  # Count a full-queue drop and force downstream reacquisition.
                scope.append(raw)                                    # Append the original receive block to the bounded live scope history.
    finally:
        # Request native streaming shutdown and release process resources.
        # Escalate from graceful join to termination only if the child remains blocked.
        stop.set()                                                   # Ask the native radio child to stop before releasing IPC resources.
        if started:
            proc.join(1.5)                                           # Allow a bounded graceful shutdown of the radio child.
            if proc.is_alive(): proc.terminate(); proc.join(1)       # Terminate a blocked native process if it did not stop gracefully.
            if proc.is_alive(): proc.kill(); proc.join()             # Force exit only if termination failed.
        parent.close(); child.close()                                # Release both local pipe endpoints during final cleanup.
        scope.publish(force=True)                                    # Publish the last available receiver trace before the worker exits.
