"""Cooperative source/DSP pause at block and CPI boundaries.

One session owns this gate. Offline work is retained; online queued work is
 discarded on pause and new live jobs are suppressed until resume or step.
"""
# Load the dependencies used by this module.
# The GUI and worker threads share a session-local pause and single-step gate.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.


# Coordinate acquisition pause, resume and one-CPI stepping.
# A condition lock serializes GUI commands with the input and DSP workers.
class AcquisitionPause:
    # Initialize a fresh gate for one acquisition session.
    # The worker checkpoints and GUI status share these protected flags.
    def __init__(self, offline):
        self.offline = bool(offline)                                 # Store whether this session can pause the actual sample source.
        self._lock = threading.Condition()                           # A condition combines a lock with notifications for sleeping workers.
        self._paused = False                                         # Begin with normal acquisition and DSP scheduling.
        self._step = False                                           # Cancel any outstanding single-step request.
        self._busy = False                                           # Track whether the DSP worker has reserved an active job.
        self._completed_step = 0                                     # Count completed single-step requests for the GUI.

    # Read the gate status atomically.
    # The GUI uses this tuple to enable player and acquisition controls.
    def snapshot(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            return self._paused, self._step, self._busy, self._completed_step            # Read a coherent gate state while holding the condition lock.

    # Pause the session according to its source mode.
    # Offline preserves pending IQ/CPI work; live mode discards stale queued radar jobs.
    def pause(self, jobs):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self._paused = True                                      # Block ordinary radar dispatch; offline workers also pause their input checkpoints.
            self._step = False                                       # Cancel any outstanding single-step request.
            dropped = 0                                              # Count pending live DSP jobs discarded by this pause.
            if not self.offline:                                     # Live IQ cannot be held indefinitely; flush queued jobs rather than replay old data.
                while True:                                          # Drain pending jobs until the nonblocking queue reports empty.
                    try:
                        jobs.get_nowait()                            # Discard one queued CPI without blocking the GUI thread.
                        dropped += 1                                 # Include the discarded job in the pause result.
                    except queue.Empty:                              # An empty queue is expected while waiting for the producer.
                        break
            self._lock.notify_all()                                  # Wake every waiting worker to recheck the protected gate state.
            return dropped                                           # Tell the caller how many queued live jobs were removed.

    # Reopen ordinary acquisition and DSP scheduling.
    # Waiting offline and DSP workers receive a condition notification.
    def resume(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self._paused = self._step = False                        # Clear both the paused state and any single-step flag atomically under the lock.
            self._lock.notify_all()                                  # Wake every waiting worker to recheck the protected gate state.

    # Request one more processed radar CPI during pause.
    # The DSP worker consumes this request when it finishes its reserved job.
    def request_step(self):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if not self._paused or self._step or self._busy:         # Reject stepping while running, already requested or still busy.
                return False
            self._step = True                                        # Permit one selected CPI to pass through the paused gate.
            self._lock.notify_all()                                  # Wake every waiting worker to recheck the protected gate state.
            return True

    # Cooperatively stop offline input at safe checkpoints.
    # The live receiver never waits here, so radio samples can keep flowing.
    def wait_input(self, stop):
        """Offline reader/PSS checkpoints; online acquisition never waits."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            while self.offline and self._paused and not self._step and not stop.is_set():                    # Offline reader/PSS waits only while paused without a step or stop request.
                self._lock.wait(.05)                                 # Release the lock while waiting; recheck shutdown at least every 50 ms.
            return not stop.is_set()                                 # Let the caller proceed only while the session is not stopping.

    # Offer a live CPI without racing with GUI pause commands.
    # The protected decision and queue insertion prevent multiple paused steps.
    def submit_online(self, jobs, item):
        """Serialize pause and live dispatch. Return false for paused drops."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            if self._paused and (not self._step or self._busy or not jobs.empty()):      # Suppress live jobs during pause except one requested, unreserved step.
                return False
            jobs.put_nowait(item)                                    # Enqueue an aligned CPI atomically with the pause decision.
            self._lock.notify_all()                                  # Wake every waiting worker to recheck the protected gate state.
            return True

    # Reserve a permitted queued CPI for the radar worker.
    # The condition handles pause, step, producer EOF and session cancellation.
    def take_job(self, jobs, stop, done):
        """Atomically reserve one CPI; a step never starts a second job."""
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            while not stop.is_set():                                 # Keep waiting for a permitted job until shutdown.
                if done is not None and done.is_set() and jobs.empty():                  # Exit cleanly after the producer finishes and no pending job remains.
                    self._step = False                               # Cancel any outstanding single-step request.
                    return None
                if not self._paused or self._step:                   # Reserve work in normal running mode or for the requested single step.
                    try:
                        item = jobs.get_nowait()                     # Fetch a queued CPI without holding the gate in a blocking queue call.
                    except queue.Empty:                              # An empty queue is expected while waiting for the producer.
                        pass
                    else:
                        self._busy = True                            # Mark the job reserved before releasing the condition lock.
                        return item, self._paused and self._step     # Return the job and whether completion must end a single step.
                self._lock.wait(.02)                                 # Temporarily release the lock and check for work or shutdown again.
            return None

    # Release the active CPI reservation.
    # A completed step closes the gate and notifies the GUI and waiting workers.
    def finish_job(self, stepped):
        with self._lock:                                             # Acquire the shared-state lock; the with block releases it even on exceptions.
            self._busy = False                                       # Track whether the DSP worker has reserved an active job.
            if stepped:                                              # A completed single-step job consumes the outstanding request.
                self._completed_step += 1                            # Advance the completion counter observed by the GUI.
                self._step = False                                   # Cancel any outstanding single-step request.
            self._lock.notify_all()                                  # Wake every waiting worker to recheck the protected gate state.
