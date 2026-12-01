# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
import time                                                          # Monotonic clocks and playback timing.
import unittest                                                      # Standard Python regression-test framework.
from unittest.mock import patch                                      # Replace external hardware or GUI objects with controllable test doubles.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from sensing_state import SensingState                               # Publish thread-safe numerical snapshots and monitoring counters.
from online_receiver import run_online_receiver, CAPACITY, SLOTS     # Isolate live UHD setup and streaming from the GUI.


# Implement fake radio for this module.
# The following code is exercised by the automated regression suite.
def fake_radio(conn, memory, stop, rate, frequency, gains, serial, fmt):
    if serial == 'error':
        conn.send(('error', 'No USRP found')); return
    if serial == 'hang':
        stop.wait(10); return
    time.sleep(.15)
    conn.send(('ready',))
    dtype = np.int32 if fmt == 'sc16' else np.complex64
    a = np.frombuffer(memory, dtype=dtype).reshape(SLOTS, 2, CAPACITY)                   # Reinterpret the array dimensions without changing sample order.
    a[0, :, :16] = 123
    conn.send(('data', 0, 0, 16, 0))
    stop.wait(10)


# Group regression checks for OnlineReceiverTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class OnlineReceiverTests(unittest.TestCase):
    # Implement setup receiver for this module.
    # The following code is exercised by the automated regression suite.
    def setup_receiver(self, serial):
        q = queue.Queue(); stop = threading.Event(); ready = threading.Event()           # Create a bounded thread-safe producer/consumer queue.
        state = SensingState(sample_rate=15.36e6)
        errors = []                                                  # Start an empty list for the results collected below.
        # Run.
        # The following code is exercised by the automated regression suite.
        def run():
            try:
                run_online_receiver(15.36e6, 3.6e9, (10, 10), serial, q, stop, state, None, ready, child_target=fake_radio)
            except Exception as exc: errors.append(exc)
        t = threading.Thread(target=run); t.start()                  # Configure a worker thread and the function it will execute.
        return q, stop, ready, errors, t

    # Verify delayed connection and iq.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_delayed_connection_and_iq(self):
        q, stop, ready, errors, t = self.setup_receiver('auto')
        try:
            self.assertFalse(ready.is_set())                         # Require the tested condition to be false.
            self.assertTrue(ready.wait(8))                           # Require the tested condition to be true.
            start, iq, token = q.get(timeout=5)                      # Read the requested dictionary entry, with a fallback if it is absent.
            self.assertEqual(start, 0); self.assertEqual(iq.shape, (2,16))               # Assert exact equality so an unexpected behavior fails the test.
            expected = 123 / 32768 if config.ONLINE_B210_FILE_TYPE == 'sc16' else 123
            np.testing.assert_allclose(iq, expected)                 # Compare numerical arrays with the specified floating-point tolerance.
        finally: stop.set(); t.join(5)                               # Signal the event to waiting threads or processes.
        self.assertFalse(t.is_alive()); self.assertFalse(errors)     # Require the tested condition to be false.

    # Verify connection error.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_connection_error(self):
        q, stop, ready, errors, t = self.setup_receiver('error')
        t.join(8)                                                    # Wait for the worker to exit before releasing shared resources.
        self.assertFalse(t.is_alive()); self.assertFalse(ready.is_set())                 # Require the tested condition to be false.
        self.assertIn('No USRP found', str(errors[0]))               # Check membership in the expected collection or message.

    # Verify connection cancel.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_connection_cancel(self):
        q, stop, ready, errors, t = self.setup_receiver('hang')
        time.sleep(.3); stop.set(); t.join(5)
        self.assertFalse(t.is_alive()); self.assertFalse(ready.is_set()); self.assertFalse(errors)           # Require the tested condition to be false.

    # Verify connection timeout.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_connection_timeout(self):
        with patch.object(config, 'USRP_CONNECT_TIMEOUT_S', .5):
            q, stop, ready, errors, t = self.setup_receiver('hang'); t.join(8)
        self.assertFalse(t.is_alive()); self.assertIsInstance(errors[0], TimeoutError)   # Require the tested condition to be false.
