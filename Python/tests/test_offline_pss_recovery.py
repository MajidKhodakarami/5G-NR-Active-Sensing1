"""Regression tests for lossless offline PSS acquisition and frequency reacquisition."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
import unittest                                                      # Standard Python regression-test framework.
from unittest.mock import patch                                      # Replace external hardware or GUI objects with controllable test doubles.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.

import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from dsp.pss_detector import PSSDetector                             # Correlate reference samples with PSS templates.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from process_data import ProcessData                                 # Run synchronization and numerical radar worker threads.
from sensing_state import SensingState                               # Publish thread-safe numerical snapshots and monitoring counters.

REFS = Path(__file__).resolve().parents[1] / 'pss_refs'


# Group regression checks for OfflinePssRecovery.
# The test suite protects these behaviors without requiring an interactive GUI.
class OfflinePssRecovery(unittest.TestCase):
    # Verify offline quality does not change online.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_offline_quality_does_not_change_online(self):
        for rate, original_decimation, offline_decimation in (
            (15.36e6, 2, 2), (30.72e6, 4, 2)):
            state = SensingState(rate)
            live = ProcessData(REFS, rate, state, offline=False)
            recorded = ProcessData(REFS, rate, state, offline=True)
            self.assertEqual(live.pss.decimation, original_decimation)                   # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(recorded.pss.decimation, offline_decimation)                # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(recorded.pss.M, int(rate / 30_000) // offline_decimation)   # Assert exact equality so an unexpected behavior fails the test.

    # Verify online 30m detector remains unchanged.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_online_30m_detector_remains_unchanged(self):
        self.assertEqual(PSSDetector(REFS, sample_rate=30.72e6).decimation, 4)           # Assert exact equality so an unexpected behavior fails the test.

    # Run stream.
    # The following code is exercised by the automated regression suite.
    def _run_stream(self, rate, frequencies=(0,)*6, wraps=False, interval=1000, expected_jobs=None):
        geometry = get_nr_profile(rate)                              # Retrieve the shared CP and symbol timing for the selected sample rate.
        template = np.fromfile(REFS / f'pss_0_{geometry.pss_length}.fc32', dtype=np.complex64)               # Read raw binary values using the specified sample encoding.
        stream = np.zeros((2, geometry.frame_samples * len(frequencies)), np.complex64)  # Initialize an array of the requested shape and dtype with zeros.
        for k, freq in enumerate(frequencies):                       # Visit each value with its zero-based loop index.
            i = k * geometry.frame_samples + 2200 * geometry.sample_factor
            shifted = template * np.exp(2j*np.pi*freq*np.arange(template.size)/rate)
            stream[0, i:i + template.size] = shifted
            stream[1, i:i + template.size] = 0.5*shifted
        state = SensingState(rate)
        p = ProcessData(REFS, rate, state, offline=True)
        p.set_process_every_n_cpi(interval)
        iq_queue = queue.Queue(maxsize=4)                            # Create a bounded thread-safe producer/consumer queue.
        cpi_queue = queue.Queue(maxsize=16)                          # Create a bounded thread-safe producer/consumer queue.
        stop = threading.Event()                                     # Create a thread/process event to signal lifecycle changes.
        done = threading.Event()                                     # Create a thread/process event to signal lifecycle changes.
        worker = threading.Thread(target=p.run, args=(iq_queue, stop, cpi_queue, done))  # Configure a worker thread and the function it will execute.
        worker.start()                                               # Start the configured worker, timer or session operation.
        block = int(rate/1000)                                       # Convert the input to an integer.
        for iteration in range(2 if wraps else 1):                   # Iterate over the requested iteration indices.
            for off in range(0, stream.shape[1], block):             # Iterate over the requested off indices.
                item = (iteration*stream.shape[1]+off,               # Group related values in an immutable tuple.
                        np.ascontiguousarray(stream[:, off:off+block]), iteration)
                iq_queue.put(item, timeout=30)
        done.set()                                                   # Signal the event to waiting threads or processes.
        worker.join(timeout=45)                                      # Wait for the worker to exit before releasing shared resources.
        if worker.is_alive():
            stop.set()                                               # Signal the event to waiting threads or processes.
            worker.join(timeout=10)                                  # Wait for the worker to exit before releasing shared resources.
            self.fail('Offline PSS worker did not drain')
        self.assertEqual(p.pss_processing_errors,0)                  # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(p.cpi_seen_count,len(frequencies) * (2 if wraps else 1))        # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(state.health_snapshot()['dropped_samples'],0)                   # Assert exact equality so an unexpected behavior fails the test.
        if expected_jobs is not None:
            self.assertEqual([number for number, _ in list(cpi_queue.queue)], expected_jobs)                 # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(p.cpi_skipped_count, p.cpi_seen_count - len(expected_jobs))                     # Assert exact equality so an unexpected behavior fails the test.
        return p

    # Verify 15m replay loops preserve all CPIs.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_15m_replay_loops_preserve_all_cpis(self):
        self._run_stream(15.36e6, wraps=True)

    # Verify 30m replay loops preserve all CPIs.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_30m_replay_loops_preserve_all_cpis(self):
        self._run_stream(30.72e6, wraps=True)

    # Verify commensurate replay rotates selected CPI.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_commensurate_replay_rotates_selected_cpi(self):
        for rate in (15.36e6, 30.72e6):
            with self.subTest(rate=rate):
                self._run_stream(rate, frequencies=(0,)*10, wraps=True,
                                 interval=10, expected_jobs=[1, 12])

    # Verify fixed stride remains available.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_fixed_stride_remains_available(self):
        with patch.object(config, 'OFFLINE_ROTATE_CPI_PHASE', False):
            self._run_stream(15.36e6, frequencies=(0,)*10, wraps=True,
                             interval=10, expected_jobs=[1, 11])

    # Verify noncommensurate replay keeps stride.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_noncommensurate_replay_keeps_stride(self):
        self._run_stream(15.36e6, frequencies=(0,)*10, wraps=True,
                         interval=3, expected_jobs=[1, 4, 7, 10, 13, 16, 19])

    # Verify single pass keeps stride.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_single_pass_keeps_stride(self):
        self._run_stream(15.36e6, frequencies=(0,)*10, interval=10,
                         expected_jobs=[1])

    # Verify 30m tracking frequency recheck.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_30m_tracking_frequency_recheck(self):
        p = self._run_stream(30.72e6, frequencies=(0,20_000,20_000,20_000,20_000,20_000))
        self.assertEqual(p.pss.locked_freq_index, 4)                 # Assert exact equality so an unexpected behavior fails the test.


# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__ == '__main__':                                           # Run the entry point only when this file is executed directly.
    unittest.main()
