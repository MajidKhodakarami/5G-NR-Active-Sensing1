# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import unittest                                                      # Standard Python regression-test framework.
from dataclasses import fields                                       # Declare structured data containers and settings with generated methods.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from process_data import PROCESS_EVERY_N_CPI, ProcessData            # Run synchronization and numerical radar worker threads.

# Group regression checks for CompactDefaultsTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class CompactDefaultsTests(unittest.TestCase):
    # Verify defaults.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_defaults(self):
        self.assertEqual(config.CLEAN_ITERATIONS, 10)                # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(SensingConfig().doppler_clean_iterations, 10)                   # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(PROCESS_EVERY_N_CPI, 10)                    # Assert exact equality so an unexpected behavior fails the test.
    # Verify energy division removed.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_energy_division_removed(self):
        names = {f.name for f in fields(SensingConfig)}              # Collect unique values satisfying the comprehension.
        self.assertNotIn('normalize_reference_energy', names)        # Verify the unwanted value is absent.
        self.assertNotIn('reference_energy_floor_db', names)         # Verify the unwanted value is absent.
        self.assertFalse(hasattr(config, 'ENABLE_REFERENCE_ENERGY_NORMALIZATION'))       # Require the tested condition to be false.
        self.assertFalse(hasattr(ProcessData, 'set_reference_energy_normalization'))     # Require the tested condition to be false.
