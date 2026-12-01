# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import unittest                                                      # Standard Python regression-test framework.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from rd_color_scale import rd_color_scale                            # Calculate a shared relative dB scale for both RD views.

# Group regression checks for RDScaleTest.
# The test suite protects these behaviors without requiring an interactive GUI.
class RDScaleTest(unittest.TestCase):
    # Verify manual shared reference.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_manual_shared_reference(self):
        pair = {'rd_tapered': np.array([[-50., 10.]]), 'rd': np.array([[-70., 5.]])}     # Group the named values into a dictionary for later lookup.
        self.assertEqual(rd_color_scale(pair, 'manual', (-80, 5)), (10., -80., 5.))      # Assert exact equality so an unexpected behavior fails the test.
    # Verify auto and invalid values.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_auto_and_invalid_values(self):
        pair = {'rd_tapered': np.array([[-50., 10., np.nan]]), 'rd': np.array([[-70., 15., -np.inf]])}       # Group the named values into a dictionary for later lookup.
        ref, low, high = rd_color_scale(pair, 'auto')
        self.assertEqual(ref, 10.)                                   # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(high, 5.)                                   # Assert exact equality so an unexpected behavior fails the test.
        self.assertLess(low, high)                                   # Check that the measured value stays below the allowed upper bound.
        self.assertEqual(rd_color_scale({'rd':np.ones((2,2))}, 'auto'), (1., -1., 0.))   # Assert exact equality so an unexpected behavior fails the test.
    # Verify bad limits.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_bad_limits(self):
        with self.assertRaises(ValueError):                          # Require the enclosed operation to raise the expected exception.
            rd_color_scale({}, 'manual', (0,0))
