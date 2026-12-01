# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import unittest                                                      # Standard Python regression-test framework.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from read_data import selected_usrp_serial, usrp_device_args         # Build input sources and transfer indexed IQ blocks.

# Group regression checks for USRPAutoTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class USRPAutoTests(unittest.TestCase):
    # Verify auto ignores serial.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_auto_ignores_serial(self):
        self.assertTrue(config.USRP_AUTO)                            # Require the tested condition to be true.
        for serial in ('31DB55E', '', 'invalid serial!'):
            self.assertNotIn('serial=', usrp_device_args(selected_usrp_serial(True, serial)))                # Verify the unwanted value is absent.
    # Verify manual serial.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_manual_serial(self):
        self.assertTrue(usrp_device_args(selected_usrp_serial(False, ' 31DB55E ')).endswith(',serial=31DB55E'))                  # Require the tested condition to be true.
        with self.assertRaises(ValueError):                          # Require the enclosed operation to raise the expected exception.
            usrp_device_args(selected_usrp_serial(False, ''))
