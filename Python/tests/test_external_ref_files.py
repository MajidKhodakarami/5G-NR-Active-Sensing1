"""Verify external RefFiles naming and rate-dependent fallback paths without UHD or Qt."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
from tempfile import TemporaryDirectory                              # Create isolated temporary test recordings and directories.
import unittest                                                      # Standard Python regression-test framework.
import shutil                                                        # Import shutil helpers for this module.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.

import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from dsp.pss_detector import PSSDetector                             # Correlate reference samples with PSS templates.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from read_data import create_source                                  # Build input sources and transfer indexed IQ blocks.

ROOT = Path(__file__).resolve().parents[1]


# Group regression checks for ExternalReferenceFiles.
# The test suite protects these behaviors without requiring an interactive GUI.
class ExternalReferenceFiles(unittest.TestCase):
    # Verify default names and sibling location.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_default_names_and_sibling_location(self):
        self.assertEqual(config.REF_FILES_DIR, ROOT.parent / 'RefFiles')                 # Assert exact equality so an unexpected behavior fails the test.
        for rate, suffix in ((15.36e6, '512'), (30.72e6, '1024')):
            a, b = config.default_offline_files(rate)
            self.assertEqual(a, config.REF_FILES_DIR / f'ch0_nr_reference_200ms_{suffix}.fc32')              # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(b, config.REF_FILES_DIR / f'ch1_nr_multitarget_echo_200ms_{suffix}.fc32')       # Assert exact equality so an unexpected behavior fails the test.

    # Verify new PSS names load both rates.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_new_pss_names_load_both_rates(self):
        with TemporaryDirectory() as directory:
            refs = Path(directory)                                   # Represent the filesystem location as a Path object.
            for rate, length in ((15.36e6, 512), (30.72e6, 1024)):
                for nid in range(3):                                 # Iterate over the requested nid indices.
                    shutil.copyfile(ROOT / 'pss_refs' / f'pss_{nid}_{length}.fc32',
                                    refs / f'pss_nid2_{nid}_{length}.fc32')
                detector = PSSDetector(refs, sample_rate=rate)
                self.assertEqual(detector.reference_length, length)  # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(detector.M, 256)                    # Assert exact equality so an unexpected behavior fails the test.

    # Verify missing templates are reported.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_missing_templates_are_reported(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'pss_nid2_0_512.fc32'):       # Require the enclosed operation to raise the expected exception.
                PSSDetector(directory, sample_rate=15.36e6)

    # Verify reject mismatched standaRD recording profile.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_reject_mismatched_standard_recording_profile(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)                                 # Represent the filesystem location as a Path object.
            samples = np.zeros(614400, dtype=np.complex64)           # Initialize an array of the requested shape and dtype with zeros.
            names = [folder / f'ch{i}_{"nr_reference" if i == 0 else "nr_multitarget_echo"}_200ms_512.fc32'  # Collect the matching items using a list comprehension.
                     for i in range(2)]
            for name in names:
                samples.tofile(name)
            with self.assertRaisesRegex(ValueError, '512-sample NR profile'):            # Require the enclosed operation to raise the expected exception.
                create_source(30.72e6, 3604.8e6, (40, 60), mode='offline',
                              reference=names[0], echo=names[1])

    # Verify default file sources follow rate.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_default_file_sources_follow_rate(self):
        # Initialize 20 ms zeroed test recordings in a temporary sister directory, then use the same API path resolution as GUI playback (without UHD/Qt).
        # The controlled inputs and resulting assertions protect this behavior from regression.
        with TemporaryDirectory() as directory:
            folder = Path(directory)                                 # Represent the filesystem location as a Path object.
            # Explicit filenames are independent of configured initial default rate.
            # The controlled inputs and resulting assertions protect this behavior from regression.
            for rate, suffix in ((15.36e6, '512'), (30.72e6, '1024')):
                g = get_nr_profile(rate)                             # Retrieve the shared CP and symbol timing for the selected sample rate.
                names = [folder / f'ch{i}_{suffix}.fc32' for i in range(2)]              # Collect the matching items using a list comprehension.
                zero = np.zeros(g.frame_samples, dtype=np.complex64)                     # Initialize an array of the requested shape and dtype with zeros.
                for name in names:
                    zero.tofile(name)
                source = create_source(rate, 3604.8e6, (40, 60), mode='offline',
                                       reference=names[0], echo=names[1])
                self.assertEqual(source.reference, names[0])         # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(source.echo, names[1])              # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(source.block_samples, round(rate / 1000))               # Assert exact equality so an unexpected behavior fails the test.


# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__ == '__main__':                                           # Run the entry point only when this file is executed directly.
    unittest.main()
