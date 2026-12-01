"""Regression smoke tests for both 30-kHz-SCS receiver sample-rate profiles.

Run from the project directory: python -m unittest discover -s tests -v
No UHD, Qt, OAI transmitter or external recording is required.
"""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import unittest                                                      # Standard Python regression-test framework.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.

from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.symbol_matrix import build_symbol_matrix                    # Segment CP-inclusive IQ into native OFDM symbol grids.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.pss_detector import PSSDetector                             # Correlate reference samples with PSS templates.
from dsp.frame_sync import FrameSync                                 # Track PSS timing and assemble aligned paired CPIs.
from dsp.matlab_pipeline import process_cpi                          # Run the complete numerical pipeline for one aligned CPI.

REFS = Path(__file__).resolve().parents[1] / 'pss_refs'


# Group regression checks for SampleRateProfiles.
# The test suite protects these behaviors without requiring an interactive GUI.
class SampleRateProfiles(unittest.TestCase):
    # Verify geometry.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_geometry(self):
        for rate, rb, width, frame in ((15.36e6, 24, 556, 307200),
                                       (30.72e6, 51, 1112, 614400)):
            with self.subTest(rate=rate):
                g = get_nr_profile(rate)                             # Retrieve the shared CP and symbol timing for the selected sample rate.
                self.assertEqual((g.prbs, g.width, g.frame_samples), (rb, width, frame))                     # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(g.slot_samples, frame // 40)        # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(g.long_symbol + 13 * g.short_symbol, g.slot_samples)    # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(g.symbol_starts.shape, (560,))      # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(g.symbol_lengths.shape, (560,))     # Assert exact equality so an unexpected behavior fails the test.

    # Verify segmentation preserves all input samples.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_segmentation_preserves_all_input_samples(self):
        for rate in (15.36e6, 30.72e6):
            with self.subTest(rate=rate):
                g = get_nr_profile(rate)                             # Retrieve the shared CP and symbol timing for the selected sample rate.
                samples = np.arange(g.frame_samples, dtype=np.float32).astype('complex64')                   # Convert array values to 'complex64'.
                matrix = build_symbol_matrix(samples, rate)
                restored = np.concatenate([matrix[:, 0].reshape(40, g.long_symbol)[:, :, None]               # Flatten the array in index order for the next operation.
                                           .reshape(40, g.long_symbol),
                                           matrix[:, 1:, :g.short_symbol].reshape(40, 13*g.short_symbol)], axis=1).ravel()
                np.testing.assert_array_equal(restored, samples)     # Require exact equality of the numerical arrays and their shapes.
                np.testing.assert_array_equal(matrix[:, 1:, g.short_symbol:], 0)         # Require exact equality of the numerical arrays and their shapes.

    # Verify PSS frame boundaries.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_pss_frame_boundaries(self):
        for rate in (15.36e6, 30.72e6):
            with self.subTest(rate=rate):
                g = get_nr_profile(rate)                             # Retrieve the shared CP and symbol timing for the selected sample rate.
                t = np.fromfile(REFS / f'pss_0_{g.pss_length}.fc32', dtype=np.complex64)                     # Read raw binary values using the specified sample encoding.
                iq = np.zeros((2, 3*g.frame_samples), dtype=np.complex64)                # Initialize an array of the requested shape and dtype with zeros.
                for k in range(3):                                   # Iterate over the requested k indices.
                    offset = k*g.frame_samples + 2200*g.sample_factor
                    iq[0, offset:offset+g.pss_length] = t
                    iq[1, offset:offset+g.pss_length] = t * .5
                detector = PSSDetector(REFS, rate)
                sync = FrameSync(sample_rate=rate)
                starts=[]                                            # Start an empty list for the results collected below.
                block=int(rate/1000)                                 # Convert the input to an integer.
                for index in range(0, iq.shape[1], block):           # Iterate over the requested index indices.
                    samples=iq[:, index:index+block]
                    sync.append(index, samples)                      # Append this item to the collection in chronological order.
                    detector.process(samples[0], start=index, search_all=not sync.locked,
                                     acquisition_id=sync.pss_id if sync.locked else None)
                    sync.observe(index, detector.scope_output(), stride=detector.decimation,
                                 phase=detector.score_phase+detector.decimation-1,
                                 full_samples=samples.shape[1])
                    if sync.frame_ready():
                        starts.append(sync.frame_start)              # Append this item to the collection in chronological order.
                        sync.pop_frame(copy=False)
                    if len(starts)==2:
                        break
                self.assertEqual(starts, [0, g.frame_samples])       # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(sync.misses, 0)                     # Assert exact equality so an unexpected behavior fails the test.

    # Verify CPI with full processing chain.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_cpi_with_full_processing_chain(self):
        for rate in (15.36e6, 30.72e6):
            with self.subTest(rate=rate):
                g=get_nr_profile(rate)                               # Retrieve the shared CP and symbol timing for the selected sample rate.
                rng=np.random.default_rng(12)                        # Create a reproducible random generator when a seed is supplied.
                x=(rng.standard_normal(g.frame_samples)+1j*rng.standard_normal(g.frame_samples)).astype('complex64')*.01
                y=(.4*x + np.roll(x, 3)*.08).astype('complex64')     # Convert array values to 'complex64'.
                result=process_cpi(x, y, SensingConfig(sample_rate=rate))                # Run the numerical radar chain on the complete aligned pair of IQ streams.
                self.assertEqual(result.reference.shape, (40,14,g.width))                # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(result.range.main.shape[0], 560)    # Assert exact equality so an unexpected behavior fails the test.
                self.assertEqual(result.doppler.tapered.shape[0], 512)                   # Assert exact equality so an unexpected behavior fails the test.
                self.assertAlmostEqual(float(result.range.range_axis_m[1]), 299792458/(2*rate), places=5)    # Compare floating-point values within the test tolerance.
                self.assertTrue(np.all(np.isfinite(result.rd_clean)))                    # Require the tested condition to be true.


# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__ == '__main__':                                           # Run the entry point only when this file is executed directly.
    unittest.main()
