"""Independent physical-sample oracles for MATLAB-style trailing padding."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import unittest                                                      # Standard Python regression-test framework.
from dataclasses import replace                                      # Declare structured data containers and settings with generated methods.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.symbol_matrix import build_symbol_matrix                    # Segment CP-inclusive IQ into native OFDM symbol grids.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.tdd_mask import build_tdd_mask                              # Generate the physical TDD grid and radar eligibility mask.
from dsp.direct_path_cancel import cpi_direct_path_ls                # Fit and subtract the CPI-wide leakage model.
from dsp.range_correlation import range_correlation, correlation_fft_length, _frequency_taper                # Compute matched-filter delay correlations and the shared spectra.
from dsp.doppler_clean import diagonal_response                      # Construct measured-reference atoms and perform Doppler CLEAN.

# Group regression checks for MatlabPaddingTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class MatlabPaddingTests(unittest.TestCase):
    # Verify physical sample dpc and range.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_physical_sample_dpc_and_range(self):
        rng = np.random.default_rng(42)                              # Create a reproducible random generator when a seed is supplied.
        for rate in (15.36e6, 30.72e6):
            g = get_nr_profile(rate)                                 # Retrieve the shared CP and symbol timing for the selected sample rate.
            ref = (rng.normal(size=g.frame_samples)+1j*rng.normal(size=g.frame_samples)).astype(np.complex64)                    # Convert array values to np.complex64.
            echo = (.4j*ref+.1*np.roll(ref, 8)).astype(np.complex64)                     # Convert array values to np.complex64.
            r, y = build_symbol_matrix(ref,rate), build_symbol_matrix(echo,rate)
            for blank in (0, 5, 20):
                cfg = SensingConfig(sample_rate=rate,zero_leading_samples=blank)         # Capture the sensing parameters in an immutable per-CPI settings object.
                mask = build_tdd_mask(cfg)
                active = np.flatnonzero(mask.ravel())                # Return flattened indices of nonzero or eligible entries.
                ids = np.concatenate([np.arange(g.symbol_starts[i]+blank,g.symbol_starts[i]+g.symbol_lengths[i]) for i in active])                   # Join arrays along an existing dimension.
                rr, yy = ref[ids].astype(complex),echo[ids].astype(complex)
                expected = np.vdot(rr,yy)/((1+1e-6)*np.vdot(rr,rr))
                dpc = cpi_direct_path_ls(r,y,mask,cfg)
                self.assertTrue(dpc.gate_passed)                     # Require the tested condition to be true.
                np.testing.assert_allclose(dpc.coefficients[0],expected,rtol=1e-12,atol=1e-12)               # Compare numerical arrays with the specified floating-point tolerance.
                np.testing.assert_array_equal(dpc.echo_dpc[:,1:,g.short_symbol:],0)      # Require exact equality of the numerical arrays and their shapes.
                result = range_correlation(r,y,dpc.echo_dpc,mask,cfg)
                nr=result.grid.shape[-1]; nf=correlation_fft_length(g,nr)
                taper=_frequency_taper(rate,nf,g.occupied_bandwidth_hz,'blackman')
                for s,m in ((0,0),(0,1),(7,5),(32,7)):
                    i=s*14+m; a=g.symbol_starts[i]; n=g.symbol_lengths[i]
                    x=ref[a:a+n].astype(complex); z=echo[a:a+n].astype(complex)-expected*x                   # Convert array values to complex.
                    x[:blank]=0; z[:blank]=0
                    X=np.fft.fft(x,nf); H=taper*sum(abs(X)**2)/sum(taper*abs(X)**2)
                    want=np.fft.ifft(np.fft.fft(z,nf)*X.conj()*H)[:nr]                   # Select the requested contiguous slice from the source sequence.
                    np.testing.assert_allclose(result.grid[s,m],want,rtol=2e-6,atol=2e-5)                    # Compare numerical arrays with the specified floating-point tolerance.

    # Verify blanked atom matches explicit echo.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_blanked_atom_matches_explicit_echo(self):
        rng=np.random.default_rng(43)                                # Create a reproducible random generator when a seed is supplied.
        for rate in (15.36e6,30.72e6):
            g=get_nr_profile(rate); cfg=SensingConfig(sample_rate=rate,zero_leading_samples=20)              # Retrieve the shared CP and symbol timing for the selected sample rate.
            ref=(rng.normal(size=g.frame_samples)+1j*rng.normal(size=g.frame_samples)).astype(np.complex64)  # Convert array values to np.complex64.
            mask=build_tdd_mask(cfg); nr=12; nf=correlation_fft_length(g,nr)
            taper=_frequency_taper(rate,nf,g.occupied_bandwidth_hz,'blackman')
            u=diagonal_response(ref,mask,nr,cfg)
            for s,m in ((0,0),(0,1),(7,5)):
                i=14*s+m; a=g.symbol_starts[i]; n=g.symbol_lengths[i]; x=ref[a:a+n].astype(complex); x[:20]=0
                X=np.fft.fft(x,nf); H=taper*sum(abs(X)**2)/sum(taper*abs(X)**2)
                for lag in (0,3,11):
                    ix=a+np.arange(n)-lag; z=np.zeros(n,complex); valid=(ix>=0)&(ix<len(ref)); z[valid]=ref[ix[valid]]; z[:20]=0
                    want=np.fft.ifft(np.fft.fft(z,nf)*X.conj()*H)[lag]
                    np.testing.assert_allclose(u[s,m,lag],want,rtol=1e-11,atol=1e-9)     # Compare numerical arrays with the specified floating-point tolerance.

# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__=='__main__': unittest.main()                             # Run the entry point only when this file is executed directly.
