"""Numerical oracles for the revised MATLAB-compatible DSP path."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import unittest                                                      # Standard Python regression-test framework.
from dataclasses import replace                                      # Declare structured data containers and settings with generated methods.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.tdd_mask import build_tdd_mask                              # Generate the physical TDD grid and radar eligibility mask.
from dsp.column_doppler import column_doppler, column_fft            # Estimate Doppler using phase-compensated slot-column FFTs.
from dsp.range_correlation import _frequency_taper, correlation_fft_length               # Compute matched-filter delay correlations and the shared spectra.
from dsp.doppler_clean import diagonal_response, doppler_clean       # Construct measured-reference atoms and perform Doppler CLEAN.
from dsp.matlab_pipeline import process_cpi                          # Run the complete numerical pipeline for one aligned CPI.

# Group regression checks for ColumnDcleanTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class ColumnDcleanTests(unittest.TestCase):
    # Verify fft complex equivalence.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_fft_complex_equivalence(self):
        rng=np.random.default_rng(19)                                # Create a reproducible random generator when a seed is supplied.
        for rate in (15.36e6,30.72e6):
            g=get_nr_profile(rate)                                   # Retrieve the shared CP and symbol timing for the selected sample rate.
            t=(g.symbol_starts+(g.symbol_lengths-1)/2)/rate
            for cfg in (SensingConfig(sample_rate=rate,fast_doppler=False), SensingConfig(sample_rate=rate,fast_doppler=False,columns_per_slot=7,manual_zero_rows=(1,))):
                mask=build_tdd_mask(cfg)
                x=rng.normal(size=(40,14,7))+1j*rng.normal(size=(40,14,7))
                d=column_doppler(x,t,mask,cfg)
                expected=np.exp(-2j*np.pi*d.frequencies_hz[:,None]*t)@(d.weights[:,:,None]*d.grid).reshape(560,-1)               # Multiply the matrices to combine the corresponding numerical dimensions.
                err=np.linalg.norm(d.tapered-expected)/np.linalg.norm(expected)
                print(f'FFT {rate/1e6:g} MS/s, {mask.sum()} symbols: relative error {err:.3g}')              # Emit this status or diagnostic message to the terminal.
                self.assertLess(err,1e-12)                           # Check that the measured value stays below the allowed upper bound.
    # Verify measured atom against explicit delayed echo.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_measured_atom_against_explicit_delayed_echo(self):
        rng=np.random.default_rng(8)                                 # Create a reproducible random generator when a seed is supplied.
        for rate in (15.36e6,30.72e6):
            cfg=SensingConfig(sample_rate=rate)                      # Capture the sensing parameters in an immutable per-CPI settings object.
            g=get_nr_profile(rate); mask=build_tdd_mask(cfg); nr=15  # Retrieve the shared CP and symbol timing for the selected sample rate.
            ref=(rng.normal(size=g.frame_samples)+1j*rng.normal(size=g.frame_samples)).astype(np.complex64)  # Convert array values to np.complex64.
            response=diagonal_response(ref,mask,nr,cfg)
            nfft=correlation_fft_length(g,nr)
            taper=_frequency_taper(rate,nfft,g.occupied_bandwidth_hz,'blackman')
            for s,m in [(0,0),(0,1),(7,5),(32,7)]:
                i=s*14+m; first=g.symbol_starts[i]; n=g.symbol_lengths[i]
                x=ref[first:first+n].astype(complex); X=np.fft.fft(x,nfft)               # Convert array values to complex.
                H=taper*(np.sum(abs(X)**2)/np.sum(abs(X)**2*taper))
                for lag in (0,1,9,14):
                    ix=first+np.arange(n)-lag
                    y=np.zeros(n,complex); valid=(ix>=0)&(ix<len(ref)); y[valid]=ref[ix[valid]]              # Initialize an array of the requested shape and dtype with zeros.
                    exact=np.fft.ifft(np.fft.fft(y,nfft)*X.conj()*H)[lag]
                    np.testing.assert_allclose(response[s,m,lag],exact,rtol=1e-11,atol=1e-9)                 # Compare numerical arrays with the specified floating-point tolerance.
            self.assertTrue(np.all(response[~mask]==0))              # Require the tested condition to be true.
    # Verify dclean matches explicit fourier iteration.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_dclean_matches_explicit_fourier_iteration(self):
        rng=np.random.default_rng(29); cfg=SensingConfig(doppler_clean_iterations=10,fast_doppler=False)     # Create a reproducible random generator when a seed is supplied.
        g=get_nr_profile(cfg.sample_rate); t=(g.symbol_starts+(g.symbol_lengths-1)/2)/cfg.sample_rate        # Retrieve the shared CP and symbol timing for the selected sample rate.
        mask=build_tdd_mask(cfg); f=(np.arange(cfg.n_doppler_fft)-cfg.n_doppler_fft//2)*2000/cfg.n_doppler_fft
        response=(1+rng.random((40,14,3)))*np.exp(.2j*rng.normal(size=(40,14,3)))
        response[~mask]=0
        x=response*np.exp(2j*np.pi*t.reshape(40,14,1)*np.array([507.8125,-312.5,0]))
        x+=.001*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        d=column_doppler(x,t,mask,cfg)
        V=np.exp(-2j*np.pi*f[:,None]*t); w=d.weights.ravel()[:,None]; u=response.reshape(560,3);u=u/np.max(abs(u),axis=0)
        for budget in (0,3,10):
            c=d.cD.copy(); restored=np.zeros_like(d.tapered); counts=np.zeros(3,int)     # Create independent storage so later changes do not mutate the source.
            sigma=75/(2*np.sqrt(2*np.log(2)))
            for _ in range(budget):                                  # Repeat this block the requested number of times; the index is unused.
                score=V@(w*c); idx=np.argmax(abs(score),axis=0); p=np.max(abs(score),axis=0)                 # Multiply the matrices to combine the corresponding numerical dimensions.
                tone=np.exp(2j*np.pi*t[:,None]*f[idx]); atom=u*tone
                den=np.sum(w*abs(atom)**2,axis=0); valid=(p/np.maximum(np.median(abs(score),axis=0),np.finfo(float).eps)>=3.5)&(den>np.finfo(float).eps)                 # Reduce values by summation over the specified axis.
                alpha=.8*np.sum(atom.conj()*w*c,axis=0)/np.maximum(den,np.finfo(float).eps); alpha[~valid]=0
                counts+=valid;c-=atom*alpha; restored+=np.exp(-.5*((f[:,None]-f[idx])/sigma)**2)*(alpha*np.sum(tone.conj()*w*atom,axis=0))
            expected=V@(w*c)+restored
            actual,accepted=doppler_clean(d,response,replace(cfg,doppler_clean_iterations=budget),True)
            np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)            # Compare numerical arrays with the specified floating-point tolerance.
            np.testing.assert_array_equal(accepted,counts)           # Require exact equality of the numerical arrays and their shapes.
            self.assertTrue(np.all(accepted<=budget))                # Require the tested condition to be true.
    # Verify pipeline default parity geometry.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_pipeline_default_parity_geometry(self):
        rng=np.random.default_rng(2)                                 # Create a reproducible random generator when a seed is supplied.
        for rate,nr in ((15.36e6,53),(30.72e6,104)):
            g=get_nr_profile(rate); cfg=SensingConfig(sample_rate=rate)                  # Retrieve the shared CP and symbol timing for the selected sample rate.
            x=(.01*(rng.normal(size=g.frame_samples)+1j*rng.normal(size=g.frame_samples))).astype('complex64')                   # Convert array values to 'complex64'.
            y=(.1*x+.02*np.roll(x,20)*np.exp(2j*np.pi*500*np.arange(len(x))/rate)).astype('complex64')       # Convert array values to 'complex64'.
            result=process_cpi(x,y,cfg)                              # Run the numerical radar chain on the complete aligned pair of IQ streams.
            self.assertEqual(result.range.grid.shape,(40,14,nr));self.assertEqual(result.mask.sum(),416)     # Assert exact equality so an unexpected behavior fails the test.
            self.assertAlmostEqual(result.doppler.weights.sum(),32)  # Compare floating-point values within the test tolerance.
            self.assertTrue(np.all(result.range.grid[~result.mask]==0))                  # Require the tested condition to be true.
            np.testing.assert_allclose(result.range.times_s,(g.symbol_starts+(g.symbol_lengths-1)/2)/rate,rtol=0,atol=0)         # Compare numerical arrays with the specified floating-point tolerance.
            self.assertEqual(result.rd_clean.shape,(512,nr));self.assertTrue(np.all(result.clean_counts<=cfg.doppler_clean_iterations))              # Assert exact equality so an unexpected behavior fails the test.

# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__=='__main__': unittest.main()                             # Run the entry point only when this file is executed directly.
