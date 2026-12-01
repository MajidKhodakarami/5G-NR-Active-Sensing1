"""Independent numerical and lazy-display regression checks."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
from dataclasses import replace                                      # Declare structured data containers and settings with generated methods.
from unittest import TestCase                                        # Standard Python regression-test framework.
from unittest.mock import patch                                      # Replace external hardware or GUI objects with controllable test doubles.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dsp.ca_cfar import ca_cfar_2d                                   # Estimate adaptive CFAR thresholds and detection masks.
from dsp.column_doppler import column_doppler, column_fft            # Estimate Doppler using phase-compensated slot-column FFTs.
from dsp.doppler_clean import diagonal_response, doppler_clean       # Construct measured-reference atoms and perform Doppler CLEAN.
from dsp.fir_mti import fir_mti                                      # Filter static clutter along each active OFDM column.
from dsp.matlab_pipeline import process_cpi                          # Run the complete numerical pipeline for one aligned CPI.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.range_correlation import range_correlation                  # Compute matched-filter delay correlations and the shared spectra.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.symbol_matrix import build_symbol_matrix                    # Segment CP-inclusive IQ into native OFDM symbol grids.
from dsp.tdd_mask import build_tdd_mask                              # Generate the physical TDD grid and radar eligibility mask.
from sensing_state import SensingState                               # Publish thread-safe numerical snapshots and monitoring counters.


# Independent full-range-bin reference loop, including MTI/clutter.
# The following code is exercised by the automated regression suite.
def full_grid_clean(d, response, cfg):
    """Independent full-range-bin reference loop, including MTI/clutter."""
    c=d.grid.copy(); w=d.weights[:,:,None]; t=d.times_s; f=d.frequencies_hz              # Create independent storage so later changes do not mutate the source.
    eps=np.finfo(float).eps
    scale=np.max(abs(response),axis=(0,1),keepdims=True)             # Find the maximum along the requested dimension.
    response=response/np.where(scale>eps,scale,1)
    restored=np.zeros_like(d.tapered); counts=np.zeros(c.shape[2],int)                   # Allocate zeros with the shape and default dtype of the source array.
    score=d.tapered.copy(); sigma=cfg.clean_beam_fwhm_hz/(2*np.sqrt(2*np.log(2)))        # Create independent storage so later changes do not mutate the source.
    for _ in range(cfg.doppler_clean_iterations):                    # Repeat this block the requested number of times; the index is unused.
        idx=np.argmax(abs(score),axis=0); p=abs(score[idx,np.arange(c.shape[2])])
        tone=np.exp(2j*np.pi*t[:,:,None]*f[idx][None,None,:]); atom=response*tone
        if cfg.remove_static_clutter:
            atom[d.mask]-=atom[d.mask].mean(axis=0)
        atom[~d.mask]=0
        if cfg.enable_mti:
            atom=fir_mti(atom.reshape(560,-1),d.mask.ravel(),cfg).reshape(c.shape)       # Reinterpret the array dimensions without changing sample order.
        den=np.sum(w*abs(atom)**2,axis=(0,1))                        # Reduce values by summation over the specified axis.
        valid=(p/np.maximum(np.median(abs(score),axis=0),eps)>=cfg.doppler_clean_min_peak_to_median)&(den>eps)
        if not valid.any(): break
        alpha=cfg.doppler_clean_gain*np.sum(atom.conj()*w*c,axis=(0,1))/np.maximum(den,eps)
        alpha[~valid]=0; counts+=valid; c-=atom*alpha[None,None,:]
        peak=alpha*np.sum(tone.conj()*w*atom,axis=(0,1))
        restored+=np.exp(-.5*((f[:,None]-f[idx][None,:])/sigma)**2)*peak[None,:]
        score=column_fft(w*c,t,cfg.n_doppler_fft,cfg.fast_doppler)
    return score+restored, counts


# Group regression checks for RuntimeOptimizations.
# The test suite protects these behaviors without requiring an interactive GUI.
class RuntimeOptimizations(TestCase):
    # Verify active bins and filtered atoms.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_active_bins_and_filtered_atoms(self):
        rng=np.random.default_rng(99)                                # Create a reproducible random generator when a seed is supplied.
        cfg=SensingConfig(sample_rate=15.36e6,fast_radar_fft=False,fast_doppler=False)   # Capture the sensing parameters in an immutable per-CPI settings object.
        g=get_nr_profile(cfg.sample_rate)                            # Retrieve the shared CP and symbol timing for the selected sample rate.
        t=(g.symbol_starts+(g.symbol_lengths-1)/2)/cfg.sample_rate
        response=(1+rng.random((40,14,9)))*np.exp(.2j*rng.normal(size=(40,14,9)))
        mask=build_tdd_mask(cfg)
        response[~mask]=0; response[:,:,0]=0
        x=response*np.exp(2j*np.pi*t.reshape(40,14,1)*np.arange(9)*72.0)
        x+=.02*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        for mti,static in [(False,False),(True,False),(False,True),(True,True)]:
            c=replace(cfg,enable_mti=mti,remove_static_clutter=static)                   # Create a new immutable settings object with the specified fields changed.
            d=column_doppler(x,t,mask,c)
            a,n=doppler_clean(d,response,c,True); b,m=full_grid_clean(d,response,c)
            np.testing.assert_array_equal(n,m)                       # Require exact equality of the numerical arrays and their shapes.
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)    # Compare numerical arrays with the specified floating-point tolerance.
            self.assertEqual(n[0],0)                                 # Assert exact equality so an unexpected behavior fails the test.

    # Verify shared spectra both precisions and tapers.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_shared_spectra_both_precisions_and_tapers(self):
        rng=np.random.default_rng(19)                                # Create a reproducible random generator when a seed is supplied.
        for rate in (15.36e6,30.72e6):
            g=get_nr_profile(rate)                                   # Retrieve the shared CP and symbol timing for the selected sample rate.
            r=(rng.normal(size=g.frame_samples)+1j*rng.normal(size=g.frame_samples)).astype(np.complex64)    # Convert array values to np.complex64.
            symbols=build_symbol_matrix(r,rate)
            for fast,window,blank in [(False,'blackman',0),(True,'blackman',0),(False,'none',3),(False,'hann',3)]:
                c=SensingConfig(sample_rate=rate,fast_radar_fft=fast,range_window=window,zero_leading_samples=blank,max_detection_range_m=100.)      # Capture the sensing parameters in an immutable per-CPI settings object.
                mask=build_tdd_mask(c); cache={}
                result=range_correlation(symbols,symbols,symbols,mask,c,reference_cache=cache)
                self.assertTrue(cache)                               # Require the tested condition to be true.
                n=result.grid.shape[2]
                a=diagonal_response(r,mask,n,c,reference_cache=cache)
                b=diagonal_response(r,mask,n,c)
                self.assertFalse(cache)                              # Require the tested condition to be false.
                err=np.linalg.norm(a-b)/np.linalg.norm(b)
                self.assertLess(err,1e-6 if fast else 1e-12)         # Check that the measured value stays below the allowed upper bound.

    # Verify CFAR lazy and historical settings.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_cfar_lazy_and_historical_settings(self):
        rng=np.random.default_rng(7)                                 # Create a reproducible random generator when a seed is supplied.
        c=SensingConfig(sample_rate=15.36e6,enable_cfar=False,doppler_clean_iterations=3)                    # Capture the sensing parameters in an immutable per-CPI settings object.
        g=get_nr_profile(c.sample_rate)                              # Retrieve the shared CP and symbol timing for the selected sample rate.
        r=(rng.normal(size=g.frame_samples)+1j*rng.normal(size=g.frame_samples)).astype(np.complex64)*.01
        e=np.roll(r,20)*.4
        with patch('dsp.matlab_pipeline.ca_cfar_2d',wraps=ca_cfar_2d) as eager:
            a=process_cpi(r,e,c)                                     # Run the numerical radar chain on the complete aligned pair of IQ streams.
            eager.assert_not_called()                                # Ensure this operation was not triggered.
            self.assertIsNone(a.display_cfar); self.assertIsNone(a.cfar_tapered)         # Require the operation to return no object.
            enabled=process_cpi(r,e,replace(c,enable_cfar=True))     # Run the numerical radar chain on the complete aligned pair of IQ streams.
            self.assertEqual(eager.call_count,1)                     # Assert exact equality so an unexpected behavior fails the test.
            self.assertIsNotNone(enabled.cfar)                       # Require a result to be available.
        state=SensingState(c.sample_rate); state.publish_sensing(a,10)
        old=state.display_frames()[0]
        state.publish_sensing(enabled,20)
        with patch('sensing_state.ca_cfar_2d',wraps=ca_cfar_2d) as lazy:
            plain=state.sensing_snapshot('RD pair',frame=old,include_cfar=False)
            self.assertNotIn('cfar_detection_mask',plain); lazy.assert_not_called()      # Verify the unwanted value is absent.
            checked=state.sensing_snapshot('RD pair',frame=old,include_cfar=True)
            self.assertEqual(lazy.call_count,2)                      # Assert exact equality so an unexpected behavior fails the test.
            for call in lazy.call_args_list: self.assertIs(call.args[1],c)
            for key,rd in [('cfar_detection_mask',a.rd_clean),('cfar_tapered_mask',a.doppler.tapered)]:
                np.testing.assert_array_equal(checked[key],ca_cfar_2d(rd,c,a.range.range_axis_m).detections)                     # Require exact equality of the numerical arrays and their shapes.
            latest=state.sensing_snapshot('RD pair',include_cfar=True)
            self.assertEqual(lazy.call_count,3)                      # Assert exact equality so an unexpected behavior fails the test.
            state.sensing_snapshot('RD pair',include_cfar=True)
            self.assertEqual(lazy.call_count,3)                      # Assert exact equality so an unexpected behavior fails the test.
            np.testing.assert_array_equal(latest['cfar_detection_mask'],enabled.cfar.detections)             # Require exact equality of the numerical arrays and their shapes.

    # Verify single precision column fft.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_single_precision_column_fft(self):
        rng=np.random.default_rng(12)                                # Create a reproducible random generator when a seed is supplied.
        for rate in (15.36e6,30.72e6):
            g=get_nr_profile(rate); t=(g.symbol_starts+(g.symbol_lengths-1)/2).reshape(40,14)/rate           # Retrieve the shared CP and symbol timing for the selected sample rate.
            x=rng.normal(size=(40,14,17))+1j*rng.normal(size=(40,14,17))
            a=column_fft(x,t,512,True); b=column_fft(x,t,512,False)
            self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(b),3e-7)                  # Check that the measured value stays below the allowed upper bound.

    # Verify column fft does not mutate input at minimum fft size.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_column_fft_does_not_mutate_input_at_minimum_fft_size(self):
        g=get_nr_profile(15.36e6)                                    # Retrieve the shared CP and symbol timing for the selected sample rate.
        t=(g.symbol_starts+(g.symbol_lengths-1)/2).reshape(40,14)/15.36e6
        rng=np.random.default_rng(42)                                # Create a reproducible random generator when a seed is supplied.
        for fast,dtype in [(False,np.complex128),(True,np.complex64)]:
            x=np.asarray(rng.normal(size=(5,14,40))+1j*rng.normal(size=(5,14,40)),dtype=dtype).transpose(2,1,0)
            before=x.copy()                                          # Create independent storage so later changes do not mutate the source.
            column_fft(x,t,40,fast)
            np.testing.assert_array_equal(x,before)                  # Require exact equality of the numerical arrays and their shapes.
