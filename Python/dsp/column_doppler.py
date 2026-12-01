"""Exact phase-compensated slot FFT for the regular 40 x 14 NR grid."""
# Load the dependencies used by this module.
# Native slot-column FFTs supply both the baseline spectrum and CLEAN residual updates.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.fft import fft, fftshift                                  # Compiled FFT and inverse FFT routines for complex arrays.
from .sensing_config import SensingConfig                            # Capture immutable numerical settings for each CPI.
from .fir_mti import fir_mti                                         # Filter static clutter along each active OFDM column.

# Precompute the physical-time phase correction for each OFDM column.
# Column FFT uses periodic 0.5 ms slots, then aligns column phases before coherent summation.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _phase(times_bytes, n):
    t = np.frombuffer(times_bytes, dtype=np.float64).reshape(40, 14)                     # Decode the physical symbol-time grid stored in the cache key.
    if n < 40 or n % 2:                                              # Require an even FFT length large enough for the 40 slot samples.
        raise ValueError('Use an even Doppler FFT length >= 40')
    if not np.allclose(t, np.arange(40)[:, None]*.0005+t[0], atol=1e-12, rtol=0):        # Verify that each symbol column repeats at exactly the 0.5 ms slot interval.
        raise ValueError('Column FFT requires periodic slot geometry')
    f = (np.arange(n)-n//2)*2000/n                                   # Center the Doppler grid around zero at a 2 kHz slot rate.
    phase = np.exp(-2j*np.pi*f[:, None]*t[0])                        # Correct the distinct physical time offset of each OFDM column.
    f.flags.writeable = phase.flags.writeable = False                # Protect both arrays shared through the geometry cache.
    return f, phase                                                  # Supply the physical frequency axis and complex phase-correction matrix.


# Prepare phase factors in contiguous, unshifted FFT layout.
# Caching by geometry and precision avoids repeated transpositions during CLEAN residual updates.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _native_phase(times_bytes, n, fast):
    _, phase = _phase(times_bytes, n)                                # Ignore the frequency vector and keep the phase correction.
    dtype = np.complex64 if fast else np.complex128                  # Select single or double complex FFT precision.
    native = np.ascontiguousarray(np.fft.ifftshift(phase, axes=0).T, dtype=dtype)        # Store phase factors in native FFT order with frequency contiguous.
    native.flags.writeable = False                                   # Keep cached phase tables immutable.
    return native


# Transform weighted slot sequences to a phase-compensated Doppler map.
# The native grid retains all fourteen columns; their spectra are coherently summed into a Doppler-by-range array.
def column_fft(weighted, times_s, n=512, fast=False):
    """Weighted grid [slot,symbol,range] -> complex [Doppler,range]."""
    x = np.asarray(weighted)                                         # Accept the weighted correlation grid without unnecessary copies.
    if x.ndim != 3 or x.shape[:2] != (40, 14):                       # Validate the required slot/symbol/range layout.
        raise ValueError('Expected native 40 x 14 x range grid')
    phase_native = _native_phase(np.asarray(times_s, dtype=np.float64).tobytes(), n, fast)                   # Reuse the phase table for the chosen times, FFT length and precision.
    dtype = np.complex64 if fast else np.complex128                  # Select single or double complex FFT precision.
    # Contiguous slot axis for FFT; shift only the reduced range-Doppler map.
    # Native slot-column FFTs supply both the baseline spectrum and CLEAN residual updates.
    work = np.ascontiguousarray(x.transpose(2,1,0), dtype=dtype)     # Put the slot dimension last so the FFT operates on contiguous memory.
    spectra = fft(work, n=n, axis=-1)                                # Zero-pad each 40-slot sequence; preserve the caller-owned input.
    spectra *= phase_native[None,:,:]                                # Apply each column's physical-time phase correction in place.
    reduced = np.sum(spectra, axis=1)                                # Coherently sum the complex spectra across OFDM columns.
    return fftshift(reduced, axes=-1).T.astype(np.complex128)        # Center frequencies and return the map in Doppler-by-range order.

# Package the Doppler baseline and its intermediate data.
# CLEAN reuses the filtered correlation grid, physical times, mask and weights.
@dataclass                                                           # Generate container methods from the annotated fields.
class DopplerResult:
    grid: np.ndarray                                                 # Filtered complex correlations on the native slot/symbol/range grid.
    frequencies_hz: np.ndarray                                       # Centered Doppler frequency axis in hertz.
    tapered: np.ndarray                                              # Complex phase-compensated FFT baseline map.
    weights: np.ndarray                                              # Slow-time window weights on the 40 by 14 grid.
    times_s: np.ndarray                                              # Actual OFDM symbol center times in seconds.
    mask: np.ndarray                                                 # Boolean eligibility mask shared by the transform and CLEAN.

    # Expose the flattened symbol grid for existing profile calculations.
    # Numerical Doppler processing itself retains the native slot and symbol dimensions.
    @property                                                        # Expose the computed value as a read-only attribute-style interface.
    def cD(self):
        """Legacy diagnostic layout only."""
        return self.grid.reshape(560, -1)                            # Flatten slot and symbol dimensions for legacy profile diagnostics.


# Apply clutter filtering and slow-time weighting to the native correlation grid.
# The result includes the baseline and all inputs for the waveform-aware estimator.
def column_doppler(corr, times_s, mask, config: SensingConfig = SensingConfig()):
    c = np.asarray(corr).reshape(40, 14, -1).astype(np.complex128)   # Work on a double-precision grid without modifying input correlation storage.
    active = np.asarray(mask, dtype=bool).reshape(40, 14)            # Restore the boolean TDD grid shape.
    c[~active] = 0                                                   # Set excluded symbols to zero before any Doppler processing.
    if config.remove_static_clutter:
        c[active] -= c[active].mean(axis=0)                          # Optionally subtract the active-row mean to suppress static clutter.
    if config.enable_mti:
        c = fir_mti(c.reshape(560,-1), active.ravel(), config).reshape(c.shape)          # Apply the optional gap-normalized slot high-pass filter.
    # Compute slow-time weights at physical symbol center times.
    # Normalize the active weights to the selected-column coherent gain used by the baseline and CLEAN.
    t = np.asarray(times_s, dtype=np.float64).reshape(40, 14)        # Use physical symbol times instead of treating all columns as simultaneous.
    f, _ = _phase(t.tobytes(), config.n_doppler_fft)                 # Obtain the cached frequency grid; phase factors are used in column_fft.
    u = (t-t[0,0])/(t[-1,-1]-t[0,0])                                 # Normalize physical times across the CPI to the interval [0, 1].
    if config.doppler_window == 'hann':
        w = .5-.5*np.cos(2*np.pi*u)                                  # Evaluate the Hann window at actual symbol times.
    elif config.doppler_window == 'blackman':
        w = .42-.5*np.cos(2*np.pi*u)+.08*np.cos(4*np.pi*u)           # Evaluate the optional Blackman slow-time window.
    elif config.doppler_window == 'none':
        w = np.ones_like(u)                                          # Use uniform weights when slow-time tapering is disabled.
    else:
        raise ValueError('Invalid Doppler window')
    w[~active] = 0                                                   # Exclude non-downlink or manually masked symbols from the window gain.
    gain = np.count_nonzero(active[:,config.selected_symbol])        # Match coherent gain to the number of active slots in the selected column.
    if gain == 0 or w.sum() <= 0:                                    # Reject masks that leave no usable coherent integration weight.
        raise ValueError('No selected-column coherent gain')
    w *= gain/w.sum()                                                # Normalize the full active-symbol window to the selected-column gain.
    return DopplerResult(c, f, column_fft(w[:,:,None]*c,t,config.n_doppler_fft,config.fast_doppler),w,t,active)                  # Package the baseline and all model inputs needed by waveform-aware CLEAN.
