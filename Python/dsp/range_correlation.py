"""MATLAB Stage 6: batched FFT correlation for the main sensing path only.

The rectangular, legacy and diagnostic display paths were removed.
The original main range correlation uses the same FFT size, taper,
leading blank, normalization and active TDD symbols as before.
"""

# Cross-correlate reference and echo symbols to estimate delay.
# The retained range bins and symbol times feed MTI and the Doppler transform.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.fft import fft, ifft, ifftshift                           # Compiled FFT and inverse FFT routines for complex arrays.
from .nr_profile import get_nr_profile                               # Use one shared physical OFDM timing model for each sample rate.
from .sensing_config import SensingConfig                            # Capture immutable numerical settings for each CPI.


# Bundle the range correlations, actual symbol times and range axis.
# MTI and Doppler use the matrix and timing; plots use the physical axis.
@dataclass                                                           # Generate container methods from the annotated fields.
class RangeResult:
    grid: np.ndarray                                                 # Reserve complex correlations for every symbol and retained delay bin.

    # Set up and execute the application entry point.
    # FFT-based delay matching supplies the complex slot/symbol/range grid to the Doppler estimator.
    @property                                                        # Expose the computed value as a read-only attribute-style interface.
    def main(self):
        return self.grid.reshape(560,-1)                             # Flatten 40 × 14 symbol positions for range-profile diagnostics.

    times_s: np.ndarray                                              # Physical CP-inclusive symbol center times in seconds.
    range_axis_m: np.ndarray                                         # Physical range coordinate of every retained delay bin.


# Compute a cached spectral window in FFT order.
# The range correlator applies it to the matched-filter product.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _frequency_taper(fs, nfft, bw, window, fast=False):
    f = np.arange(-nfft//2, nfft//2, dtype=np.float64) * fs/nfft     # Construct the centered frequency grid in hertz.
    inside = np.abs(f) <= bw/2                                       # Include only frequencies inside the configured occupied bandwidth.
    u = 2*np.pi*f[inside]/bw                                         # Convert in-band frequencies to the cosine-window argument.
    taper = np.zeros(nfft, dtype=np.float64)                         # Start with zero weight outside the occupied band.
    taper[inside] = (.42+.5*np.cos(u)+.08*np.cos(2*u) if window == "blackman" else .5*(1+np.cos(u)))         # Apply the chosen Blackman or Hann frequency-domain taper.
    taper = ifftshift(taper)                                         # Convert centered taper weights to native FFT bin ordering.
    if fast:
        taper = taper.astype(np.float32)                             # Store single-precision weights for the fast FFT path.
    taper.flags.writeable = False                                    # Make cached or published arrays read-only before sharing them.
    return taper                                                     # Expose the taper to the next stage.


# Implement correlation fft length for this module.
# FFT-based delay matching supplies the complex slot/symbol/range grid to the Doppler estimator.
def correlation_fft_length(geometry,n_range):
    return 1 << (2*geometry.width+n_range-3).bit_length()            # Round the required linear-correlation transform length up to a power of two.


# Compute matched-filter delay correlations for active symbols.
# The range axis controls retained columns; the result supplies slow-time radar processing.
def range_correlation(ref_matrix, echo_matrix, dpc_matrix, mask, config: SensingConfig = SensingConfig(), *, reference_cache=None):
    if config.range_window not in ('blackman', 'hann', 'none'):
        raise ValueError('Invalid range_window')

    geometry = get_nr_profile(config.sample_rate)                    # Load the physical CP lengths and sample geometry for this rate.
    maxlag = geometry.short_symbol-1                                 # Limit nonnegative delay to less than the shortest physical symbol.
    if config.limit_radar_processing_range:
        maxlag = int(np.ceil(2*config.max_detection_range_m*config.sample_rate/299792458))                   # Convert the requested monostatic-equivalent range to a ceiling sample lag.
        if not 0 <= maxlag < geometry.short_symbol:
            raise ValueError('Range lag must be below the shortest CP-inclusive symbol length (L=0)')
    n_range=maxlag+1                                                 # Include zero delay as well as the maximum retained lag.
    range_axis=299792458*np.arange(n_range)/(2*config.sample_rate)   # Convert round-trip sample delays to equivalent range in meters.
    nfft=correlation_fft_length(geometry,n_range)                    # Choose an FFT length large enough to avoid circular wrap in retained delays.
    taper=None if config.range_window=='none' else _frequency_taper(config.sample_rate,nfft,config.occupied_bandwidth_hz,config.range_window,config.fast_radar_fft)      # Reuse a cached in-band spectral taper or choose the unweighted branch.
    main=np.zeros((40,14,n_range),dtype=np.complex64)                # Allocate the full native correlation grid with inactive rows initially zero.
    times=(geometry.symbol_starts+(geometry.symbol_lengths-1)/2)/config.sample_rate      # Calculate CP-inclusive physical sample-center times in seconds.
    active = np.asarray(mask, dtype=bool).reshape(-1)                # Flatten the TDD eligibility mask in slot-major order.
    active_indices = np.flatnonzero(active)                          # List eligible symbol row indices.

    # Select arithmetic precision and select the echo source.
    # Batching by cyclic prefix length preserves the physical symbol layout.
    dtype = np.complex64 if config.fast_radar_fft else np.complex128                     # Select complex64 or complex128 FFT arithmetic.
    selected = dpc_matrix if config.cancel_direct_path else echo_matrix                  # Choose canceled or original echo depending on the DPC setting.
    for is_long in (True, False):                                    # Handle each physical CP length separately; storage padding is not correlated.
        indices = active_indices[(active_indices % 14 == 0) == is_long]                  # Group active rows by long or short cyclic prefix.
        if not indices.size:
            continue
        for first in range(0, indices.size, 32):                     # Iterate over the requested first indices.
            group = indices[first:first+32]                          # Take a batch of at most 32 eligible symbols.
            slot, sym = group // 14, group % 14                      # Recover slot and symbol indices from flattened row numbers.
            pad = 0 if is_long else geometry.pad                     # Short symbols have 8 or 16 artificial trailing samples, depending on rate.
            actual = geometry.width - pad                            # Count physical samples after removing artificial padding.
            nblank = min(actual, max(0, config.zero_leading_samples))                    # Transform the configured leading blanking to physical samples.
            rr = ref_matrix[slot, sym, :actual].astype(dtype, copy=False)                # Gather reference symbols for this batch in the selected precision.
            ee = selected[slot, sym, :actual].astype(dtype, copy=False)                  # Gather corresponding echo symbols in the selected precision.
            rr[:, :nblank] = 0                                       # Zero only the requested physical leading reference samples.
            ee[:, :nblank] = 0                                       # Apply identical leading blanking to the echo batch.

            # Compute the frequency-domain cross-correlation.
            # The inverse FFT returns delay samples after the optional taper and taper-loss compensation.
            rf = fft(rr, nfft, axis=1)                               # Transform the reference symbols along the sample axis.
            spectrum = fft(ee, nfft, axis=1)                         # Transform the echo symbols to the frequency domain.
            np.conjugate(rf, out=rf)                                 # Reverse complex phase by conjugating the values.
            spectrum *= rf                                           # Multiply echo FFT by the conjugate reference FFT for matched filtering.
            if taper is not None:
                refspec = np.abs(rf)                                 # Determine the reference spectrum magnitude for taper normalization.
                np.square(refspec, out=refspec)                      # Square the values; out= reuses the requested destination.
                energy = refspec.sum(axis=1)                         # Sum reference power across FFT bins.
                norm = energy / np.maximum(np.einsum('ij,j->i', refspec, taper), np.finfo(float).eps)        # Compensate taper energy loss with one factor per symbol.
                spectrum *= taper[None, :]                           # Broadcast the spectral taper across the batch in place.
                spectrum *= norm[:, None]                            # Compensate taper energy loss with one gain per symbol.
            if reference_cache is not None:
                # Transfer the conjugated spectrum to the CPI-local cache.
                # The response stage consumes it; no copy or second reference FFT.
                reference_cache[tuple(group)] = (rf, norm if taper is not None else None)                    # Hand the spectrum and normalization to CLEAN without an extra copy.
            retained = min(actual, n_range)                          # Bound output to available physical delays and configured range.
            main[group//14,group%14, :retained] = ifft(spectrum, axis=1, overwrite_x=True)[:, :retained]     # Inverse-transform and retain only the needed linear delay bins.

    return RangeResult(main, times, range_axis)
