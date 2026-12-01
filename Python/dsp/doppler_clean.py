"""Measured-reference waveform-aware D-CLEAN, matching MATLAB's tapered diagonal PSF."""
# Load the dependencies used by this module.
# The measured reference builds a waveform-specific atom; CLEAN subtracts it from each range residual.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.fft import fft, ifft                                      # Compiled FFT and inverse FFT routines for complex arrays.
from .nr_profile import get_nr_profile                               # Use one shared physical OFDM timing model for each sample rate.
from .range_correlation import _frequency_taper, correlation_fft_length                  # Compute matched-filter delay correlations and the shared spectra.
from .column_doppler import column_fft                               # Estimate Doppler using phase-compensated slot-column FFTs.
from .fir_mti import fir_mti                                         # Filter static clutter along each active OFDM column.


# Construct the zero-Doppler diagonal response from the measured reference IQ.
# The model uses the same physical CP, delay bins and taper as correlation; CLEAN later steers it in Doppler.
def diagonal_response(reference_iq, mask, n_range, config, *, reference_cache=None):
    """Zero-Doppler delayed-reference diagonal, including previous samples.

    Same cumulative-sum formula as MATLAB cmpDiagonalResponse for L=0.
    No DPC projection or intra-symbol Doppler in the atom.
    """
    # Prepare the measured-reference stream and physical delay grid.
    # The range correlator and diagonal model must use identical FFT length and taper conventions.
    ref = np.asarray(reference_iq).ravel()                           # View the reference CPI as one sample stream, avoiding a needless copy.
    if ref.dtype != np.complex64:                                    # Retain native complex64 storage; other inputs use the original double-precision path.
        ref = ref.astype(np.complex128, copy=False)                  # Promote when required; copy=False permits reuse of matching storage.
    g = get_nr_profile(config.sample_rate)                           # Retrieve the CP lengths, symbol starts and sample geometry for this rate.
    nfft = correlation_fft_length(g, n_range)                        # Match the linear-correlation FFT length used by the range stage.
    lag = np.arange(n_range)                                         # Enumerate the retained nonnegative delay bins in samples.
    maxlag = n_range-1                                               # Maximum delay needed from the preceding reference samples.
    response = np.zeros((40,14,n_range), dtype=np.complex128)        # Allocate the complex diagonal response for every slot, symbol and delay.
    taper = None if config.range_window == 'none' else _frequency_taper(config.sample_rate,nfft,config.occupied_bandwidth_hz,config.range_window,False)                  # Match the range-stage frequency taper; None selects the untapered model.
    eps = np.finfo(float).eps                                        # Small floating-point constant protects energy divisions.
    # Batch by symbol length, bounded intermediate allocations.
    # The measured reference builds a waveform-specific atom; CLEAN subtracts it from each range residual.
    active_ids = np.flatnonzero(np.asarray(mask).ravel())            # Flatten the TDD grid and collect only the eligible symbol indices.
    for long in (True,False):                                        # Separate long-CP and short-CP symbols so physical lengths match within each batch.
        ids = active_ids[(active_ids%14==0)==long]                   # Symbol zero in each slot is the long-CP symbol; filter indices accordingly.
        n = g.long_symbol if long else g.short_symbol                # Choose the actual CP-inclusive length, excluding storage padding.
        blank = min(n,max(0,int(config.zero_leading_samples)))       # Clamp optional leading blanking to the valid physical interval.
        sample_offsets = np.arange(n)                                # Reuse the sample offsets for all batches of this symbol length.
        offsets = np.arange(-maxlag,n)                               # Include preceding samples needed to model delayed echoes.
        fft_offsets = offsets % nfft                                 # Map signed offsets into the circular FFT index space.
        for start in range(0,len(ids),32):                           # Process up to 32 eligible symbols at a time to bound scratch memory.
            group = ids[start:start+32]                              # Slice the current batch of flattened slot/symbol indices.
            first = g.symbol_starts[group]                           # Look up each symbol's absolute starting sample within the CPI.
            cached = reference_cache.pop(tuple(group), None) if reference_cache is not None else None        # Consume this CPI's cached matched-filter spectrum and normalization if available.
            if cached is None:                                       # Fall back to computing the reference FFT when the range stage supplied no cache.
                x = ref[first[:,None]+sample_offsets].astype(np.complex128, copy=False)  # Broadcast starts against sample offsets to gather physical reference symbols.
                x[:,:blank] = 0                                      # Apply the same optional leading blanking as the range correlator.
                X = fft(x,nfft,axis=1)                               # Zero-pad and transform along each symbol's sample axis.
                norm = None                                          # Mark taper normalization as not yet calculated.
            else:
                X, norm = cached                                     # Unpack the shared conjugated spectrum and its per-symbol taper gain.
                np.conjugate(X, out=X)                               # Recover the reference spectrum in place; the cache entry is no longer needed.
            if taper is None:                                        # Use the unweighted reference response when no spectral taper is selected.
                q = ifft(X.astype(np.complex128, copy=False),axis=1)                     # Transform the reference spectrum back to the time-domain template.
            else:
                if norm is None:                                     # Calculate taper loss only when the range stage did not supply it.
                    power = abs(X)**2                                # Compute power in every reference FFT bin.
                    norm = power.sum(axis=1)/np.maximum(np.einsum('ij,j->i',power,taper),eps)                # Divide total reference power by taper-weighted power for each symbol.
                weighted_spectrum = X*taper[None,:]                  # Broadcast the spectral taper across symbols.
                weighted_spectrum *= norm[:,None]                    # Apply per-symbol compensation in place, avoiding another large allocation.
                q = ifft(weighted_spectrum, axis=1, overwrite_x=True)                    # Allow the inverse FFT to reuse disposable spectrum storage.
            # Blanked surveillance samples do not enter the correlation.
            # The measured reference builds a waveform-specific atom; CLEAN subtracts it from each range residual.
            if blank:                                                # Explicit leading blanking requires the delayed-sample branch.
                # Non-default blanking: use direct delayed echo for each lag.
                # The measured reference builds a waveform-specific atom; CLEAN subtracts it from each range residual.
                for d in lag:                                        # Evaluate each retained delay separately when leading blanking is active.
                    ii = first[:,None]+sample_offsets-d              # Gather source indices for a replica delayed by d samples.
                    y = ref[np.clip(ii,0,len(ref)-1)]                # Clip indices before indexing so negative or out-of-CPI offsets are safe.
                    y[(ii<0)|(ii>=len(ref))] = 0                     # Replace clipped boundary values with zero rather than repeating endpoints.
                    y[:,:blank] = 0                                  # Blank the surveillance part of the template consistently.
                    response[group//14,group%14,d] = np.sum(y*np.conj(q[:,(sample_offsets-d)%nfft]),axis=1)  # Correlate delayed samples with the conjugated weighted reference at this delay.
            else:
                ix = first[:,None]+offsets                           # Gather all samples needed for every sliding delay interval together.
                # Interior symbol batches are entirely within the CPI; only boundary batches need clipping.
                # The measured reference builds a waveform-specific atom; CLEAN subtracts it from each range residual.
                if first[0] >= maxlag and first[-1] + n <= len(ref):                     # Interior batches do not need boundary clipping or a validity mask.
                    samples = ref[ix]                                # Direct indexing avoids extra work for in-CPI sample positions.
                else:
                    samples = ref[np.clip(ix,0,len(ref)-1)]          # Safely index batches that cross the CPI boundary.
                    samples[(ix<0)|(ix>=len(ref))] = 0               # Enforce zero extension outside the measured CPI.
                prod = samples*np.conj(q[:,fft_offsets])             # Form the complex sample products of the diagonal matched-filter response.
                cumulative = np.empty((len(group), prod.shape[1]+1), dtype=np.complex128)                    # Allocate one prefix-sum array with a leading zero column.
                cumulative[:, 0] = 0                                 # A zero prefix allows a sliding sum to start at index zero.
                np.cumsum(prod, axis=1, out=cumulative[:, 1:])       # Write cumulative sums directly into the preallocated buffer.
                lo = maxlag-lag                                      # Convert each delay to its starting prefix-sum index.
                response[group//14,group%14,:] = cumulative[:,lo+n]-cumulative[:,lo]     # Difference of prefix sums gives each length-n window in constant time.
    return response                                                  # Return the measured-reference diagonal response to the CLEAN estimator.


# Cache fixed complex Doppler steering vectors.
# All CPIs with identical symbol times and frequencies reuse the table rather than evaluating exponentials repeatedly.
@lru_cache(maxsize=4)                                                # Cache results by arguments so repeated geometry or filter requests are cheap.
def _steering(times_bytes, frequencies_bytes):
    t = np.frombuffer(times_bytes, dtype=np.float64)                 # Recover fixed physical symbol times from a hashable cache key.
    f = np.frombuffer(frequencies_bytes, dtype=np.float64)           # Recover the Doppler frequency grid without copying its byte buffer.
    table = np.exp(2j*np.pi*t[None,:]*f[:,None])                     # Precompute exp(j 2π f t) for every Doppler bin and symbol time.
    table.flags.writeable = False                                    # Protect cached tables against accidental mutation by later CPIs.
    return table


# Cache the Gaussian restoration beams on the Doppler grid.
# CLEAN adds fitted complex peaks with the configured magnitude FWHM.
@lru_cache(maxsize=4)                                                # Cache results by arguments so repeated geometry or filter requests are cheap.
def _restoration(frequencies_bytes, fwhm):
    f = np.frombuffer(frequencies_bytes, dtype=np.float64)           # Recover the Doppler frequency grid without copying its byte buffer.
    sigma = fwhm/(2*np.sqrt(2*np.log(2)))                            # Convert Gaussian magnitude FWHM in hertz to standard deviation.
    table = np.exp(-.5*((f[:,None]-f[None,:])/sigma)**2)             # Each column is a Gaussian restoration beam centered on one Doppler bin.
    table.flags.writeable = False                                    # Protect cached tables against accidental mutation by later CPIs.
    return table


# Estimate and remove waveform-specific Doppler sidelobes independently at each range.
# Start from the tapered baseline and restore fitted components after iterative weighted complex LS subtraction.
def doppler_clean(doppler, response, config, return_counts=False):
    # Initialize the residual and restoration state.
    # The complex baseline is preserved for comparison while CLEAN works on a private residual copy.
    C = doppler.grid.copy()                                          # Copy the complex slow-time grid so CLEAN may subtract atoms without changing the baseline.
    t = doppler.times_s                                              # Actual physical OFDM symbol center times, in seconds.
    w = doppler.weights[:,:,None]                                    # Add a length-one range axis to broadcast weights across delay bins.
    f = doppler.frequencies_hz                                       # Frequency values of the phase-compensated Doppler FFT bins.
    active = doppler.mask                                            # Boolean TDD eligibility mask; inactive symbols must remain zero.
    response = np.asarray(response,dtype=np.complex128)              # Use double precision for the complex atom and least-squares calculations.
    scale = np.max(abs(response),axis=(0,1),keepdims=True)           # Obtain a maximum magnitude for each delay; keep axes for broadcasting.
    eps = np.finfo(float).eps                                        # Small floating-point constant protects energy divisions.
    response = response/np.where(scale>eps,scale,1)                  # Normalize per-range atom amplitude without dividing by a zero response.
    response[~active] = 0                                            # Exclude noneligible TDD rows from the waveform model.
    restored = np.zeros_like(doppler.tapered)                        # Accumulate fitted components as narrow Gaussian Doppler beams.
    counts = np.zeros(C.shape[2],dtype=int)                          # Count accepted CLEAN fits independently at every range bin.
    score = doppler.tapered.copy()                                   # Initial residual spectrum is the tapered column-FFT map.
    remaining = np.arange(C.shape[2])                                # Begin with every retained range bin; prune converged bins after each iteration.
    # Precompute the frequency-independent weighted LS terms.
    # With no extra filtering, the steering phasor has unit magnitude; filtered atoms retain the general LS calculation.
    simple = not (config.remove_static_clutter or config.enable_mti)                     # Cached LS energy is valid only without the extra atom filtering.
    energy = np.sum(w*abs(response)**2,axis=(0,1)) if simple else None                   # Unit-magnitude steering leaves weighted atom energy independent of Doppler.
    response_sum = np.sum(w*response,axis=(0,1)) if simple else None                     # Precompute the simple branch's restoration gain for each range bin.
    if config.doppler_clean_iterations <= 0:                         # Zero iterations requests the original FFT estimate.
        return (score, counts) if return_counts else score           # Return counts only when the caller requests the diagnostic output.
    # Retrieve immutable Doppler geometry from the caches.
    # The steering and restoration tables are reused across iterations and CPIs with identical geometry.
    frequencies_bytes = np.asarray(f, dtype=np.float64).tobytes()    # Serialize the frequency grid into an immutable cache key.
    steering = _steering(np.asarray(t,dtype=np.float64).tobytes(), frequencies_bytes)    # Reuse fixed complex steering vectors across CPIs with the same geometry.
    beams = _restoration(frequencies_bytes, config.clean_beam_fwhm_hz)                   # Reuse Gaussian beams for this frequency grid and restoration width.
    # Iteratively fit the strongest remaining residual component in each eligible range bin.
    # Only changed range columns are transformed again, and converged columns leave the active set.
    for _ in range(config.doppler_clean_iterations):                 # Limit the number of fitted components per range bin.
        if not remaining.size:                                       # No eligible residual columns remain; there is no more CLEAN work.
            break
        magnitude = abs(score[:,remaining])                          # Evaluate residual magnitude only in still-active range columns.
        idx = np.argmax(magnitude,axis=0)                            # Find the strongest residual Doppler bin in each active range column.
        peak = magnitude[idx,np.arange(remaining.size)]              # Gather the corresponding peak magnitudes using paired indices.
        eligible = peak/np.maximum(np.median(magnitude,axis=0),eps)>=config.doppler_clean_min_peak_to_median                     # Stop fitting columns whose peak-to-median ratio falls below the threshold.
        remaining, idx = remaining[eligible], idx[eligible]          # Remove converged bins and preserve matching peak indices.
        if not remaining.size:                                       # No eligible residual columns remain; there is no more CLEAN work.
            break
        tone = steering[idx].T.reshape(40,14,-1)                     # Retrieve precomputed steering vectors in slot/symbol/range order.
        atom = response[:,:,remaining]*tone                          # Modulate each measured-reference response at the selected Doppler frequency.
        if config.remove_static_clutter:                             # Apply the same optional mean subtraction used in the baseline.
            # Inactive rows are irrelevant; subtract only active-row mean.
            # The measured reference builds a waveform-specific atom; CLEAN subtracts it from each range residual.
            atom[active] -= atom[active].mean(axis=0)                # Remove the active-symbol complex mean independently for each atom.
        atom[~active] = 0                                            # Ensure excluded TDD rows do not contribute to the fit.
        if config.enable_mti:                                        # Match the optional gap-normalized high-pass filter in the baseline.
            atom = fir_mti(atom.reshape(560,-1),active.ravel(),config).reshape(40,14,-1)                     # Filter the model in the same slow-time domain as the measured correlations.
        # Test atom energy before solving the weighted complex projection.
        # Reject invalid atoms and align the selected range and Doppler indices with the residual columns.
        den = energy[remaining] if simple else np.sum(w*abs(atom)**2,axis=(0,1))         # Use cached LS energy or recompute after frequency-dependent filtering.
        valid = den>eps                                              # Reject zero-energy or numerically degenerate atoms.
        remaining, idx = remaining[valid], idx[valid]                # Keep range and Doppler indices for valid fits only.
        if not remaining.size:                                       # No eligible residual columns remain; there is no more CLEAN work.
            break
        if not valid.all():                                          # Avoid advanced-index copies when all candidate atoms are valid.
            atom, tone, den = atom[:,:,valid], tone[:,:,valid], den[valid]               # Filter model, steering and energy arrays consistently.
        # Subtract accepted components and restore their Doppler peaks.
        # Update only surviving columns, then form the final map from residual plus accumulated beams.
        residual = C[:,:,remaining]                                  # Gather current residual columns; advanced indexing produces a separate array.
        alpha = config.doppler_clean_gain*np.sum(atom.conj()*w*residual,axis=(0,1))/den  # Weighted complex LS projection scaled by the configured CLEAN loop gain.
        counts[remaining] += 1                                       # Record an accepted fit for every surviving range bin.
        residual -= atom*alpha[None,None,:]                          # Subtract the fitted complex waveform contribution in slow time.
        C[:,:,remaining] = residual                                  # Write the changed residual columns back to the full grid.
        peak = alpha*(response_sum[remaining] if simple else np.sum(tone.conj()*w*atom,axis=(0,1)))          # Evaluate each fitted component at its selected Doppler frequency.
        restored[:,remaining] += beams[:,idx]*peak[None,:]           # Add a narrow Gaussian beam weighted by the fitted complex peak.
        score[:,remaining] = column_fft(w*residual,t,config.n_doppler_fft,config.fast_doppler)               # Recompute residual spectra only for the columns that actually changed.
    result = score+restored                                          # Combine the final complex residual and all restored components.
    return (result,counts) if return_counts else result              # Preserve the public optional-count return interface.
