"""Stateful 5G NR PSS correlation detector for an RF sensing DSP chain.

Input: complex IQ, shape (N,) at 15.36 or 30.72 MS/s.
Scope output: normalized correlation scores on the configured decimated grid.
No threads, queues, or GUI code.
"""

# Correlate incoming IQ with frequency-shifted PSS references.
# The worker uses normalized scores and frequency choices to synchronize frames.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.fft import fft, ifft, next_fast_len                       # Compiled FFT and inverse FFT routines for complex arrays.
from .nr_profile import get_nr_profile, pss_decimation               # Use one shared physical OFDM timing model for each sample rate.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.

# Declare the reference geometry and correlation energy limits.
# These constants control the detector FFT chunks and valid normalized scores.
PSS_SAMPLE_RATE = float(config.SAMPLE_RATE)                          # Default detector sampling rate in samples/s; sessions can override it.
PSS_BLOCK_SIZE = 8192                                                # Nominal full-rate FFT chunk length at 15.36 MS/s, before decimation.
PSS_REFERENCE_LENGTH = get_nr_profile(PSS_SAMPLE_RATE).pss_length    # Useful PSS template length: 512 or 1024 samples, depending on the rate.
PSS_DECIMATION = pss_decimation(PSS_SAMPLE_RATE, config.PSS_DECIMATION)                  # Load the configured direct sample-selection factor.
if PSS_DECIMATION not in (1, 2, 4, 8) or PSS_REFERENCE_LENGTH % PSS_DECIMATION:
    raise ValueError('PSS decimation must be 1, 2, 4 or 8')
NUM_PSS_IDS = 3                                                      # There are three 5G NR primary synchronization identities.
PSS_FREQUENCIES_HZ = (-20000., -10000., 0., 10000., 20000.)          # Test five carrier-frequency offsets in acquisition.
MIN_VALID_ENERGY = 1e-12                                             # Absolute lower limit for accepting a correlation window.
RELATIVE_ENERGY_THRESHOLD = 1e-6                                     # Reject windows too weak relative to the chunk maximum.
MIN_NORMALIZATION_ENERGY = 1e-20                                     # Floor used to prevent division by zero.

# Own reference spectra, overlap buffers and PSS search state.
# Each call processes one received channel and updates the most recent scores.
class PSSDetector:

    # Read and normalize PSS templates and precompute filter spectra.
    # Reusable numeric work buffers support continuous low-allocation correlation.
    def __init__(self, refs_dir, sample_rate=PSS_SAMPLE_RATE, block_size=PSS_BLOCK_SIZE, decimation=None):
        self.profile = get_nr_profile(sample_rate)                   # Retrieve the shared CP and symbol timing for the selected sample rate.
        self.sample_rate = float(sample_rate)                        # Convert the input to a floating-point number.
        self.decimation = (pss_decimation(self.sample_rate, config.PSS_DECIMATION)
                           if decimation is None else int(decimation))
        self.fast_fft = bool(config.PSS_FAST_FFT)                    # Use native single-precision FFT spectra when enabled.
        self.smooth_fft = self.fast_fft and bool(config.PSS_SMOOTH_FFT)                  # Use smooth-factor FFT sizes only in fast mode.
        self.reference_length = self.profile.pss_length
        if self.decimation not in (1, 2, 4, 8) or self.reference_length % self.decimation:
            raise ValueError('PSS decimation must divide the template length (1, 2, 4 or 8)')
        self.M = self.reference_length // self.decimation            # Number of samples in the decimated PSS reference.
        self.block_size = max(1, int(block_size) * self.profile.sample_factor // self.decimation)            # Transform the requested full-rate chunk length to decimated samples.

        # Read and normalize each stored PSS reference waveform.
        # Frequency-shifted matched filters are constructed from these references.
        refs = []                                                    # Gather the three normalized reference sequences.
        for k in range(NUM_PSS_IDS):                                 # Iterate over the requested k indices.
            parent = Path(refs_dir).expanduser()
            external = parent / f'pss_nid2_{k}_{self.reference_length}.fc32'
            legacy = parent / f'pss_{k}_{self.reference_length}.fc32'
            path = external if external.is_file() else legacy
            if not path.is_file():
                raise FileNotFoundError(
                    f'Missing PSS reference NID2={k} for {self.sample_rate/1e6:g} MS/s: '
                    f'{external}. Place your PSS files in the sibling RefFiles directory.')
            ref = np.fromfile(path, dtype=np.complex64)              # Read raw binary values using the specified sample encoding.
            if ref.size != self.reference_length or not np.all(np.isfinite(ref)):
                raise ValueError(f'Invalid PSS reference: {path}')
            norm = np.linalg.norm(ref)
            if norm <= 0:
                raise ValueError(f'Zero-energy PSS reference: {path}')
            ref = np.ascontiguousarray(ref[::self.decimation])       # Ensure data is laid out contiguously in memory.
            refs.append(ref / np.linalg.norm(ref))                   # Append this item to the collection in chronological order.

        self.fft_size = self._fft_length(self.block_size + self.M - 1)                   # Select an FFT length for one chunk plus retained overlap.

        # Prepare time-reversed conjugate templates for every frequency hypothesis.
        # Cached FFT spectra are reused for incoming chunks.
        taps = np.stack([[np.conj((ref * np.exp(2j*np.pi*f*np.arange(self.M)/(self.sample_rate/self.decimation)))[::-1])         # Assemble time-reversed conjugate filters for each identity and frequency.
                                for f in PSS_FREQUENCIES_HZ] for ref in refs])
        self.H = self._make_filters(taps, self.fft_size)             # Precompute the full-chunk matched-filter spectra.
        self._filters = {self.fft_size: self.H}                      # Translate FFT lengths to reusable filter spectra.
        if self.fast_fft:
            for samples in (int(round(self.sample_rate / 1000)),
                            int(round(config.OFFLINE_BLOCK_SAMPLES * self.sample_rate / config.SAMPLE_RATE))):
                for count in {samples // self.decimation, (samples + self.decimation - 1) // self.decimation}:
                    tail = count % self.block_size                   # Use modulo to wrap the index into its repeating interval.
                    if tail:
                        length = self._fft_length(tail + self.M - 1)                     # Select the FFT length for this chunk, with a cached fallback.
                        if length not in self._filters:
                            self._filters[length] = self._make_filters(taps, length)

        # Reserve reusable convolution and energy work arrays.
        # Persistent buffers reduce allocations during continuous detection.
        self._signal = np.empty(self.block_size + self.M - 1, dtype=np.complex64)        # Reserve storage for one chunk plus reference overlap.
        self._power = np.empty(self._signal.size, dtype=np.float64)  # Reserve float64 real-part energy workspace.
        self._imag_power = np.empty_like(self._power)                # Reserve matching imaginary-part energy workspace.
        self._cs = np.empty(self._signal.size + 1, dtype=np.float64)                     # Reserve a cumulative-energy array with an initial zero entry.
        self.history = np.zeros(self.M - 1, dtype=np.complex64)      # Preserve the last M minus one decimated IQ samples across chunks.
        self.latest_scope = np.empty((NUM_PSS_IDS, 0), dtype=np.float32)                 # Retain the most recent three-row correlation score array.
        self.latest_frequency_indices = np.empty((NUM_PSS_IDS, 0), dtype=np.uint8)       # Retain winning frequency indices during SEARCH.
        self.locked_pss_id = None                                    # Preserve the confirmed identity, or None when searching.
        self.locked_freq_index = None                                # Preserve the confirmed frequency hypothesis index.
        self.search_next_id = 0                                      # Begin round-robin acquisition at identity zero.
        self.search_id = None                                        # Monitor the identity currently selected for acquisition.
        self._tracking_frequency_search = False                      # True only when offline TRACK rechecks all five frequency hypotheses.

    # Select a supported efficient FFT length for a correlation chunk.
    # The filter cache uses the same length so frequency-domain multiplication aligns.
    def _fft_length(self, size):
        return next_fast_len(size, real=self.smooth_fft)

    # Transform the prepared PSS matched-filter taps to spectra.
    # The detector reuses these spectra across successive receive blocks.
    def _make_filters(self, taps, length):
        h = fft(taps, n=length, axis=-1)                             # Choose the matched-filter spectrum for this identity and frequency.
        if self.fast_fft:
            h = h.astype(np.complex64)                               # Choose the matched-filter spectrum for this identity and frequency.
        h.flags.writeable = False                                    # Make cached or published arrays read-only before sharing them.
        return h

    # Provide whether a PSS identity and frequency are locked.
    # The detector uses this property to select SEARCH or TRACK correlations.
    @property                                                        # Expose the computed value as a read-only attribute-style interface.
    def tracking(self):
        return self.locked_pss_id is not None

    # Retain a confirmed PSS identity and frequency index.
    # Subsequent tracking correlates using the locked hypothesis.
    def lock(self, pss_id, freq_index):
        pss_id, freq_index = int(pss_id), int(freq_index)
        if not 0 <= pss_id < NUM_PSS_IDS or not 0 <= freq_index < len(PSS_FREQUENCIES_HZ):
            raise ValueError('Invalid PSS identity or frequency index')
        self.locked_pss_id = pss_id                                  # Preserve the confirmed identity, or None when searching.
        self.locked_freq_index = freq_index                          # Preserve the confirmed frequency hypothesis index.

    # Release the confirmed PSS hypothesis.
    # The detector can resume searching identities and frequencies.
    def unlock(self):
        self.locked_pss_id = None                                    # Preserve the confirmed identity, or None when searching.
        self.locked_freq_index = None                                # Preserve the confirmed frequency hypothesis index.

    # Load the frequency hypothesis associated with a score position.
    # Frame synchronization uses the winning frequency when confirming a PSS candidate.
    def frequency_index_at(self, pss_id, offset):
        if self.tracking and not self._tracking_frequency_search and int(pss_id) == self.locked_pss_id:
            return int(self.locked_freq_index)                       # Convert the input to an integer.
        return int(self.latest_frequency_indices[int(pss_id), int(offset)])              # Convert the input to an integer.

    # Clear the persistent synchronization or detector state.
    # The next continuous input can start acquisition without stale history.
    def reset(self):
        self.unlock()
        self.history.fill(0)                                         # Overwrite every array entry with the requested value.
        self.latest_scope = np.empty((NUM_PSS_IDS, 0), dtype=np.float32)                 # Retain the most recent three-row correlation score array.
        self.latest_frequency_indices = np.empty((NUM_PSS_IDS, 0), dtype=np.uint8)       # Retain winning frequency indices during SEARCH.
        self.search_id = None                                        # Monitor the identity currently selected for acquisition.
        self._tracking_frequency_search = False

    # Compute normalized PSS scores from one indexed IQ block.
    # Persistent overlap connects chunks; SEARCH tests five frequencies and TRACK tests one.
    def process(self, iq, start=0, acquisition_id=None, *, search_all=False,
                search_tracking_frequencies=False):
        iq = np.asarray(iq)                                          # View or convert the input as a NumPy array, copying only when required.
        if iq.ndim != 1 or not np.issubdtype(iq.dtype, np.complexfloating):
            raise ValueError('Expected a 1-D complex IQ array')

        # Select the PSS identity to evaluate.
        # The locked identity is reused; acquisition can retain a provisional identity or rotate.
        if self.tracking:                                            # Use the confirmed PSS identity and frequency in TRACK mode.
            self.search_id = None                                    # Monitor the identity currently selected for acquisition.
        elif acquisition_id is not None:
            self.search_id = int(acquisition_id)                     # Monitor the identity currently selected for acquisition.
        elif search_all:
            self.search_id = None                                    # Offline acquisition evaluates all three identities.
        else:
            self.search_id = self.search_next_id                     # Monitor the identity currently selected for acquisition.
            self.search_next_id = (self.search_next_id + 1) % NUM_PSS_IDS                # Begin round-robin acquisition at identity zero.

        # During offline tracking, optionally test alternate frequency offsets at the expected PSS.
        # This is normally only requested for the 1-ms block containing the predicted PSS.
        self._tracking_frequency_search = bool(self.tracking and search_tracking_frequencies)                # Convert the input to a true/false flag.

        # Decimate while respecting the absolute full-rate sample grid.
        # The returned score positions can be mapped back to original IQ indices.
        self.score_phase = (-int(start)) % self.decimation           # Align decimation to absolute full-rate sample indices.
        iq = np.ascontiguousarray(iq[self.score_phase::self.decimation])                 # Ensure data is laid out contiguously in memory.
        scores = np.zeros((NUM_PSS_IDS, iq.size), dtype=np.float32)  # Reserve a compact normalized score trace for each identity.
        freq_indices = (np.empty((NUM_PSS_IDS, 0), dtype=np.uint8) if self.tracking and not self._tracking_frequency_search
                        else np.zeros((NUM_PSS_IDS, iq.size), dtype=np.uint8))

        # Split IQ into FFT chunks and prepend retained overlap.
        # Boundary-spanning references can be detected without gaps.
        for pos in range(0, iq.size, self.block_size):               # Iterate over the requested pos indices.
            chunk = iq[pos:pos + self.block_size]                    # Slice the next contiguous decimated sample block.
            count = chunk.size                                       # Count the samples in the current chunk.
            size = count + self.M - 1                                # Include M minus one overlap samples in the convolution input.
            if chunk.dtype == np.complex64 and self.history.dtype == np.complex64:
                signal = self._signal[:size]                         # Join retained history and new samples for boundary-safe correlation.
                signal[:self.M-1] = self.history
                signal[self.M-1:] = chunk                            # Retain the values at the selected signal positions.
            else:
                signal = np.concatenate((self.history, chunk))       # Join retained history and new samples for boundary-safe correlation.
            length = self._fft_length(size) if self.fast_fft else self.fft_size          # Select the FFT length for this chunk, with a cached fallback.
            filters = self._filters.get(length)                      # Look up precomputed matched-filter spectra for the FFT size.
            if filters is None:
                length, filters = self.fft_size, self.H
            X = fft(signal, n=length)                                # Transform overlapped input samples into frequency bins.

            # Calculate sliding-window energy from cumulative squared magnitudes.
            # Normalization and energy gating prevent invalid low-energy score peaks.
            power = self._power[:size]                               # Use the preallocated real-part energy buffer for this chunk.
            imag_power = self._imag_power[:size]                     # Use the matching imaginary-part energy buffer.
            np.square(signal.real, dtype=np.float64, out=power)      # Square real samples in float64 into reusable energy storage.
            np.square(signal.imag, dtype=np.float64, out=imag_power)                     # Square imaginary samples in float64 into matching energy storage.
            power += imag_power                                      # Add I squared and Q squared to obtain sample power.
            cs = self._cs[:size+1]                                   # Slice cumulative energy storage to the current signal length.
            cs[0] = 0                                                # Reset the selected entries of cs.
            np.cumsum(power, out=cs[1:])                             # Accumulate a running sum along the selected axis.
            energy = power[:count]                                   # Reuse workspace for the energy of each M-sample window.
            np.subtract(cs[self.M:], cs[:-self.M], out=energy)       # Subtract cumulative sums M samples apart to get each window energy.
            np.maximum(energy, 0.0, out=energy)                      # Clamp tiny negative roundoff in window energy to zero.
            valid = energy > max(MIN_VALID_ENERGY, float(np.max(energy)) * RELATIVE_ENERGY_THRESHOLD)        # Accept only windows above absolute and relative energy thresholds.
            denom = energy                                           # Reuse the energy array for normalization by square-root energy.
            np.maximum(denom, MIN_NORMALIZATION_ENERGY, out=denom)   # Perform a positive denominator floor before taking square roots.
            np.sqrt(denom, out=denom)                                # Calculate square roots; out= can overwrite the destination.

            # Calculate matched-filter correlation for the selected identity.
            # SEARCH compares five hypotheses; TRACK evaluates the confirmed frequency.
            ids = (self.locked_pss_id,) if self.tracking else (range(NUM_PSS_IDS) if self.search_id is None else (self.search_id,))                  # Choose only the confirmed or current acquisition identity.
            for k in ids:
                if self.tracking and not self._tracking_frequency_search:                # Fast single-frequency TRACK except at the predicted offline event.
                    fi = self.locked_freq_index                      # Use the locked frequency hypothesis during tracking.
                    h = filters[k, fi]                               # Choose the matched-filter spectrum for this identity and frequency.
                    if X.dtype == h.dtype:
                        X *= h
                        spectrum = X                                 # Use the product of the receive FFT and the matched-filter FFT.
                    else:
                        spectrum = X * h                             # Use the product of the receive FFT and the matched-filter FFT.
                    corr = ifft(spectrum, overwrite_x=True)[self.M - 1:self.M - 1 + count]                   # Inverse transform and retain the valid overlap-save output.
                    peak_magnitude = np.abs(corr)                    # Preserve the strongest correlation magnitude at each sample position.
                else:
                    corr = ifft(X[None, :] * filters[k], axis=1, overwrite_x=True)[:, self.M - 1:self.M - 1 + count]             # Inverse transform and retain the valid overlap-save output.
                    magnitudes = np.abs(corr)                        # Determine magnitudes of all evaluated frequency correlations.
                    peak_magnitude = magnitudes[0].copy()            # Preserve the strongest correlation magnitude at each sample position.
                    winner = freq_indices[k, pos:pos + count]        # Take a writable slice of the selected identity's frequency choices.
                    for fi in range(1, magnitudes.shape[0]):         # Iterate over the requested fi indices.
                        better = magnitudes[fi] > peak_magnitude     # Flag positions where a later frequency has strictly higher magnitude.
                        winner[better] = fi                          # Save the frequency whose magnitude strictly improves the current winner.
                        np.maximum(peak_magnitude, magnitudes[fi], out=peak_magnitude)   # Combine maxima in place, preserving the earlier winner on ties.
                # Keep the shared denominator when evaluating multiple identities.
                # Single-identity tracking retains the original in-place arithmetic.
                normalized = np.divide(peak_magnitude, denom) if len(ids) > 1 else np.divide(peak_magnitude, denom, out=denom)
                np.minimum(normalized, 1.0, out=normalized)          # Apply an elementwise upper bound to the values.
                normalized[~valid] = 0.0
                scores[k, pos:pos + count] = normalized
            if self.history.dtype == signal.dtype:
                self.history[:] = signal[-(self.M - 1):]             # Keep the last M minus one samples for the next convolution chunk.
            else:
                self.history = signal[-(self.M - 1):].copy()         # Keep overlap independently when the signal dtype changes.

        # Share the score and frequency traces for the completed block.
        # The worker retrieves them for synchronization and monitoring.
        self.latest_scope = scores                                   # Retain the most recent three-row correlation score array.
        self.latest_frequency_indices = freq_indices                 # Retain winning frequency indices during SEARCH.

    # Provide the latest normalized PSS correlation traces.
    # The PSS worker uses these traces for frame timing and scope history.
    def scope_output(self):
        return self.latest_scope                                     # Provide the stored latest scope to the next stage.
