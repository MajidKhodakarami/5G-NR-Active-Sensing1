"""PSS-based 20 ms frame synchronization and continuous dual-channel buffering."""

# Detect PSS peaks and maintain frame alignment in a circular IQ buffer.
# The PSS worker consumes aligned CPIs and forwards selected frames to radar processing.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from .nr_profile import get_nr_profile, pss_offset as pss_offset_for_rate                # Use one shared physical OFDM timing model for each sample rate.
import config as app_config                                          # Startup configuration shared by the GUI and numerical pipeline.


# Locate local maxima above the normalized PSS threshold.
# Synchronization and PSS scope event counting share these candidates.
def pss_peak_indices(scores, threshold):
    """Shared local maxima; synchronization and GUI apply separate spacing rules."""
    v = np.asarray(scores)                                           # View or convert the input as a NumPy array, copying only when required.
    if not v.size:
        return np.empty(0, dtype=np.intp)                            # Allocate uninitialized array storage to be filled before it is read.
    candidate = v >= threshold                                       # Flag correlation positions meeting the PSS detection threshold.
    indices = np.flatnonzero(candidate)                              # Expose the flat indices where the condition is true.
    if indices.size < v.size // 8:
        left = np.maximum(indices - 1, 0)                            # Clip left-neighbor indices at the beginning of the trace.
        right = np.minimum(indices + 1, v.size - 1)                  # Clip right-neighbor indices at the end of the trace.
        keep = np.where(indices == 0, v[indices] >= 0, v[indices] >= v[left])            # Choose values elementwise according to the boolean condition.
        keep &= np.where(indices == v.size - 1, v[indices] > 0, v[indices] > v[right])
        return indices[keep]
    candidate[0] &= v[0] >= 0                                        # Preserve only entries satisfying this additional condition.
    candidate[-1] &= v[-1] > 0                                       # Preserve only entries satisfying this additional condition.
    candidate[1:] &= v[1:] >= v[:-1]                                 # Require each candidate to be at least as high as its left neighbor.
    candidate[:-1] &= v[:-1] > v[1:]                                 # Require strict superiority to the right neighbor to break plateau ties.
    return np.flatnonzero(candidate)                                 # Return flattened indices of nonzero or eligible entries.


# Track the circular IQ buffer and synchronization anchors.
# The PSS worker updates this state and extracts aligned 20 ms frames.
class FrameSync:

    # Configure PSS timing tolerances and initialize frame tracking.
    # The buffer and anchor state are reset before the first IQ block.
    def __init__(self, pss_id=None, threshold=None, pss_offset=None,
                 tolerance=None, max_misses=2, sample_rate=None):
        self.profile = get_nr_profile(config.SAMPLE_RATE if sample_rate is None else sample_rate)            # Retrieve the shared CP and symbol timing for the selected sample rate.
        self.frame_samples = self.profile.frame_samples
        self.pss_reference_length = self.profile.pss_length
        self.pss_id = None if pss_id is None else int(pss_id)        # Identity currently used for candidate confirmation or tracking.
        self._configured_id = self.pss_id                            # Keep the optional fixed identity for later resets.
        self.threshold = float(config.PSS_THRESHOLD if threshold is None else threshold)                     # Use the configured default unless explicitly overridden.
        self.pss_offset = int(pss_offset_for_rate(self.profile.sample_rate, app_config.PSS_USEFUL_OFFSET) if pss_offset is None else pss_offset)     # Template start offset relative to the CPI start.
        self.tolerance = int(128 * self.profile.sample_factor if tolerance is None else tolerance)           # Allowed full-rate timing error around the predicted PSS.
        self.max_misses = int(max_misses)                            # Number of missed expected PSS events allowed before reset.
        self.reset()                                                 # Reset synchronization or trigger history before reacquisition.

    # Clear the persistent synchronization or detector state.
    # The next continuous input can start acquisition without stale history.
    def reset(self):
        if not hasattr(self, '_storage'):
            self._storage = np.empty((2, 3 * self.frame_samples), dtype=np.complex64)    # Reserve uninitialized array storage to be filled later.
        self._head = 0                                               # Physical circular-buffer position of the oldest valid sample.
        self._length = 0                                             # Count currently retained samples per channel.
        self.pss_id = self._configured_id                            # Identity currently used for candidate confirmation or tracking.
        self.base = None                                             # Absolute sample number corresponding to the oldest retained sample.
        self.frame_start = None                                      # Absolute index of the next aligned CPI start.
        self.expected_pss = None                                     # Predicted absolute end-sample index of the next PSS match.
        self.next_anchor = None                                      # Defer a revised frame anchor until the prior CPI is consumed.
        self.last_peak = None                                        # Remember the most recent accepted PSS peak.
        self.misses = 0                                              # Count consecutive missed expected PSS events.
        self.frames = 0                                              # Count aligned CPIs consumed by the worker.
        self.confirmations = 0                                       # Count PSS events that confirm frame timing.

    # Provide whether frame timing is currently established.
    # The worker uses this property to choose the synchronization policy.
    @property                                                        # Expose the computed value as a read-only attribute-style interface.
    def locked(self):
        return self.frame_start is not None                          # A known frame start means synchronization is established.

    # Add an indexed two-channel block to the circular buffer.
    # Retained history allows a PSS peak to anchor a complete CPI.
    def append(self, start, frame):
        frame = np.asarray(frame, dtype=np.complex64)                # View or convert the input as a NumPy array, copying only when required.
        if frame.ndim != 2 or frame.shape[0] != 2:
            raise ValueError('Expected synchronized IQ of shape (2,N)')
        if self.base is None:
            self.base = int(start)                                   # Absolute sample number corresponding to the oldest retained sample.
        elif start != self.base + self._length:
            raise ValueError('Discontinuous sample indices; reset synchronization')

        needed = self._length + frame.shape[1]                       # Calculate retained-buffer space required after appending this block.
        capacity = self._storage.shape[1]                            # Select the circular storage capacity in samples per channel.
        if needed > capacity:
            old = self._copy_interval(0, self._length)               # Keep existing IQ in temporal order before resizing the buffer.
            self._storage = np.empty((2, max(needed, 2 * capacity)), dtype=np.complex64)                     # Reserve uninitialized array storage to be filled later.
            self._storage[:, :self._length] = old                    # Retain the values at the selected storage positions.
            self._head = 0                                           # Physical circular-buffer position of the oldest valid sample.
            capacity = self._storage.shape[1]                        # Select the circular storage capacity in samples per channel.
        tail = (self._head + self._length) % capacity                # Locate the circular write position after the existing samples.
        first = min(frame.shape[1], capacity - tail)                 # Compute how many samples fit before the storage boundary.
        self._storage[:, tail:tail+first] = frame[:, :first]         # Save the first input portion up to the circular buffer boundary.
        self._storage[:, :frame.shape[1]-first] = frame[:, first:]   # Save the remaining input at the start after wraparound.
        self._length = needed                                        # Count currently retained samples per channel.

        # Bound acquisition history while no frame is locked.
        # Retained recent samples still permit extraction once timing is confirmed.
        if not self.locked and self._length > 2 * self.frame_samples:
            self._discard_before(self.base + self._length - 2 * self.frame_samples)      # Preserve only the recent acquisition history when unlocked.

    # Duplicate a logical interval from the circular buffer.
    # Wraparound is handled so the radar receives a contiguous aligned frame.
    def _copy_interval(self, offset, length):
        capacity = self._storage.shape[1]                            # Select the circular storage capacity in samples per channel.
        begin = (self._head + offset) % capacity                     # Translate a logical buffer offset to a physical circular index.
        first = min(length, capacity - begin)                        # Compute how many samples fit before the storage boundary.
        out = np.empty((2, length), dtype=np.complex64)              # Reserve an independent contiguous frame or interval array.
        out[:, :first] = self._storage[:, begin:begin+first]         # Duplicate samples from the starting ring position to its boundary.
        out[:, first:] = self._storage[:, :length-first]             # Duplicate any wrapped samples into the remaining output positions.
        return out

    # Release buffered samples older than an absolute index.
    # Frame extraction can advance without copying the discarded data.
    def _discard_before(self, index):
        count = min(max(int(index) - self.base, 0), self._length)    # Calculate how many buffered samples can be released.
        self._head = (self._head + count) % self._storage.shape[1]   # Physical circular-buffer position of the oldest valid sample.
        self._length -= count                                        # Subtract the contribution from length in place.
        self.base += count

    # Use PSS peaks to confirm, track or lose frame synchronization.
    # Absolute full-rate positions translate detector scores into CPI anchors.
    def observe(self, start, scores, threshold=None, stride=1, phase=0, full_samples=None, peaks_by_id=None):
        """Correlation indices represent full-rate end positions:
        start + phase + stride*i. The PSS reference start is
        recovered using its full-rate reference end offset.
        """
        if threshold is not None:
            self.threshold = float(threshold)                        # Minimum normalized correlation score for a PSS candidate.
        scores = np.asarray(scores)                                  # View or convert the input as a NumPy array, copying only when required.
        if self.pss_id is None:
            self.pss_id = int(np.argmax(scores.max(axis=1))) if scores.size and float(scores.max()) >= self.threshold else None  # Identity currently used for candidate confirmation or tracking.
        if self.pss_id is None:
            return
        v = np.asarray(scores[self.pss_id])                          # View or convert the input as a NumPy array, copying only when required.
        if not v.size:
            return

        # Locate candidate correlation peaks and convert them into absolute positions.
        # The matched-filter end index is corrected to obtain the CPI anchor.
        peaks = (pss_peak_indices(v, self.threshold) if peaks_by_id is None
                 else peaks_by_id[self.pss_id])
        for i in peaks:
            peak = int(start) + int(phase) + int(i) * int(stride)
            if self.last_peak is not None and peak - self.last_peak < self.pss_reference_length:
                continue
            if not self.locked:
                frame_start = peak - (self.pss_reference_length - 1) - self.pss_offset   # Absolute index of the next aligned CPI start.
                if frame_start < self.base:
                    continue
                self.frame_start = frame_start                       # Absolute index of the next aligned CPI start.
                self.expected_pss = peak + self.frame_samples        # Predicted absolute end-sample index of the next PSS match.
                self.last_peak = peak                                # Remember the most recent accepted PSS peak.
            elif abs(peak - self.expected_pss) <= self.tolerance:
                self.last_peak = peak                                # Remember the most recent accepted PSS peak.
                new_anchor = peak - (self.pss_reference_length - 1) - self.pss_offset    # Subtract template length correction and PSS offset from the peak.
                if abs(new_anchor - self.frame_start) <= self.tolerance:
                    self.frame_start = new_anchor                    # Absolute index of the next aligned CPI start.
                else:
                    self.next_anchor = new_anchor                    # Defer a revised frame anchor until the prior CPI is consumed.
                self.confirmations += 1                              # Advance confirmations by one.
                self.misses = 0                                      # Count consecutive missed expected PSS events.
                self.expected_pss += self.frame_samples

        # Validate whether expected PSS events have been missed.
        # Repeated misses release the lock so acquisition can search again.
        newest = int(start) + (int(full_samples) - 1 if full_samples is not None else int(phase) + (v.size - 1) * int(stride))
        while self.locked and newest > self.expected_pss + self.tolerance:
            self.misses += 1                                         # Advance misses by one.
            self.expected_pss += self.frame_samples
            if self.misses >= self.max_misses:
                self.frame_start = None                              # Absolute index of the next aligned CPI start.
                self.expected_pss = None                             # Predicted absolute end-sample index of the next PSS match.
                self.last_peak = None                                # Remember the most recent accepted PSS peak.
                self.pss_id = self._configured_id                    # Identity currently used for candidate confirmation or tracking.
                break

    # Validate whether the next aligned CPI is fully buffered.
    # The dispatcher can decide whether to copy or skip that frame.
    def frame_ready(self):
        if not self.locked or self.base is None:
            return False                                             # Summarize that the condition is not satisfied.
        if self.frame_start < self.base:
            self.reset()                                             # Reset synchronization or trigger history before reacquisition.
            return False                                             # Summarize that the condition is not satisfied.
        return self.base + self._length >= self.frame_start + self.frame_samples

    # Consume the next aligned CPI and advance the buffer.
    # Only a selected frame needs a copied array for radar processing.
    def pop_frame(self, copy=True):
        """Consume one aligned CPI; return IQ, True for discard, or None if incomplete."""
        if not self.frame_ready():
            return None                                              # Expose None to indicate that no result is available.
        out = self._copy_interval(self.frame_start - self.base, self.frame_samples) if copy else True        # Reserve an independent contiguous frame or interval array.
        self.frame_start += self.frame_samples
        if self.next_anchor is not None and abs(self.next_anchor-self.frame_start) <= self.tolerance:
            self.frame_start = self.next_anchor                      # Absolute index of the next aligned CPI start.
            self.next_anchor = None                                  # Defer a revised frame anchor until the prior CPI is consumed.
        self.frames += 1                                             # Advance frames by one.
        self._discard_before(self.frame_start)
        return out
