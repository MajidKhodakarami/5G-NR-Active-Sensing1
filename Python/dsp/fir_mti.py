"""MATLAB Stage 7 gap-normalized FIR high-pass across 40 slots, per OFDM column."""

# Derive and apply a gap-normalized high-pass filter across slots.
# MTI suppresses slow clutter in range correlations before the Doppler transform.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.special import i0                                         # Special mathematical functions for numerical filter design.


# Derive a normalized low-pass FIR prototype for the MTI cutoff.
# The complementary high-pass operator is built from these cached coefficients.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def lowpass_coefficients(cutoff_hz=50., order=38, window='kaiser', fs=2000.):
    if not (0 < cutoff_hz < fs/2 and isinstance(order, int) and 2 <= order <= 38 and order % 2 == 0):
        raise ValueError('MTI requires 0 < cutoff < 1000 Hz, even FIR order 2..38')
    n = np.arange(order+1, dtype=float)                              # Make a centered-filter sample index grid of order plus one values.
    omega = 2*np.pi*cutoff_hz/fs                                     # Transform the desired cutoff to digital angular frequency.
    target = 1/np.sqrt(2)                                            # The 3 dB amplitude target is one over square root of two.
    window = window.lower()
    if window == 'kaiser':
        lo, hi = 0., 20.
        z = 2*n/order - 1                                            # Translate coefficient positions onto the Kaiser interval from -1 to 1.
        for _ in range(45):                                          # Loop over the operation without needing the loop counter.
            beta = (lo+hi)/2                                         # Use the midpoint of the current Kaiser parameter search interval.
            w = i0(beta*np.sqrt(np.maximum(0., 1-z*z)))/i0(beta)     # Evaluate the selected FIR window.
            b = w/w.sum()                                            # Scale the prototype coefficients to unit DC gain.
            gain = abs(1-np.sum(b*np.exp(-1j*omega*(n-order/2))))    # Determine the complementary high-pass response at the cutoff.
            if gain > target: lo = beta
            else: hi = beta
    else:
        if window == 'hamming': w = .54-.46*np.cos(2*np.pi*n/order)
        elif window == 'hann': w = .5-.5*np.cos(2*np.pi*n/order)
        elif window == 'blackman': w = .42-.5*np.cos(2*np.pi*n/order)+.08*np.cos(4*np.pi*n/order)
        else: raise ValueError('Invalid MTI window')

        # Construct a windowed sinc low-pass candidate for one cutoff.
        # The surrounding search adjusts the candidate until the high-pass gain matches its goal.
        def prototype(fc):
            v = (2*fc/fs)*np.sinc(2*fc/fs*(n-order/2))*w
            return v/v.sum()
        lo, hi = 1e-6, fs/2-1e-6
        for _ in range(45):                                          # Loop over the operation without needing the loop counter.
            mid=(lo+hi)/2                                            # Bisect the candidate low-pass cutoff interval.
            test=prototype(mid)                                      # Compute coefficients for the current candidate cutoff.
            gain=abs(1-np.sum(test*np.exp(-1j*omega*(n-order/2))))   # Determine the complementary high-pass response at the cutoff.
            if gain > target: lo=mid
            else: hi=mid
        b=prototype((lo+hi)/2)                                       # Scale the prototype coefficients to unit DC gain.
    b.flags.writeable=False                                          # Make cached or published arrays read-only before sharing them.
    return b


# Reuse the high-pass operators for active slots of each OFDM column.
# Gap normalization is incorporated before applying MTI to range samples.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _filter_matrices(mask_bytes, cutoff, order, window):
    """Cache the zero-padded convolution operator and gap normalization."""
    active = np.frombuffer(mask_bytes, dtype=np.bool_).reshape(40, 14)                   # Interpret the TDD mask as 40 slots by 14 symbol columns.
    b = lowpass_coefficients(cutoff, order, window)                  # Scale the prototype coefficients to unit DC gain.
    delta = np.arange(40)[:, None] - np.arange(40)[None, :] + len(b)//2                  # Assemble signed slot differences shifted to the center FIR index.
    h = np.where((delta >= 0) & (delta < len(b)),                    # Construct the zero-padded convolution matrix from FIR coefficients.
                 b[np.clip(delta, 0, len(b)-1)], 0.)
    matrices = []                                                    # Gather per-column active indices and filtering operators.
    for j in np.flatnonzero(active.any(axis=0)):                     # Visit only the nonzero or eligible indices.
        valid = active[:, j]                                         # Choose eligible slot positions for this OFDM column.
        denom = np.maximum(np.convolve(valid.astype(float), b, mode='same'), 1e-12)      # Scale the low-pass filter for missing or edge slots.

        # Limit the high-pass operator to valid slot rows.
        # The matrix incorporates normalization and subtraction in one multiplication.
        ids = np.flatnonzero(valid)                                  # List only the active slot indices.
        operator = (np.eye(40) - h / denom[:, None])[np.ix_(ids, ids)]                   # Fold identity subtraction and gap normalization into the high-pass matrix.
        operator = np.ascontiguousarray(operator)                    # Fold identity subtraction and gap normalization into the high-pass matrix.
        operator.flags.writeable = ids.flags.writeable = False       # Make cached or published arrays read-only before sharing them.
        matrices.append((int(j), ids, operator))                     # Append this item to the collection in chronological order.
    return tuple(matrices)                                           # Create an immutable tuple of the supplied values.


# Perform cached high-pass matrices to active slot correlations.
# The filtered complex array retains the symbol grid for the Doppler transform.
def fir_mti(correlation, active_mask, config):
    """Gap-normalized FIR high-pass across slots; inactive symbols remain zero.

    A cached 40 x 40 convolution operator replaces repeated 2D convolutions.
    The same coefficients, padding and normalization are used; only floating
    point summation order can differ.
    """
    c = np.asarray(correlation, dtype=np.complex128).reshape(40, 14, -1)                 # View the input as complex correlation indexed by slot, symbol and range.
    active = np.asarray(active_mask, dtype=bool).reshape(40, 14)     # Interpret the TDD mask as 40 slots by 14 symbol columns.
    matrices = _filter_matrices(active.tobytes(), float(config.mti_cutoff_3db_hz),       # Gather per-column active indices and filtering operators.
                                int(config.mti_fir_order), str(config.mti_window))
    out = np.zeros_like(c)                                           # Prepare inactive outputs to zero.

    # Process one active OFDM column at a time.
    # A real matrix acts on interleaved real and imaginary correlation values.
    for j, ids, operator in matrices:
        x = np.ascontiguousarray(c[ids, j, :])                       # Gather active slots as contiguous complex storage.
        out[ids, j, :] = (operator @ x.view(np.float64)).view(np.complex128)             # Perform the real high-pass operator to the interleaved I/Q components.
    return out.reshape(560, -1)                                      # Reinterpret the array dimensions without changing sample order.
