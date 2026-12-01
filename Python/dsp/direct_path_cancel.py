"""MATLAB Stage 5: one CPI-wide ridge-regularized complex LS estimate."""

# Fit reference leakage using CPI-wide complex least squares.
# Active symbol samples determine a coefficient used to subtract direct-path energy.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from .sensing_config import SensingConfig                            # Capture immutable numerical settings for each CPI.
from .nr_profile import get_nr_profile                               # Use one shared physical OFDM timing model for each sample rate.


# Bundle the residual echo and direct-path fit diagnostics.
# Correlation consumes the echo while monitoring reports the coherence gate.
@dataclass                                                           # Generate container methods from the annotated fields.
class DPCResult:
    echo_dpc: np.ndarray                                             # Echo matrix after the optional direct-path subtraction.
    coefficients: np.ndarray                                         # Complex fitted leakage coefficient for each modeled lag.
    global_coherence: float                                          # Normalized correlation across all eligible symbol samples.

    gate_passed: bool                                                # True when the coherence permits cancellation.




# Gather one symbol and blank its configured leading samples.
# The general least-squares path uses the physical samples without artificial padding.
def _symbol_samples(matrix, slot, sym, blank):
    pad = 0 if sym == 0 else (8 if matrix.shape[-1] == 556 else 16)  # Number of trailing storage zeros.
    x = matrix[slot, sym, :matrix.shape[-1]-pad].astype(np.complex128, copy=True)        # Duplicate physical symbol samples into double-precision complex arithmetic.
    nblank = min(x.size, max(0, blank))                              # Count physical samples to blank before estimating leakage.
    x[:nblank] = 0                                                   # Reset the selected entries of x.
    return x, pad


# Construct a matrix of delayed reference copies.
# Each column represents a leakage path in the multi-lag least-squares model.
def _lag_matrix(reference, lags):
    n = len(reference)                                               # Count the elements in the object.
    a = np.zeros((n, len(lags)), dtype=np.complex128)                # Reserve a zero-padded reference lag matrix.
    for j, lag in enumerate(lags):                                   # Iterate over values together with their indices.
        if lag < n:
            a[lag:, j] = reference[:n-lag]                           # Retain the values at the selected a positions.
    return a


# Fit the default single-lag leakage coefficient in a batch.
# The coherence gate decides whether to subtract the modeled direct path.
def _zero_lag_ls(ref_matrix, echo_matrix, mask, config):
    """Batch the default single-lag LS over the active symbol rows."""
    slot, sym = np.nonzero(mask)                                     # Expose coordinate indices for nonzero or true elements.
    rr = ref_matrix[slot, sym, :].astype(np.complex128)              # Gather eligible reference samples for the least-squares fit.
    ee = echo_matrix[slot, sym, :].astype(np.complex128)             # Gather the corresponding echo samples.

    # Exclude artificial padding and blank leading samples.
    # Only retained samples contribute to the leakage fit.
    rr[sym != 0, get_nr_profile(config.sample_rate).short_symbol:] = 0                   # Reset the selected entries of rr.
    ee[sym != 0, get_nr_profile(config.sample_rate).short_symbol:] = 0                   # Reset the selected entries of ee.
    blank = max(0, int(config.zero_leading_samples))                 # Load the nonnegative leading-sample blanking length.
    rr[:, :blank] = 0                                                # Reset the selected entries of rr.
    ee[:, :blank] = 0                                                # Reset the selected entries of ee.
    xy = np.vdot(rr, ee)                                             # Calculate the conjugate reference-echo inner product.
    rp = float(np.vdot(rr, rr).real)                                 # Reference energy from the real part of its inner product.
    ep = float(np.vdot(ee, ee).real)                                 # Echo energy from the real part of its inner product.
    if rp <= 0:
        raise ValueError('No reference energy in eligible DL symbols')
    coherence = float(abs(xy) / max(np.sqrt(rp*ep), np.finfo(float).eps))                # Scale cross-correlation by reference and echo energies.

    # Recompute a near-threshold coherence using the original accumulation order.
    # This reduces the chance that roundoff changes the cancellation gate.
    if abs(coherence - config.min_direct_path_coherence) <= 1e-12:
        xy = 0j                                                      # Calculate the conjugate reference-echo inner product.
        rp = ep = 0.0                                                # Reference energy from the real part of its inner product.
        for i, j in zip(slot, sym):                                  # Visit the corresponding elements from each input together.
            r, _ = _symbol_samples(ref_matrix, i, j, config.zero_leading_samples)        # Gather one symbol and blank its configured leading samples.
            e, _ = _symbol_samples(echo_matrix, i, j, config.zero_leading_samples)       # Gather one symbol and blank its configured leading samples.
            xy += np.vdot(r, e)
            rp += float(np.vdot(r, r).real)
            ep += float(np.vdot(e, e).real)
        coherence = float(abs(xy) / max(np.sqrt(rp*ep), np.finfo(float).eps))            # Scale cross-correlation by reference and echo energies.
    gate = coherence >= config.min_direct_path_coherence             # Test the global correlation against the cancellation threshold.
    coeff = np.zeros(1, dtype=np.complex128)                         # Fit the complex leakage coefficient.
    if gate:
        coeff[0] = xy / (rp + 1e-6 * rp)
        ee -= rr * coeff[0]                                          # Subtract the contribution from ee in place.
    residual = np.zeros_like(echo_matrix, dtype=np.complex128)       # Assemble or retain the echo after optional leakage subtraction.
    residual[slot, sym] = ee                                         # Retain the values at the selected residual positions.
    return DPCResult(residual, coeff, coherence, bool(gate))


# Fit and subtract direct-path interference across the active CPI.
# The residual echo matrix is passed to the range correlator.
def cpi_direct_path_ls(ref_matrix, echo_matrix, mask, config: SensingConfig = SensingConfig()):
    lags = tuple(int(l) for l in config.direct_path_lags)            # Transform configured sample delays to a tuple.
    if not lags or min(lags) < 0:
        raise ValueError('direct_path_lags must contain nonnegative integers')
    if lags == (0,):
        return _zero_lag_ls(ref_matrix, echo_matrix, mask, config)
    G = np.zeros((len(lags), len(lags)), dtype=np.complex128)        # Accumulate the complex least-squares Gram matrix.
    b = np.zeros(len(lags), dtype=np.complex128)                     # Accumulate the reference-echo cross-products.
    xy = 0j                                                          # Calculate the conjugate reference-echo inner product.
    rp = ep = 0.0                                                    # Reference energy from the real part of its inner product.

    active = np.argwhere(mask)                                       # Gather matching coordinate tuples as rows.
    for slot, sym in active:
        rr, _ = _symbol_samples(ref_matrix, slot, sym, config.zero_leading_samples)      # Gather one symbol and blank its configured leading samples.
        ee, _ = _symbol_samples(echo_matrix, slot, sym, config.zero_leading_samples)     # Gather one symbol and blank its configured leading samples.
        A = _lag_matrix(rr, lags)                                    # Construct the delayed reference design matrix.
        G += A.conj().T @ A
        b += A.conj().T @ ee
        xy += np.vdot(rr, ee)
        rp += float(np.vdot(rr, rr).real)
        ep += float(np.vdot(ee, ee).real)
    if rp <= 0:
        raise ValueError('No reference energy in eligible DL symbols')
    global_coherence = float(abs(xy)/max(np.sqrt(rp*ep), np.finfo(float).eps))           # Normalized correlation across all eligible symbol samples.
    gate = global_coherence >= config.min_direct_path_coherence      # Test the global correlation against the cancellation threshold.
    coeff = np.zeros(len(lags), dtype=np.complex128)                 # Fit the complex leakage coefficient.
    if gate:
        ridge = 1e-6 * np.trace(G).real / len(lags)                  # Regularize the least-squares system to improve conditioning.
        coeff = np.linalg.solve(G + ridge*np.eye(len(lags)), b)      # Fit the complex leakage coefficient.
    residual = np.zeros_like(echo_matrix, dtype=np.complex128)       # Assemble or retain the echo after optional leakage subtraction.
    for slot, sym in active:
        ee, pad = _symbol_samples(echo_matrix, slot, sym, config.zero_leading_samples)   # Gather one symbol and blank its configured leading samples.
        if gate:
            rr, _ = _symbol_samples(ref_matrix, slot, sym, config.zero_leading_samples)  # Gather one symbol and blank its configured leading samples.
            ee -= _lag_matrix(rr, lags) @ coeff                      # Subtract the contribution from ee in place.
        residual[slot, sym, :residual.shape[-1]-pad] = ee
    return DPCResult(residual, coeff, global_coherence, bool(gate))
