"""Display-only shared range–Doppler color limits (input: magnitude dB)."""
# Load the dependencies used by this module.
# Both RD tabs use a common FFT-peak reference and color limits for the selected CPI.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.


# Choose one shared relative dB scale for the FFT and D-CLEAN maps.
# The selected frame supplies the FFT peak and pooled finite statistics; no DSP arrays are modified.
def rd_color_scale(snapshot, mode='manual', manual=(-60., 0.)):
    """Use FFT peak as common 0 dB; auto covers pooled finite 5th percentile to peak."""
    arrays = [np.asarray(snapshot[k]) for k in ('rd_tapered', 'rd') if k in snapshot]    # Collect available FFT and CLEAN magnitude-dB arrays, baseline first.
    finite = [a[np.isfinite(a)] for a in arrays]                     # Ignore NaN and infinity when choosing display statistics.
    reference = next((float(a.max()) for a in finite if a.size), 0.)                     # Use the FFT baseline's finite peak as the common relative 0 dB reference.
    lo, hi = map(float, manual)                                      # Convert the requested manual limits to ordinary floating-point values.
    if not np.isfinite([lo, hi]).all() or lo >= hi:                  # Reject nonfinite or reversed color limits.
        raise ValueError('RD color minimum must be below maximum')
    if mode == 'auto':                                               # Compute shared limits from the same selected radar frame.
        pooled = np.concatenate(finite) if finite else np.empty(0)   # Pool valid values from both maps for a fair common scale.
        if pooled.size:                                              # Keep the manual fallback when neither map has finite values.
            lo = float(np.percentile(pooled, 5)) - reference         # Set the lower limit to the pooled fifth percentile relative to the FFT peak.
            hi = float(pooled.max()) - reference                     # Set the upper limit to the stronger of the two relative map peaks.
            lo = min(lo, hi - 1.)                                    # Guarantee at least a 1 dB display span for constant-valued maps.
    elif mode != 'manual':
        raise ValueError('Unknown RD color mode')
    return reference, lo, hi                                         # Return the common reference and effective relative color limits.
