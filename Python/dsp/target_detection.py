"""Report distinct delay-profile peaks and Doppler at each peak's range bin.

This is a lightweight post-processing step; it does not alter the radar maps,
PSS synchronization, direct-path cancellation or existing DSP calculations.
"""

# Order prominent delay peaks and assign Doppler and CFAR status.
# Reports are derived from the radar map without modifying its numerical values.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.signal import find_peaks                                  # Signal-processing filters and peak detection.
import config as app_config                                          # Startup configuration shared by the GUI and numerical pipeline.


# Represent one reported delay peak and its Doppler measurement.
# The target table and terminal report consume these immutable fields.
@dataclass(frozen=True)                                              # Generate container methods from the annotated fields; frozen=True blocks field reassignment.
class Target:
    delay_bin: int                                                   # Zero-based correlation delay column selected for this target.
    range_m: float                                                   # Monostatic-equivalent delay range in meters.
    doppler_hz: float                                                # Signed Doppler frequency of the strongest RD cell at this range.
    relative_db: float                                               # Relative profile magnitude in decibels for this peak.
    prominence_db: float                                             # Peak height above its local base in decibels.
    cfar_passed: bool = False                                        # Whether the strongest RD cell passes adaptive detection.


# Locate prominent range peaks and their strongest Doppler bins.
# The final target list applies range, separation, count and optional CFAR rules.
def detect_targets(profile, rd, frequencies_hz, range_axis_m, cfar=None, only_cfar=False, max_range_m=None,
                   detection_range_m=None, target_range_m=None):
    """Return up to TARGET_MAX_COUNT prominent peaks, sorted by range.

    Range candidates come from the integrated delay profile. For each selected
    delay bin, Doppler is the frequency of maximum RD magnitude in that column.
    The signed Doppler can be converted to radial velocity for the monostatic geometry.
    """
    p = np.asarray(profile, dtype=np.float64).reshape(-1)            # Flatten the integrated profile into double-precision magnitude values.
    z = np.asarray(rd)                                               # View the range-Doppler matrix without changing its precision.
    frequencies = np.asarray(frequencies_hz, dtype=np.float64).reshape(-1)               # Flatten the Doppler grid in hertz.
    ranges = np.asarray(range_axis_m, dtype=np.float64).reshape(-1)  # Flatten the physical range grid in meters.
    if (p.size < 3 or ranges.size != p.size or z.ndim != 2 or
            z.shape != (frequencies.size, p.size)):
        raise ValueError('Target detection requires profile[N], RD[F,N], frequencies[F], range[N]')
    if not np.isfinite(p).all() or np.any(p < 0) or not np.isfinite(z).all():
        raise ValueError('Nonfinite or negative sensing magnitudes in target detection')
    if p.max() <= 0:
        return ()

    if only_cfar and cfar is None:
        raise ValueError('CFAR_ONLY_TARGETS requires ENABLE_CFAR')
    count = int(app_config.TARGET_MAX_COUNT)                         # Read the maximum number of reportable peaks.
    separation = int(app_config.TARGET_MIN_SEPARATION_BINS)          # Read the minimum distance between selected range bins.
    prominence = float(app_config.TARGET_MIN_PROMINENCE_DB)          # Read the minimum delay-peak prominence in decibels.
    min_range = float(getattr(app_config, 'TARGET_MIN_RANGE_M', 20.0))                   # Reject peaks too close to the receiver or direct path.
    max_range = min(float(app_config.TARGET_MAX_RANGE_M if target_range_m is None else target_range_m),      # Find the smallest value in the requested array region.
                    float(app_config.MAX_DETECTION_RANGE_M if detection_range_m is None else detection_range_m))
    if count < 1 or separation < 1 or prominence < 0:
        raise ValueError('Invalid TARGET_* settings in config.py')
    if max_range_m is not None:
        max_range = min(max_range, float(max_range_m))               # Use the smaller of the report and detection range caps.
        if max_range < min_range:
            return ()
    elif max_range <= min_range:
        raise ValueError('Invalid TARGET_* settings in config.py')

    # Locate range peaks in relative decibels.
    # Peak prominence and separation constrain the target candidates.
    relative_db = 20 * np.log10(np.maximum(p / p.max(), 1e-12))      # Scale magnitude to the strongest profile value and convert to dB.
    peaks, properties = find_peaks(relative_db, prominence=prominence,                   # Locate local maxima meeting the prominence and distance constraints.
                                   distance=separation)
    eligible = (ranges[peaks] >= min_range) & (ranges[peaks] <= max_range)               # Preserve peaks whose physical ranges fall inside the reporting interval.
    peaks = peaks[eligible]                                          # Process candidate peak indices by the allowed range mask.
    strengths = properties['prominences'][eligible]                  # Preserve the prominence values corresponding to eligible peaks.
    if not peaks.size:
        return ()

    # Order candidates and assign each its strongest Doppler bin.
    # CFAR and target-count rules determine the final reported list.
    ranked=np.argsort(-strengths,kind='stable')                      # Sort by descending prominence while preserving ties.
    selected=[]                                                      # Gather candidates that satisfy CFAR, spacing and count constraints.
    for index in ranked:
        k=int(peaks[index])                                          # Transform the selected peak index to an ordinary Python integer.
        fd=int(np.argmax(np.abs(z[:,k])))                            # Locate the strongest Doppler bin in this range column.
        passed=bool(cfar is not None and cfar.detections[fd,k])      # Validate whether the strongest cell is marked by CFAR.
        if only_cfar and not passed:
            continue
        if all(abs(k-prev[0])>=separation for prev in selected):
            selected.append((k,float(strengths[index]),fd,passed))   # Append this item to the collection in chronological order.
        if len(selected)>=count:
            break
    result=[]                                                        # Gather immutable Target records for reporting.
    for k,prom,fd,passed in sorted(selected):
        result.append(Target(k,float(ranges[k]),float(frequencies[fd]),                  # Append this item to the collection in chronological order.
                             float(relative_db[k]),prom,passed))
    return tuple(result)                                             # Create an immutable tuple of the supplied values.
