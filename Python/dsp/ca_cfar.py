"""MATLAB-compatible 2D CA-CFAR on post-CLEAN linear RD power."""

# Fit local noise and detect cells above an adaptive threshold.
# The RD map feeds 2D CFAR; the delay profile can separately feed display-only 1D CFAR.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from scipy.ndimage import correlate1d, maximum_filter                # Array-based neighborhood operations for adaptive detection.
import config as app_config                                          # Startup configuration shared by the GUI and numerical pipeline.
from .nr_profile import get_nr_profile                               # Use one shared physical OFDM timing model for each sample rate.


# Bundle the full CFAR decision mask and display marker mask.
# Target detection uses the first mask; the GUI uses the second.
@dataclass                                                           # Generate container methods from the annotated fields.
class CFARResult:
    detections: np.ndarray                                           # Boolean decision for every range-Doppler cell.
    plot_detections: np.ndarray                                      # Subset of detections retained as local-maximum markers.

# Verify 2D CFAR stencil dimensions and compute the threshold multiplier.
# The cached full-stencil count and factor are reused across radar maps.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _kernel(td,tr,gd,gr,pfa):
    if any(not isinstance(v,int) for v in (td,tr,gd,gr)) or min(td,tr)<1 or min(gd,gr)<0 or not 0<pfa<1:
        raise ValueError('Invalid CA-CFAR training/guard/Pfa settings')
    hd,hr=td+gd,tr+gr
    kernel=np.ones((2*hd+1,2*hr+1),dtype=float)                      # Construct training weights with the guard rectangle removed.
    kernel[hd-gd:hd+gd+1,hr-gr:hr+gr+1]=0                            # Reset the selected entries of kernel.
    n=int(kernel.sum())                                              # Count training cells (not guard cells or the CUT).
    return n,n*(pfa**(-1/n)-1)

# Reuse separable training kernels and edge-specific cell counts.
# These factors let CFAR estimate noise without including guard cells.
@lru_cache(maxsize=32)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _training_geometry(td, tr, gd, gr, stop, pfa):
    hd, hr = td + gd, tr + gr
    range_full = np.ones(2 * hr + 1)                                 # One-dimensional kernel spanning the full range neighborhood.
    range_wings = range_full.copy()                                  # Range kernel with the central guard interval removed.
    range_wings[hr-gr:hr+gr+1] = 0                                   # Reset the selected entries of range wings.
    doppler_wings = np.ones(2 * hd + 1)                              # Doppler kernel excluding the central guard interval.
    doppler_wings[hd-gd:hd+gd+1] = 0                                 # Reset the selected entries of doppler wings.
    doppler_guard = np.ones(2*gd+1)                                  # Doppler kernel spanning the guard interval and CUT row.
    full_counts = correlate1d(np.ones(stop), range_full, mode='constant')                # Count available full-stencil range cells using zero padding.
    wing_counts = correlate1d(np.ones(stop), range_wings, mode='constant')               # Count available range-wing training cells at each range.
    counts = 2*td*full_counts + (2*gd+1)*wing_counts                 # Combine disjoint strips to count the available training cells.
    factors = np.zeros(stop)                                         # Reserve the edge-dependent mean-noise threshold multipliers.
    eligible = counts > 0                                            # Flag cells with a nonzero number of training samples.
    factors[eligible] = pfa**(-1.0/counts[eligible]) - 1.0
    for arr in (range_full, range_wings, doppler_wings, doppler_guard, factors, eligible):
        arr.flags.writeable = False                                  # Make cached or published arrays read-only before sharing them.
    return range_full, range_wings, doppler_wings, doppler_guard, factors, eligible

# Perform cell-averaging CFAR to range-Doppler power.
# Detection masks feed the target report and optional local-maximum markers.
def ca_cfar_2d(rd, config, range_axis_m=None):
    td,tr,gd,gr=(config.cfar_training_doppler,config.cfar_training_range,
                 config.cfar_guard_doppler,config.cfar_guard_range)
    n,alpha=_kernel(td,tr,gd,gr,float(config.cfar_pfa))              # Verify 2D CFAR stencil dimensions and compute the threshold multiplier.
    hd,hr=td+gd,tr+gr
    z = np.asarray(rd, dtype=np.complex128)                          # View or convert the input as a NumPy array, copying only when required.
    if z.ndim != 2 or z.shape[0]<=2*hd or z.shape[1]<=2*hr:
        raise ValueError('CFAR stencil exceeds RD map')

    # Bound the CFAR noise estimate and tested cells to the detection range.
    # The physical range axis determines the last eligible column.
    n_range = z.shape[1]                                             # Load the number of retained range columns.
    if range_axis_m is None:
        stop = n_range                                               # Locate the last eligible column boundary (exclusive).
    else:
        axis = np.asarray(range_axis_m, dtype=float).reshape(-1)     # Flatten the input physical range coordinates.
        if axis.size != n_range or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):              # Require finite, strictly increasing range coordinates matching the RD width.
            raise ValueError('CFAR range axis must be finite, increasing and match RD width')
        max_range = float(config.max_detection_range_m)              # Load the numerical detection-range limit.
        if not np.isfinite(max_range) or max_range <= 0:
            raise ValueError('MAX_DETECTION_RANGE_M must be positive and finite')
        stop = int(np.searchsorted(axis, max_range, side='right'))   # Locate the last eligible column boundary (exclusive).
    detections = np.zeros(z.shape, dtype=bool)                       # Boolean decision for every range-Doppler cell.
    edge_aware = bool(getattr(config, 'cfar_edge_aware_range', False))                   # Select partial range stencils or full stencils only.
    if stop > 0 and (edge_aware or stop > 2 * hr):

        # Sum disjoint training strips in linear power.
        # Separable sums avoid subtracting large guard values from a total.
        x = np.abs(z[:, :stop])**2                                   # Transform eligible RD magnitudes to nonnegative linear power.
        range_full, range_wings, doppler_wings, doppler_guard, factors, eligible = _training_geometry(       # Reuse separable training kernels and edge-specific cell counts.
            td, tr, gd, gr, stop, float(config.cfar_pfa))
        full_range_sum = correlate1d(x, range_full, axis=1, mode='constant')             # Sum each complete horizontal training neighborhood.
        wing_range_sum = correlate1d(x, range_wings, axis=1, mode='constant')            # Sum horizontal training wings with guard cells excluded.
        training_sum = (correlate1d(full_range_sum, doppler_wings, axis=0, mode='constant') +                # Add disjoint outer Doppler strips and central range wings.
                        correlate1d(wing_range_sum, doppler_guard, axis=0, mode='constant'))
        if edge_aware:
            detections[hd:-hd, :stop] = eligible & (x[hd:-hd] > training_sum[hd:-hd] * factors)              # Configure CFAR decisions by comparing tested power with adaptive training thresholds.
        else:
            detections[hd:-hd, hr:stop-hr] = (x[hd:-hd, hr:stop-hr] >                    # Configure CFAR decisions by comparing tested power with adaptive training thresholds.
                training_sum[hd:-hd, hr:stop-hr] * (alpha/n))
    if not app_config.CFAR_SHOW_DETECTIONS:                          # Skip calculating marker maxima when scatter markers are disabled.
        return CFARResult(detections, np.zeros_like(detections))

    # Locate local maxima for sparse display markers.
    # Marker selection does not replace the complete CFAR decision mask.
    rows, cols = np.nonzero(detections)                              # Expose coordinate indices for nonzero or true elements.
    if not rows.size:
        return CFARResult(detections, np.zeros_like(detections))
    cropped = bool(getattr(config, 'limit_radar_processing_range', False)) and n_range < get_nr_profile(config.sample_rate).width                    # Detect a truncated range grid requiring nonperiodic range neighbors.
    if rows.size < z.size // 16:
        peaks = x[rows, cols]                                        # Gather linear power at cells that passed CFAR.
        keep = np.ones(rows.size, dtype=bool)                        # Begin with every detected point eligible as a local maximum.
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    neighbor_cols = (np.clip(cols+dc, 0, n_range-1) if cropped           # Select clipped range neighbors for a cropped map, otherwise wrap.
                                     else (cols+dc) % n_range)
                    neighbors = z[(rows+dr) % z.shape[0], neighbor_cols]                 # Load neighboring complex RD cells at the chosen coordinates.
                    keep &= peaks >= np.abs(neighbors)**2            # Keep a marker only if its power is at least that of this neighbor.
        markers = np.zeros_like(detections)                          # Reserve a separate local-maximum marker mask.
        markers[rows[keep], cols[keep]] = True                       # Flag the selected entries as eligible or detected.
        return CFARResult(detections, markers)
    power = np.abs(z)**2                                             # Square magnitudes to calculate linear power.
    localmax = power == maximum_filter(power, size=3, mode=('wrap', 'nearest') if cropped else 'wrap')       # Compare every cell with the maximum of its 3-by-3 neighborhood.
    return CFARResult(detections, detections & localmax)


# Fit a CFAR threshold on the integrated delay-profile power.
# The GUI overlays the resulting magnitude threshold without changing 2D detections.
def ca_cfar_1d_profile(profile, range_axis_m, *, training=12, guard=4,
                       pfa=1e-4, max_range_m=4000.0, edge_aware=False):
    """CA-CFAR on integrated delay-profile POWER (not RD-cell power).

    Returns linear-magnitude thresholds and a valid CUT mask. When edge_aware
    is enabled, truncate the training stencil at 0 m and max_range_m, and
    recompute the CA-CFAR multiplier for the actual number of training cells.
    The guard cells and CUT are always excluded from the noise estimate.
    """
    amplitude = np.asarray(profile, dtype=float).reshape(-1)         # Flatten the integrated linear-magnitude delay profile.
    ranges = np.asarray(range_axis_m, dtype=float).reshape(-1)       # Flatten the corresponding physical range axis.
    if amplitude.size != ranges.size or not np.all(np.isfinite(amplitude)) or np.any(amplitude < 0):         # Require one finite, nonnegative amplitude per range bin.
        raise ValueError('Profile must be finite, nonnegative and match range axis')
    if training < 1 or guard < 0 or not (0 < pfa < 1):
        raise ValueError('Invalid 1D CFAR parameters')
    half = int(training) + int(guard)                                # Combine training and guard widths for one side of the stencil.
    stop = int(np.searchsorted(ranges, max_range_m, side='right'))   # Locate the last eligible column boundary (exclusive).
    threshold = np.full(amplitude.shape, np.nan, dtype=float)        # Use NaN for positions where no threshold is available.
    valid = np.zeros(amplitude.shape, dtype=bool)                    # Flag the profile bins with a defined threshold.
    if stop <= 0:
        return threshold, valid

    # Compute the one-dimensional training-cell sum.
    # The profile threshold is converted back to linear amplitude for plotting.
    power = amplitude[:stop] ** 2                                    # Square magnitudes to calculate linear power.
    kernel = np.ones(2 * half + 1, dtype=float)                      # Construct training weights with the guard rectangle removed.
    kernel[half - guard:half + guard + 1] = 0.0                      # Reset the selected entries of kernel.
    n = int(np.count_nonzero(kernel))                                # Count training cells (not guard cells or the CUT).
    alpha = n * (pfa ** (-1.0 / n) - 1.0)                            # Compute the full-stencil CA-CFAR noise multiplier.
    if stop > 2 * half:
        noise_sum = np.convolve(power, kernel, mode='same')          # Sum noise power using the selected training weights.
        threshold[half:stop-half] = np.sqrt(alpha * noise_sum[half:stop-half] / n)       # Transform the full-stencil adaptive power threshold back to amplitude.
        valid[half:stop-half] = True                                 # Flag the selected entries as eligible or detected.
    if edge_aware:
        for col in range(stop):                                      # Iterate over the requested col indices.
            if half <= col < stop - half:
                continue
            left = max(0, col - half)                                # Clip the left training boundary to the available range.
            right = min(stop, col + half + 1)                        # Clip the exclusive right boundary to the detection range.
            weights = kernel[left-col+half:right-col+half]           # Choose the portion of the stencil inside valid range bins.
            n_edge = int(np.count_nonzero(weights))                  # Count training cells remaining at this edge position.
            if n_edge == 0:
                continue
            alpha_edge = n_edge * (pfa ** (-1.0 / n_edge) - 1.0)     # Recalculate the threshold multiplier for the partial stencil.
            noise_sum = float(np.dot(power[left:right], weights))    # Sum noise power using the selected training weights.
            threshold[col] = np.sqrt(alpha_edge * noise_sum / n_edge)                    # Transform the edge-adjusted adaptive power threshold to magnitude.
            valid[col] = True                                        # Flag the selected entries as eligible or detected.
    return threshold, valid
