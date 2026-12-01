"""One CPI: MATLAB Stage 3 to Stage 8, no acquisition or GUI dependencies."""

# Link the numerical stages of a single 20 ms sensing CPI.
# Aligned IQ becomes correlation, Doppler, CLEAN, CFAR and target results.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
from time import perf_counter                                        # Monotonic clocks and playback timing.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from .symbol_matrix import build_symbol_matrix                       # Segment CP-inclusive IQ into native OFDM symbol grids.
from .tdd_mask import build_tdd_mask                                 # Generate the physical TDD grid and radar eligibility mask.
from .direct_path_cancel import DPCResult, cpi_direct_path_ls        # Fit and subtract the CPI-wide leakage model.
from .range_correlation import range_correlation                     # Compute matched-filter delay correlations and the shared spectra.
from .column_doppler import column_doppler                           # Estimate Doppler using phase-compensated slot-column FFTs.
from .doppler_clean import doppler_clean, diagonal_response          # Construct measured-reference atoms and perform Doppler CLEAN.
from .sensing_config import SensingConfig                            # Capture immutable numerical settings for each CPI.
from .target_detection import detect_targets                         # Rank range peaks and estimate target Doppler.
from .ca_cfar import ca_cfar_2d                                      # Estimate adaptive CFAR thresholds and detection masks.


PRINT_STAGE_TIMING = bool(config.PRINT_STAGE_TIMING)                 # Convert the input to a true/false flag.


# Gather the numerical outputs from all radar stages.
# The worker publishes this object and the headless script exports its arrays.
@dataclass                                                           # Generate container methods from the annotated fields.
class CPIResult:
    reference: np.ndarray                                            # Reference-channel CP-preserving OFDM matrix.
    echo: np.ndarray                                                 # Echo-channel CP-preserving OFDM matrix.
    mask: np.ndarray                                                 # TDD grid indicating the eligible symbol positions.
    dpc: object                                                      # Direct-path cancellation result and coherence diagnostics.
    range: object                                                    # Range correlation, time and physical range axes.
    doppler: object                                                  # Weighted Doppler transform and filtered correlations.
    rd_clean: np.ndarray                                             # Final complex range-Doppler output used for detection.
    profile: np.ndarray                                              # Integrated magnitude profile after optional MTI.
    targets: tuple                                                   # Ranked reported targets with range and Doppler values.
    cfar: object = None                                              # Optional adaptive detection result.
    profile_pre_mti: np.ndarray | None = None                        # Integrated magnitude before the clutter filter.
    clean_counts: np.ndarray | None = None                           # Optional accepted-fit counts for each retained delay bin.
    mti_enabled: bool = False                                        # Record whether the profile used the optional MTI filter.
    clean_iterations: int = 0                                        # Configured maximum number of CLEAN fits, not the accepted count.
    display_cfar: object = None                                      # Optional CFAR result reused by the display when already available.
    cfar_tapered: object = None                                      # Optional CFAR result for the baseline FFT map.
    cfar_config: object = None                                       # Immutable settings retained for lazy historical-frame CFAR.


# Run the complete numerical radar processing chain for one CPI.
# The returned result contains the matrices, profiles and target decisions used by the GUI and export.
def process_cpi(reference_iq, echo_iq, config: SensingConfig = SensingConfig()):
    """Run one 20 ms CPI; optionally print per-stage wall-clock timings.

    The main DSP remains active; removed comparison/diagnostic branches
    are not calculated. Timing excludes PSS, input reading and GUI rendering.
    """
    t0 = perf_counter()                                              # Save the start of the CPI processing timer.
    reference = build_symbol_matrix(reference_iq, config.sample_rate)                    # Reference-channel CP-preserving OFDM matrix.
    echo = build_symbol_matrix(echo_iq, config.sample_rate)          # Echo-channel CP-preserving OFDM matrix.
    t1 = perf_counter()                                              # Flag the end of OFDM segmentation.

    mask = build_tdd_mask(config)                                    # TDD grid indicating the eligible symbol positions.
    t2 = perf_counter()                                              # Flag the end of TDD mask construction.

    # Fit the direct path only when cancellation is enabled.
    # The disabled branch passes the original echo to the correlator without fitting a leakage model.
    if config.cancel_direct_path:
        dpc = cpi_direct_path_ls(reference, echo, mask, config)      # Compute the residual echo and coherence diagnostics.
    else:
        dpc = DPCResult(echo, np.zeros(len(config.direct_path_lags), dtype=np.complex128), float('nan'), False)                  # No fit: raw echo, zero coefficients and unavailable coherence.
    t3 = perf_counter()                                              # Flag the end of direct-path cancellation.

    # Share only within this CPI. Non-complex64 callers retain the original raw-reference precision in diagonal_response rather than using rounded symbols.
    # A single aligned IQ pair is transformed into radar arrays, detection masks and target reports.
    reference_cache = {} if (config.enable_doppler_clean and config.doppler_clean_iterations                 # Share spectra within this CPI only when CLEAN will consume them.
                             and np.asarray(reference_iq).dtype == np.complex64) else None                   # Keep non-complex64 caller precision unchanged by disabling that cache.
    range_result = range_correlation(reference, echo, dpc.echo_dpc, mask, config, reference_cache=reference_cache)               # Correlate active reference and echo rows in delay.
    t4 = perf_counter()                                              # Flag the end of range correlation.

    doppler = column_doppler(range_result.grid, range_result.times_s, mask, config)      # Weighted Doppler transform and filtered correlations.
    t5 = perf_counter()                                              # Flag the end of MTI and the Doppler transform.

    # Choose the CLEAN result or the ordinary tapered Doppler map.
    # The same chosen map feeds the adaptive detector and target reporting.
    if config.enable_doppler_clean and config.doppler_clean_iterations:
        response = diagonal_response(reference_iq, mask, range_result.grid.shape[2], config, reference_cache=reference_cache)    # Construct the measured-reference diagonal atom model at every retained delay.
        clean, counts = doppler_clean(doppler, response, config, return_counts=True)     # Estimate and subtract Doppler sidelobes; retain accepted-fit counts.
    else:
        clean = doppler.tapered                                      # No CLEAN: use exactly the same complex FFT baseline map.
        counts = np.zeros(range_result.grid.shape[2],dtype=int)      # Record zero accepted CLEAN components for the bypass branch.
    t6 = perf_counter()                                              # Flag the end of Doppler CLEAN.

    # Sum correlation magnitudes across the symbol dimension.
    # Split pre-MTI and final profiles let the GUI show the clutter-filtering effect.
    profile_pre_mti = np.sum(np.abs(range_result.main), axis=0, dtype=np.float64).astype(np.float32)         # Integrated magnitude before the clutter filter.
    profile = (np.sum(np.abs(doppler.cD), axis=0, dtype=np.float64).astype(np.float32)   # Integrated magnitude profile after optional MTI.
               if config.enable_mti else profile_pre_mti)
    # Numerical detector only when requested. Display CFAR is evaluated lazily from the retained complex map and this CPI's immutable settings.
    # A single aligned IQ pair is transformed into radar arrays, detection masks and target reports.
    cfar = ca_cfar_2d(clean, config, range_result.range_axis_m) if config.enable_cfar else None              # Run numerical CFAR for targets only when enabled in the sensing settings.
    display_cfar = cfar                                              # Reuse numerical detections instead of recomputing for the same map.
    cfar_tapered = cfar if clean is doppler.tapered else None        # Reuse CFAR for the baseline only when both maps are the same object.
    targets = detect_targets(profile, clean, doppler.frequencies_hz, range_result.range_axis_m,              # Ranked reported targets with range and Doppler values.
                             cfar=cfar, only_cfar=config.cfar_only_targets,
                             max_range_m=config.max_detection_range_m,
                             detection_range_m=config.max_detection_range_m,
                             target_range_m=config.target_max_range_m)
    t7 = perf_counter()                                              # Flag the end of profile, CFAR and target processing.

    if PRINT_STAGE_TIMING:
        ms = lambda a, b: (b - a) * 1000.0                           # Define a short callback expression without a separate named function.
        total_ms = ms(t0, t7)                                        # Sum elapsed wall time across the complete numerical pipeline.
        print(                                                       # Emit this status or diagnostic message to the terminal.
            '[DSP STAGES] '
            f'Segmentation {ms(t0, t1):.2f} ms | '
            f'TDD mask {ms(t1, t2):.2f} ms | '
            f'DPC {ms(t2, t3):.2f} ms | '
            f'Range correlation {ms(t3, t4):.2f} ms | '
            f'Doppler {ms(t4, t5):.2f} ms | '
            f'CLEAN {ms(t5, t6):.2f} ms | '
            f'Profile {ms(t6, t7):.2f} ms | '
            f'Total {total_ms:.2f} ms | '
            f'20-ms budget {total_ms / 20.0:.2f}x',
            flush=True,                                              # Flush diagnostic output immediately rather than waiting for buffering.
        )

    return CPIResult(reference, echo, mask, dpc, range_result, doppler, clean, profile,
                     targets, cfar, profile_pre_mti,
                     counts, config.enable_mti, config.doppler_clean_iterations if config.enable_doppler_clean else 0,
                     display_cfar, cfar_tapered, config)
