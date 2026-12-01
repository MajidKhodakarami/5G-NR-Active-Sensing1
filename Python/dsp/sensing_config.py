"""Numerical settings copied from sensig4_dynamic_tdd_grid_ok(2).m.

GUI PSS threshold defaults to config.PSS_THRESHOLD and can be adjusted in main.py.
All indexing here is Python 0-based; MATLAB's manualZeroRows are 1-based.
"""

# Gather immutable numerical settings in a dataclass.
# Workers pass a consistent configuration into each CPI and cached DSP stage.
from dataclasses import dataclass, field                             # Declare structured data containers and settings with generated methods.
import config as app_config                                          # Startup configuration shared by the GUI and numerical pipeline.
from .nr_profile import get_nr_profile                               # Use one shared physical OFDM timing model for each sample rate.


# Declare the immutable numerical settings for a CPI.
# A worker can replace the settings between CPIs without changing an in-flight calculation.
@dataclass(frozen=True)                                              # Generate container methods from the annotated fields; frozen=True blocks field reassignment.
class SensingConfig:
    sample_rate: float = field(default_factory=lambda: float(app_config.SAMPLE_RATE))    # Samples per second used to convert delay and symbol times.
    selected_symbol: int = 0                                         # Zero-based reference symbol index for Doppler weight normalization.
    columns_per_slot: int = field(default_factory=lambda: app_config.PROCESS_COLUMNS_PER_SLOT)               # Load the initial symbol-column count from config.py.
    manual_zero_rows: tuple = ()                                     # Exclude these one-based MATLAB slot numbers.
    zero_non_dl_rows: bool = False                                   # Optionally exclude slots lacking the selected downlink symbol.
    zero_ssb_rows: bool = False                                      # Optionally remove entire slots containing the SSB.
    zero_leading_samples: int | None = None                          # Blank this many leading samples, of the physical symbol.
    remove_static_clutter: bool = False                              # Optionally subtract the mean active correlation row.
    cancel_direct_path: bool = field(default_factory=lambda: bool(app_config.ENABLE_DPC))                    # Select residual echo rather than raw echo for range processing.
    direct_path_lags: tuple = (0,)                                   # Model leakage with the requested nonnegative sample delays.
    min_direct_path_coherence: float = 0.40                          # Minimum normalized correlation needed to cancel leakage.
    range_window: str = 'blackman'                                   # Name of the frequency-domain range taper.
    fast_radar_fft: bool = field(default_factory=lambda: bool(app_config.RADAR_FAST_FFT))                    # Load the optional single-precision range FFT setting.
    fast_doppler: bool = field(default_factory=lambda: bool(app_config.RADAR_FAST_DOPPLER))                  # Load the optional single-precision Doppler setting.
    occupied_bandwidth_hz: float | None = None                       # Bandwidth used to construct the range taper.
    n_doppler_fft: int = field(default_factory=lambda: int(app_config.DOPPLER_FFT_SIZE))                     # Number of Doppler output frequency bins.
    doppler_window: str = 'hann'                                     # Slow-time taper evaluated at physical symbol times.
    enable_doppler_clean: bool = field(default_factory=lambda: bool(app_config.ENABLE_DOPPLER_CLEAN))        # Load the CLEAN branch toggle at object creation.
    doppler_clean_iterations: int = field(default_factory=lambda: int(app_config.CLEAN_ITERATIONS))          # Maximum number of CLEAN peak-removal passes.
    doppler_clean_gain: float = 0.8                                  # Fraction of the complex peak removed per iteration.
    doppler_clean_min_peak_to_median: float = 3.5                    # Ignore peaks below this magnitude-to-median ratio.
    clean_beam_fwhm_hz: float = 75.0                                 # Gaussian restoration beam full width at half maximum.
    enable_mti: bool = field(default_factory=lambda: bool(app_config.ENABLE_MTI))        # Load the configured FIR clutter-filter switch.
    mti_cutoff_3db_hz: float = field(default_factory=lambda: float(app_config.MTI_CUTOFF_3DB_HZ))            # High-pass cutoff used when designing the MTI operator.
    mti_fir_order: int = field(default_factory=lambda: int(app_config.MTI_FIR_ORDER))    # Process order used for the slot-domain FIR prototype.
    mti_window: str = field(default_factory=lambda: str(app_config.MTI_WINDOW))          # Choose the window family for FIR design.
    enable_cfar: bool = field(default_factory=lambda: bool(app_config.ENABLE_CFAR))      # Load the adaptive detector enable setting.
    cfar_only_targets: bool = field(default_factory=lambda: bool(app_config.CFAR_ONLY_TARGETS))              # Require detected RD cells for reported delay peaks.
    cfar_edge_aware_range: bool = field(default_factory=lambda: bool(app_config.CFAR_EDGE_AWARE_RANGE))      # Use available training cells near range boundaries.
    max_detection_range_m: float = field(default_factory=lambda: float(app_config.MAX_DETECTION_RANGE_M))    # Maximum range considered by the 2D detector.
    target_max_range_m: float = field(default_factory=lambda: float(app_config.TARGET_MAX_RANGE_M))
    cfar_pfa: float = field(default_factory=lambda: float(app_config.CFAR_PFA))          # False-alarm probability used for threshold scaling.
    cfar_training_doppler: int = field(default_factory=lambda: int(app_config.CFAR_TRAINING_DOPPLER))        # Doppler training width beyond guard cells.
    cfar_training_range: int = field(default_factory=lambda: int(app_config.CFAR_TRAINING_RANGE))            # Range training width beyond guard cells.
    cfar_guard_doppler: int = field(default_factory=lambda: int(app_config.CFAR_GUARD_DOPPLER))              # Doppler guard width around the tested cell.
    cfar_guard_range: int = field(default_factory=lambda: int(app_config.CFAR_GUARD_RANGE))                  # Range guard width around the tested cell.
    limit_radar_processing_range: bool = field(default_factory=lambda: bool(app_config.LIMIT_RADAR_PROCESSING_RANGE))            # Turn on cropped numerical range processing with a halo.

    # Choose the matching OFDM geometry when the next stage overrides sample_rate.
    # An immutable per-CPI settings object prevents mid-processing GUI changes from mixing parameters.
    def __post_init__(self):
        """Select the matching OFDM geometry when the caller overrides sample_rate."""
        geometry = get_nr_profile(self.sample_rate)                  # Retrieve the shared CP and symbol timing for the selected sample rate.
        if self.zero_leading_samples is None:
            object.__setattr__(self, 'zero_leading_samples', 0)
        if self.occupied_bandwidth_hz is None:
            object.__setattr__(self, 'occupied_bandwidth_hz', geometry.occupied_bandwidth_hz)
