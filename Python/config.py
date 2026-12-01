"""User-editable input and display settings. Edit this file, then run main.py."""

# Load the dependencies used by this module.
# The GUI and headless DSP read the same startup settings and supported sample profiles.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.


# Select live radio acquisition or paired-file replay.
# The source factory reads this mode and the offline file settings.
USRP_CONNECT_TIMEOUT_S = 30                                          # Seconds allowed for UHD discovery and stream startup before reporting an error.
USRP_AUTO = True                                                     # Let UHD choose a B200-series radio instead of enforcing the stored serial.
USRP_SERIAL = '31DB55E'                                              # Device serial used only when automatic selection is off; set yours before use.
MODE = 'online'                                                      # Start in live radio mode; choose offline for paired recordings.

# Configure the default radio tuning and scope timebase.
# Select one of the supported 30-kHz NR sample-rate and bandwidth profiles.
# 15.36 MS/s corresponds to nominal 10 MHz/24 PRBs; 30.72 to 20 MHz/51 PRBs.
SAMPLE_RATE = 30.72e6                                                # Startup sample rate in samples/s; 15.36e6 is the other supported profile.
CENTER_FREQUENCY = 3604.8e6                                          # RF center frequency in hertz, also used to convert Doppler to speed.
RX_GAIN1 = 40                                                        # Reference-channel receiver gain in dB.
RX_GAIN2 = 40                                                        # Echo-channel receiver gain in dB.
RX_SCOPE_TIME_MS = 50.0                                              # Duration of the live receiver scope trace in milliseconds.

# Shared test-vector folder sits beside (not inside) the application folder.
# Both acquisition modes use these PSS templates; offline mode also uses its recordings.
REF_FILES_DIR = Path(__file__).resolve().parent.parent / 'RefFiles'  # Locate the sibling RefFiles directory relative to this Python module.


# Find a complete set of PSS templates for offline synchronization.
# Prefer the external RefFiles bank; bundled templates are a fallback for replay and testing.
def offline_pss_directory(sample_rate):
    """Prefer a complete external template bank; otherwise use bundled PSS."""
    length = 1024 if float(sample_rate) == 30.72e6 else 512          # Pick the useful-symbol PSS template length for the chosen rate.
    if all(any((REF_FILES_DIR / name).is_file() for name in
               (f'pss_nid2_{k}_{length}.fc32', f'pss_{k}_{length}.fc32')) for k in range(3)):
        return REF_FILES_DIR                                         # Prefer the user's external directory if all three PSS templates exist.
    return Path(__file__).resolve().parent / 'pss_refs'              # Use bundled regression templates as the offline fallback.


# Choose the default paired recordings for the selected sampling profile.
# The GUI updates both channel paths on sample-rate changes, while allowing manual selection.
def default_offline_files(sample_rate):
    """Return the user-provided CH0/CH1 recording names for a selected NR sample rate."""
    rate = int(round(float(sample_rate)))                            # Convert the input to an integer.
    if rate == 15_360_000:
        suffix = '512'                                               # Match filenames for the 15.36 MS/s profile.
    elif rate == 30_720_000:
        suffix = '1024'                                              # Match filenames for the 30.72 MS/s profile.
    else:
        raise ValueError('The offline defaults support 15.36 and 30.72 MS/s only')
    return (REF_FILES_DIR / f'ch0_nr_reference_200ms_{suffix}.fc32',
            REF_FILES_DIR / f'ch1_nr_multitarget_echo_200ms_{suffix}.fc32')


# Configure the default paired replay files and playback policy.
# Offline acquisition preserves channel alignment and applies backpressure instead of dropping samples.
OFFLINE_REF_FILE, OFFLINE_ECHO_FILE = map(str, default_offline_files(SAMPLE_RATE))       # Resolve the two rate-specific recording paths and convert them to text.

OFFLINE_FILE_TYPE = 'fc32'                                           # Default for standalone run_offline.py; GUI infers each file extension.

OFFLINE_ROTATE_CPI_PHASE = True                                      # Rotate CPI selection on commensurate file loops to avoid repeating the same CPI.
OFFLINE_LOOP = True                                                  # Repeat paired recordings after EOF instead of ending the session.

OFFLINE_BLOCK_SAMPLES = int(round(SAMPLE_RATE / 1000))               # Handle 1-ms blocks at the selected configured sample rate.
OFFLINE_PLAYBACK_SPEED = 1.0                                         # Replay at RF time; 0 means as fast as processing allows.
OFFLINE_MAX_PENDING_BLOCKS = 4                                       # Preserve offline PSS backlog small without dropping IQ.
OFFLINE_PSS_DECIMATION_30M = 2                                       # Better 30.72-MS/s PSS fidelity for replay (2 vs original 4); online retains original 4.
OFFLINE_PSS_TRACK_FREQUENCY_SEARCH = True                            # Recheck all five CFO hypotheses near each predicted offline PSS event.
OFFLINE_PSS_LOG_MISSES = True                                        # Print details only when an offline PSS timing check misses.

# Configure the detection, computation and visible range limits.
# Cropping retains range resolution and a small halo for boundary processing.
MAX_DETECTION_RANGE_M = 500.0                                        # Default maximum detection range in meters; computation may include boundary bins.
LIMIT_RADAR_PROCESSING_RANGE = True                                  # Keep only required range bins plus boundary context.

DISPLAY_RANGE_M = (0, MAX_DETECTION_RANGE_M)                         # Tuple of visible minimum and maximum range in meters.

# Configure the radar symbol workload, CLEAN and arithmetic precision.
# These flags are captured in the numerical settings on initialization.
PROCESS_COLUMNS_PER_SLOT = 14                                        # Handle the first 1 to 14 OFDM symbols of each slot.

ENABLE_DPC = True                                                    # Turn on least-squares direct-path cancellation.
DOPPLER_FFT_SIZE = 512                                               # Number of slow-time FFT frequency bins; zero padding densifies the display grid.
CLEAN_ITERATIONS = 10                                                # Maximum accepted Doppler CLEAN fits per range bin in each CPI.
ENABLE_DOPPLER_CLEAN = True                                          # Turn on iterative Doppler sidelobe removal.

RADAR_FAST_FFT = True                                                # Use single-precision range FFTs; disable for the original precision path.
RADAR_FAST_DOPPLER = True                                            # Use single-precision column Doppler FFTs; validate weak-target accuracy as needed.

# Establish target selection and optional console reports.
# The target detector ranks peaks and limits the reported candidates.
TARGET_MAX_COUNT = 6                                                 # Maximum number of reported delay peaks.
TARGET_MAX_RANGE_M = MAX_DETECTION_RANGE_M                           # Follow the CFAR range cap for target reporting.
TARGET_MIN_PROMINENCE_DB = 1.5                                       # Reject delay peaks with insufficient prominence in dB.
TARGET_MIN_SEPARATION_BINS = 4                                       # Require this spacing between reported range peaks.

PRINT_TARGET_REPORT = False                                          # Turn on the console target list.
TARGET_REPORT_EVERY_N_CPI = 5                                        # Print a target report every N processed CPIs.

# Choose how often radar DSP processes an aligned CPI.
# PSS alignment and recording continue even for deliberately skipped CPIs.
PROCESS_EVERY_N_CPI = 10                                             # Schedule every tenth aligned CPI by default, nominally 5 updates per second.
PRINT_SKIPPED_CPI = False                                            # Log intentionally skipped aligned CPIs if True.


# Select which radar timing diagnostics are printed.
# The DSP worker measures stages independently of display updates.
PRINT_CPI_TIMING = False                                             # Print total radar DSP time per selected CPI.
PRINT_STAGE_TIMING = False                                           # Print the elapsed time of each numerical radar stage.

# Establish clutter suppression across the 2 kHz slot grid.
# MTI filters range correlations before the Doppler transform.
ENABLE_MTI = False                                                   # Turn on the gap-normalized FIR clutter filter.
MTI_CUTOFF_3DB_HZ = 50.0                                             # Desired high-pass cutoff in hertz at the 3 dB point.
MTI_FIR_ORDER = 38                                                   # Even FIR order; the number of coefficients is order plus one.
MTI_WINDOW = 'kaiser'                                                # Select Kaiser, Hamming, Hann or Blackman prototype.

# Establish adaptive detection and optional scatter markers.
# 2D CFAR supplies the final detection mask and target decisions.
ENABLE_CFAR = False                                                  # Turn on adaptive 2D range-Doppler detection.
CFAR_ONLY_TARGETS = False                                            # Require a CFAR pass for a reported target if True.
CFAR_SHOW_DETECTIONS = True                                          # Allow local-maximum scatter markers when CFAR output is requested.

# Establish the independent one-dimensional display threshold.
# The integrated delay-profile plot uses these training and guard settings.
CFAR_SHOW_RANGE_THRESHOLD = False                                    # Show the separate 1D profile CFAR threshold.
CFAR_1D_TRAINING_RANGE = 12                                          # Noise training bins on each side of the profile CUT.
CFAR_1D_GUARD_RANGE = 4                                              # Excluded guard bins on each side of the profile CUT.
CFAR_1D_PFA = 1e-4                                                   # Desired false-alarm probability for the 1D threshold.
CFAR_1D_EDGE_AWARE_RANGE = True                                      # Permit partial training neighborhoods at range edges.

# Configure the 2D CFAR false-alarm probability and stencil geometry.
# Training cells estimate noise while guard cells protect each tested cell.
CFAR_PFA = 1e-4                                                      # Desired false-alarm probability for the 2D detector.

CFAR_TRAINING_DOPPLER = 8                                            # Doppler training cells beyond the guard band on each side.
CFAR_TRAINING_RANGE = 6                                              # Range training cells beyond the guard band on each side.
CFAR_GUARD_DOPPLER = 2                                               # Excluded Doppler cells adjacent to the tested cell.
CFAR_GUARD_RANGE = 2                                                 # Excluded range cells adjacent to the tested cell.
CFAR_MAX_PLOT_DETECTIONS = 150                                       # Cap the number of displayed scatter markers.

CFAR_EDGE_AWARE_RANGE = True                                         # Recompute the threshold using available range training cells.

# Configure the offset between a matched PSS reference and CPI start.
# FrameSync subtracts the reference length correction and this offset.
PSS_USEFUL_OFFSET = 2200                                             # Baseline offset at 15.36 MS/s; multiply by two at 30.72 MS/s.

# Select the initial radar display filters.
# These controls affect plotting, not the underlying radar map.
CFAR_DETECTIONS_ONLY_DEFAULT = False                                 # Initially show the full maps rather than masking nondetected cells.

SHOW_PEAK_LINE = False                                               # Turn on the vertical peak-position guide on profile plots.


# Choose the B210 host sample encoding and recording format.
# UHD still transfers SC16 over USB; the DSP receives normalized complex IQ.
ONLINE_B210_FILE_TYPE = 'sc16'                                       # Host and raw log encoding; restart to change it.

# Establish the raw IQ disk writer.
# The bounded queue and file-size limit control paired recording segments.
RECORD_DIRECTORY = 'recordings'                                      # Destination folder for paired raw files and JSON metadata.
RECORD_QUEUE_BLOCKS = 256                                            # Buffer capacity in raw blocks for short disk stalls.
RECORD_MAX_FILE_BYTES = 2_000_000_000                                # Rotate each channel file at a decimal 2 GB limit.

# Configure the independent synchronization and radar queue capacities.
# Bounded queues separate receive timing from CPI computation.
PSS_QUEUE_BLOCKS = 32                                                # Maximum pending indexed IQ blocks for synchronization.
DSP_CPI_QUEUE_SIZE = 16                                              # Maximum pending aligned frames for radar DSP.

# Turn on worker diagnostics and periodic PSS profiling.
# The terminal reports queue state, detection transitions and timing.
HEALTH_REPORT_INTERVAL_S = 1.0                                       # Seconds between background health reports.

PRINT_PSS_EVENTS = False                                             # Print identity, frequency and lock-state transitions.

PRINT_PSS_TIMING = False                                             # Turn on per-stage synchronization-worker profiling.
PSS_TIMING_EVERY_BLOCKS = 20                                         # Emit a timing report every N processed input blocks.

# Establish PSS-only sample selection and FFT arithmetic.
# The detector uses the decimated grid; frame indices remain at the full rate.
PSS_THRESHOLD = 0.50                                                 # Default normalized PSS detection threshold (GUI and offline CLI).
PSS_DECIMATION = 2                                                   # Baseline decimation at 15.36 MS/s; 30.72 uses 4 for the same 7.68-MS/s PSS grid.
PSS_FAST_FFT = True                                                  # Use complex64 matched-filter spectra; energy stays float64.
PSS_SMOOTH_FFT = True                                                # Prefer 2/3/5-factor FFT lengths in fast mode.

# Manage stale-IQ recovery while searching online.
# Offline playback instead waits for available queue space.
PSS_QUEUE_RESET_DIVISOR = 4                                          # Online SEARCH drops stale backlog at capacity divided by this value.

# Bounded numerical radar frame history for display-only playback.
# The GUI and headless DSP read the same startup settings and supported sample profiles.
DISPLAY_HISTORY_FRAMES = 100                                         # Maximum count of completed radar snapshots in the rolling history.
DISPLAY_HISTORY_MIB = 2048                                           # History array-storage budget in MiB; total process RAM can be larger.

# Shared RD display controls (no effect on DSP).
# The GUI and headless DSP read the same startup settings and supported sample profiles.
RD_COLOR_MODE = "auto"                                               # Start with automatic common RD color limits for the selected CPI.
WATERFALL_DB_RANGE = (-70.0, 0.0)                                    # Manual color limits in relative dB, used when Manual mode is selected.
