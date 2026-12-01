"""Normal-CP 20-ms OFDM symbol segmentation for 30-kHz NR at either sample rate."""
# Load the dependencies used by this module.
# Physical CP-inclusive symbol samples feed direct-path cancellation and range correlation.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import config as app_config                                          # Startup configuration shared by the GUI and numerical pipeline.
from .nr_profile import get_nr_profile, pss_offset                   # Use one shared physical OFDM timing model for each sample rate.

_DEFAULT = get_nr_profile(app_config.SAMPLE_RATE)                    # Load geometry for module-level diagnostic constants.
FRAME_SAMPLES = _DEFAULT.frame_samples                               # Default physical samples per 20 ms CPI.
SLOT_SAMPLES = _DEFAULT.slot_samples                                 # Default samples per 0.5 ms slot.
SLOTS = 40                                                           # Fixed number of slots in one coherent processing interval.
SYMBOLS = 14                                                         # OFDM symbols in each normal-CP slot.
WIDTH = _DEFAULT.width                                               # Stored sample width of the rectangular symbol array.
SYMBOL_STARTS = _DEFAULT.symbol_starts                               # Default physical symbol start indices.
SYMBOL_LENGTHS = _DEFAULT.symbol_lengths                             # Default physical symbol lengths including CP.
PSS_USEFUL_OFFSET = pss_offset(app_config.SAMPLE_RATE, app_config.PSS_USEFUL_OFFSET)     # Default rate-adjusted timing offset used for synchronization.


# Segment a complete aligned 20 ms IQ stream into physical CP-inclusive symbols.
# Zero-filled trailing storage keeps the rectangular shape; later correlation excludes those artificial samples.
def build_symbol_matrix(iq20, sample_rate=None):
    """Convert one aligned CPI to 40 x 14 x (556 or 1112) CP-preserving symbols.

    Short-CP symbols are right-padded with 8 or 16 zeros; every *physical*
    received sample is represented exactly once in the output.
    """
    g = get_nr_profile(app_config.SAMPLE_RATE if sample_rate is None else sample_rate)   # Use the caller's rate or the startup configuration when omitted.
    iq20 = np.asarray(iq20)                                          # View the input as a NumPy sample array.
    if iq20.shape != (g.frame_samples,):                             # Enforce exactly one complete aligned CPI for a single channel.
        raise ValueError(f'Expected {g.frame_samples} IQ samples, got {iq20.shape}')
    out = np.zeros((40, 14, g.width), dtype=np.complex64)            # Allocate rectangular storage; short-symbol trailing entries stay zero.
    slots = iq20.reshape(40, g.slot_samples)                         # Reshape the continuous CPI into 40 consecutive physical slots.
    out[:, 0, :] = slots[:, :g.long_symbol]                          # Copy the first long-CP symbol from every slot.
    out[:, 1:, :g.short_symbol] = slots[:, g.long_symbol:].reshape(40, 13, g.short_symbol)                   # Copy the other thirteen symbols left-aligned without discarding the CP.
    return out                                                       # Supply the CP-preserving symbol grid to DPC and range correlation.
