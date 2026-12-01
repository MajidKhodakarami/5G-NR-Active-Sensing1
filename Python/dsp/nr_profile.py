"""5G NR 30-kHz-SCS sampling profiles shared by live and offline sensing.

30-kHz SCS supports 24 PRBs in a nominal 10-MHz channel and 51 PRBs
in a nominal 20-MHz channel (3GPP TS 38.104, Table 5.3.2-1).
These are *nominal configurations*: the transmitter must be configured
with the matching carrier and actual occupied bandwidth independently.
"""
# Load the dependencies used by this module.
# The rate-specific CP and symbol timing is shared by synchronization, range and Doppler stages.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.

SUPPORTED_SAMPLE_RATES = (15_360_000, 30_720_000)                    # Allowed sample rates in samples/s; underscores improve numeric readability.


# Describe the physical normal-CP NR timing at one sample rate.
# Acquisition, PSS, segmentation and radar processing use the same immutable geometry.
@dataclass(frozen=True)                                              # Generate container methods from the annotated fields; frozen=True blocks field reassignment.
class NRProfile:
    sample_rate: int                                                 # Sampling frequency in samples per second.
    sample_factor: int                                               # Integer scale relative to the 15.36 MS/s geometry.
    bandwidth_mhz: int                                               # Nominal channel bandwidth, not the occupied-subcarrier bandwidth.
    prbs: int                                                        # Number of configured physical resource blocks.
    occupied_bandwidth_hz: float                                     # Occupied bandwidth = PRBs × 12 subcarriers × 30 kHz.
    fft_size: int                                                    # Useful OFDM symbol length in samples.
    long_cp: int                                                     # First-symbol cyclic prefix length in samples.
    short_cp: int                                                    # Cyclic prefix length for the remaining symbols of each slot.
    long_symbol: int                                                 # Full first symbol length including its cyclic prefix.
    short_symbol: int                                                # Full remaining-symbol length including the short cyclic prefix.
    width: int                                                       # Common stored symbol width equal to the long-symbol length.
    pad: int                                                         # Artificial trailing samples added only for rectangular array storage.
    slot_samples: int                                                # Physical samples in a 0.5 ms slot.
    frame_samples: int                                               # Physical samples in a 40-slot, 20 ms coherent interval.
    pss_length: int                                                  # Useful reference-template length for PSS correlation.
    symbol_starts: np.ndarray                                        # Flattened absolute symbol start indices within one CPI.
    symbol_lengths: np.ndarray                                       # Physical sample counts for every symbol, excluding storage padding.


# Build the exact 40-slot sample geometry for a supported 30 kHz SCS profile.
# The cached symbol starts and lengths keep all DSP stages on the same physical timing grid.
@lru_cache(maxsize=2)                                                # Cache results by arguments so repeated geometry or filter requests are cheap.
def get_nr_profile(sample_rate):
    rate = int(round(float(sample_rate)))                            # Convert an integer-like rate to its canonical integer sample-rate key.
    if rate not in SUPPORTED_SAMPLE_RATES or not np.isclose(float(sample_rate), rate, rtol=0, atol=1):       # Reject unsupported rates and noninteger values outside tolerance.
        raise ValueError('Supported NR sample rates: 15.36 or 30.72 MS/s (30-kHz SCS)')
    scale = rate // 15_360_000                                       # Double the base sample counts at 30.72 MS/s.
    nfft, cp_long, cp_short = 512 * scale, 44 * scale, 36 * scale    # Derive useful FFT and CP sample lengths for 30 kHz subcarrier spacing.
    long_symbol, short_symbol = nfft + cp_long, nfft + cp_short      # Include the CP in the two physical symbol lengths.
    slot_samples = long_symbol + 13 * short_symbol                   # One long symbol plus thirteen short symbols forms one slot.
    starts = np.asarray([slot * slot_samples +                       # Enumerate physical starts in slot-major order using the real CP lengths.
                         (0 if symbol == 0 else long_symbol + (symbol - 1) * short_symbol)
                         for slot in range(40) for symbol in range(14)], dtype=np.int64)
    lengths = np.tile(np.asarray([long_symbol] + [short_symbol] * 13, dtype=np.int64), 40)                   # Repeat the one-slot length pattern 40 times for a complete CPI.
    starts.flags.writeable = False                                   # Prevent changes to the shared cached timing table.
    lengths.flags.writeable = False                                  # Protect the corresponding physical symbol lengths.
    return NRProfile(rate, scale, 10 if scale == 1 else 20, 24 if scale == 1 else 51,    # Package the rate-specific geometry and bandwidth profile.
                     (24 if scale == 1 else 51) * 12 * 30_000.0, nfft, cp_long, cp_short,
                     long_symbol, short_symbol, long_symbol, long_symbol-short_symbol,
                     slot_samples, 40 * slot_samples, nfft, starts, lengths)


# Convert the calibrated base-rate PSS timing offset to the active sample rate.
# FrameSync uses this offset to locate the start of an aligned 20 ms CPI.
def pss_offset(sample_rate, configured_15m_offset=2200):
    return int(configured_15m_offset) * get_nr_profile(sample_rate).sample_factor        # Scale the calibrated base-rate PSS offset to the chosen sample rate.


# Derive the integer PSS decimation for a selected sample rate.
# Validate that the useful reference length can be decimated without a partial sample group.
def pss_decimation(sample_rate, configured_15m_decimation=2):
    decimation = int(configured_15m_decimation) * get_nr_profile(sample_rate).sample_factor                  # Scale the PSS decimation to keep its effective detection rate comparable.
    if decimation not in (1, 2, 4, 8) or get_nr_profile(sample_rate).pss_length % decimation:                # Validate supported integer decimation and exact reference length divisibility.
        raise ValueError('Invalid decimation for the chosen NR sample rate')
    return decimation
