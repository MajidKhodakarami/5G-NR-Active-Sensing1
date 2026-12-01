"""MATLAB Stage 4: preserve all 40x14 positions and mask UL/guard symbols."""

# Construct the downlink eligibility grid for a 40-slot CPI.
# The mask selects symbol rows for cancellation, correlation and Doppler calculations.
from functools import lru_cache                                      # Cache repeated calculations by their arguments.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from .sensing_config import SensingConfig                            # Capture immutable numerical settings for each CPI.


# Choose the cached mask matching the current sensing configuration.
# The same mask is shared by the numerical stages of a CPI.
def build_tdd_mask(config: SensingConfig = SensingConfig()):
    return _build_tdd_mask(config.manual_zero_rows, config.zero_non_dl_rows,             # Build or reuse the mask keyed by the configured exclusions.
                           config.zero_ssb_rows, config.selected_symbol, config.columns_per_slot)


# Construct the physical slot/symbol types independently of the processing mask.
# The DSP and GUI share this read-only grid so their classifications cannot drift.
@lru_cache(maxsize=1)                                                # Cache results by arguments so repeated geometry or filter requests are cheap.
def build_tdd_grid():
    grid_type = np.zeros((40, 14), dtype=np.uint8)                   # Store compact symbol-type codes on the full CPI grid.
    for slot in range(40):                                           # Assign a physical TDD type to each 0.5 ms slot.
        phase = slot % 10                                            # Modulo repeats the ten-slot TDD pattern four times per CPI.
        if phase <= 6:                                               # First seven slots of each pattern are downlink.
            grid_type[slot, :] = 2                                   # Code 2 marks ordinary downlink symbols.
            grid_type[slot, 0] = 1                                   # Code 1 distinguishes the long-CP downlink symbol.
        elif phase == 7:                                             # The eighth slot contains downlink, guard and uplink portions.
            grid_type[slot, :6] = 2                                  # Mark the first six symbols of the mixed slot as downlink.
            grid_type[slot, 0] = 1                                   # Code 1 distinguishes the long-CP downlink symbol.
            grid_type[slot, 6:10] = 4                                # Code 4 marks four guard symbols.
            grid_type[slot, 10:14] = 3                               # Code 3 marks the final four symbols as uplink.
        else:
            grid_type[slot, :] = 3                                   # The final two slots in each pattern are uplink.
    grid_type[0, 4:8] = 5                                            # Code 5 identifies the SSB symbols at the configured position.
    grid_type.flags.writeable = False                                # Make cached or published arrays read-only before sharing them.
    return grid_type


# Construct the 40-by-14 TDD symbol eligibility mask.
# Manual exclusions and column selection preserve the original grid shape.
@lru_cache(maxsize=16)                                               # Cache results by arguments so repeated geometry or filter requests are cheap.
def _build_tdd_mask(manual_zero_rows, zero_non_dl_rows, zero_ssb_rows, selected_symbol, columns_per_slot):

    # Define the repeating TDD slot and symbol types.
    # The grid is converted into a boolean downlink mask for radar DSP.
    grid_type = build_tdd_grid()                                     # Use the same physical grid as the GUI.
    is_dl = np.isin(grid_type, [1, 2, 5])                            # Choose downlink, long-CP downlink and SSB symbol codes.
    rows = set(int(r)-1 for r in manual_zero_rows)                   # Transform manual one-based slot exclusions to Python zero-based indices.
    if not all(0 <= r < 40 for r in rows):
        raise ValueError('manual_zero_rows must contain MATLAB slot indices 1..40')
    if zero_non_dl_rows:
        rows.update(np.flatnonzero(~is_dl[:, selected_symbol]).tolist())                 # Exclude slots whose selected OFDM column is not downlink.
    if zero_ssb_rows:
        rows.update(np.flatnonzero(np.any(grid_type == 5, axis=1)).tolist())             # Exclude slots containing SSB when the option is enabled.

    # Perform selected-column and manual-slot exclusions.
    # The fixed-size mask keeps downstream arrays aligned to the same symbol grid.
    ncols = columns_per_slot                                         # Load the requested number of active OFDM columns.
    if isinstance(ncols, bool) or not isinstance(ncols, (int, np.integer)) or not 1 <= ncols <= 14:
        raise ValueError('PROCESS_COLUMNS_PER_SLOT must be an integer from 1 to 14')
    if not 0 <= selected_symbol < ncols:
        raise ValueError('selected_symbol must be within the processed columns (0-based)')
    mask = is_dl.copy()                                              # Duplicate the downlink eligibility grid before modifying eligibility.
    mask[:, ncols:] = False                                          # Disable OFDM columns beyond the requested processing workload.
    if rows:
        mask[sorted(rows), :] = False                                # Disable all symbols in the excluded slots.
    if not mask.any():
        raise ValueError('No eligible downlink symbols')
    mask.flags.writeable = False                                     # Make cached or published arrays read-only before sharing them.
    return mask                                                      # Expose the mask to the next stage.
