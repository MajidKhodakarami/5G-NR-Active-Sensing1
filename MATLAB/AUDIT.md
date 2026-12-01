# Source audit and refactor notes

## Removed

- `compareRangeWindows`: passed to the range plot options but never read; the diagnostic plots are unconditional when enabled.
- `rangeProfileSlowWindow`: passed to the range plot options but never read; slow-time weighting is controlled by `dopplerWindow`.
- `plotMaxRange_m`: assigned from `displayRange_m` but passed only to an unused CPI processor argument.
- `carrierFrequencyHz` argument of `processCPIStages`: unused inside that function; the configuration value remains for Doppler/velocity truth and evaluation.
- `truthPower_dB`: duplicate receiver-side target powers not consumed by receiver metrics. Simulation target powers remain intact in the generator.
- Unread range-plot option fields `minDirectPathCoherence`, `numSlots`, `nDopplerFFT`, `rangeProfileSlowWindow` and `compareRangeWindows`. Their processing parameters, where used elsewhere, remain intact.
- `cmpOpts.shortCP`: no consumer in the comparison code. The receiver `shortCP` parameter remains intact.
- Unused local variables `ns` and `nj` in `runSensingComparisons`, and `i` in `cmpLinearGrid`.

## Retained

All 46 original receiver functions have callers, including test-only `cmpUniformFFT`. The latter now lives with the comparison self-test. The selected-symbol FFT and diagnostic branches, optional CP removal and extension, CFAR, and alternative waveform response mode remain available. No numerical processing feature was removed. Interactive output variables are intentionally retained even when not read later in the script.

## Other changes

- Split configuration, IQ/PSS scheduling, reporting and functions into modules; grouped helpers with their sole caller where safe.
- Input directory defaults to `data/` with root-file fallback. Results default to `results/`. File names and FC32 encoding remain unchanged.
- Close input streams when processing ends, including errors; close CH0 if opening CH1 fails.
- Short technical comments and function help; remove stale revision wording and obsolete commented examples.
- Correct the main heading to active sensing and clarify iteration labels in comparison legends.

## Scientific consistency note (not changed)

The simulation generator uses fractional delays with linear interpolation and circular wrap, adds independent noise to both channels, and generates its own NR reference using the 5G Toolbox. The supplied manuscript's simulation equation describes rounded integer delays and a measured reference. Verify which data-generation method produced the submitted figures; do not silently substitute one for the other. The refactor preserves the supplied generator.

## Validation scope

Static source inventory and function-call placement checked. MATLAB/Octave unavailable; no MATLAB execution, numerical equivalence claim, or runtime test pass claim is made. Original files remain unchanged.
