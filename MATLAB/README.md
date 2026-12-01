# 5G NR active sensing — MATLAB

Research implementation of a two-channel, offline 5G NR sensing receiver using CP-inclusive linear range correlation, phase-compensated column-wise FFT and measured-reference waveform-aware Doppler CLEAN (D-CLEAN). It supports 15.36 and 30.72 MS/s with 30 kHz subcarrier spacing and a 20 ms coherent processing interval (CPI).

This repository is the **MATLAB offline implementation**. It does not control a USRP directly, provide a live acquisition GUI or perform receiver CFO/SFO correction. The simulation generators produce synthetic recordings; captured, synchronized IQ can also be supplied. The software is intended for research and reproducible algorithm evaluation.

## 1. Requirements

- MATLAB with modern graphics and table support (`tiledlayout`, `turbo`, `exportgraphics`, MAT v7.3, etc.). R2020b or newer is a reasonable starting point, but the exact minimum compatible release has not been established by runtime testing.
- **5G Toolbox** is required for `generate_nr_pss_templates.m` and `simulate_nr_target_echoes.m`. The receiver and numerical self-tests are designed to use base MATLAB. No USRP or network connection is required to run the MATLAB receiver on existing data.
- Sufficient free disk space and RAM. The two 200 ms IQ pairs occupy 147,456,000 bytes in total (about 141 MiB); generation, FFT work arrays and publication figures require additional memory and storage. The demonstration files can be distributed separately or tracked in `data/`; see the input-data README.

Check the installation from the MATLAB Command Window:

```matlab
version
ver
which nrWaveformGenerator
```

If `which` cannot find `nrWaveformGenerator`, install/enable 5G Toolbox before running the generators. If you have matching templates and recordings already, you can skip generation. No third-party MEX binary or proprietary transform is required by the receiver.

## 2. Open the project

Download the ZIP and extract **all** files, preserving the folder structure. In MATLAB, use the Current Folder browser to open the extracted project root (the directory that contains `run_nr_active_sensing.m`), or type:

```matlab
cd('C:/path/to/MATLAB_5G_NR_Active_Sensing_Documented')
pwd
which run_nr_active_sensing
```

Replace the example path with your actual path on Windows, Linux or macOS. Run the scripts by their names in the Command Window, not by opening and running individual selected lines. The main entry point adds its module folders to the MATLAB path automatically. The internal scripts intentionally share its workspace, so do not run `internal/process_recordings.m` or `sensing_config.m` in isolation.

## 3. Run a synthetic self-test first

**Without 5G Toolbox:** if `data/` contains the six matching PSS templates and the four demonstration recording files, skip sections 4 and 5, select the sample rate in section 6 and run the receiver. See [input data](data/README.md).

```matlab
run_self_tests
```

The self-tests need no IQ recordings or 5G Toolbox. They check six CP-mode/sample-rate combinations, physical overlap, TDD masking, positive-delay linear correlation, direct-path cancellation, Doppler sign, exact column-FFT equivalence to a direct complex Fourier sum, and a deterministic CA-CFAR case. Successful execution prints PASS messages; an assertion stops execution if a check fails. These tests are not a full end-to-end simulation or a proof of measured radar performance.

## 4. Generate the PSS templates (optional with supplied inputs)

```matlab
generate_nr_pss_templates
```

This generates six unit-energy complex templates in `data/`: `pss_nid2_0_512.fc32`, `pss_nid2_1_512.fc32`, `pss_nid2_2_512.fc32`, and the corresponding three `_1024.fc32` files. The suffix is the **number of complex samples** in one template, not the file length in bytes. The generator starts from the first nonzero SSB waveform sample (PSS CP onset convention) and takes exactly `Nfft` samples; it is not the entire CP plus useful symbol. Files must contain 4,096 bytes for `_512` and 8,192 bytes for `_1024`. Match templates to the recording's NR configuration and sample rate.

## 5. Generate a reference/target recording pair (optional with supplied inputs)

```matlab
simulate_nr_target_echoes
```

By default the generator runs both modes and generates 200 ms of paired complex baseband IQ. It uses a 30 kHz SCS, a 20 ms SSB period, a repeating 5 ms TDD pattern, QPSK PDSCH and six simulated targets. The two output channels have identical sample counts. CH0 is the waveform reference; CH1 includes delayed, Doppler-shifted copies, optional leakage and independent noise. To generate only the 30.72 MS/s pair, edit `modesToRun = 2;` in the simulator before running it. For only 15.36 MS/s, use `modesToRun = 1;`.

| Mode | Sample rate | Channel bandwidth | PRBs | Nfft | Samples/channel (200 ms) | Bytes/channel |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 15.36 MS/s | 10 MHz | 24 | 512 | 3,072,000 | 24,576,000 |
| 2 | 30.72 MS/s | 20 MHz | 51 | 1024 | 6,144,000 | 49,152,000 |

Default scene (power is relative to CH0, not dBm or RCS):

| Target | Range (m) | Radial speed (m/s) | Relative power (dB) |
|---|---:|---:|---:|
| 1 | 100 | +21 | -30 |
| 2 | 200 | -13 | -60 |
| 3 | 350 | 0 | -40 |
| 4 | 300 | +17 | -40 |
| 5 | 300 | 0 | -50 |
| 6 | 300 | -17 | -60 |

The simulator uses a monostatic-equivalent delay `2*Range_m/c` and Doppler `2*Speed_mps*fc/c`, fractional-delay linear interpolation with periodic wrapping, and deterministic random seeding per mode. Default leakage is -20 dB relative to CH0; noise is -60 dB relative to active CH0 average power. It does not independently normalize CH1. Change target records in the simulator as needed, and update the receiver's truth arrays to match enabled targets. If you change `numSubframes`, also change `fileRef` and `fileEcho` names in the receiver configuration (the default receiver looks for `200ms` files). The generator uses the actual waveform duration in names.

## 6. Select the receiver configuration

Open `sensing_config.m` in the MATLAB Editor. Edit the values **in the file** and save; the main script resets the workspace, so defining the variables interactively before calling it will not override the configuration.

| Setting | Default | Meaning |
|---|---|---|
| `Fs` | `30.72e6` | Select `15.36e6` for the `_512` recording pair |
| `displayRange_m` | `[0 500]` | Common searched and displayed range in metres |
| `removeCP`, `L` | `false`, `0` | CP-inclusive correlation without extension |
| `maxSensingFrames` | `inf` | Process all available complete CPIs; use `1` for a quick smoke test |
| `manualZeroRows`, `manualZeroCols` | `[]`, `[]` | Optional exclusions in the one-based 40-by-14 grid |
| `cancelDirectPath` | `true` | Choose leakage-subtracted main branch when the coherence gate passes |
| `directPathLags` | `0` | Reference-tap delays in samples |
| `minDirectPathCoherence` | `0.40` | CPI-wide zero-delay coherence gate |
| `removeStaticClutter` | `false` | Keep stationary targets; enable only if intentionally removing the active mean |
| `rangeWindow` | `'blackman'` | `'none'`, `'hann'`, or `'blackman'` |
| `dopplerWindow` | `'hann'` | `'none'`, `'hann'`, or `'blackman'` |
| `nDopplerFFT` | `512` | Centered Doppler grid; even integer >= 40 |
| `enableDopplerClean` | `true` | Enable main receiver D-CLEAN |
| `dopplerCleanIterations` | `3` | Maximum iterations per range bin in the main receiver |
| `dopplerCleanGain` | `0.8` | Fractional subtraction gain |
| `dopplerCleanMinPeakToMedian` | `3.5` | Acceptance ratio (linear, not dB) |
| `cleanBeamFwhmHz` | `75` | Gaussian restoration width in Hz |
| `carrierFrequencyHz` | `3604.8e6` | RF used for velocity conversion |
| `runComparisons` | `true` | Evaluate FFT and D-CLEAN methods |
| `comparisonEveryCPI` | `false` | Evaluate only the last complete CPI |
| `comparisonCleanIterations` | `[3 10]` | Separate comparison-method iteration budgets |
| `comparisonEnableCFAR` | `false` | Optional detector and detection-conditioned metrics |
| `waterfallColorRange_dB` | `[-60 0]` | Common diagnostic plot limits |
| `ieeeExport` | `true` | Export publication figures (can be expensive) |

The default range mode is mode 2. Use `removeCP=true; L=0;` for mode 1 (CP removed), or `removeCP=false; L=rangeMaxLag;` for mode 3 (full physical surveillance overlap over the searched delay grid). The code validates mode compatibility and extension length. Do not artificially append zeros to emulate physical extension. `displayRange_m(2)` determines `rangeMaxLag`; the input data must include enough samples for the extended CPI.

For a quick first run, edit `maxSensingFrames=1; show3DWaterfall=false; ieeeExport=false;` in the configuration. Restore the desired values after confirming the installation. `comparisonPlots=false` suppresses comparison plots only if `ieeeExport` is also false. Setting `runComparisons=false` skips the comparison branch entirely. `plotLatestResult=false` suppresses the main range/Doppler plots, but PSS diagnostics and enabled comparison outputs can still be produced.

## 7. Run the receiver

```matlab
run_nr_active_sensing
```

The receiver reads paired 1 ms chunks into two circular buffers, searches the 3-by-5 PSS bank, predicts the next 20 ms PSS opportunity, and extracts complete synchronized CPIs. It then segments the 40-by-14 OFDM grid, masks non-downlink symbols, estimates CPI-wide leakage, performs linear range correlation, applies a phase-compensated column FFT and optionally runs waveform-aware D-CLEAN. This is a serial, offline implementation, not separate real-time producer and worker threads.

Watch the Command Window for acquisition, tracking, completed CPI counts, synchronization errors, DPC coherence, active symbol counts and comparison timing. With the default mask, a complete CPI contains 560 grid positions, 416 eligible DL observations and 32 selected-symbol baseline slots. Inactive positions stay in the grid with zero weight. The actual number of complete CPIs depends on acquisition timing and file boundaries; do not assume every 200 ms recording yields exactly 10 accepted CPIs.

## 8. Interpret figures and inspect arrays

- **PSS timing diagnostic:** inspect detected identity, normalized score, peak-to-median ratio and prediction errors before interpreting sensing outputs.
- **Range profiles:** compare no-DPC, DPC and DPC + Blackman. Common-reference plots preserve relative amplitudes; own-peak plots show shapes only.
- **Main range-Doppler panels:** no Doppler taper, selected slow-time taper, and waveform-aware D-CLEAN (or taper-only if disabled). Default peak-relative color scaling uses the untapered map peak in the displayed range; the separate method comparison uses the common M1 FFT peak.
- **Comparison:** M1 = phase-compensated FFT; M2 = D-CLEAN with the lower iteration budget; M3 = D-CLEAN with the higher budget. M3 is **not** joint range-Doppler CLEAN. The legacy one-symbol-per-slot branch is a separate diagnostic.

Useful variables in the main workspace after successful processing:

```matlab
frameCount
size(latestResult.corrGrid)
size(latestResult.RangeDopplerTapered)
size(latestResult.RangeDoppler)
nnz(latestResult.dlSymbolMask)
latestResult.globalDirectCoherence
latestResult.cpiDpcGatePassed
latestResult.cpiDirectPathCoefficients
comparisonResult.metrics
```

`corrGrid` is indexed by slot, symbol, range lag; the RD maps are indexed by Doppler and range. At 30.72 MS/s with 0–500 m search the default lag maximum is 103, so 104 range bins are calculated (including the outer bin at approximately 502.6 m, which is outside the visible 500 m limit). At 15.36 MS/s the maximum lag is 52 and there are 53 bins. Both modes use 512 Doppler grid samples at 3.90625 Hz spacing; the 20 ms CPI sets the nominal 50 Hz Fourier resolution scale before tapering, not the zero-padded bin spacing.

## 9. Find the exported results

With comparisons enabled, the default output directory is `results/`. Paper metrics are written even if `comparisonSave=false`; the latter controls the additional MAT and comparison CSV files. Existing files of the same name can be overwritten, so preserve each experiment in a different directory or copy the outputs after each run.

| File | Content |
|---|---|
| `paper_per_target.csv` | Per-target/anchor peak, PNFR, observed PSLR/ISLR, ghost and errors |
| `paper_summary.csv` | Method-wise mean metrics, timing and accepted fit counts |
| `simulation_metrics.tex` | LaTeX table body using booktabs rules |
| `comparison_latest.mat` | Full comparison result, settings, histories and summaries |
| `comparison_metrics.csv` | Per-CPI method metric rows |
| `comparison_summary.csv` | Aggregated comparison results |
| `comparison_truth.csv` | Optional truth association rows (only when produced) |
| `figures/simulation_profiles.{pdf,png,fig}` | Exported range/Doppler profiles |
| `figures/simulation_FFT_DClean.{pdf,png,fig}` | Common-scale method maps |

Open saved results without reprocessing IQ:

```matlab
S = load(fullfile('results','comparison_latest.mat'));
S.comparisonResult.metrics
T = readtable(fullfile('results','paper_summary.csv'));
disp(T)
```

The metrics are not interchangeable with calibrated RF SNR or guaranteed detection probability. PNFR uses a local median background; the fixed cut windows determine PSLR/ISLR; other targets and their sidelobes can contaminate them. Use independent ground truth and a target-free region for detection and false-alarm statistics. Timing fields measure named estimator scopes, not real-time throughput.

## 10. Run captured data instead of the simulator

Provide synchronous CH0 reference and CH1 surveillance **headerless little-endian FC32** recordings at the same sample rate, start time and sample count. Each complex sample contains an I float32 followed by a Q float32 (8 bytes). Save both recordings and the appropriate three PSS templates in `data/`. The receiver also supports the matching filenames in the root directory as a compatibility fallback.

Use the expected names, or edit `fileRef` and `fileEcho` in `sensing_config.m` to point to your actual paths. The software does not read hardware timestamps, compensate CFO/SFO on the sensing IQ, estimate the actual TDD pattern, or calibrate channel delay automatically. PSS template frequency hypotheses are used only for detection. Ensure coherent channel capture, suitable amplitude scaling, compatible PSS placement and a TDD pattern consistent with the hard-coded mask.

For measured data without independently known target positions/speeds, set `comparisonTruth=[];` **after the original assignment and before the `cmpOpts` structure is built**. Set `comparisonTargetRange_m=[]; comparisonTargetDopplerHz=[];` if the simulation-specific 350 m/0 Hz anchor is not appropriate. Select a meaningful search region. Do not populate truth with estimated peak positions. In bistatic geometry the displayed axes are monostatic-equivalent; actual physical range/velocity require geometry-aware interpretation.

## 11. Troubleshooting

| Symptom | Action |
|---|---|
| Unknown `nrWaveformGenerator` | Check `ver`, `which nrWaveformGenerator`, and the 5G Toolbox installation |
| Missing FC32/PSS file | Check `pwd`, `data/`, selected `Fs`, exact filenames and suffixes; generate inputs first |
| Bad FC32 length or mismatched channels | Verify byte lengths are equal and divisible by 8; confirm IQ format and endianness |
| No PSS acquisition | Check template length/rate, waveform/SSB timing, signal quality and detection thresholds; do not change the thresholds before checking the input |
| No complete CPI | Supply a longer capture with a full PSS-anchored 20 ms interval and optional extension; inspect timing diagnostics |
| Weak or missing static targets | Confirm `removeStaticClutter=false`, DPC settings, mask and expected Doppler; zero-delay targets can be suppressed by DPC |
| Weak-target details hidden | Adjust the common display dB limits; verify complex data and shared normalization before concluding suppression |
| Runtime/memory expensive | Reduce `maxSensingFrames`, disable 3-D plots/IEEE export or comparison processing, choose one simulation mode; lower the range limit for a smaller grid if scientifically appropriate |
| Empty benchmark target region | Review anchor/search range and Doppler bounds; use `[]` for automatic anchor when no known target is specified |
| Inconsistent ground-truth metrics | Update truth to enabled simulation targets, or set `comparisonTruth=[]` for unknown truth |
| No `comparison_truth.csv` | Check `comparisonEnableCFAR`, `comparisonTruth` and whether truth rows were produced; CFAR is disabled by default |

For an exception, preserve the complete error text, stack trace, MATLAB release/toolbox versions, and the settings used. The tests and static verification in this repository do not replace runtime or hardware validation.

## 12. Project organization

```text
MATLAB_5G_NR_Active_Sensing_Documented/
  generate_nr_pss_templates.m     Generate six unit-energy PSS templates
  simulate_nr_target_echoes.m    Generate synthetic paired FC32 recordings
  run_nr_active_sensing.m        Main receiver entry point
  sensing_config.m              Configuration and validation
  run_self_tests.m               Independent deterministic tests
  io/                            FC32 template reading, ring and PSS functions
  dsp/                           OFDM grid, mask, DPC, range, FFT and D-CLEAN
  evaluation/                    Estimator comparison, metrics and CA-CFAR
  visualization/                 Diagnostic figures and publication exports
  internal/                      Streaming and result orchestration scripts
  tests/                         Range-mode and comparison numerical tests
  data/                          Generated or supplied recordings and PSS templates
  results/                       Generated outputs
  docs/                          PDF user and algorithm guide
  README.md                      This getting-started procedure
  COMMENT_VERIFICATION.md        Comment-only revision checks and limitations
  comment_verification.json      Per-file static checks
  AUDIT.md                       Earlier modularization audit
```

The main script and the internal orchestration scripts share the workspace deliberately. DSP, I/O, evaluation and visualization modules are normal MATLAB functions. Local helpers are private to the file containing them. All 36 MATLAB source files are included; the annotation revision does not alter their executable lines.

## 13. Reproduce and publish results

Record the MATLAB/toolbox versions, exact input files or their hashes, target scene, `sensing_config.m`, selected CPI count, CP mode, tapers, CLEAN budgets, acceptance settings and metric windows. Keep experiment outputs separate. Run the self-tests and compare numerical maps against a known baseline before making scientific claims. Keep the main and comparison CLEAN budgets distinct. The supplied synthetic generator uses fractional delay and periodic wrap; if a manuscript uses different assumptions, document that difference rather than treating this simulator as a measured-reference reproduction.

See `docs/MATLAB_5G_NR_Active_Sensing_User_Guide.pdf` for the detailed installation, mathematical derivations, processing diagrams, synchronization state machine, CLEAN flowchart and evaluation procedures. The 3GPP documents relevant to the waveform configuration are TS 38.211 (physical channels and modulation) and TS 38.104 (radio transmission and reception). The source code and guide do not by themselves establish compliance for every NR deployment.

Before publishing publicly, add the license you intend to use, author/affiliation information, and a citation containing the final paper title, author list, venue, year and DOI when available. No license or publication identifiers have been invented in this documentation revision. Ensure you have permission to publish any measured recordings or externally sourced data. Arbitrary generated `.fc32` files and result files are excluded by `.gitignore`; the ten named demonstration inputs are explicitly permitted.
