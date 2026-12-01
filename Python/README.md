# 5G NR gNodeB-Based Active Sensing

A Python research prototype for dual-channel, waveform-aware active sensing with a 5G NR downlink. The receiver uses a measured reference signal and a synchronized echo signal to produce range profiles, phase-compensated FFT range–Doppler maps, waveform-aware Doppler CLEAN maps and candidate target reports. It supports live USRP B210 acquisition and paired raw-IQ file replay. The project includes a standalone DSP receiver, a precision/runtime benchmark and regression tests.

## 1. Processing algorithm

### 1.1 System architecture and signal flow

The sensing receiver does not need to decode the transmitted payload. Channel 0 (RX1) measures the transmitted NR waveform, and channel 1 (RX2) measures the surveillance/echo signal. The recorded channels must share a sample clock, sample rate and time alignment. A separate reference signal is essential to this measured-waveform implementation.

```mermaid
flowchart TD
    A[Live B210: isolated UHD process] --> C[Indexed paired complex IQ blocks]
    B[Offline paired IQ files] --> C
    C --> Q[PSS IQ queue]
    Q --> P[Normalized PSS detection and frame synchronization]
    P --> S[Select one aligned CPI every N CPIs]
    S --> J[Radar CPI queue]
    J --> O[CP-inclusive OFDM segmentation and TDD mask]
    O --> D[CPI-wide direct-path cancellation]
    D --> R[Linear delay correlation and spectral taper compensation]
    R --> M[Optional MTI]
    M --> F[Phase-compensated column-wise FFT]
    F --> W[Measured-reference Doppler CLEAN]
    R --> W
    F --> H[Immutable numerical result and history]
    W --> T[Range profile, optional CFAR, candidate targets]
    T --> H
    H --> G[Qt GUI: selected radar frame]
```

The main application uses separate receive, synchronization and radar workers. The receive worker publishes indexed two-channel IQ blocks. The PSS worker maintains the timing buffer and selects complete coherent processing intervals (CPIs). The radar worker receives these aligned CPIs through a second bounded queue. `SensingState` publishes read-only numerical snapshots under a lock. The Qt thread only prepares display data and renders the selected view. It does not execute the full radar estimator. In online mode a spawned child process isolates UHD discovery and streaming; a bounded shared-memory transport passes IQ back to the receiver worker. An optional asynchronous writer saves raw online IQ separately from the numerical processing.

### 1.2 Supported NR profiles and numerical grid

The implemented waveform geometry is normal CP, 30 kHz subcarrier spacing, 40 slots per 20 ms CPI, 14 symbols per slot. The nominal channel configurations and derived sample counts are:

| Parameter | 15.36 MS/s | 30.72 MS/s |
|---|---:|---:|
| Nominal channel bandwidth | 10 MHz | 20 MHz |
| Configured PRBs | 24 | 51 |
| Occupied bandwidth (PRBs × 12 × 30 kHz) | 8.64 MHz | 18.36 MHz |
| Useful OFDM FFT size | 512 | 1024 |
| Long / short CP (samples) | 44 / 36 | 88 / 72 |
| Long / short physical symbol (samples) | 556 / 548 | 1112 / 1096 |
| Stored symbol width | 556 | 1112 |
| Trailing storage zeros per short symbol | 8 | 16 |
| Slot length (samples) | 7,680 | 15,360 |
| CPI length (samples per channel) | 307,200 | 614,400 |
| CPI duration | 20 ms | 20 ms |
| Range sample spacing, c/(2Fs) | 9.759 m | 4.879 m |
| Range FFT length at default 500 m cap | 2048 | 4096 |
| Retained range bins at default cap | 53 | 104 |
| Doppler FFT length | 512 | 512 |
| Doppler bin spacing | 3.90625 Hz | 3.90625 Hz |

The sample spacing is not the independent range resolution, and the zero-padded Doppler bin spacing is not the independent Doppler resolution. Range resolution depends on waveform bandwidth and taper; coherent Doppler resolution depends on the CPI and window. The physical range axis uses the monostatic-equivalent convention `r = c τ / 2`, with delay `τ = l/Fs`. For separated transmitter/reference/receiver geometries, the displayed range and speed must be interpreted using the experimental geometry rather than as an automatically calibrated target distance or velocity.

### 1.3 PSS detection and CPI alignment

**Files:** `dsp/pss_detector.py`, `dsp/frame_sync.py`, `dsp/nr_profile.py`, `process_data.py`.

The detector uses three known PSS templates (NID2 0, 1, 2). It forms frequency-shifted matched filters and correlates the selected receiver channel in overlapping FFT chunks. Sliding-window input energy normalizes the correlation score. Search and tracking use different hypothesis policies; the locked identity and frequency are retained, and offline tracking can re-evaluate frequency hypotheses near predicted events. The detector maps its decimated score positions back to full-rate sample indices. The frame synchronizer uses confirmed correlation peaks, timing offsets and buffered paired IQ to establish the start of each CPI. Gaps invalidate synchronization rather than joining noncontiguous samples.

`PSS_THRESHOLD = 0.50` is the default detector threshold. `PSS_USEFUL_OFFSET = 2200` is the base-rate calibrated sample offset, scaled for 30.72 MS/s. It must match the actual template/transmitter timing. Online decimation is normally 2 at 15.36 MS/s and 4 at 30.72 MS/s; offline uses the separate 30.72 MS/s decimation setting (2 by default). These parameters affect synchronization, not the physical radar CPI length.

### 1.4 CP-inclusive segmentation and TDD eligibility

**Files:** `dsp/symbol_matrix.py`, `dsp/tdd_mask.py`.

Each channel becomes a `40 × 14 × width` complex64 array. Physical samples retain their CP. Short symbols are left-aligned and padded with zeros at the end for rectangular storage only; the range and direct-path stages exclude these artificial samples. Actual physical symbol center times are calculated from the sample starts and lengths.

The TDD mask retains the original grid, setting ineligible symbols to zero. The configured ten-slot pattern consists of seven downlink slots, one mixed slot (six DL, four guard, four UL symbols) and two UL slots. SSB symbols are identified separately and are eligible by default. Over four repetitions the default full-column mask has `4 × (7 × 14 + 6) = 416` eligible symbols. `PROCESS_COLUMNS_PER_SLOT` may reduce the first processed columns; additional mask options are in `dsp/sensing_config.py`. The pattern is specific to the prototype and must match the transmitter configuration.

### 1.5 Direct-path cancellation (DPC)

**File:** `dsp/direct_path_cancel.py`.

Direct leakage can dominate the echo channel and hide weaker reflections. The default configuration uses a CPI-wide complex least-squares fit with a zero-sample reference lag and a minimum global coherence of 0.40. In the single-lag interpretation, with eligible physical samples `x` and `y`, the ideal LS coefficient is `a = Σ conj(x)y / Σ |x|²`; the implementation regularizes the fit. When the coherence gate is met, the fitted reference contribution is subtracted from the echo. If it is not met, cancellation is not applied. The optional multi-lag mode uses within-symbol delayed reference matrices. Enable DPC for ordinary sensing and disable it for controlled direct-path calibration or baseline experiments.

### 1.6 CP-inclusive linear range correlation

**File:** `dsp/range_correlation.py`.

For every eligible symbol, the receiver transforms the physical reference and chosen echo to the frequency domain. The product `FFT(echo) × conj(FFT(reference))` is inverse-transformed to estimate nonnegative sample delays. FFT padding prevents circular contamination in the retained linear-delay interval. The default range window is Blackman over the occupied frequency band. Per-symbol compensation divides total reference spectral power by taper-weighted reference power so the window does not arbitrarily reduce the reference gain. There is no optional per-symbol reference-energy division in this release.

The retained range grid has shape `[40 slots, 14 symbols, range bins]`. With range-limited computation, the maximum lag is `ceil(2 Rmax Fs / c)` and zero lag is included. This may leave a boundary bin beyond the visible cap. The range cap must remain smaller than the shortest physical-symbol length expressed as equivalent range. The default range cap is 500 m.

### 1.7 Optional MTI and phase-compensated column FFT

**Files:** `dsp/fir_mti.py`, `dsp/column_doppler.py`.

Optional moving target indication (MTI) applies a gap-normalized FIR high-pass operator to eligible slots within each OFDM column, suppressing slow clutter without compressing the TDD time grid. Its default cutoff is 50 Hz, order 38, Kaiser prototype. MTI is disabled by default; enabling it also requires filtering the CLEAN atom consistently. Optional static-mean subtraction is a separate numerical configuration, also disabled by default.

Let `C[s,m,l]` be the complex delay correlation for slot `s`, OFDM column `m` and range bin `l`. The physical symbol time is `t[s,m] = s Ts + t[0,m]`, with `Ts = 0.5 ms`. A Hann window is evaluated at the actual symbol times, masked and normalized to the active count of the selected reference column (32 for the default mask). For each symbol column the slot dimension is zero-padded to the configured Doppler FFT length. Each column's spectrum is multiplied by its physical-time phase correction, then the complex columns are coherently summed:

```text
RD(f,l) = Σ_m exp(-j 2π f t[0,m]) · FFT_s{ W[s,m] C[s,m,l] }(f)
```

The result is the phase-compensated **RD-FFT** baseline. At a 2 kHz slot rate, the centered grid spans approximately −1000 to +1000 Hz (upper FFT endpoint excluded). The GUI can display the same grid in monostatic-equivalent speed, `v = c f / (2 fc)`, using the session RF carrier. At 3.6048 GHz, 1000 Hz corresponds to about 41.58 m/s.

### 1.8 Measured-reference waveform-aware D-CLEAN

**File:** `dsp/doppler_clean.py`.

D-CLEAN suppresses waveform-dependent Doppler sidelobes independently at each retained range bin. It is not a joint two-dimensional RD-CLEAN algorithm and does not use a NUFFT backend.

1. Construct the zero-Doppler diagonal response `U[s,m,l]` from the measured reference. It models a delayed reference replica with the same CP-inclusive range correlation and taper; preceding reference samples are included where needed. CPI-external samples are zero-extended. The atom does not include intra-symbol Doppler or a DPC projection.
2. Initialize the residual with the filtered correlation grid and the initial Doppler score with the phase-compensated FFT baseline. Normalize the reference response per delay and zero excluded symbols.
3. For each still-active range bin, select the largest residual Doppler magnitude. Stop that range column when its peak-to-median ratio falls below 3.5 or the atom energy is degenerate.
4. Construct the waveform-aware atom at the selected frequency: `B[s,m,l] = U[s,m,l] exp(j 2π f_l t[s,m])`. If extra clutter filtering is enabled, apply the same filtering to the atom as to the correlation grid.
5. Fit the complex amplitude using the weighted LS projection:

   ```text
   alpha_l = gain · Σ_(s,m) W[s,m] conj(B[s,m,l]) C_res[s,m,l]
                    / Σ_(s,m) W[s,m] |B[s,m,l]|²
   ```

   The default loop gain is 0.8. Subtract `alpha_l B` from the complex residual grid, accumulate the fitted complex Doppler peak using a Gaussian magnitude restoration beam (75 Hz FWHM), and update the residual spectrum for the changed range columns.
6. Repeat at most `CLEAN_ITERATIONS = 10` times per range bin. Return the final residual spectrum plus the accumulated Gaussian-restored components. Setting the iterations to zero or disabling D-CLEAN returns the FFT baseline.

The implementation reuses the matched reference spectra and taper factors within a CPI, caches fixed steering and restoration tables across compatible CPIs, precomputes frequency-independent LS terms when no extra filtering is active, and prunes converged range bins. It batches diagonal-response construction, uses prefix sums for sliding delays, and uses contiguous FFT memory layout. Optional single-precision FFTs are enabled by default; fitting and key model operations retain double precision. `RADAR_FAST_FFT` and `RADAR_FAST_DOPPLER` can be set to `False` for original FFT arithmetic. Validate weak-target accuracy when changing precision or numerical settings.

### 1.9 Range profile, adaptive detection and targets

**Files:** `dsp/ca_cfar.py`, `dsp/target_detection.py`, `dsp/matlab_pipeline.py`.

The range profile integrates correlation magnitudes across active symbol positions. The optional 2D cell-averaging CFAR detector estimates local noise power in training cells while excluding the tested and guard cells. Default false-alarm probability is `1e-4`; range boundaries can use the available training neighborhood. Numerical CFAR for target reporting is disabled by default (`ENABLE_CFAR = False`). The GUI's detections-only overlay independently calculates the appropriate CFAR mask from the selected stored complex RD map on demand; turning it on does not enable numerical CFAR for target reporting. Each map has its own mask.

Candidate targets are selected from prominent range-profile peaks. The report uses the strongest Doppler magnitude in each selected range column, filters candidates by range and peak separation, ranks by prominence and reports up to six peaks. By default the target-report minimum range falls back to 20 m, the minimum prominence is 1.5 dB and the minimum separation is four range bins. The optional `CFAR_ONLY_TARGETS` requires numerical CFAR to be enabled. These are candidate estimates, not multi-target tracks or a calibrated ground-truth classification. A separate optional 1D range-profile CFAR threshold can be displayed.

### 1.10 Workload selection and runtime

One complete CPI always spans 20 ms. `PROCESS_EVERY_N_CPI` changes how many aligned CPIs are selected for radar DSP, not the CPI integration time, waveform bandwidth or FFT resolution. The PSS worker still handles the input stream. For N = 5, nominal scheduling is 100 ms / 10 Hz; for N = 10, it is 200 ms / 5 Hz. The actual processed-frame rate depends on input pacing, alignment, queue pressure and computation time. Offline phase rotation may change spacing at file-loop boundaries to avoid repeatedly selecting identical file-relative CPIs.

Monitor processing latency against `20 × N` milliseconds. Keep enough CPU margin for acquisition, synchronization and GUI work. In offline mode, backpressure slows file replay rather than dropping queued samples. In live mode, queue saturation can cause dropped IQ or selected radar jobs; these are reported in health counters. A successful DSP-only benchmark does not establish sustainable live throughput.

The previous optimization release measured approximately 30.91 ms/CPI (15.36 MS/s) and 60.61 ms/CPI (30.72 MS/s) with both fast FFT settings on a particular warmed-up test recording. These historical figures exclude PSS, acquisition and GUI work, and are not performance guarantees. See `RUNTIME_OPTIMIZATION.md` for the earlier numerical validation and benchmark context.

### 1.11 Source-code reading map

| File or directory | Purpose |
|---|---|
| `config.py` | Central startup settings, IQ paths, radio, processing, plotting and diagnostics. |
| `main.py` | Qt application, controls, worker lifecycle, timers and player integration. |
| `read_data.py` | Source validation, UHD configuration helper, offline replay and RX scope history. |
| `online_receiver.py` | Isolated native radio process, shared-memory IQ slots and receiver interface. |
| `iq_formats.py` | Packed SC16 to normalized complex64 conversion and file reading. |
| `process_data.py` | PSS and radar workers, CPI scheduling, recovery and timing. |
| `acquisition_pause.py` | Thread-safe acquisition pause/resume and one-CPI stepping. |
| `sensing_state.py` | Read-only numerical snapshots, monitoring, PSS history and lazy display conversions. |
| `frame_player.py` | Bounded frame history and GUI playback cursor. |
| `raw_iq_recorder.py` | Background paired IQ recording and segment metadata. |
| `update_plots.py` | RX/PSS scopes, image/curve construction and sensing-view rendering. |
| `rd_color_scale.py`, `status_label.py` | Shared RD color limits and stable status-label geometry. |
| `dsp/` | NR geometry, PSS, frame synchronization and the numerical stages described above. |
| `run_offline.py`, `benchmark_runtime.py` | Headless numerical processing and precision/runtime comparison. |
| `tests/`, `pss_refs/` | Automated regression tests and bundled PSS template fixtures. |

For learning the code, start with `config.py`, then follow `process_cpi()` in `dsp/matlab_pipeline.py` through the numerical stages. For the live application, follow `main()` → source setup → `ProcessData.run()` → `ProcessData.run_dsp()` → `SensingState.publish_sensing()` → the GUI refresh callback. The rewritten inline comments explain important statements, and section introductions explain the connection to surrounding components. Python docstrings remain available for interactive help.

## 2. GUI user manual and functions

### 2.1 Installation and dependencies

Use a 64-bit Python 3.10 or newer environment on the intended Linux desktop; the actual dependency versions must be mutually compatible. The main GUI imports NumPy, SciPy, PyQtGraph and a Qt binding. Live operation additionally requires compatible UHD drivers, firmware/images and the UHD Python binding for the B210. The GUI selects the X11-compatible `xcb` Qt platform on Linux. A desktop/X11-compatible display environment is therefore required for interactive use.

From the project directory, create an environment for offline operation, for example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pyqtgraph PyQt6
```

These are example installation commands, not a pinned or independently tested dependency lockfile. On Linux, Qt may additionally require system XCB libraries. If using a system-installed UHD Python package, ensure that the interpreter used to run the application can import `uhd`; a standalone virtual environment may not automatically see it. Use the UHD installation procedure appropriate to the host and verify the binding with `python -c "import uhd"`. Hardware is not required for offline mode or for the headless DSP tests.

### 2.2 Files and directory layout

Keep user-supplied recordings and external PSS templates outside the Git repository, in the sibling `RefFiles/` directory. For example:

```text
workspace/
├── Sensing5GProject/
│   ├── main.py
│   ├── config.py
│   ├── dsp/
│   ├── pss_refs/
│   ├── tests/
│   └── README.md
└── RefFiles/
    ├── pss_nid2_0_512.fc32
    ├── pss_nid2_1_512.fc32
    ├── pss_nid2_2_512.fc32
    ├── pss_nid2_0_1024.fc32
    ├── pss_nid2_1_1024.fc32
    ├── pss_nid2_2_1024.fc32
    ├── ch0_nr_reference_200ms_512.fc32
    ├── ch1_nr_multitarget_echo_200ms_512.fc32
    ├── ch0_nr_reference_200ms_1024.fc32
    └── ch1_nr_multitarget_echo_200ms_1024.fc32
```

Only the supported template bank for the selected rate is required. The source archive includes `pss_refs/pss_0_512.fc32` through the corresponding three identities and both lengths. These are bundled regression templates and offline fallback references; verify the correct physical reference and timing for your waveform. Live startup uses the external template directory. Offline recordings are not included in the original application ZIP; provide your own synchronized pair or the experiment's sample recordings separately. The GUI allows arbitrary supported recording filenames via **Browse**. The filename suffix `_512` / `_1024` in the supplied examples identifies the NR useful-symbol size; it is not a general raw-file metadata standard.

Supported raw formats:

| Extension | Representation per complex sample | Size |
|---|---|---:|
| `.fc32` | Little-endian complex float32 I/Q (`<c8`) | 8 bytes |
| `.sc16` | Little-endian signed int16 I followed by signed int16 Q | 4 bytes |

SC16 is normalized by 32768 before DSP. The GUI infers format separately from each extension. The paired files must have equal sample counts and contain at least one complete CPI per channel. If acquiring PSS automatically, leave enough extra samples to permit a complete aligned CPI after the synchronization anchor. Files do not contain their sample rate in the raw payload; select the rate that matches acquisition metadata. The receiver rejects incorrect sizes, unsupported extensions and mismatching known demonstration profile names.

### 2.3 Start the application

Save edits to `config.py` before launching. From the project directory:

```bash
python main.py
```

For a system interpreter on Ubuntu, `/usr/bin/python3 main.py` is also suitable if all dependencies are installed for it. The startup window is 1100 × 900 pixels (minimum requested size 900 × 600), with **RD-D-CLEAN** selected. The upper tabs are **Acquisition** and **Settings**; the lower tabs contain the live scopes and radar results. The actual minimum usable geometry can depend on platform fonts and Qt layout requirements.

![GUI schematic preview](docs/gui_preview.png)

*Illustrative GUI schematic using optimized RD data. The example shows an offline session; it is not a live Qt screenshot.*

### 2.4 Acquisition tab: online and offline operation

| Control | Function |
|---|---|
| Mode | Online uses the B210; Offline replays the two selected raw files. |
| USRP serial / Auto | Auto ignores the stored serial and lets UHD choose a compatible radio. Uncheck to select a specific unit by serial. |
| CH0 reference / CH1 echo | Paired input paths used only for offline replay. Their displayed format is derived from the extension. |
| Sample rate | Choose 15.36 or 30.72 MS/s to match the actual waveform; changing this control updates the suggested file paths. |
| Center frequency | MHz in the GUI; RF tuning in online mode and the carrier for Doppler-to-speed conversion in either mode. |
| RX1 / RX2 gain | Per-channel receive gain in dB. Offline playback uses stored samples, not new hardware gain. |
| Start | Validate input, initialize a new session and launch the workers. A new Start clears the previous frame history. |
| Pause / Resume | Pause acquisition according to the source mode; also pin or resume the displayed radar frame. |
| Stop | Request shutdown, stop recording if applicable and allow the workers to finish. Retained radar frames remain reviewable until a new session starts. |
| Status | Shows stopped, connecting, replay, active, paused or error states. Hover to read a long message. |

**Offline first-run procedure.** Select Offline, choose the correct sampling profile, browse to the reference and echo files, then press Start. The application finds PSS and processes selected aligned CPIs. By default `OFFLINE_LOOP = True` and `OFFLINE_PLAYBACK_SPEED = 1.0`. A speed of zero replays as fast as processing permits; any positive speed requests paced playback, subject to backpressure. Set `OFFLINE_LOOP = False` to stop after one pass and allow queued work to drain. `OFFLINE_ROTATE_CPI_PHASE` prevents the repeated-frame display effect when a short loop contains an integer multiple of the selected CPI interval. Stop before changing acquisition parameters or choosing another source.

**Online procedure.** Connect the B210, verify that UHD discovers it (`uhd_find_devices` if installed), attach the reference and surveillance receive channels to the corresponding RX2 ports used by the source code, and set frequency, gains and rate for the experiment. Make sure a matching external PSS bank is present and the receive paths are calibrated. Avoid excessive input power and receiver saturation. In Acquisition, choose Online, leave Auto checked for a single compatible radio or enter the intended serial, then Start. The GUI should stay responsive while UHD opens in its separate process. `USRP_CONNECT_TIMEOUT_S = 30` bounds setup waiting. Stop cancels a connection attempt or shuts down an active stream. A no-device error indicates that discovery did not find a matching radio; inspect USB/power, UHD installation, serial and driver permissions before retrying. Actual live throughput depends on the USB link, host CPU and drivers.

### 2.5 Settings tab: numerical workload and view controls

| Control | Function and default |
|---|---|
| Start raw IQ recording / folder | Save paired host-format samples from an active online session. Disabled for offline input. |
| Max detection range | 500 m by default; affects detection and cropped processing at the next CPI. The valid maximum follows the shortest physical symbol. |
| Doppler axis | Frequency in Hz or monostatic-equivalent Speed in m/s. Display only. |
| Doppler display span | Symmetric frequency limit, initially ±1000 Hz, with equivalent speed shown. Display only. |
| Enable FIR MTI | Optional clutter high-pass filtering; disabled by default. |
| Enable DPC | CPI-wide leakage cancellation; enabled by default. |
| Enable D-CLEAN | Waveform-aware Doppler sidelobe suppression; enabled by default. |
| D-CLEAN iterations | 0–100; default 10 maximum fits per range bin. Use 0 for the baseline, 3 or 10 for experiments. |
| Process columns/slot | First 1–14 OFDM symbol columns to process; default 14. Changing this changes the eligible workload and sensing response. |
| Process every N CPI | Select one out of N aligned CPIs; use 5 for a nominal 10 Hz update, 10 for 5 Hz. Larger N provides a greater processing budget. |

Numerical settings are applied through a replacement immutable configuration at a subsequent CPI boundary; they do not retroactively recalculate a retained frame. The Doppler display units and color controls can redraw retained frames without numerical radar recomputation. Settings not exposed by the GUI, including CFAR training/guard cells, FFT length, precision, template directory, recording format and print diagnostics, can be edited in `config.py` (or advanced numerical settings in `dsp/sensing_config.py`) before restarting. Avoid changing those experimental parameters without understanding their effect on the sensing method.

### 2.6 Receiver, synchronization and sensing tabs

| Tab | What it shows and how to use it |
|---|---|
| RX1 | Reference-channel time-domain I/Q trace. Trigger ON, I/Q source, rising/falling edge, level and Auto/Normal select the scope alignment. |
| RX2 | Echo-channel time-domain I/Q trace, with independent trigger controls. |
| PSS | Normalized correlation for PSS identities 0–2, synchronization status and detector events. Choose the PSS RX source and threshold; these affect acquisition. |
| TDD Mask | Physical slot/symbol categories and the current eligibility mask. Check it against the configured downlink pattern. |
| Ref. Symbols | Magnitude of the segmented CP-inclusive reference symbols. |
| Echo Symbols | Magnitude of the segmented echo symbols. |
| Correlation | Symbol-by-range correlation magnitude before the Doppler transform. |
| RD-FFT | Phase-compensated, tapered column-wise FFT baseline. |
| RD-D-CLEAN | Waveform-aware Doppler CLEAN output (FFT baseline when disabled). |
| Range Profile | Integrated relative-magnitude delay profile, peak markers, optional pre-MTI curve and optional 1D CFAR threshold. |
| Targets | Candidate range-bin, range, signed Doppler, relative level, prominence and numerical-CFAR status. |

**PSS scope controls.** Scope modes Auto, Normal, Single and Run change how the normalized-score history is displayed. The trigger ID may be Any or one identity. Trigger level is a display capture threshold, separate from the detector's PSS threshold. Timebase (1–80 ms) and Position (0–90%) define capture duration and pretrigger fraction. Arm / Clear restarts the scope capture. Reset time zoom restores the timebase after manual zoom. The GUI polls PSS history independently of the numerical radar frame player.

### 2.7 Range–Doppler color and CFAR controls

The persistent RD toolbar applies one shared scale to **RD-FFT** and **RD-D-CLEAN** for the selected CPI. Both maps use the finite FFT peak as the common relative 0 dB reference. In **Auto**, the lower bound is the pooled finite fifth percentile and the upper bound is the pooled maximum, with a minimum 1 dB span. The effective limits are shown beside the selector. In **Manual**, enter Min and Max dB values; the default stored range is −70 to 0 dB. Manual scale is useful for comparisons across CPIs. The relative dB scale is not calibrated received power in dBm.

The **CFAR detections only** checkboxes on the two RD pages are linked. When checked, each map uses its own detection mask and shows eligible local-maximum markers; cells below the threshold are displayed at the color floor. Masks are computed lazily from the selected frame when missing, so historical frames can be filtered without rerunning the radar pipeline. The numerical target report follows `ENABLE_CFAR` and `CFAR_ONLY_TARGETS` independently. Only the visible RD page is rendered; the two numerical maps and their scale remain synchronized.

### 2.8 Player, acquisition pause and full screen

Do not confuse the acquisition **Pause** button with the display player's **Pause / Play**:

| Action | Behavior |
|---|---|
| Player Pause | Freeze the currently displayed radar result. Acquisition, PSS, DSP and raw recording continue. |
| Previous / Next | Pause display and select the nearest retained result. Both RD pages and the other radar result tabs follow the same frame. |
| Player Play | Resume chronological display review at the GUI refresh cadence, then follow the newest available result. This is not RF-time playback. |
| Acquisition Pause — Offline | Cooperatively pause file reading, PSS and radar work at block/CPI checkpoints; preserve pending data and file offsets. A current job may finish. |
| Acquisition Pause — Online | Keep live USRP acquisition, PSS and recording active while suppressing radar jobs; discard pending live radar jobs. |
| Next at newest frame while acquisition paused | Request one selected radar CPI and automatically pause again after completion. The scheduler's N interval still applies. |
| Acquisition Resume | Resume the applicable acquisition/DSP path and display playback. |
| Full screen / F11 | Expand the display while retaining the plot tabs, frame player and shared RD controls. Escape or the exit button restores the ordinary layout. |

The player status includes the publication frame number and original CPI number. Asterisks/history notices indicate unavailable intermediate frames; hover for details. Original CPI numbers may skip because of scheduling or queue drops. The rolling history defaults to 100 frames and 2048 MiB. Both limits apply, and a single frame is always retained even if it exceeds the budget. The frozen review window can hold additional references; actual process RAM also includes current DSP and display data. RX/PSS traces are live scope histories, not individually reconstructed historical radar CPIs. Pausing the display freezes their existing drawn traces.

### 2.9 Raw IQ recording

During active online acquisition, open Settings and choose a writable recording directory. Press **Start raw IQ recording** to begin asynchronously saving the synchronized raw host samples; press Stop raw IQ recording to finalize the capture. The default host/log format is SC16, configured by `ONLINE_B210_FILE_TYPE`; the UHD wire format remains SC16. The writer creates paired `Log_..._part0001_ch0.sc16` and `..._ch1.sc16` files (or `.fc32`), rotating both channels together when the configured per-channel file-size limit is reached (2,000,000,000 bytes by default). A JSON metadata file describes format, settings, segments, counts and recording continuity. Preserve that metadata with the paired recordings. Replay matching channel segments in order; the GUI selects one pair at a time.

At 30.72 MS/s the raw two-channel SC16 payload alone is about 245.76 MB/s; FC32 host recording is twice that amount. Ensure adequate disk capacity and sustained throughput. A recorder failure or continuity gap should be investigated rather than treating a discontinuous capture as a clean synchronized experiment.

### 2.10 Startup configuration reference

| Parameter | Packaged default | Purpose |
|---|---|---|
| `MODE` | `'online'` | Startup acquisition selection. |
| `USRP_AUTO` | `True` | Let UHD choose a compatible radio. |
| `SAMPLE_RATE` | `30.72e6` | Sample rate in samples/s. |
| `CENTER_FREQUENCY` | `3604.8e6` | RF carrier in Hz. |
| `RX_GAIN1`, `RX_GAIN2` | `40`, `40` | Hardware gain in dB. |
| `MAX_DETECTION_RANGE_M` | `500.0` | Detection range and default cropped processing. |
| `PROCESS_COLUMNS_PER_SLOT` | `14` | Number of OFDM columns considered. |
| `PROCESS_EVERY_N_CPI` | `10` | Scheduling stride; 20 × N ms nominal interval. |
| `DOPPLER_FFT_SIZE` | `512` | Number of Doppler FFT bins. |
| `CLEAN_ITERATIONS` | `10` | Maximum CLEAN fits per range bin. |
| `ENABLE_DPC`, `ENABLE_DOPPLER_CLEAN` | `True`, `True` | Main radar branches enabled. |
| `ENABLE_MTI`, `ENABLE_CFAR` | `False`, `False` | Optional numerical branches disabled. |
| `RADAR_FAST_FFT`, `RADAR_FAST_DOPPLER` | `True`, `True` | Fast FFT precision paths. |
| `PSS_QUEUE_BLOCKS`, `DSP_CPI_QUEUE_SIZE` | `32`, `16` | Bounded producer/consumer queues. |
| `DISPLAY_HISTORY_FRAMES`, `DISPLAY_HISTORY_MIB` | `100`, `2048` | Completed-frame retention limits. |
| `RD_COLOR_MODE` | `"auto"` | Shared RD startup mode. |
| `WATERFALL_DB_RANGE` | `(-70.0, 0.0)` | Manual relative dB scale. |
| `OFFLINE_LOOP`, `OFFLINE_PLAYBACK_SPEED` | `True`, `1.0` | File replay policy. |

`config.py` also contains the file formats, PSS offsets, CFAR stencil and optional reporting controls. Save the file and restart after editing startup parameters. The archive retains the existing stored USRP serial, which is ignored in Auto mode; review it before publishing or sharing your own configuration. No licenses or author affiliations have been inferred or added; repository owners should choose an appropriate license and confirm rights to distribute the waveform fixtures and recordings.

### 2.11 Health monitoring and troubleshooting

The persistent PSS queue row shows queued receive blocks/capacity and latest/rolling-average PSS processing time in ms/block. The DSP queue row shows pending selected CPIs/capacity and latest/rolling-average radar DSP time in ms/CPI. The means use up to ten recent completed jobs. These are worker processing times, not complete acquisition-to-display latency. The periodic terminal health report contains received samples, overflow and gap counters, dropped IQ, PSS lock and misses, aligned/skipped/processed CPI counts, busy drops and worker status.

| Symptom | Check or action |
|---|---|
| `No devices found` | Verify B210 connection, UHD tools and compatible Python binding. Use Offline for file-only experiments. |
| Qt `xcb` platform error | Check display/X11 support and missing Qt platform libraries; verify the installed Qt binding. |
| Missing PSS templates | Supply the matching external bank for live operation; verify all three identities and correct FFT size. |
| No complete aligned CPI | Check sample-rate match, template/offset calibration, threshold, PSS source and recording duration. |
| Repeated maps in a short looping recording | Check offline phase rotation and CPI stride; a repeated image may simply be the same input CPI. |
| Queues grow or live busy drops increase | Increase N to provide more DSP time, enable validated fast FFT settings, or reduce workload only if experimentally acceptable. |
| Only a few previous frames are accessible | Confirm both history limits and save the correct `config.py`; large per-frame arrays may reach the byte budget before the count limit. |
| RD color range differs from expectation | Check Auto/Manual and the common FFT peak reference; a changed scale is a visualization setting, not a numerical detection change. |
| CFAR filter unavailable | Check that the retained range supports the configured training/guard geometry. The GUI can disable the invalid filter and keep the unfiltered map. |
| Apparent recording discontinuity | Inspect raw recording metadata and receive/backlog loss counters; do not silently concatenate IQ across gaps. |

### 2.12 Headless processing, benchmarks and regression tests

The GUI is not required for numerical experiments. For a paired FC32 recording, the following command acquires PSS automatically and processes the first complete aligned CPI:

```bash
python run_offline.py \
  --ref ../RefFiles/ch0_nr_reference_200ms_1024.fc32 \
  --echo ../RefFiles/ch1_nr_multitarget_echo_200ms_1024.fc32 \
  --sample-rate 30.72 --file-type fc32 --iterations 10 \
  --output result.npz
```

Add `--frame-start INDEX` only if you know the correct zero-based physical sample index of an aligned CPI. Use `--compare` to export the same-CPI FFT, D-CLEAN(3) and D-CLEAN(10) comparison maps, accepted counts and timing fields. The headless script uses one format choice for both inputs. Use `--help` to see the CLI options. The exported NumPy archive contains numerical results suitable for later analysis; it is not a raw IQ recorder.

To compare original and fast FFT precision on the same aligned CPI:

```bash
OPENBLAS_NUM_THREADS=1 python benchmark_runtime.py \
  --ref ../RefFiles/ch0_nr_reference_200ms_1024.fc32 \
  --echo ../RefFiles/ch1_nr_multitarget_echo_200ms_1024.fc32 \
  --sample-rate 30.72 --runs 5
```

The benchmark expects FC32 input. It warms caches before timing, compares median CPI time, relative complex RD error, accepted CLEAN counts, both CFAR masks and reported target bins. Numerical CFAR, if enabled, is included in DSP time; display-only CFAR verification is outside timing. Repeat with `--sample-rate 15.36` and the matching `_512` inputs to test the lower sampling profile.

Run the regression suite and syntax compilation from the project directory:

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
python -m compileall -q .
```

These tests cover supported geometry, padding, numerical transforms and CLEAN, reference-spectrum reuse, precision paths, CFAR, synchronization recovery, playback and acquisition-pause logic, and isolated receiver/display callbacks. They do not substitute for direct MATLAB comparison, interactive Qt testing, RF calibration, or live USRP validation. Confirm numerical metrics and experimental conditions independently before publishing scientific conclusions.
