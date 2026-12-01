# 5G NR Active Sensing

Research software for two-channel 5G New Radio (NR) sensing, developed in the context of research at the Interdisciplinary Centre for Security, Reliability and Trust (SnT), University of Luxembourg. The framework exploits a synchronized reference and surveillance signal to estimate target range and radial velocity using a monostatic-equivalent convention.

## Implementations

| Implementation | Purpose | Documentation |
|---|---|---|
| [MATLAB](MATLAB/) | Offline simulation, algorithm development, quantitative evaluation and publication figures | [User instructions](MATLAB/README.md) · [Technical guide (PDF)](MATLAB/docs/MATLAB_5G_NR_Active_Sensing_User_Guide.pdf) |
| [Python](Python/) | SDR acquisition, offline replay, interactive visualization and numerical sensing | [User instructions](Python/README.md) |

## Processing overview

Synchronized CH0 reference and CH1 surveillance IQ → PSS acquisition and CPI alignment → OFDM segmentation and TDD masking → CPI-wide least-squares direct-path cancellation → linear range correlation → phase-compensated column-wise FFT → waveform-aware Doppler CLEAN (D-CLEAN) → range–Doppler visualization and evaluation.

The MATLAB implementation supports 15.36 and 30.72 MS/s, 30 kHz subcarrier spacing and a 20 ms CPI. The two implementations have independent configuration and operating instructions; optional features and scheduling can differ.

## Getting started

Clone the repository:

```bash
git clone https://github.com/MajidKhodakarami/5G-NR-Active-Sensing1.git
cd 5G-NR-Active-Sensing1
```

### MATLAB

Open `MATLAB/` as the Current Folder in MATLAB. Follow its [README](MATLAB/README.md) for software requirements, input filenames, configuration and troubleshooting. Run:

```matlab
run_self_tests
run_nr_active_sensing
```

The receiver expects matching PSS templates and paired FC32 recordings in `MATLAB/data/`. If they are supplied, waveform generation is not needed. Otherwise, with MATLAB 5G Toolbox installed, run `generate_nr_pss_templates` and `simulate_nr_target_echoes` before the receiver. The receiver and self-tests are designed to use base MATLAB; the minimum supported MATLAB release has not been established by runtime testing.

### Python

Follow the [Python README](Python/README.md) to install the appropriate numerical, Qt and (for live acquisition) UHD dependencies. From `Python/`, launch `python main.py`. Use Offline mode for file-based playback or Online mode with compatible configured USRP hardware. Match the input sampling rate to the recording. Run `python -m unittest discover -s tests -v` to execute the regression suite.

## Technical documentation

[Open the MATLAB technical guide (PDF)](MATLAB/docs/MATLAB_5G_NR_Active_Sensing_User_Guide.pdf).

[![Technical guide preview](MATLAB/docs/MATLAB_Technical_Guide_Preview.png)](MATLAB/docs/MATLAB_5G_NR_Active_Sensing_User_Guide.pdf)

## Repository organization

- `MATLAB/`: standalone offline sensing implementation and its documentation.
- `Python/`: interactive sensing implementation and its documentation.
- `RefFiles/`: reference-file directory.
- `Results/`: repository-level results directory.
- `docs/`: repository-level documentation.

## Reproducibility

Use matched sample rates, PSS templates, carrier frequency and simulation truth. The synthetic recordings are demonstrations rather than evidence of measured sensing performance. Generated results and arbitrary new recordings should not be committed. Consult the individual implementation documentation for validation status and limitations.

## Citation and licensing

Use the software citation in [CITATION.cff](CITATION.cff). The final paper citation can be added once its bibliographic details are confirmed. See [LICENSE](LICENSE) for applicable terms once the rights holders approve the release. Third-party dependencies retain their respective licenses.
