# Demonstration input data

The receiver reads little-endian interleaved float32 I,Q (FC32), eight bytes per complex sample. Suffixes 512 and 1024 identify the OFDM FFT size. Use all three PSS identities for the selected rate.

| Sampling rate | Reference recording | Surveillance recording | Bytes per recording |
|---|---|---|---:|
| 15.36 MS/s | `ch0_nr_reference_200ms_512.fc32` | `ch1_nr_multitarget_echo_200ms_512.fc32` | 24576000 |
| 30.72 MS/s | `ch0_nr_reference_200ms_1024.fc32` | `ch1_nr_multitarget_echo_200ms_1024.fc32` | 49152000 |

Each rate also requires `pss_nid2_0_NFFT.fc32`, `pss_nid2_1_NFFT.fc32` and `pss_nid2_2_NFFT.fc32`, replacing NFFT with 512 or 1024. The templates occupy 4096 or 8192 bytes each.

If these files are present, open the parent MATLAB folder, run `run_self_tests`, select `Fs` in `sensing_config.m`, and run `run_nr_active_sensing`. No 5G Toolbox is needed for these steps by design. If files are missing, a user with 5G Toolbox can generate them with `generate_nr_pss_templates` and `simulate_nr_target_echoes` from the parent folder. Do not mix recordings or templates from incompatible waveform settings. The files represent synthetic data, not field measurements.

Maintain the published demonstration dataset unchanged. Put experimental recordings elsewhere or use a different ignored filename, then configure the receiver accordingly.
