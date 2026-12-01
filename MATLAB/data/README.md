# Input IQ data

Run `generate_nr_pss_templates` and `simulate_nr_target_echoes` from the project root to populate this folder. Alternatively, copy the matching paired recordings and PSS templates here.

FC32 format: little-endian float32 interleaved I,Q, 8 bytes per complex sample. File suffix 512 or 1024 denotes the OFDM FFT size.

The original large recordings are not included in the source archive.
