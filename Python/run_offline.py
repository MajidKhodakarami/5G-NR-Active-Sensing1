"""Run MATLAB-aligned Python DSP without UHD or Qt, using .fc32 or .sc16 recordings.

Example:
 python run_offline.py --ref ch0.fc32 --echo ch1.fc32 --frame-start 0 --output result.npz
Without --frame-start, detect PSS and extract the first complete 20-ms CPI.
"""

# Load recordings and run the radar pipeline without Qt or UHD.
# The same PSS and CPI-processing modules used by the live program supply the export.
import argparse                                                      # Build and validate a command-line interface.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from iq_formats import read_sc16                                     # Convert and read the supported raw IQ encodings.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import time                                                          # Monotonic clocks and playback timing.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from dsp.pss_detector import PSSDetector                             # Correlate reference samples with PSS templates.
from dsp.frame_sync import FrameSync                                 # Track PSS timing and assemble aligned paired CPIs.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.matlab_pipeline import process_cpi                          # Run the complete numerical pipeline for one aligned CPI.


# Locate a PSS-aligned CPI start in the input recording.
# The headless pipeline uses the detected sample index to slice a complete frame.
def detect_frame(ref, echo, refs_dir, threshold, sample_rate=None):
    rate = float(config.SAMPLE_RATE if sample_rate is None else sample_rate)             # Convert the input to a floating-point number.
    geometry = get_nr_profile(rate)                                  # Retrieve the shared CP and symbol timing for the selected sample rate.
    quality_decimation = (int(config.OFFLINE_PSS_DECIMATION_30M)
                          if geometry.sample_factor == 2 else None)
    detector = PSSDetector(refs_dir, sample_rate=rate, decimation=quality_decimation)    # Align GUI's offline PSS quality.
    sync = FrameSync(pss_id=None, threshold=threshold, sample_rate=rate)                 # Initialize a FrameSync object from the input fields.
    count = min(len(ref), len(echo))                                 # Scan only the common sample interval of the two recordings.
    for start in range(0, count, int(rate / 1000)):                  # Iterate over the requested start indices.
        end = min(start + int(rate / 1000), count)                   # Clip the final 1 ms input block to the shared recording length.
        block = np.stack((ref[start:end], echo[start:end]))          # Assemble a synchronized two-channel block from the same index interval.
        sync.append(start, block)                                    # Keep the indexed IQ in the circular synchronization buffer.
        detector.process(block[0], start=start, acquisition_id=sync.pss_id if sync.locked else None, search_all=not sync.locked)                     # Correlate channel zero while retaining a confirmed identity when available.
        if not sync.locked:
            sync.pss_id = sync._configured_id
        sync.observe(start, detector.scope_output(), stride=detector.decimation,         # Translate the compact scores to full-rate positions using stride and phase.
                     phase=detector.score_phase + detector.decimation - 1,
                     full_samples=block.shape[1])
        result = sync.pop_frame()                                    # Retrieve the first complete aligned CPI when available.
        if result is not None:
            return result, sync.pss_id
    raise RuntimeError('No complete PSS-aligned CPI; check PSS template, threshold, and recording length')


# Interpret replay options and execute a complete offline CPI.
# The numerical results are exported using the same radar pipeline as the GUI.
def main():

    # Declare replay command-line arguments.
    # These options choose the input files, alignment and numerical result destination.
    parser = argparse.ArgumentParser(description=__doc__)            # Construct the command-line interface using this module's docstring.
    parser.add_argument('--ref', type=Path, required=True)           # Require the reference-channel recording path.
    parser.add_argument('--file-type', choices=('fc32', 'sc16'), default=None,           # Accept either complex float32 or packed int16 input files.
                        help='Input format (default: OFFLINE_FILE_TYPE in config.py)')
    parser.add_argument('--echo', type=Path, required=True)          # Require the synchronized echo recording path.
    parser.add_argument('--frame-start', type=int, default=None,     # Permit manual CPI alignment instead of PSS detection.
                        help='Optional zero-based sample index; skips PSS acquisition')
    parser.add_argument('--sample-rate', type=float, default=config.SAMPLE_RATE / 1e6, choices=(15.36, 30.72),                   # Declare an accepted command-line option and its validation/default rules.
                        help='IQ recording sample rate in MS/s (must match file metadata)')
    parser.add_argument('--threshold', type=float, default=config.PSS_THRESHOLD)         # Use the configured default; CLI may override it.
    parser.add_argument('--output', type=Path, default=Path('offline_result.npz'))       # Select the NPZ export filename.
    parser.add_argument("--iterations",type=int,default=config.CLEAN_ITERATIONS,choices=range(101),metavar="0..100",help="0=FFT; positive=D-CLEAN per range bin")        # Declare an accepted command-line option and its validation/default rules.
    parser.add_argument("--compare",action="store_true",help="Export same-CPI FFT, D-CLEAN(3), D-CLEAN(10) maps and runtimes")   # Declare an accepted command-line option and its validation/default rules.
    args = parser.parse_args()                                       # Parse command-line arguments into an attribute-based namespace.
    selected_rate = float(args.sample_rate) * 1e6
    geometry = get_nr_profile(selected_rate)                         # Interpret and validate the input command-line arguments.

    # Read the two synchronized sample streams.
    # Both complex float32 and packed SC16 are converted to the shared IQ representation.
    file_type = args.file_type or str(config.OFFLINE_FILE_TYPE).lower()
    if file_type == 'sc16':
        with args.ref.open('rb') as f: ref = read_sc16(f)            # Open the file for this block; with closes it automatically on exit.
        with args.echo.open('rb') as f: echo = read_sc16(f)          # Open the file for this block; with closes it automatically on exit.
    elif file_type == 'fc32':
        ref = np.fromfile(args.ref, dtype='<c8')                     # Read raw binary values using the specified sample encoding.
        echo = np.fromfile(args.echo, dtype='<c8')                   # Read raw binary values using the specified sample encoding.
    else:
        raise ValueError('file type must be fc32 or sc16')

    # Select automated PSS synchronization or the explicit frame index.
    # Both paths produce the same fixed-length pair of aligned channel arrays.
    if args.frame_start is None:
        frame, nid2 = detect_frame(ref, echo, config.offline_pss_directory(selected_rate), args.threshold, selected_rate)        # Locate a PSS-aligned CPI start in the input recording.
        r, e = frame
        print(f'PSS synchronized: NID2={nid2}')                      # Emit this status or diagnostic message to the terminal.
    else:
        a = args.frame_start                                         # Load the requested zero-based CPI start sample.
        if a < 0 or a+geometry.frame_samples > min(len(ref), len(echo)):
            raise ValueError('Frame outside recording')
        r, e = ref[a:a+geometry.frame_samples], echo[a:a+geometry.frame_samples]         # Gather exactly one aligned 20 ms frame from each recording.

    # Handle the aligned CPI and export its numerical outputs.
    # The NPZ file supports later analysis without requiring the GUI.
    t = time.perf_counter()                                          # Read a high-resolution monotonic timestamp for elapsed-time measurement.
    settings = SensingConfig(sample_rate=selected_rate, doppler_clean_iterations=args.iterations, enable_doppler_clean=args.iterations>0,            # Capture the sensing parameters in an immutable per-CPI settings object.
                                        zero_leading_samples=0,
                                        occupied_bandwidth_hz=geometry.occupied_bandwidth_hz)
    out = process_cpi(r,e,settings)                                  # Run the complete numerical radar DSP chain for one CPI.
    elapsed = time.perf_counter()-t
    extra = {}                                                       # Initialize an empty dictionary for keyed results.
    if args.compare:
        from dataclasses import replace                              # Declare structured data containers and settings with generated methods.
        for n in (0,3,10):
            start=time.perf_counter()                                # Read a high-resolution monotonic timestamp for elapsed-time measurement.
            result=process_cpi(r,e,replace(settings,enable_doppler_clean=n>0,doppler_clean_iterations=n))    # Run the numerical radar chain on the complete aligned pair of IQ streams.
            extra[f'rd_iter_{n}']=result.rd_clean
            extra[f'counts_iter_{n}']=result.clean_counts
            extra[f'time_ms_iter_{n}']=1000*(time.perf_counter()-start)
            print(f'Iterations {n}: {extra[f"time_ms_iter_{n}"]:.2f} ms, accepted fits {result.clean_counts.sum()}')             # Emit this status or diagnostic message to the terminal.
    np.savez_compressed(args.output,
                        **extra, clean_iterations=args.iterations, clean_counts=out.clean_counts,
                        corr_grid=out.range.grid,                    # Export the twelve named numerical results in a compressed NPZ archive.
                        mask=out.mask,
                        dpc_coefficients=out.dpc.coefficients,
                        dpc_global_coherence=out.dpc.global_coherence,
                        dpc_gate_passed=out.dpc.gate_passed,
                        dpc_echo=out.dpc.echo_dpc,
                        corr=out.range.main,
                        range_axis_m=out.range.range_axis_m,
                        symbol_times_s=out.range.times_s,
                        profile=out.profile,
                        doppler_hz=out.doppler.frequencies_hz,
                        rd_tapered=out.doppler.tapered,
                        rd_clean=out.rd_clean)
    print(f'Active DL symbols: {out.mask.sum()}/560')                # Emit this status or diagnostic message to the terminal.
    print(f'Global direct-path coherence: {out.dpc.global_coherence:.6f}; gate={out.dpc.gate_passed}' if config.ENABLE_DPC else 'Direct-path cancellation disabled')     # Emit this status or diagnostic message to the terminal.
    print(f'Integrated peak delay: {int(out.profile.argmax())} samples')                 # Emit this status or diagnostic message to the terminal.
    print(f'Processing time: {elapsed:.3f} s / 20 ms CPI')           # Emit this status or diagnostic message to the terminal.
    print(f'Saved {args.output}')                                    # Emit this status or diagnostic message to the terminal.


# Provide the direct-execution entry point.
# Importing this module defines its helpers without launching the program.
if __name__ == '__main__':                                           # Execute the entry point only when this file is executed directly.
    main()
