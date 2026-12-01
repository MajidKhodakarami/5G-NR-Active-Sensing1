"""Benchmark the optimized radar DSP on the same aligned CPI in both precisions.

Input: paired FC32 recordings. Excludes PSS acquisition, disk IO, GUI, and
optional display-only CFAR. Numerical CFAR, if enabled in config, is timed.
"""
# Load the dependencies used by this module.
# The benchmark uses a fixed aligned CPI to isolate numerical processing from acquisition and display.
import argparse                                                      # Build and validate a command-line interface.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
from time import perf_counter                                        # Monotonic clocks and playback timing.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from dsp.matlab_pipeline import process_cpi                          # Run the complete numerical pipeline for one aligned CPI.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
from dsp.sensing_config import SensingConfig                         # Capture immutable numerical settings for each CPI.
from dsp.ca_cfar import ca_cfar_2d                                   # Estimate adaptive CFAR thresholds and detection masks.
from run_offline import detect_frame                                 # Extract PSS-aligned recording samples for headless processing.


# Benchmark the same aligned CPI in original and fast FFT precision.
# Warm caches before timing, then compare complex RD arrays, CLEAN fits, CFAR masks and target bins.
def main():
    # Declare benchmark inputs and repeat count.
    # The same recording slice is used in each FFT precision configuration.
    parser=argparse.ArgumentParser(description=__doc__)              # Create a benchmark command-line parser using this module's docstring.
    parser.add_argument('--ref',required=True,type=Path)             # Declare an accepted command-line option and its validation/default rules.
    parser.add_argument('--echo',required=True,type=Path)            # Declare an accepted command-line option and its validation/default rules.
    parser.add_argument('--sample-rate',type=float,choices=(15.36,30.72),default=config.SAMPLE_RATE/1e6)     # Declare an accepted command-line option and its validation/default rules.
    parser.add_argument('--runs',type=int,default=5)                 # Declare an accepted command-line option and its validation/default rules.
    parser.add_argument('--pss-dir',type=Path,default=None)          # Declare an accepted command-line option and its validation/default rules.
    parser.add_argument('--frame-start',type=int,default=None,help='Known zero-based CPI start; otherwise acquire PSS')          # Declare an accepted command-line option and its validation/default rules.
    args=parser.parse_args()                                         # Read and validate the user's command-line arguments.
    if args.runs<1: parser.error('--runs must be positive')
    rate=args.sample_rate*1e6                                        # Convert the supplied MS/s value to samples per second.
    n=get_nr_profile(rate).frame_samples                             # Determine the exact physical sample count for one CPI.
    ref=np.memmap(args.ref,dtype='<c8',mode='r')                     # Map the reference FC32 file read-only without loading the complete recording.
    echo=np.memmap(args.echo,dtype='<c8',mode='r')                   # Map the synchronized echo file using the same sample encoding.
    if args.frame_start is None:                                     # Acquire PSS automatically when no known aligned start was provided.
        (r,e),nid=detect_frame(ref,echo,args.pss_dir or config.offline_pss_directory(rate),config.PSS_THRESHOLD,rate)            # Extract one common PSS-aligned reference/echo CPI for both precision tests.
        print(f'PSS synchronized: NID2={nid}')                       # Emit this status or diagnostic message to the terminal.
    else:
        i=args.frame_start
        if i<0 or i+n>min(len(ref),len(echo)): parser.error('CPI outside recording')
        r,e=ref[i:i+n],echo[i:i+n]                                   # Extract the identical complete CPI from both recording channels.
    # Warm the DSP and time each precision on the same aligned CPI.
    # CFAR equivalence is checked outside the timed interval, then complex RD errors are reported.
    results=[]                                                       # Start an empty list for the results collected below.
    for fast in (False,True):                                        # Benchmark original precision first and then both fast FFT settings.
        settings=SensingConfig(sample_rate=rate,fast_radar_fft=fast,fast_doppler=fast)   # Change FFT arithmetic only; other sensing parameters remain configured identically.
        result=process_cpi(r,e,settings)                             # Run once before timing to warm geometry and FFT-related caches.
        times=[]                                                     # Collect elapsed milliseconds for the repeated DSP calls.
        for _ in range(args.runs):                                   # Repeat this block the requested number of times; the index is unused.
            start=perf_counter(); result=process_cpi(r,e,settings)   # Measure the complete numeric CPI pipeline using a high-resolution clock.
            times.append(1000*(perf_counter()-start))                # Convert elapsed seconds to milliseconds and save this run.
        # Show CFAR verification outside the DSP timing interval.
        # The benchmark uses a fixed aligned CPI to isolate numerical processing from acquisition and display.
        clean_cfar=ca_cfar_2d(result.rd_clean,settings,result.range.range_axis_m)        # Check CLEAN CFAR outside the benchmark's numeric timing interval.
        fft_cfar=ca_cfar_2d(result.doppler.tapered,settings,result.range.range_axis_m)   # Check the independent baseline CFAR outside the timing interval.
        results.append((result,clean_cfar,fft_cfar))                 # Save numerical results and both masks for precision comparison.
        print(f'{"Fast FFT" if fast else "Original FFT precision"}: median {np.median(times):.2f} ms/CPI; '  # Emit this status or diagnostic message to the terminal.
              f'accepted CLEAN fits {result.clean_counts.sum()}; CFAR cells CLEAN/FFT '
              f'{clean_cfar.detections.sum()}/{fft_cfar.detections.sum()}')
    (a,ac,af),(b,bc,bf)=results                                      # Unpack original-precision and fast-FFT output triples.
    error=np.linalg.norm(a.rd_clean-b.rd_clean)/max(np.linalg.norm(a.rd_clean),np.finfo(float).tiny)         # Measure relative complex-map L2 error with a safe denominator.
    print(f'Relative complex RD error: {error:.3g}')                 # Emit this status or diagnostic message to the terminal.
    print('Identical CLEAN counts:',np.array_equal(a.clean_counts,b.clean_counts))       # Emit this status or diagnostic message to the terminal.
    print('Identical CFAR masks:',np.array_equal(ac.detections,bc.detections) and np.array_equal(af.detections,bf.detections))   # Emit this status or diagnostic message to the terminal.
    print('Identical target range/Doppler bins:',[(t.delay_bin,t.doppler_hz) for t in a.targets]==[(t.delay_bin,t.doppler_hz) for t in b.targets])   # Emit this status or diagnostic message to the terminal.


# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__=='__main__':                                             # Run the entry point only when this file is executed directly.
    main()
