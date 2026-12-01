"""Packed little-endian SC16 and FC32 conversion helpers.

UHD Python sc16 CPU buffers use one int32 word per complex sample:
low 16 bits = signed I, high 16 bits = signed Q on little-endian hosts.
"""

# Translate packed signed 16-bit IQ to complex floating-point samples.
# Both offline and online readers use this conversion before DSP.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.

SC16_SCALE = 1.0 / 32768.0                                           # Scale signed 16-bit values to approximately [-1, 1).


# Transform interleaved I/Q integers into normalized complex64 samples.
# The returned array has the channel/sample shape required by downstream DSP.
def sc16_to_fc32(packed):
    """Convert packed (channels, samples) int32 SC16 into complex64."""
    packed = np.asarray(packed)                                      # Interpret the packed input array without copying when possible.
    if packed.dtype.kind not in 'iu' or packed.dtype.itemsize != 4:  # Require signed or unsigned integer words containing four bytes each.
        raise TypeError('SC16 samples must be packed 32-bit integer words')
    words = np.asarray(packed, dtype='<i4')                          # Interpret the packed words as little-endian int32 values.
    if words.ndim and words.shape[-1] and words.strides[-1] != words.itemsize:
        words = np.ascontiguousarray(words)                          # Make the last sample axis contiguous before viewing its I/Q halves.
    iq = words.view('<i2').reshape(words.shape + (2,))               # Represent the pairs of real and imaginary integer components.
    out = np.empty(words.shape, dtype=np.complex64)                  # Reserve the output as complex64 samples.
    np.multiply(iq, np.float32(SC16_SCALE),                          # Scale int16 I/Q directly into the float32 halves of the complex output.
                out=out.reshape(-1).view(np.float32).reshape(iq.shape), dtype=np.float32)
    return out


# Load packed little-endian I/Q values from an open file.
# The converter produces one complex sample for each complete I/Q pair.
def read_sc16(file_handle, count=-1):
    """Read interleaved little-endian int16 I/Q as normalized complex64."""
    words = np.fromfile(file_handle, dtype='<i4', count=count)       # Load one little-endian 32-bit packed word per complex sample.
    return sc16_to_fc32(words)                                       # Transform the retrieved packed words into normalized complex64 IQ.
