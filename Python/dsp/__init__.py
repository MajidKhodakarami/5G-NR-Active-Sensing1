# Provide the PSS detector through the DSP package.
# The processing worker imports this public name rather than its implementation file.
from .pss_detector import PSSDetector                                # Correlate reference samples with PSS templates.
