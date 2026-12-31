"""Oversampling, noise transfer function, and DEM/DWA mismatch-shaping tools.

This subpackage contains:

- ``ifilter``: ideal FFT brickwall filtering
- ``perfosr``: performance metrics versus OSR
- ``ntfperf`` / ``ntf_analyzer``: NTF in-band noise suppression
- ``dem_select`` / ``dwa_select`` / ``dac_mismatch_output``: multi-bit DAC
  Dynamic Element Matching (DWA, Bi-DWA, FILO-DWA, RDWA, VQ1/VQ2)
"""

from .ifilter import ifilter
from .ntf_analyzer import ntf_analyzer
from .ntfperf import ntfperf
from .perfosr import perfosr
from .dem import dem_select, dwa_select, dac_mismatch_output

__all__ = [
    'ifilter',
    'ntf_analyzer',
    'ntfperf',
    'perfosr',
    'dem_select',
    'dwa_select',
    'dac_mismatch_output',
]
