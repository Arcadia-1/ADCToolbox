"""Oversampling, noise transfer function, and DEM/DWA mismatch-shaping tools.

This subpackage contains:

- ``ifilter``: ideal FFT brickwall filtering
- ``ntf_analyzer``: NTF in-band noise suppression (supports ``grid_policy='python'|'matlab'``)
- ``dem_select`` / ``dwa_select`` / ``dac_mismatch_output``: multi-bit DAC
  Dynamic Element Matching (DWA, Bi-DWA, FILO-DWA, RDWA, VQ1/VQ2)
"""

from .ifilter import ifilter
from .ntf_analyzer import ntf_analyzer
from .dem import dem_select, dwa_select, dac_mismatch_output

__all__ = [
    'ifilter',
    'ntf_analyzer',
    'dem_select',
    'dwa_select',
    'dac_mismatch_output',
]
