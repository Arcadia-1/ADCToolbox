import numpy as np
import matplotlib.pyplot as plt

from adctoolbox import analyze_spectrum
from tests._utils import save_variable, save_fig
from tests.unit._runner import run_unit_test_batch
from tests import config

plt.rcParams['font.size'] = 14
plt.rcParams['axes.grid'] = True

def _process_analyze_spectrum(raw_data, sub_folder, dataset_name, figures_folder, test_name):
    # 1. Spectral Analysis - using Pythonic names
    fig = plt.figure(figsize=(8, 6))
    result = analyze_spectrum(
        raw_data,
        show_label=True,
        max_harmonic=5,
        osr=1,
        nf_method=0
    )
    enob = result['enob']
    sndr = result['sndr_dbc']
    sfdr = result['sfdr_dbc']
    snr = result['snr_dbc']
    thd = result['thd_dbc']
    signal_power = result['sig_pwr_dbfs']
    noise_floor = result['noise_floor_dbfs']
    noise_spectral_density = result['nsd_dbfs_hz']
    plt.title("Spectrum")

    metrics = np.array([
        enob,
        sndr,
        sfdr,
        snr,
        thd,
        signal_power,
        noise_floor,
        noise_spectral_density,
    ], dtype=float)
    assert np.all(np.isfinite(metrics))
    assert enob > 0
    assert sndr > 0
    assert sfdr > 0

    # 2. Save Variables - auto-mapped to MATLAB names
    save_variable(sub_folder, enob, 'enob')                                        # -> enob_python.csv
    save_variable(sub_folder, sndr, 'sndr')                                        # -> sndr_python.csv
    save_variable(sub_folder, sfdr, 'sfdr')                                        # -> sfdr_python.csv
    save_variable(sub_folder, snr, 'snr')                                          # -> snr_python.csv
    save_variable(sub_folder, thd, 'thd')                                          # -> thd_python.csv
    save_variable(sub_folder, signal_power, 'signal_power')                        # -> sigpwr_python.csv
    save_variable(sub_folder, noise_floor, 'noise_floor')                          # -> noi_python.csv
    save_variable(sub_folder, noise_spectral_density, 'noise_spectral_density')    # -> nsd_python.csv

    # 3. Save Figure
    figure_name = f"{test_name}_{dataset_name}_python.png"
    save_fig(figures_folder, figure_name, dpi=100)
    plt.close(fig)

def test_analyze_spectrum(project_root, artifact_root):
    """
    Batch runner for analyze_spectrum (Single Channel Version).
    """
    result = run_unit_test_batch(
        project_root=project_root,
        artifact_root=artifact_root,
        input_subpath=config.AOUT['input_path'], test_module_name="test_analyze_spectrum", file_pattern=config.AOUT['file_pattern'],        process_callback=_process_analyze_spectrum
    )
    assert result.success_count == len(result.files) > 0
