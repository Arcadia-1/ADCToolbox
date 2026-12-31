import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from adctoolbox.aout import analyze_error_by_phase
from adctoolbox.fundamentals.fit_sine_4param import fit_sine_4param
from tests._utils import save_variable, save_fig
from tests.unit._runner import run_unit_test_batch
from tests import config

plt.rcParams['font.size'] = 14
plt.rcParams['axes.grid'] = True

def _process_plot_error_hist_phase(raw_data, sub_folder, dataset_name, figures_folder, test_name):
    freq = fit_sine_4param(raw_data, max_iterations=100, tolerance=1e-12)["frequency"]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    result = analyze_error_by_phase(
        raw_data,
        norm_freq=freq,
        n_bins=360,
        max_iterations=0,
        create_plot=True,
        axes=axes,
    )
    fig.suptitle(f'Error by Phase: {dataset_name}', fontsize=14)

    assert np.isfinite(result['am_noise_rms_v'])
    assert np.isfinite(result['pm_noise_rms_v'])
    assert np.any(np.isfinite(result['bin_error_rms_v']))

    figure_name = f"{test_name}_{dataset_name}_python.png"
    save_fig(figures_folder, figure_name, close_fig=False)

    save_variable(sub_folder, result['am_noise_rms_v'], 'anoi')
    save_variable(sub_folder, result['pm_noise_rms_v'], 'pnoi')
    save_variable(sub_folder, np.rad2deg(result['phase_bin_centers_rad']), 'phase_code')
    save_variable(sub_folder, result['bin_error_mean_v'], 'emean')
    save_variable(sub_folder, result['bin_error_rms_v'], 'erms')

    plt.close(fig)

def test_plot_error_hist_phase(project_root, artifact_root):
    result = run_unit_test_batch(
        project_root=project_root,
        artifact_root=artifact_root,
        input_subpath=config.AOUT['input_path'],
        test_module_name="test_plot_error_hist_phase",
        file_pattern=config.AOUT['file_pattern'],
        process_callback=_process_plot_error_hist_phase,
    )
    assert result.success_count == len(result.files) > 0
