import numpy as np
import matplotlib.pyplot as plt

from adctoolbox.aout import analyze_error_by_value
from adctoolbox.fundamentals.fit_sine_4param import fit_sine_4param
from tests._utils import save_variable, save_fig
from tests.unit._runner import run_unit_test_batch
from tests import config

plt.rcParams['font.size'] = 14
plt.rcParams['axes.grid'] = True

def _process_plot_error_hist_code(raw_data, sub_folder, dataset_name, figures_folder, test_name):
    freq = fit_sine_4param(raw_data, max_iterations=100, tolerance=1e-12)["frequency"]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    result = analyze_error_by_value(
        raw_data,
        norm_freq=freq,
        n_bins=256,
        max_iterations=0,
        create_plot=True,
        axes=axes,
    )
    fig.suptitle(f'Error by Value: {dataset_name}', fontsize=14)

    assert np.any(np.isfinite(result['error_mean']))
    assert np.any(np.isfinite(result['error_rms']))

    figure_name = f"{test_name}_{dataset_name}_python.png"
    save_fig(figures_folder, figure_name, close_fig=False)

    save_variable(sub_folder, result['value_bin_centers'], 'code_axis')
    save_variable(sub_folder, result['error_mean'], 'emean_code')
    save_variable(sub_folder, result['error_rms'], 'erms_code')

    plt.close(fig)

def test_plot_error_hist_code(project_root, artifact_root):
    result = run_unit_test_batch(
        project_root=project_root,
        artifact_root=artifact_root,
        input_subpath=config.AOUT['input_path'],
        test_module_name="test_plot_error_hist_code",
        file_pattern=config.AOUT['file_pattern'],
        process_callback=_process_plot_error_hist_code,
    )
    assert result.success_count == len(result.files) > 0
