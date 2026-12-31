import numpy as np
import matplotlib.pyplot as plt

from adctoolbox import analyze_overflow, calibrate_weight_sine
from tests._utils import save_variable, save_fig
from tests.unit._runner import run_unit_test_batch
from tests import config

plt.rcParams['font.size'] = 14
plt.rcParams['axes.grid'] = True

def _process_check_overflow(raw_data, sub_folder, dataset_name, figures_folder, test_name):
    """
    Callback function to process a single file:
    1. Run foreground calibration to get calibrated weights
    2. Run analyze_overflow to get overflow statistics
    3. Create visualization plot
    4. Save variables and plot
    """
    # Match MATLAB run_ovfchk.m: wcalsin(read_data) uses automatic frequency
    # search with the default fundamental-only calibration model.
    weight = calibrate_weight_sine(
        raw_data,
        freq=0,
        harmonic_order=1,
        frequency_policy="matlab",
    )['weight']

    # Run analyze_overflow and get overflow statistics
    range_min, range_max, ovf_percent_zero, ovf_percent_one = analyze_overflow(
        raw_data, weight, ofb=None, create_plot=False
    )

    # Create visualization plot
    fig = plt.figure(figsize=(10, 6))
    analyze_overflow(raw_data, weight, ofb=None, create_plot=True)
    plt.title(f'Overflow Check: {dataset_name}')

    # Save outputs
    figure_name = f"{test_name}_{dataset_name}_python.png"
    save_fig(figures_folder, figure_name, dpi=100)
    plt.close(fig)

    # Save variables
    save_variable(sub_folder, range_min, 'range_min')
    save_variable(sub_folder, range_max, 'range_max')
    save_variable(sub_folder, ovf_percent_zero, 'ovf_percent_zero')
    save_variable(sub_folder, ovf_percent_one, 'ovf_percent_one')

def test_check_overflow(project_root, artifact_root):
    """
    Batch runner for analyze_overflow function.
    Tests overflow detection by analyzing bit segment residue distributions.
    """
    result = run_unit_test_batch(
        project_root=project_root,
        artifact_root=artifact_root,
        input_subpath=config.DOUT['input_path'],
        test_module_name="test_check_overflow",
        file_pattern=config.DOUT['file_pattern'],
        process_callback=_process_check_overflow,
        flatten=False  # Digital output data is 2D (N samples x M bits)
    )
    assert result.success_count == len(result.files) > 0
