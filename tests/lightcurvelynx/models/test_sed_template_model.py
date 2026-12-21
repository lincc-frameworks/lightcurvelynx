import matplotlib

matplotlib.use("Agg")  # Suppress the plots

import numpy as np
import pytest
from citation_compass import find_in_citations

from lightcurvelynx.astro_utils.mag_flux import flux2mag
from lightcurvelynx.models.sed_template_model import (
    MultiSEDTemplateModel,
    SEDTemplate,
    SEDTemplateModel,
    SIMSEDModel,
)


def test_three_column_to_matrix_handles_unordered_data_and_gaps() -> None:
    """Unordered rows map correctly and absent phase/wavelength pairs stay zero."""
    data = np.array(
        [
            [2.0, 2000.0, 22.0],
            [1.0, 1000.0, 11.0],
            [2.0, 1000.0, 21.0],
        ]
    )

    with pytest.warns(UserWarning):
        phases, wavelengths, sed_matrix = SEDTemplate._three_column_to_matrix(data)

    np.testing.assert_array_equal(phases, [1.0, 2.0])
    np.testing.assert_array_equal(wavelengths, [1000.0, 2000.0])
    np.testing.assert_array_equal(sed_matrix, [[11.0, 0.0], [21.0, 22.0]])


def test_three_column_to_matrix_warns_on_duplicate_coordinates_and_keeps_first() -> None:
    """Duplicate phase/wavelength pairs warn and retain the first input value."""
    data = np.array([[1.0, 1000.0, 10.0], [1.0, 1000.0, 20.0]])

    with pytest.warns(UserWarning, match="keeping the first value"):
        _, _, sed_matrix = SEDTemplate._three_column_to_matrix(data)

    np.testing.assert_array_equal(sed_matrix, [[10.0]])


def test_linear_sed_template_data() -> None:
    """Test that we can create a SEDTemplate object with linear interpolation."""
    data = np.array(
        [
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [2.0, 1000.0, 15.0],
            [2.0, 2000.0, 25.0],
            [3.0, 1000.0, 20.0],
            [3.0, 2000.0, 30.0],
        ]
    )
    data_obj = SEDTemplate(data, interpolation_type="linear", periodic=False)
    assert not data_obj.is_periodic
    assert data_obj.period is None

    eval_times = np.array([-1.5, 1.5, 2.5, 3.5])
    eval_waves = np.array([1000.0, 2000.0])
    sed_values = data_obj.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [0.0, 0.0],  # 0.0 when not baseline provided
            [12.5, 22.5],
            [17.5, 27.5],
            [0.0, 0.0],  # 0.0 when not baseline provided
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # Test that we correctly broadcast everything when we only have
    # a single query time or wavelength.
    sed_values = data_obj.evaluate_sed(np.array([1.5]), eval_waves)
    expected_values = np.array([[12.5, 22.5]])
    assert np.allclose(sed_values, expected_values)

    sed_values = data_obj.evaluate_sed(eval_times, np.array([1000.0]))
    expected_values = np.array([[0.0], [12.5], [17.5], [0.0]])
    assert np.allclose(sed_values, expected_values)

    # Note that we correct for sed_data_t0.
    data_obj2 = SEDTemplate(
        data,
        interpolation_type="linear",
        periodic=False,
        sed_data_t0=1.0,
    )
    sed_values = data_obj2.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [0.0, 0.0],  # 0.0 when not baseline provided
            [17.5, 27.5],
            [0.0, 0.0],  # 0.0 when not baseline provided
            [0.0, 0.0],  # 0.0 when not baseline provided
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # Add a baseline and check that it is used outside the time range.
    baseline = np.array([1.0, 2.0])
    data_obj3 = SEDTemplate(
        data,
        interpolation_type="linear",
        periodic=False,
        baseline=baseline,
    )
    sed_values = data_obj3.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [1.0, 2.0],  # Baseline values when not in time range
            [12.5, 22.5],
            [17.5, 27.5],
            [1.0, 2.0],  # Baseline values when not in time range
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # We fail if we have the wrong number of columns.
    with pytest.raises(ValueError):
        SEDTemplate(
            np.array([[1.0, 1000.0], [2.0, 2000.0]]),
            interpolation_type="linear",
            periodic=False,
        )

    # We fail if we use a incorrectly shaped baseline.
    with pytest.raises(ValueError):
        SEDTemplate(
            data,
            interpolation_type="linear",
            periodic=False,
            baseline=np.array([1.0, 2.0, 3.0]),
        )


def test_linear_sed_template_data_wavelength_bounds() -> None:
    """Test that we can create a SEDTemplate object and handle queries with
    wavelengths outside the range of the data. The flux for those wavelengths
    should be zero.
    """
    data = np.array(
        [
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [2.0, 1000.0, 15.0],
            [2.0, 2000.0, 25.0],
            [3.0, 1000.0, 20.0],
            [3.0, 2000.0, 30.0],
        ]
    )
    baseline = np.array([1.0, 2.0])
    data_obj = SEDTemplate(data, interpolation_type="linear", periodic=False, baseline=baseline)

    eval_times = np.array([0.5, 1.5, 2.5, 3.5])
    eval_waves = np.array([500.0, 1000.0, 1500.0, 2000.0, 2500.0])
    sed_values = data_obj.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [0.0, 1.0, 1.5, 2.0, 0.0],  # T before uses baseline.
            [0.0, 12.5, 17.5, 22.5, 0.0],
            [0.0, 17.5, 22.5, 27.5, 0.0],
            [0.0, 1.0, 1.5, 2.0, 0.0],  # T after uses baseline.
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # Check that we correctly handle the periodic case.
    data2 = np.array(
        [
            [0.0, 1000.0, 10.0],
            [0.0, 2000.0, 20.0],
            [1.0, 1000.0, 15.0],
            [1.0, 2000.0, 25.0],
            [2.0, 1000.0, 20.0],
            [2.0, 2000.0, 30.0],
            [3.0, 1000.0, 10.0],
            [3.0, 2000.0, 20.0],
        ]
    )
    data_obj2 = SEDTemplate(data2, interpolation_type="linear", periodic=True)
    eval_times = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    sed_values2 = data_obj2.evaluate_sed(eval_times, eval_waves)
    expected_values2 = np.array(
        [
            [0.0, 15.0, 20.0, 25.0, 0.0],  # -0.5 wraps to 2.5
            [0.0, 10.0, 15.0, 20.0, 0.0],  # 0.0
            [0.0, 12.5, 17.5, 22.5, 0.0],  # Halfway between 0.0 and 1.0
            [0.0, 15.0, 20.0, 25.0, 0.0],  # 1.0
            [0.0, 17.5, 22.5, 27.5, 0.0],  # Halfway between 1.0 and 2.0
            [0.0, 20.0, 25.0, 30.0, 0.0],  # 2.0
            [0.0, 15.0, 20.0, 25.0, 0.0],  # Halfway between 2.0 and 3.0
            [0.0, 10.0, 15.0, 20.0, 0.0],  # 3.0
            [0.0, 12.5, 17.5, 22.5, 0.0],  # 3.5 wraps to 0.5
        ]
    )
    assert np.allclose(sed_values2, expected_values2)


def test_linear_sed_template_unsorted_data() -> None:
    """Test that we can create a SEDTemplate object if the data is unsorted."""
    data = np.array(
        [
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [3.0, 2000.0, 30.0],
            [3.0, 1000.0, 20.0],
            [2.0, 1000.0, 15.0],
            [2.0, 2000.0, 25.0],
        ]
    )
    data_obj = SEDTemplate(data, interpolation_type="linear", periodic=False)
    assert not data_obj.is_periodic
    assert data_obj.period is None
    assert np.allclose(data_obj.times, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(data_obj.wavelengths, np.array([1000.0, 2000.0]))

    eval_times = np.array([-1.5, 1.5, 2.5, 3.5])
    eval_waves = np.array([1000.0, 2000.0])
    sed_values = data_obj.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [0.0, 0.0],  # 0.0 when not baseline provided
            [12.5, 22.5],
            [17.5, 27.5],
            [0.0, 0.0],  # 0.0 when not baseline provided
        ]
    )
    assert np.allclose(sed_values, expected_values)


def test_linear_sed_template_data_periodic() -> None:
    """Test that we can create periodic SEDTemplate object with linear interpolation."""
    data = np.array(
        [
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [2.0, 1000.0, 15.0],
            [2.0, 2000.0, 25.0],
            [3.0, 1000.0, 10.0],
            [3.0, 2000.0, 20.0],
        ]
    )
    data_obj = SEDTemplate(data, interpolation_type="linear", periodic=True)
    assert data_obj.is_periodic
    assert data_obj.period == 2.0

    eval_times = np.array([0.5, 1.5, 2.25, 3.25])
    eval_waves = np.array([1000.0, 2000.0])
    sed_values = data_obj.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [12.5, 22.5],
            [12.5, 22.5],
            [11.25, 21.25],
            [13.75, 23.75],
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # We fail if we have a periodic model with only one time point or
    # if the first and last time points are not the same.
    with pytest.raises(ValueError):
        SEDTemplate(
            np.array([[1.0, 1000.0, 10.0], [1.0, 2000.0, 10.0]]),
            interpolation_type="linear",
            periodic=True,
        )
    with pytest.raises(ValueError):
        SEDTemplate(
            np.array([[1.0, 1000.0, 10.0], [2.0, 1000.0, 15.0]]),
            interpolation_type="linear",
            periodic=True,
        )


def test_sed_template_data_from_components() -> None:
    """Test that we can create a SEDTemplate object from separate time, wavelength, and flux arrays."""
    times = np.array([1.0, 2.0, 3.0])
    wavelengths = np.array([1000.0, 2000.0])
    fluxes = np.array(
        [
            [10.0, 20.0],
            [15.0, 25.0],
            [20.0, 30.0],
        ]
    )
    data_obj = SEDTemplate(
        fluxes,
        times=times,
        wavelengths=wavelengths,
        interpolation_type="linear",
        periodic=False,
    )

    eval_times = np.array([1.5, 2.5])
    eval_waves = np.array([1000.0, 2000.0])
    sed_values = data_obj.evaluate_sed(eval_times, eval_waves)
    expected_values = np.array(
        [
            [12.5, 22.5],
            [17.5, 27.5],
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # We can construct a SEDTemplate object using the from_components method,
    # but will get a deprecation warning.
    with pytest.warns(DeprecationWarning):
        data_obj_from_components = SEDTemplate.from_components(
            times=times,
            wavelengths=wavelengths,
            sed_values=fluxes,
            interpolation_type="linear",
            periodic=False,
        )
    assert np.allclose(data_obj_from_components.evaluate_sed(eval_times, eval_waves), expected_values)

    # We fail if the shapes of the input arrays are inconsistent.
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=np.array([1.0, 2.0]),
            wavelengths=wavelengths,
            interpolation_type="linear",
            periodic=False,
        )

    # We fail if only one of the two arrays is provided.
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=times,
            interpolation_type="linear",
            periodic=False,
        )

    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            wavelengths=wavelengths,
            interpolation_type="linear",
            periodic=False,
        )


def test_sed_template_data_from_components_fail() -> None:
    """Test failure cases when creating from components."""
    times = np.array([1.0, 2.0, 3.0])
    wavelengths = np.array([1000.0, 2000.0])
    fluxes = np.array(
        [
            [10.0, 20.0],
            [15.0, 25.0],
            [20.0, 30.0],
        ]
    )

    # We fail if the times or wavelengths are not sorted.
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=np.array([2.0, 1.0, 3.0]),
            wavelengths=wavelengths,
            interpolation_type="linear",
            periodic=False,
        )
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=times,
            wavelengths=np.array([2000.0, 1000.0]),
            interpolation_type="linear",
            periodic=False,
        )

    # We fail is the arrays are not monotonically increasing.
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=np.array([1.0, 1.0, 3.0]),
            wavelengths=wavelengths,
            interpolation_type="linear",
            periodic=False,
        )
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=times,
            wavelengths=np.array([1000.0, 1000.0]),
            interpolation_type="linear",
            periodic=False,
        )

    # We fail if any of the three inputs contain NaNs.
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=np.array([1.0, 2.0, np.nan]),
            wavelengths=wavelengths,
            interpolation_type="linear",
            periodic=False,
        )
    with pytest.raises(ValueError):
        SEDTemplate(
            fluxes,
            times=times,
            wavelengths=np.array([1000.0, np.nan]),
            interpolation_type="linear",
            periodic=False,
        )
    with pytest.raises(ValueError):
        SEDTemplate(
            np.array(
                [
                    [10.0, 20.0],
                    [15.0, np.nan],
                    [20.0, 30.0],
                ]
            ),
            times=times,
            wavelengths=wavelengths,
            interpolation_type="linear",
            periodic=False,
        )


def test_sed_template_data_from_file(test_data_dir):
    """Test that we can create a SEDTemplate from a file."""
    filename = test_data_dir / "truncated-salt2-h17" / "salt2_template_0.dat"
    data = SEDTemplate.from_file(filename)
    assert len(data.times) == 26
    assert len(data.wavelengths) == 401

    with pytest.raises(FileNotFoundError):
        SEDTemplate.from_file(test_data_dir / "nonexistent-file.dat")


def test_create_sed_template_model() -> None:
    """Test that we can create an SEDTemplateModel object."""
    data = np.array(
        [
            [0.0, 1000.0, 5.0],
            [0.0, 2000.0, 15.0],
            [0.0, 3000.0, 5.0],
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [1.0, 3000.0, 5.0],
            [2.0, 1000.0, 15.0],
            [2.0, 2000.0, 25.0],
            [2.0, 3000.0, 5.0],
            [3.0, 1000.0, 10.0],
            [3.0, 2000.0, 15.0],
            [3.0, 3000.0, 5.0],
        ]
    )
    model = SEDTemplateModel(data, sed_data_t0=0.0, interpolation_type="linear", periodic=False, t0=0.0)
    assert len(model.times) == 4
    assert len(model.wavelengths) == 3
    assert model.minwave() == 1000.0
    assert model.maxwave() == 3000.0
    assert model.minphase() == 0.0
    assert model.maxphase() == 3.0

    # Evaluate the model at some times and wavelengths.
    eval_times = np.array([1.5, 2.5, 3.5])
    eval_waves = np.array([1000.0, 2000.0, 2500.0])
    state = model.sample_parameters(num_samples=1)

    # We should get a warning, because the last point is outside the range of the data.
    with pytest.warns(UserWarning):
        sed_values = model.evaluate_sed(eval_times, eval_waves, graph_state=state)
    expected_values = np.array(
        [
            [12.5, 22.5, 13.75],
            [12.5, 20.0, 12.5],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.allclose(sed_values, expected_values)

    # We fail is we provide the data in numpy array form without sed_data_t0.
    with pytest.raises(ValueError):
        _ = SEDTemplateModel(data, interpolation_type="linear", periodic=False, t0=0.0)

    # Set a non-zero t0. An evaluation time of 2.0 now corresponds to phase 0.0 in the
    # curve. We should get a warning, because the first and last points are outside the
    # range of the data.
    model2 = SEDTemplateModel(data, sed_data_t0=0.0, interpolation_type="linear", periodic=False, t0=2.0)
    state2 = model2.sample_parameters(num_samples=1)
    eval_times = np.array([1.5, 2.5, 3.5, 5.5])
    with pytest.warns(UserWarning):
        sed_values2 = model2.evaluate_sed(eval_times, eval_waves, graph_state=state2)
    expected_values2 = np.array(
        [
            [0.0, 0.0, 0.0],
            [7.5, 17.5, 11.25],
            [12.5, 22.5, 13.75],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.allclose(sed_values2, expected_values2)

    # Test that if we create a model with a baseline, the time bounds are None.
    baseline = np.array([1.0, 2.0, 3.0])
    model3 = SEDTemplateModel(
        data,
        sed_data_t0=0.0,
        interpolation_type="linear",
        periodic=False,
        t0=0.0,
        baseline=baseline,
    )
    assert model3.minphase() is None
    assert model3.maxphase() is None


def test_create_sed_template_model_from_grid() -> None:
    """Test that we can create an SEDTemplateModel object from grid data."""
    times = np.array([0.0, 1.0, 2.0, 3.0])
    wavelengths = np.array([1000.0, 2000.0, 3000.0])
    sed_values = np.array(
        [
            [5.0, 15.0, 5.0],
            [10.0, 20.0, 5.0],
            [15.0, 25.0, 5.0],
            [10.0, 15.0, 5.0],
        ]
    )
    model = SEDTemplateModel(
        sed_values,
        times=times,
        wavelengths=wavelengths,
        sed_data_t0=0.0,
        interpolation_type="linear",
        periodic=False,
        t0=0.0,
    )
    assert len(model.times) == 4
    assert len(model.wavelengths) == 3
    assert model.minwave() == 1000.0
    assert model.maxwave() == 3000.0
    assert model.minphase() == 0.0
    assert model.maxphase() == 3.0

    # Evaluate the model at some times and wavelengths.
    eval_times = np.array([1.5, 2.5, 3.5])
    eval_waves = np.array([1000.0, 2000.0, 2500.0])
    state = model.sample_parameters(num_samples=1)

    # We should get a warning, because the last point is outside the range of the data.
    with pytest.warns(UserWarning):
        sed_values = model.evaluate_sed(eval_times, eval_waves, graph_state=state)
    expected_values = np.array(
        [
            [12.5, 22.5, 13.75],
            [12.5, 20.0, 12.5],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.allclose(sed_values, expected_values)


def test_create_sed_template_model_from_template() -> None:
    """Test that we can create an SEDTemplateModel from an SEDTemplate."""
    data = np.array(
        [
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [2.0, 1000.0, 15.0],
            [2.0, 2000.0, 25.0],
            [3.0, 1000.0, 10.0],
            [3.0, 2000.0, 20.0],
        ]
    )
    data_obj = SEDTemplate(data, interpolation_type="linear", periodic=True)
    model = SEDTemplateModel(data_obj, t0=0.0)
    assert len(model.times) == 3
    assert len(model.wavelengths) == 2
    assert model.template.is_periodic
    assert model.template.period == 2.0
    assert model.minwave() == 1000.0
    assert model.maxwave() == 2000.0
    assert model.minphase() is None
    assert model.maxphase() is None


def test_sed_model_data_from_file(test_data_dir):
    """Test that we can create a SEDTemplateModel from a file."""
    filename = test_data_dir / "truncated-salt2-h17" / "salt2_template_0.dat"
    model = SEDTemplateModel.from_file(filename, t0=0.0)
    assert len(model.template.times) == 26
    assert len(model.template.wavelengths) == 401

    # We fail if we don't have t0.
    with pytest.raises(ValueError):
        _ = SEDTemplateModel.from_file(filename)


def test_basic_sed_template_plotting() -> None:
    """Test very basic plotting functionality of SEDTemplate and SEDTemplateModel."""
    data = np.array(
        [
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [1.0, 3000.0, 30.0],
            [2.0, 1000.0, 40.0],
            [2.0, 2000.0, 50.0],
            [2.0, 3000.0, 60.0],
        ]
    )
    template = SEDTemplate(data, sed_data_t0=1.0)

    # Plot with and without t0 specified.
    template.plot()
    template.plot(t0=1.0)

    # Create a SEDTemplateModel from the template and plot it with and without
    # the GraphState specified.
    model = SEDTemplateModel(template, t0=1.0)
    model.plot()
    model.plot(graph_state=model.sample_parameters())

    # We raise an error if we try to plot a SEDTemplateModel with multiple samples
    #  in the graph state.
    multi_sample_state = model.sample_parameters(num_samples=2)
    with pytest.raises(ValueError):
        model.plot(graph_state=multi_sample_state)

    # Close all the open figures.
    matplotlib.pyplot.close("all")


def test_create_multi_sed_template_model() -> None:
    """Test that we can create a MultiSEDTemplateModel object."""
    data1 = np.array(
        [
            [0.0, 1000.0, 5.0],
            [0.0, 2000.0, 15.0],
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
        ]
    )
    lc1 = SEDTemplate(data1, interpolation_type="linear", periodic=False)

    data2 = np.array(
        [
            [0.0, 1000.0, 20.0],
            [0.0, 2000.0, 30.0],
            [1.0, 1000.0, 25.0],
            [1.0, 2000.0, 35.0],
        ]
    )
    lc2 = SEDTemplate(data2, interpolation_type="linear", periodic=False)
    model = MultiSEDTemplateModel(
        [lc1, lc2],
        weights=[0.25, 0.75],
        t0=0.0,
        node_label="model",
    )
    assert len(model) == 2

    # Evaluate the model at some times and wavelengths.
    eval_times = np.array([0.5])
    eval_waves = np.array([1000.0])

    rng = np.random.default_rng(12345)
    state = model.sample_parameters(num_samples=10_000, rng_info=rng)
    sed_values = model.evaluate_sed(eval_times, eval_waves, graph_state=state)
    chose_first = state["model"]["selected_template"] == 0
    assert 0.15 < np.count_nonzero(chose_first) / 10000.0 < 0.35  # Check weights are roughly correct.
    assert np.allclose(sed_values[chose_first, 0, 0], 7.5)
    assert np.allclose(sed_values[~chose_first, 0, 0], 22.5)

    # If we use the same seed, we get the same templates.
    model2 = MultiSEDTemplateModel(
        [lc1, lc2],
        weights=[0.25, 0.75],
        t0=0.0,
        node_label="model2",
    )
    rng2 = np.random.default_rng(12345)
    state2 = model2.sample_parameters(num_samples=10_000, rng_info=rng2)
    assert np.all(state["model"]["selected_template"] == state2["model2"]["selected_template"])

    # If we use a different seed, we select different templates.
    model3 = MultiSEDTemplateModel(
        [lc1, lc2],
        weights=[0.25, 0.75],
        t0=0.0,
        node_label="model3",
    )
    rng3 = np.random.default_rng(123456)
    state3 = model3.sample_parameters(num_samples=10_000, rng_info=rng3)
    assert not np.all(state["model"]["selected_template"] == state3["model3"]["selected_template"])


def test_create_multi_sed_template_model_bounds() -> None:
    """Test that we can create a MultiSEDTemplateModel object from templates
    with different time and wavelength bounds."""
    data1 = np.array(
        [
            [0.0, 1000.0, 5.0],
            [0.0, 2000.0, 15.0],
            [1.0, 1000.0, 10.0],
            [1.0, 2000.0, 20.0],
            [2.0, 1000.0, 10.0],
            [2.0, 2000.0, 20.0],
        ]
    )
    lc1 = SEDTemplate(data1, interpolation_type="linear", periodic=False)

    data2 = np.array(
        [
            [0.0, 3000.0, 20.0],
            [0.0, 4000.0, 30.0],
            [1.0, 3000.0, 25.0],
            [1.0, 4000.0, 35.0],
        ]
    )
    lc2 = SEDTemplate(data2, interpolation_type="linear", periodic=False)
    model = MultiSEDTemplateModel([lc1, lc2], t0=0.0, node_label="model")
    state = model.sample_parameters(num_samples=1)

    # Overwrite the sampled template selection to test the bounds.
    state["model"]["selected_template"] = 0
    assert model.minphase(graph_state=state) == 0.0
    assert model.maxphase(graph_state=state) == 2.0
    assert model.minwave(graph_state=state) == 1000.0
    assert model.maxwave(graph_state=state) == 2000.0

    state["model"]["selected_template"] = 1
    assert model.minphase(graph_state=state) == 0.0
    assert model.maxphase(graph_state=state) == 1.0
    assert model.minwave(graph_state=state) == 3000.0
    assert model.maxwave(graph_state=state) == 4000.0

    # We fail with no state.
    with pytest.raises(ValueError):
        _ = model.minphase()
    with pytest.raises(ValueError):
        _ = model.maxphase()
    with pytest.raises(ValueError):
        _ = model.minwave()
    with pytest.raises(ValueError):
        _ = model.maxwave()

    # We fail when we have more than one sample.
    states = model.sample_parameters(num_samples=10)
    with pytest.raises(ValueError):
        _ = model.minphase(graph_state=states)
    with pytest.raises(ValueError):
        _ = model.maxphase(graph_state=states)
    with pytest.raises(ValueError):
        _ = model.minwave(graph_state=states)
    with pytest.raises(ValueError):
        _ = model.maxwave(graph_state=states)


def test_simsed_model_compute_sed(test_data_dir) -> None:
    """Test that we can load and compute SEDs from a SIMSEDModel."""
    model = SIMSEDModel.from_dir(
        test_data_dir / "fake_simsed",
        t0=0.0,
        distance=10.0,
        node_label="model",
    )
    assert len(model) == 2
    assert model.flux_scale == 2.0

    # Compute the SLSN SED at a specific time and wavelength.
    rng1 = np.random.default_rng(54321)
    times = np.array([0.0, 1.0, 2.0])
    wavelengths = np.array([4500.0, 5000.0])
    sed_values = model.evaluate_sed(times, wavelengths, rng_info=rng1)
    assert sed_values.shape == (3, 2)
    assert np.all(sed_values > 0.0)

    # If we use the same seed, we should get the same samples.
    model2 = SIMSEDModel.from_dir(
        test_data_dir / "fake_simsed",
        t0=0.0,
        distance=10.0,
        node_label="model",
    )
    rng2 = np.random.default_rng(54321)
    sed_values2 = model2.evaluate_sed(times, wavelengths, rng_info=rng2)
    assert np.allclose(sed_values, sed_values2)

    # Confirm that we have noted the data in the citations registry.
    citations = find_in_citations("SIMSED Data")
    assert len(citations) == 1
    assert str(test_data_dir / "fake_simsed") in citations[0]

    # We fail if we try to load a SIMSEDModel without a valid distance.
    with pytest.raises(ValueError):
        SIMSEDModel.from_dir(test_data_dir / "fake_simsed", t0=0.0, distance=None, node_label="model")


def test_slsn_simsed_model(test_data_dir) -> None:
    """Test that we can compute the fluxes from a fake SLSN SIMSEDModel."""
    # Use fake data that sits around the peak of the SLSN lightcurve defined in
    # SIMSED.SLSN-I-MOSFIT/slsn0.dat.gz from https://zenodo.org/records/2612896
    # and use a similar flux_scale as given in SIMSED.SLSN-I-MOSFIT/SED.INFO to give
    # reasonable fluxes.
    data = np.array(
        [
            [0.0, 1000.0, 5.0e41],
            [0.0, 2000.0, 5.0e41],
            [1.0, 1000.0, 5.0e41],
            [1.0, 2000.0, 5.0e41],
            [2.0, 1000.0, 5.0e41],
            [3.0, 1000.0, 5.0e41],
            [2.0, 2000.0, 5.0e41],
            [3.0, 2000.0, 5.0e41],
        ]
    )
    template = SEDTemplate(data, interpolation_type="linear", periodic=False)
    model = SIMSEDModel([template], flux_scale=8.4e-41, t0=0.0, distance=10.0)
    assert len(model) == 1
    assert model.flux_scale == 8.4e-41

    # Compute the SLSN SED at a specific time and wavelength.
    times = np.array([0.5, 1.0])
    wavelengths = np.array([1200.0])
    sed_values = model.evaluate_sed(times, wavelengths)
    assert sed_values.shape == (2, 1)
    assert np.all(sed_values > 0.0)

    # We know that the expected magntiudes for a SLSN at 10 pc will be around -22.
    mag_vals = flux2mag(sed_values.flatten())
    assert np.all((mag_vals > -23.0) & (mag_vals < -21.0))
