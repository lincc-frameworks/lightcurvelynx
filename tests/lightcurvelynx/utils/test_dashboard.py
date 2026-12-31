import numpy as np
import pandas as pd
import pytest
import sncosmo
from astropy import units as u

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.obstable.lsst_obstable import LSSTObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils import dashboard
from lightcurvelynx.utils.results_builder import SimulationResultBuilder

widgets = pytest.importorskip("ipywidgets")
pytest.importorskip("IPython")


def test_extract_meta_data():
    """Test that we can extract the metadata for a given position."""
    # Create fake results data (using SimulationResultBuilder)
    num_rows = 3
    ra = np.array([0.0, 30.0, 60.0])
    dec = np.array([-30.0, 0.0, 30.0])
    t0 = 10.0 * np.arange(num_rows).astype(float)
    redshift = 0.01 * np.arange(num_rows).astype(float)
    builder = SimulationResultBuilder(ra, dec, t0, redshift)

    mjds = [[0.0, 1.0, 2.0], [1.0], [2.0, 3.0]]
    filters = [["g", "r", "i"], ["g"], ["g", "r"]]
    fluxes = [[1.0, 100.0, 1.0], [1.0], [1.0, 2.0]]
    is_saturated = [[False, True, False], [False], [False, False]]

    # Add object 0 with three observations.
    for i in range(num_rows):
        builder.start_new_object(i)
        builder.add_light_curve_observations(
            mjd=mjds[i],
            filter=filters[i],
            flux=fluxes[i],
            fluxerr=[0.1] * len(fluxes[i]),
            flux_perfect=fluxes[i],
            survey_idx=[1] * len(fluxes[i]),
            obs_idx=list(range(len(fluxes[i]))),
            is_saturated=is_saturated[i],
        )

        # Two spectra for object 2.
        if i == 2:
            builder.add_spectra_observations(
                mjd=0.0,
                waves=[4000.0, 5000.0, 6000.0],
                measured_flux=[1.0, 1.0, 1.0],
                measured_flux_perfect=[1.0, 1.0, 1.0],
                measured_flux_error=[0.1, 0.1, 0.1],
                instrument="inst1",
            )
            builder.add_spectra_observations(
                mjd=10.0,
                waves=[4000.0, 5000.0, 6000.0],
                measured_flux=[1.0, 1.0, 1.0],
                measured_flux_perfect=[1.0, 1.0, 1.0],
                measured_flux_error=[0.1, 0.1, 0.1],
                instrument="inst1",
            )

        builder.append_current_object()

    # Build extract the results from the builder and add fake parameters.
    results = builder.build_results()
    results["params"] = [
        {"node.param1": "value1.1", "node.param2": "value2.1"},
        {"node.param1": "value1.2"},
        {"node.param2": "value3.1"},
    ]

    # Extract the metadata for each object and test that it is as expected.
    for i in range(3):
        meta = dashboard._extract_meta_data(results, i, custom_params=["node.param1", "node.param2"])

        # Get a dictionary of key, value for each row.
        meta_dict = {row["Attribute"]: row["Value"] for _, row in meta.iterrows()}

        num_spectra_expected = 2 if i == 2 else 0
        assert meta_dict["id"] == i
        assert meta_dict["ra"] == ra[i]
        assert meta_dict["dec"] == dec[i]
        assert meta_dict["t0"] == t0[i]
        assert meta_dict["z"] == redshift[i]
        assert meta_dict["Num. Saturated"] == sum(is_saturated[i])
        assert meta_dict["nobs"] == len(mjds[i]) + num_spectra_expected
        assert meta_dict["First Obs. (MJD)"] == mjds[i][0]
        assert meta_dict["Last Obs. (MJD)"] == mjds[i][-1]
        assert meta_dict["Num. Spectra"] == num_spectra_expected
        assert meta_dict["node.param1"] == results["params"][i].get("node.param1", "Not Found")
        assert meta_dict["node.param2"] == results["params"][i].get("node.param2", "Not Found")


def test_sky_figure_ra_orientation():
    """Test that RA increases from right to left on the Mollweide projection."""
    pytest.importorskip("plotly.graph_objects")
    results = pd.DataFrame({"ra": [0.0, 90.0, 180.0, 270.0, 360.0, -90.0], "dec": [0.0] * 6})

    fig = dashboard._sky_figure(results, 1)

    assert list(fig.data[0].lon) == [-180, -90, 0, 90, 180]
    assert list(fig.data[0].text) == ["180°", "90°", "RA 0°", "270°", "180°"]
    selected = fig.data[-1]
    np.testing.assert_array_equal(selected.lon, [-90.0])
    np.testing.assert_array_equal(selected.customdata, [[90.0, 1]])
    assert "%{customdata[0]}" in selected.hovertemplate
    assert "Result: %{customdata[1]}" in selected.hovertemplate
    others = fig.data[-2]
    np.testing.assert_array_equal(others.lon, [0.0, -180.0, 90.0, 0.0, 90.0])
    np.testing.assert_array_equal(
        others.customdata, [[0.0, 0], [180.0, 2], [270.0, 3], [360.0, 4], [-90.0, 5]]
    )
    assert "%{customdata[0]}" in others.hovertemplate
    assert "Result: %{customdata[1]}" in others.hovertemplate


@pytest.mark.parametrize("with_model", [False, True])
def test_dashboard_basic(monkeypatch, with_model, test_data_dir):
    """Display simulated two-survey light curves with and without a model overlay."""
    plotly = pytest.importorskip("plotly.graph_objects")
    times = np.arange(3) + 60676.0
    lsst1 = LSSTObsTable(
        {
            "expMidptMJD": times,
            "ra": [150.0] * 3,
            "dec": [-30.0] * 3,
            "band": ["g"] * 3,
            "expTime": [30.0] * 3,
            "pixelScale": [0.2] * 3,
            "seeing": [0.86] * 3,
            "skyBg": [1425.0] * 3,
            "zeroPoint": [30.0] * 3,
        }
    )
    lsst2 = LSSTObsTable(
        {
            "expMidptMJD": times,
            "ra": [150.0] * 3,
            "dec": [-30.0] * 3,
            "band": ["g"] * 3,
            "expTime": [0.005] * 3,
            "zeroPoint": [20.0] * 3,
            "skyBg": [1.0] * 3,
            "seeing": [2.3] * 3,
        }
    )

    # Use the pre-downloaded passbands so we don't need to download them during the test.
    passbands = PassbandGroup.from_preset("LSST", table_dir=test_data_dir / "passbands", filters=["g"])
    surveys = [
        SurveyInfo(obstable=lsst1, passbands=passbands, survey_name="LSST"),
        SurveyInfo(obstable=lsst2, passbands=passbands, survey_name="LSST"),
    ]

    # Use an in-memory sncosmo source instead of downloading SALT2 data.
    source = sncosmo.TimeSeriesSource(
        phase=np.linspace(-30.0, 60.0, 8),
        wave=np.linspace(2000.0, 12000.0, 24),
        flux=np.full((8, 24), 1e-14),
    )
    model = SncosmoWrapperModel(
        source,
        amplitude=NumpyRandomFunc("uniform", low=0.8, high=1.2),
        t0=60676.0,
        ra=NumpyRandomFunc("uniform", low=149.99, high=150.01),
        dec=-30.0,
        redshift=0.05,
        node_label="source",
    )
    results = simulate_lightcurves(model, 2, surveys, rng=np.random.default_rng(42), progress_bar=False)
    assert len(results) == 2
    assert set(results["lightcurve"].iloc[0]["survey_idx"]) == {0, 1}

    displayed = []
    monkeypatch.setattr(dashboard, "display", displayed.append)
    monkeypatch.setattr(plotly.Figure, "show", lambda fig: displayed.append(fig))
    widget = dashboard.results_explorer_dashboard(
        results, model=model if with_model else None, survey_info=surveys
    )
    assert isinstance(widget, widgets.VBox)
    assert widget.children[0].description == "Result (0 - 1):"
    left_children = widget.children[1].children[0].children
    assert isinstance(left_children[1], widgets.Output)
    assert left_children[2].description == "Hide Internal Nodes"
    assert isinstance(left_children[3], widgets.Output)

    figures = [item for item in displayed if isinstance(item, plotly.Figure)]
    assert len(figures) == 2
    sky, lightcurve = figures
    assert sky.layout.height == 160
    assert sky.layout.margin.t == 5
    assert sky.layout.geo.projection.type == "mollweide"
    assert len(sky.data) == 4
    assert list(sky.data[-2].customdata[0]) == [results["ra"].iloc[1], 1]
    assert list(sky.data[-1].customdata[0]) == [results["ra"].iloc[0], 0]
    assert lightcurve.layout.yaxis.domain[0] > lightcurve.layout.yaxis2.domain[1]
    assert any(trace.name.startswith("Model ") for trace in lightcurve.data) == with_model

    widget.children[0].value = 1
    sky = [item for item in displayed if isinstance(item, plotly.Figure)][-2]
    assert list(sky.data[-2].customdata[0]) == [results["ra"].iloc[0], 0]
    assert list(sky.data[-1].customdata[0]) == [results["ra"].iloc[1], 1]

    if with_model:
        simulated_states = []
        simulated_results = []
        real_simulate = dashboard.simulate_lightcurves

        def capture_simulation(*args, **kwargs):
            simulated_states.append(kwargs["graph_state"])
            result = real_simulate(*args, **kwargs)
            simulated_results.append(result)
            return result

        monkeypatch.setattr(dashboard, "simulate_lightcurves", capture_simulation)
        explorer = dashboard.parameter_explorer_dashboard(model, surveys)
        left, right = explorer.children[0].children
        assert isinstance(right.children[0], widgets.Output)
        source_fields = next(node for node in left.children[3:] if "source" in node.children[0].value)
        amplitude = next(field for field in source_fields.children[1:] if field.description == "amplitude")
        amplitude.value = "2.0"
        left.children[1].children[0].click()
        assert len(simulated_states) == 2
        assert model.get_param(simulated_states[-1], "amplitude") == 2.0
        initial_amplitude = model.get_param(simulated_states[0], "amplitude")
        initial_flux = simulated_results[0]["lightcurve"].iloc[0]["flux_perfect"].to_numpy()
        updated_flux = simulated_results[1]["lightcurve"].iloc[0]["flux_perfect"].to_numpy()
        np.testing.assert_allclose(updated_flux, initial_flux * (2.0 / initial_amplitude))
        assert isinstance(displayed[-1], plotly.Figure)
        assert len(displayed[-1].data) > 0


def test_parameter_explorer_edits_and_dependencies(monkeypatch):
    """Keep edits through filtering and recompute dependent graph values on Apply."""
    upstream = FunctionNode(lambda value: value * 2, value=2.0, node_label="_internal")
    model = FunctionNode(
        lambda value, other, array, quantity, items, mapping, pair, optional: value + other,
        value=upstream,
        other=7.0,
        array=np.array([1.0, 2.0]),
        quantity=1 * u.m,
        items=[1, 2],
        mapping={"a": 1},
        pair=(1, 2),
        optional=None,
        node_label="visible",
    )
    states = []

    def simulate(model, num_samples, survey_info, *, graph_state, progress_bar):
        states.append(graph_state)
        return pd.DataFrame({"lightcurve": [None]})

    monkeypatch.setattr(dashboard, "simulate_lightcurves", simulate)
    monkeypatch.setattr(dashboard, "display", lambda value: None)
    explorer = dashboard.parameter_explorer_dashboard(model, object())
    left = explorer.children[0].children[0]
    checkbox, buttons, status = left.children[:3]
    apply_button = buttons.children[0]
    nodes = {node.children[0].value: node for node in left.children[3:]}
    internal = nodes["<b>_internal</b>"]
    visible = nodes["<b>visible</b>"]
    fields = {field.description: field for field in internal.children[1:]}
    downstream = {field.description: field for field in visible.children[1:]}
    assert internal.layout.display == "none"
    assert fields["value"].value == "2.0"
    assert downstream["value"].value == "4.0"
    assert downstream["quantity"].disabled
    assert downstream["array"].value == str(np.array([1.0, 2.0]))
    for name in ("array", "items", "mapping", "pair"):
        assert downstream[name].disabled

    checkbox.value = False
    fields["value"].value = "3.0"
    checkbox.value = True
    assert internal.layout.display == "none"
    apply_button.click()
    assert states[-1]["_internal"]["value"] == 3.0
    assert states[-1]["_internal"]["function_node_result"] == 6.0
    assert states[-1]["visible"]["value"] == 6.0
    assert states[-1]["visible"]["other"] == 7.0
    np.testing.assert_array_equal(states[-1]["visible"]["array"], [1.0, 2.0])
    assert states[-1]["visible"]["items"] == [1, 2]
    assert states[-1]["visible"]["mapping"] == {"a": 1}
    assert states[-1]["visible"]["pair"] == (1, 2)
    assert states[-1]["visible"]["quantity"] == 1 * u.m
    assert downstream["function_node_result"].value == "13.0"

    fields["value"].value = "not a number"
    apply_button.click()
    assert len(states) == 2
    assert "_internal.value" in status.value

    fields["value"].value = "3.0"
    downstream["optional"].value = "[1, 2]"
    apply_button.click()
    assert len(states) == 2
    assert "visible.optional" in status.value


@pytest.mark.parametrize("empty_on_initial", [True, False])
def test_parameter_explorer_empty_results(monkeypatch, empty_on_initial):
    """Show the no-observations message for empty initial or updated results."""
    model = FunctionNode(lambda value: value, value=1, node_label="source")
    empty = pd.DataFrame()
    no_observations = pd.DataFrame({"lightcurve": [None]})
    results = iter([empty, no_observations] if empty_on_initial else [no_observations, empty])
    displayed = []
    monkeypatch.setattr(dashboard, "simulate_lightcurves", lambda *args, **kwargs: next(results))
    monkeypatch.setattr(dashboard, "display", displayed.append)

    explorer = dashboard.parameter_explorer_dashboard(model, object())
    explorer.children[0].children[0].children[1].children[0].click()

    assert len(displayed) == 2
    assert all(isinstance(item, widgets.HTML) for item in displayed)
    assert all(item.value == "No survey observations for this object." for item in displayed)


def test_parameter_explorer_updates_read_only_state(monkeypatch):
    """Recomputed values can switch between editable and read-only types."""
    model = FunctionNode(lambda value: [value] if value > 1 else value, value=1, node_label="source")
    monkeypatch.setattr(
        dashboard,
        "simulate_lightcurves",
        lambda *args, **kwargs: pd.DataFrame({"lightcurve": [None]}),
    )
    monkeypatch.setattr(dashboard, "display", lambda value: None)
    explorer = dashboard.parameter_explorer_dashboard(model, object())
    left = explorer.children[0].children[0]
    fields = {field.description: field for field in left.children[3].children[1:]}
    fields["value"].value = "2"
    left.children[1].children[0].click()
    assert fields["function_node_result"].disabled
    assert fields["function_node_result"].value == "[2]"
    fields["value"].value = "1"
    left.children[1].children[0].click()
    assert not fields["function_node_result"].disabled
    assert fields["function_node_result"].value == "1"


def test_parameter_explorer_reset_resamples(monkeypatch):
    """Reset discards edits, resamples the graph, and refreshes the plot."""
    values = iter([1.0, 2.0, 3.0])
    upstream = FunctionNode(lambda: next(values), node_label="_internal")
    model = FunctionNode(lambda value: value * 2, value=upstream, node_label="source")
    states = []

    def simulate(model, num_samples, survey_info, *, graph_state, progress_bar):
        states.append(graph_state)
        return pd.DataFrame({"lightcurve": [None]})

    monkeypatch.setattr(dashboard, "simulate_lightcurves", simulate)
    monkeypatch.setattr(dashboard, "display", lambda value: None)
    explorer = dashboard.parameter_explorer_dashboard(model, object())
    left = explorer.children[0].children[0]
    hide_internal, buttons, status = left.children[:3]
    apply_button, reset_button = buttons.children
    assert (apply_button.description, reset_button.description) == ("Apply", "Reset")
    nodes = {node.children[0].value: node for node in left.children[3:]}
    hidden = nodes["<b>_internal</b>"]
    internal_field = hidden.children[1]
    fields = {field.description: field for field in nodes["<b>source</b>"].children[1:]}

    fields["value"].value = "10"
    apply_button.click()
    assert states[-1]["source"]["function_node_result"] == 20.0
    fields["value"].value = "invalid"
    apply_button.click()
    assert status.value
    internal_field.value = "99"
    reset_button.click()

    assert len(states) == 3
    assert states[-1]["_internal"]["function_node_result"] == 3.0
    assert states[-1]["source"]["value"] == 3.0
    assert states[-1]["source"]["function_node_result"] == 6.0
    assert fields["value"].value == "3.0"
    assert fields["function_node_result"].value == "6.0"
    assert internal_field.value == "3.0"
    assert not status.value
    assert hide_internal.value and hidden.layout.display == "none"

    apply_button.click()
    assert len(states) == 4
    assert states[-1] is states[-2]


def test_spatial_dashboard_basic(monkeypatch):
    """Display a basic set of spatial dashboard results."""
    plotly = pytest.importorskip("plotly.graph_objects")

    displayed = []
    monkeypatch.setattr(dashboard, "display", displayed.append)
    monkeypatch.setattr(plotly.Figure, "show", lambda fig: displayed.append(fig))

    # Create fake results data (using SimulationResultBuilder)
    num_rows = 10
    ra = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0])
    dec = np.array([-30.0, 0.0, 30.0, -30.0, 0.0, 30.0, -30.0, 0.0, 30.0, -30.0])
    t0 = 10.0 * np.arange(num_rows).astype(float)
    redshift = 0.01 * np.arange(num_rows).astype(float)
    builder = SimulationResultBuilder(ra, dec, t0, redshift)

    # Add each object.
    for i in range(num_rows):
        builder.start_new_object(i)
        builder.add_light_curve_observations(
            mjd=[0.0, 1.0, 2.0],
            filter=["g", "g", "g"],
            flux=[1.0, 1.0, 1.0],
            fluxerr=[0.1, 0.1, 0.1],
            flux_perfect=[1.0, 1.0, 1.0],
            survey_idx=[1, 1, 1],
            obs_idx=[0, 1, 2],
            is_saturated=[False, False, False],
        )
        builder.append_current_object()

    results = builder.build_results()
    widget = dashboard.spatial_explorer_dashboard(results)
    assert isinstance(widget, widgets.VBox)
    assert widget.children[0].max == num_rows - 1
    metadata, sky = displayed
    assert metadata.set_index("Attribute").loc["ra", "Value"] == ra[0]
    assert len(sky.data[-2].lon) == num_rows - 1
    assert list(sky.data[-1].customdata[0]) == [ra[0], 0]

    widget.children[0].value = 1
    metadata, sky = displayed[-2:]
    assert metadata.set_index("Attribute").loc["ra", "Value"] == ra[1]
    assert list(sky.data[-1].customdata[0]) == [ra[1], 1]
