from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import sncosmo

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.graph_state import DependencyGraph
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.obstable.lsst_obstable import LSSTObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils import dashboard
from lightcurvelynx.utils.results_builder import SimulationResultBuilder

widgets = pytest.importorskip("ipywidgets")
pytest.importorskip("IPython")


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


def test_parameter_dashboard(monkeypatch, capsys):
    """Update summaries and plots as parameter selections change."""
    plotly = pytest.importorskip("plotly.graph_objects")
    displayed = []
    cleared = []
    clear_output = widgets.Output.clear_output

    def track_clear(output, *args, **kwargs):
        cleared.append(output)
        clear_output(output, *args, **kwargs)

    monkeypatch.setattr(dashboard, "display", displayed.append)
    monkeypatch.setattr(widgets.Output, "clear_output", track_clear)
    results = pd.DataFrame(
        {
            "params": [
                {
                    "source.x": x,
                    "source.y": y,
                    "source.vector": [x, y],
                    "_private.value": x,
                    "myNumpyRandomFunc.value": y,
                }
                for x, y in [(1.0, 3.0), (2.0, 4.0)]
            ]
        }
    )

    widget = dashboard.parameter_explorer_dashboard(results)
    instructions, _, node_row, parameter_row, scatter_row, summary_row, plot_row, graph_section = (
        widget.children
    )
    assert isinstance(instructions, widgets.HTML)
    assert "Select a node and parameter" in instructions.value
    node1, node2 = [column.children[0] for column in node_row.children]
    param1, param2 = [column.children[0] for column in parameter_row.children]
    summary1, summary2 = [column.children[0] for column in summary_row.children]
    output1, output2 = [column.children[0] for column in plot_row.children]
    scatter = scatter_row.children[1].children[0]
    slider = graph_section.children[1]
    assert slider.disabled
    assert "Provide a model to display parameter dependencies." in capsys.readouterr().out
    options1, options2 = node1.options, node2.options
    assert {value for value in options1} == {"source", "_private", "myNumpyRandomFunc"}
    assert node2.value is None
    assert options2 == ("-None-",) + tuple(options1)
    assert not node2.disabled and param2.disabled and scatter.disabled
    node1.value = "source"
    param1.value = "x"

    # When the first node and parameter are selected, the stats should be displayed.
    # But the second node has not been selected yet, so its stats are not.
    fig = displayed[-1]
    assert isinstance(fig.data[0], plotly.Histogram)
    assert list(fig.data[0].x) == [1.0, 2.0]
    assert fig.layout.xaxis.title.text == "source.x"
    for row in (
        "<th>Min</th><td>1.0</td>",
        "<th>Max</th><td>2.0</td>",
        "<th>Mean</th><td>1.5</td>",
        "<th>Median</th><td>1.5</td>",
    ):
        assert row in summary1.value
    assert summary2.value == ""

    # Check that the 2-D histogram is displayed after selecting the second node.
    before = len(displayed)
    node2.value = "source"
    assert len(displayed) == before + 2
    assert isinstance(displayed[-1].data[0], plotly.Histogram2d)
    assert not param2.disabled and not scatter.disabled
    param2.value = "y"
    fig = displayed[-1]
    assert isinstance(fig.data[0], plotly.Histogram2d)
    assert list(fig.data[0].x) == [1.0, 2.0]
    assert list(fig.data[0].y) == [3.0, 4.0]
    assert fig.layout.yaxis.title.text == "source.y"
    assert "<th>Mean</th><td>3.5</td>" in summary2.value

    # Change to scatter plot and back to 2-D histogram.
    scatter.value = True
    assert isinstance(displayed[-1].data[0], plotly.Scatter)
    assert displayed[-1].data[0].mode == "markers"
    scatter.value = False
    assert isinstance(displayed[-1].data[0], plotly.Histogram2d)

    # Switch the first parameter to "y" and check that the histogram updates.
    param1.value = "y"
    assert list(displayed[-1].data[0].x) == [3.0, 4.0]
    param1.value = "x"

    # Select a non-scalar parameter for the second node and check that an
    # error is displayed.
    before = len(displayed)
    param2.value = "vector"
    assert len(displayed) == before + 1
    assert "Cannot plot source.vector" in capsys.readouterr().out
    assert "Statistics require scalar values." in summary2.value
    param2.value = "y"


def test_parameter_dashboard_dependency_depth(monkeypatch):
    """Filter the first parameter's incoming graph by the selected depth."""
    plotly = pytest.importorskip("plotly.graph_objects")
    displayed = []
    monkeypatch.setattr(dashboard, "display", displayed.append)

    # Create a fake dependency graph with some upstream and downstream parameters.
    graph = DependencyGraph()
    for name in ("upstream.root", "upstream.middle", "source.x", "source.y", "downstream.value"):
        graph.add_parameter(name)
    graph.add_edge("upstream.root", "upstream.middle")
    graph.add_edge("upstream.middle", "source.x")
    graph.add_edge("source.x", "downstream.value")
    model = SimpleNamespace(build_dependency_graph=lambda: graph)
    results = pd.DataFrame(
        {"params": [{"source.x": 1.0, "source.y": 3.0}, {"source.x": 2.0, "source.y": 4.0}]}
    )

    widget = dashboard.parameter_explorer_dashboard(results, model=model)
    node1 = widget.children[2].children[0].children[0]
    param1 = widget.children[3].children[0].children[0]
    node2 = widget.children[2].children[1].children[0]
    slider = widget.children[-1].children[1]
    node1.value = "source"
    param1.value = "x"

    def graph_figure():
        """Return the most recent dependency graph figure."""
        return next(
            fig
            for fig in reversed(displayed)
            if isinstance(fig.data[0], plotly.Scatter) and fig.data[0].mode == "markers+text"
        )

    # The slider should be set for the maximum depth of the dependency graph for the
    # selected parameter (source.x). It should only have the upstream nodes visible.
    assert (slider.min, slider.max, slider.value, slider.disabled) == (0, 2, 2, False)
    fig = graph_figure()
    assert dict(zip(fig.data[0].text, fig.data[0].x, strict=True)) == {
        "upstream.root": 0,
        "upstream.middle": 1,
        "source.x": 2,
    }
    assert {(arrow.ax, arrow.x) for arrow in fig.layout.annotations} == {(0, 1), (1, 2)}

    # If we change the depth, we should no longer see the upstream.root node.
    slider.value = 1
    fig = graph_figure()
    assert dict(zip(fig.data[0].text, fig.data[0].x, strict=True)) == {
        "upstream.middle": 0,
        "source.x": 1,
    }
    assert {(arrow.ax, arrow.x) for arrow in fig.layout.annotations} == {(0, 1)}
    node2.value = "source"
    assert slider.value == 1

    # If we set the slider to 0, we should only see the selected parameter itself.
    slider.value = 0
    fig = graph_figure()
    assert list(fig.data[0].text) == ["source.x"]
    assert not fig.layout.annotations

    # Changing the parameter to "y" should update the slider to reflect the new
    # maximum depth (of 0 instead of 2). This should disable the slider.
    param1.value = "y"
    assert (slider.max, slider.value, slider.disabled) == (0, 0, True)
    param1.value = "x"
    assert (slider.max, slider.value, slider.disabled) == (2, 2, False)
