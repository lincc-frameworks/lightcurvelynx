import numpy as np
import pandas as pd
import pytest
import sncosmo

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.obstable.lsst_obstable import LSSTObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils import dashboard

widgets = pytest.importorskip("ipywidgets")
pytest.importorskip("IPython")


@pytest.mark.parametrize("show_all", [False, True])
def test_sky_figure_ra_orientation(show_all):
    """Test that RA increases from right to left on the Mollweide projection."""
    pytest.importorskip("plotly.graph_objects")
    results = pd.DataFrame({"ra": [0.0, 90.0, 180.0, 270.0, 360.0, -90.0], "dec": [0.0] * 6})

    fig = dashboard._sky_figure(results, 1, show_all=show_all)

    assert list(fig.data[0].lon) == [-180, -90, 0, 90, 180]
    assert list(fig.data[0].text) == ["180°", "90°", "RA 0°", "270°", "180°"]
    selected = fig.data[-1]
    np.testing.assert_array_equal(selected.lon, [-90.0])
    np.testing.assert_array_equal(selected.customdata, [[90.0, 1]])
    assert "%{customdata[0]}" in selected.hovertemplate
    assert "Result: %{customdata[1]}" in selected.hovertemplate
    if show_all:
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
    sky_configs = []
    monkeypatch.setattr(dashboard, "display", displayed.append)

    def show_sky(fig, *, config):
        sky_configs.append(config)
        displayed.append(fig)

    monkeypatch.setattr(plotly.Figure, "show", show_sky)
    widget = dashboard.create_dashboard(results, model=model if with_model else None, survey_info=surveys)
    assert isinstance(widget, widgets.VBox)
    assert widget.children[0].description == "Result (0 - 1):"
    left_children = widget.children[1].children[0].children
    assert isinstance(left_children[1], widgets.Output)
    assert left_children[2].description == "Show All Results"
    assert isinstance(left_children[3], widgets.Output)
    assert left_children[4].description == "Hide Internal Nodes"
    figures = [item for item in displayed if isinstance(item, plotly.Figure)]
    assert len(figures) == 2
    sky, lightcurve = figures
    assert sky_configs == [{"displayModeBar": False}]
    assert sky.layout.height == 160
    assert sky.layout.margin.t == 5
    assert sky.layout.geo.projection.type == "mollweide"
    assert len(sky.data) == 3
    assert lightcurve.layout.yaxis.domain[0] > lightcurve.layout.yaxis2.domain[1]
    assert any(trace.name.startswith("Model ") for trace in lightcurve.data) == with_model
