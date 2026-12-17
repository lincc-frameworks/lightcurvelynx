import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ipywidgets")
pytest.importorskip("plotly")

from lightcurvelynx.utils.dashboard import create_dashboard
from lightcurvelynx.utils.results_builder import SimulationResultBuilder


def _results():
    builder = SimulationResultBuilder(
        np.array([10.0, 20.0]),
        np.array([1.0, 2.0]),
        np.array([3.0, 4.0]),
        np.array([0.1, 0.2]),
    )
    builder.start_new_object(0)
    builder.add_light_curve_observations(
        mjd=[1.0, 2.0, 3.0],
        filter=["g", "r", "g"],
        flux=[10.0, 20.0, 30.0],
        fluxerr=[1.0, 2.0, 3.0],
        flux_perfect=[11.0, 21.0, 31.0],
        survey_idx=[0, 0, 0],
        obs_idx=[0, 1, 2],
        is_saturated=[False, False, False],
    )
    builder.append_current_object()
    return builder.build_results()


def test_dashboard_plots_and_selects_rows(monkeypatch, capsys):
    """The selector updates metadata and plots, including objects without observations."""
    displayed = []
    monkeypatch.setattr("IPython.display.display", displayed.append)
    results = _results()
    results.index = [10, 20]

    dashboard = create_dashboard(results)
    selector = dashboard.children[0]
    assert displayed[0]["ra"] == 10.0
    figure = displayed[1]
    assert [trace.name for trace in figure.data] == ["g", "r"]
    assert list(figure.data[0].x) == [1.0, 3.0]
    assert list(figure.data[0].error_y.array) == [1.0, 3.0]
    assert figure.data[0].customdata[1][0] == 3.0
    assert "%{customdata[0]}" in figure.data[0].hovertemplate

    selector.value = 1
    assert displayed[-1]["ra"] == 20.0
    assert "No light-curve observations" in capsys.readouterr().out


def test_dashboard_rejects_invalid_results():
    """Empty results and results without a lightcurve column are rejected."""
    with pytest.raises(ValueError, match="empty"):
        create_dashboard(pd.DataFrame())
    with pytest.raises(ValueError, match="lightcurve"):
        create_dashboard(pd.DataFrame({"id": [0]}))
