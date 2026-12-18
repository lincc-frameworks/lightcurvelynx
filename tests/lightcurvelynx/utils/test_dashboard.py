import pandas as pd
import pytest

from lightcurvelynx.utils import dashboard

widgets = pytest.importorskip("ipywidgets")
pytest.importorskip("IPython")


@pytest.mark.parametrize("with_model", [False, True])
def test_parameter_accordion_updates_for_selected_result(monkeypatch, with_model):
    """Saved parameters are grouped by node and follow the selected result."""
    displayed = []
    plotted_states = []
    monkeypatch.setattr("IPython.display.display", displayed.append)
    monkeypatch.setattr(
        dashboard,
        "_lightcurve_figure",
        lambda lightcurve, **kwargs: plotted_states.append(kwargs["graph_state"]),
    )
    results = pd.DataFrame(
        {
            "lightcurve": [pd.DataFrame(), pd.DataFrame()],
            "object_id": [101, 102],
            "params": [
                {
                    "source.redshift": 0.1,
                    "source.t0": 42.0,
                    "source.values": [1.0, 2.0],
                    "effect.strength": 2.0,
                },
                {"source.redshift": 0.2, "effect.strength": 3.0},
            ],
        }
    )
    model = object() if with_model else None
    dashboard_widget = dashboard.create_dashboard(
        results, model=model, survey_info=object() if with_model else None
    )

    accordion = next(item for item in displayed if isinstance(item, widgets.Accordion))
    assert accordion.selected_index is None
    assert [accordion.get_title(i) for i in range(len(accordion.children))] == ["source", "effect"]
    tables = [item for item in displayed if isinstance(item, pd.DataFrame)]
    assert all(list(table.columns) == ["name", "value"] for table in tables)
    assert tables[0].to_dict("records") == [{"name": "object_id", "value": 101}]
    assert tables[1].to_dict("records") == [
        {"name": "redshift", "value": 0.1},
        {"name": "t0", "value": 42.0},
        {"name": "values", "value": [1.0, 2.0]},
    ]
    assert plotted_states[-1]["source"]["redshift"] == 0.1

    displayed.clear()
    dashboard_widget.children[0].value = 1
    accordion = next(item for item in displayed if isinstance(item, widgets.Accordion))
    assert accordion.selected_index is None
    tables = [item for item in displayed if isinstance(item, pd.DataFrame)]
    assert tables[0].to_dict("records") == [{"name": "object_id", "value": 102}]
    assert tables[1].to_dict("records") == [{"name": "redshift", "value": 0.2}]
    assert plotted_states[-1]["effect"]["strength"] == 3.0


@pytest.mark.parametrize("params_column", [{}, {"params": None}, {"params": {}}])
def test_no_accordion_for_missing_parameters(monkeypatch, params_column):
    """Missing or empty saved parameters do not produce an accordion."""
    displayed = []
    monkeypatch.setattr("IPython.display.display", displayed.append)
    monkeypatch.setattr(dashboard, "_lightcurve_figure", lambda *args, **kwargs: None)
    results = pd.DataFrame([{"lightcurve": pd.DataFrame(), **params_column}])

    dashboard.create_dashboard(results)

    assert not any(isinstance(item, widgets.Accordion) for item in displayed)
