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
    assert all(list(table.columns) == ["Parameter", "Value"] for table in tables)
    assert tables[0].to_dict("records") == [{"Parameter": "object_id", "Value": 101}]
    assert tables[1].to_dict("records") == [
        {"Parameter": "redshift", "Value": 0.1},
        {"Parameter": "t0", "Value": 42.0},
        {"Parameter": "values", "Value": [1.0, 2.0]},
    ]
    assert plotted_states[-1]["source"]["redshift"] == 0.1

    displayed.clear()
    dashboard_widget.children[0].value = 1
    accordion = next(item for item in displayed if isinstance(item, widgets.Accordion))
    assert accordion.selected_index is None
    tables = [item for item in displayed if isinstance(item, pd.DataFrame)]
    assert tables[0].to_dict("records") == [{"Parameter": "object_id", "Value": 102}]
    assert tables[1].to_dict("records") == [{"Parameter": "redshift", "Value": 0.2}]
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


def test_hide_internal_nodes_updates_without_replotting(monkeypatch):
    """The checkbox filters node names and retains its state between results."""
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
            "params": [
                {"source.x": 1, "_hidden.x": 2, "prefixBasicMathNode_3.x": 3},
                {"_other.x": 4, "BasicMathNode_1.x": 5},
            ],
        }
    )
    dashboard_widget = dashboard.create_dashboard(results)
    selector, columns = dashboard_widget.children
    checkbox = next(child for child in columns.children[0].children if isinstance(child, widgets.Checkbox))
    assert checkbox.description == "Hide Internal Nodes"
    assert not checkbox.value

    def titles():
        accordions = [item for item in displayed if isinstance(item, widgets.Accordion)]
        if not accordions:
            return []
        accordion = accordions[-1]
        return [accordion.get_title(i) for i in range(len(accordion.children))]

    assert titles() == ["source", "_hidden", "prefixBasicMathNode_3"]
    displayed.clear()
    checkbox.value = True
    assert titles() == ["source"]
    assert len(plotted_states) == 1
    assert "_hidden" in plotted_states[0].states

    displayed.clear()
    selector.value = 1
    assert checkbox.value
    assert titles() == []
    assert len(plotted_states) == 2

    displayed.clear()
    checkbox.value = False
    assert titles() == ["_other", "BasicMathNode_1"]
    assert len(plotted_states) == 2
