"""Notebook dashboard for exploring simulated light curves."""

import pandas as pd


def _lightcurve_figure(lightcurve):
    """Create an interactive Plotly figure for one light curve."""
    try:
        import plotly.graph_objects as go
    except ModuleNotFoundError as exc:
        if exc.name != "plotly":
            raise
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc

    fig = go.Figure()
    for filter_name, observations in lightcurve.groupby("filter", sort=False, dropna=False):
        fig.add_trace(
            go.Scatter(
                x=observations["mjd"].tolist(),
                y=observations["flux"].tolist(),
                customdata=observations[["fluxerr"]].to_numpy().tolist(),
                error_y={"type": "data", "array": observations["fluxerr"].tolist(), "visible": True},
                mode="markers",
                name=str(filter_name),
                hovertemplate=(
                    "Filter: %{fullData.name}<br>MJD: %{x}<br>"
                    "Flux: %{y} nJy<br>Flux error: %{customdata[0]} nJy<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        xaxis_title="Time (MJD)",
        yaxis_title="Flux (nJy)",
        legend_title="Filter",
        dragmode="zoom",
    )
    return fig


def create_dashboard(results):
    """Create a notebook widget for exploring simulation results.

    Select an object by its zero-based row position to see its metadata and
    light curve. Plotly supports hovering, zooming, panning, and toggling
    filters from the legend.

    Parameters
    ----------
    results : nested_pandas.NestedFrame
        Nonempty simulation results containing a ``lightcurve`` column. Each
        light curve must have ``mjd``, ``filter``, ``flux``, and ``fluxerr``
        columns; fluxes and errors are in nJy.

    Returns
    -------
    ipywidgets.VBox
        Display the returned widget in a live Jupyter notebook.

    Raises
    ------
    ValueError
        If the results are empty or do not contain a lightcurve column.
    ImportError
        If the optional notebook dashboard dependencies are not installed.
    """
    try:
        import ipywidgets as widgets
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets":
            raise
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc
    from IPython.display import display

    if len(results) == 0:
        raise ValueError("Cannot explore empty simulation results.")
    if "lightcurve" not in results.columns:
        raise ValueError("Simulation results must contain a 'lightcurve' column.")

    selector = widgets.IntSlider(
        value=0, min=0, max=len(results) - 1, description="Object row", continuous_update=False
    )
    output = widgets.Output()

    def show_object(position):
        with output:
            output.clear_output(wait=True)
            metadata = {
                column: results[column].iloc[position]
                for column in results.columns
                if column not in ("lightcurve", "spectra")
            }
            display(pd.Series(metadata, name=f"Object row {position}"))
            lightcurve = results["lightcurve"].iloc[position]
            if lightcurve is None or lightcurve is pd.NA:
                print("No light-curve observations for this object.")
            elif lightcurve.empty:
                print("No light-curve observations for this object.")
            else:
                display(_lightcurve_figure(lightcurve))

    selector.observe(lambda change: show_object(change["new"]), names="value")
    show_object(selector.value)
    return widgets.VBox([selector, output])
