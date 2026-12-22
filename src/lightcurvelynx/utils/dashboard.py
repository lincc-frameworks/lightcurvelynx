"""Notebook dashboards for interactively exploring a table of simulated
light curves. These widgets require the optional dashboard dependencies,
which can be installed with:
`
    pip install 'lightcurvelynx[dashboard]'

This feature is experimental and may change (or be removed) in future releases.
"""

import warnings
from html import escape
from numbers import Number

import ipywidgets as widgets
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import to_hex

from lightcurvelynx.astro_utils.mag_flux import flux2mag
from lightcurvelynx.graph_state import GraphState
from lightcurvelynx.math_nodes import _INTERNAL_MATH_NODES
from lightcurvelynx.utils.plotting import _build_colormap


def _extract_meta_data(results, position):
    """Get the object metadata for a given position in the results DataFrame.

    Parameters
    ----------
    results : nested_pandas.NestedFrame
        The results DataFrame.
    position : int
        The index of the selected object in the results DataFrame.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing the metadata for the selected object,
        with columns "Attribute" and "Value".
    """
    if position < 0 or position >= len(results):
        raise IndexError("Position out of range.")  # pragma: no cover

    # Extract the metadata columns for the selected object, skipping the
    # columns that contain nested data like "lightcurve", "spectra", or "params".
    metadata = {
        column: results[column].iloc[position]
        for column in results.columns
        if column not in ("lightcurve", "spectra", "params")
    }

    # Add columns for things that can be derived from the light curve data.
    if "lightcurve" in results.columns:
        lc = results["lightcurve"].iloc[position]
        if lc is not None and len(lc) > 0:
            metadata["First Obs. (MJD)"] = lc["mjd"].min()
            metadata["Last Obs. (MJD)"] = lc["mjd"].max()
            metadata["Peak Flux (nJy)"] = lc["flux"].max()

    # Check if the data has spectra and, if so, count the number of unique
    # observation times.
    num_spectra = 0
    if "spectra" in results.columns:
        spec = results["spectra"].iloc[position]
        if spec is not None and len(spec) > 0:
            num_spectra = len(np.unique(spec["mjd"]))
    metadata["Num. Spectra"] = num_spectra

    # Return the metadata as a DataFrame with columns "Attribute" and "Value".
    return pd.DataFrame(
        list(metadata.items()),
        columns=["Attribute", "Value"],
        dtype=object,
    )


def _sky_figure(
    results,
    position,
    *,
    width=280,
    height=160,
    showlegend=False,
):
    """Create a Mollweide sky map from result coordinates in degrees.

    Parameters
    ----------
    results : pandas.DataFrame
        The top-level results data frame containing ``ra`` and ``dec`` columns.
    position : int
        The index of the selected object in the results data frame.
    width : int, optional
        The width of the figure in pixels.
        Default is 280.
    height : int, optional
        The height of the figure in pixels.
        Default is 160.
    showlegend : bool, optional
        Whether to display the legend.
        Default is False.
    """
    try:
        import plotly.graph_objects as go
    except ModuleNotFoundError as exc:
        if exc.name != "plotly":
            raise  # pragma: no cover
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc  # pragma: no cover

    # Extract and validate the coordinates.
    ra = results["ra"].to_numpy(dtype=float, na_value=np.nan)
    dec = results["dec"].to_numpy(dtype=float, na_value=np.nan)
    if np.any(np.isfinite(dec) & (np.abs(dec) > 90)):
        raise ValueError("Declination must be between -90 and 90 degrees.")  # pragma: no cover
    valid = np.isfinite(ra) & np.isfinite(dec)

    # Reverse RA so it increases from right to left, as viewed from inside the sky.
    longitude = np.full(ra.shape, np.nan)
    longitude[valid] = (180.0 - ra[valid]) % 360.0 - 180.0

    # Plotly's geographic grid does not provide tick labels, so we add them here.
    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lon=[-180, -90, 0, 90, 180],
            lat=[0, 0, 0, 0, 0],
            text=["180°", "90°", "RA 0°", "270°", "180°"],
            mode="text",
            textposition=["bottom right", "bottom center", "bottom center", "bottom center", "bottom left"],
            textfont={"size": 9, "color": "black"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=[0, 0, 0, 0],
            lat=[-60, -30, 30, 60],
            text=["−60°", "−30°", "Dec +30°", "+60°"],
            mode="text",
            textposition="middle right",
            textfont={"size": 9, "color": "black"},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Plot the other (valid) objects first so the selected marker remains visible.
    other_objects = valid.copy()
    other_objects[position] = False
    fig.add_trace(
        go.Scattergeo(
            lon=longitude[other_objects].tolist(),
            lat=dec[other_objects].tolist(),
            customdata=list(
                zip(
                    ra[other_objects].tolist(),
                    np.flatnonzero(other_objects).tolist(),
                    strict=True,
                )
            ),
            hovertemplate=(
                "Result: %{customdata[1]}<br>RA: %{customdata[0]}°<br>Dec: %{lat}°<extra></extra>"
            ),
            mode="markers",
            marker={"size": 5, "color": "royalblue", "opacity": 0.6},
            name="Other objects",
        )
    )

    # Highlight the selected object if it has valid coordinates.
    if valid[position]:
        fig.add_trace(
            go.Scattergeo(
                lon=[longitude[position]],
                lat=[dec[position]],
                customdata=[[ra[position], position]],
                hovertemplate=(
                    "Result: %{customdata[1]}<br>RA: %{customdata[0]}°<br>Dec: %{lat}°<extra></extra>"
                ),
                mode="markers",
                marker={"size": 10, "color": "red"},
                name="Selected object",
            )
        )
    else:
        fig.add_annotation(
            text="Selected object has no valid coordinates.",
            showarrow=False,
        )  # pragma: no cover

    fig.update_layout(
        width=width,
        height=height,
        showlegend=showlegend,
        margin={"l": 10, "r": 10, "t": 5, "b": 5},
        hoverlabel=dict(bgcolor="white", font_color="black"),
        geo={
            "projection": {"type": "mollweide"},
            "showcoastlines": False,
            "showland": False,
            "showocean": False,
            "showcountries": False,
            "lonaxis": {"showgrid": True, "dtick": 90},
            "lataxis": {"showgrid": True, "dtick": 30},
        },
    )
    return fig


def _lightcurve_figure(
    lightcurve,
    *,
    model=None,
    graph_state=None,
    survey_info=None,
    plot_magnitudes=False,
):
    """Create an interactive Plotly figure for one light curve with subplots for
    each survey.

    Parameters
    ----------
    lightcurve : pandas.DataFrame
        A light curve containing ``mjd``, ``filter``, ``flux``, and ``fluxerr``
        columns. This is the nested frame from a single row of the results.
    model : BasePhysicalModel, optional
        The model to evaluate for an overlay. If not provided, only the observed light
        curve is shown.
    graph_state : GraphState, optional
        The selected object's sampled parameters, required with ``model``.
    survey_info : list of SurveyInfo, optional
        Surveys in simulation order, used to label the panels and determine the passbands
        for each survey.
    plot_magnitudes : bool, optional
        Whether to plot AB magnitudes instead of fluxes. Nonpositive fluxes are
        omitted. Default is False.

    Returns
    -------
    plotly.graph_objects.Figure
        An interactive Plotly figure for the light curve.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ModuleNotFoundError as exc:
        if exc.name != "plotly":
            raise  # pragma: no cover
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc  # pragma: no cover

    # Check whether we are able to overlay the model. If so, precompute the times at
    # which to evaluate the model.
    model_start_time = lightcurve["mjd"].min()
    if model is not None:
        if graph_state is None or survey_info is None:
            warnings.warn(
                "Both graph_state and survey_info are required when model is provided. "
                "Ignoring the model overlay."
            )  # pragma: no cover
            model = None  # pragma: no cover
        if graph_state.num_samples != 1:  # pragma: no cover
            raise ValueError("Only single-object graph_states are supported for plotting.")
        model_times = np.linspace(model_start_time, lightcurve["mjd"].max(), 500)

    # Extract the survey index from the light curve data frame. If it doesn't
    # exist, assume all observations belong to the first survey.
    if "survey_idx" in lightcurve:
        survey_indices = lightcurve["survey_idx"].to_numpy()
    else:
        survey_indices = np.zeros(len(lightcurve), dtype=int)  # pragma: no cover

    # Break up all the data into per-survey groupings based on the survey_indices.
    # (survey index, survey_name, light curve subset, passbands).
    survey_data = []
    titles = []
    for idx in np.unique(survey_indices):
        if not isinstance(idx, (int, np.integer)) or idx < 0:  # pragma: no cover
            raise ValueError(f"Survey index must be a nonnegative integer. Got: {idx}")
        survey_name = survey_info[idx].survey_name if survey_info is not None else "unknown"
        survey_passbands = survey_info[idx].passbands if survey_info is not None else None
        survey_data.append((idx, survey_name, lightcurve[survey_indices == idx], survey_passbands))
        titles.append(f"Survey {idx}: {survey_name}")

    fig = make_subplots(
        rows=len(survey_data),
        cols=1,
        shared_xaxes=True,
        subplot_titles=titles,
        vertical_spacing=0.1,
    )
    for row, survey_tuple in enumerate(survey_data, start=1):
        # Unpack the survey tuple into its components.
        _, survey_name, survey_observations, survey_passbands = survey_tuple

        # Create a legend for the current subplot row. This allows each subplot
        # to have its own legend instead of all the subplot sharing one.
        legend = "legend" if row == 1 else f"legend{row}"
        fig.update_layout(
            {
                legend: {
                    "title_text": "Filter",
                    "traceorder": "normal",
                    "x": 1.02,
                    "xanchor": "left",
                    "y": fig.get_subplot(row, 1).yaxis.domain[1],
                    "yanchor": "top",
                }
            }
        )

        # Get the list of unique filters for this survey and build the color map.
        current_filters = np.unique(survey_observations["filter"])
        colormap = _build_colormap(current_filters)

        # Plot the observations for each filter in this survey's subplot. We plot in
        # days since the first observation to make the x-axis more interpretable.
        for filter_name in current_filters:
            observations = survey_observations[survey_observations["filter"] == filter_name]
            name = f"{survey_name}_{filter_name}"
            color = to_hex(colormap[filter_name])

            # If we have the model (and graph state and survey passbands), evaluate the model
            # fluxes and plot the overlay for the noise free model.
            if model is not None and graph_state is not None and survey_passbands is not None:
                flux = np.asarray(
                    model.evaluate_bandfluxes(
                        survey_passbands,
                        model_times,
                        np.full(len(model_times), filter_name),
                        graph_state,
                    )
                )
                if plot_magnitudes:
                    valid = np.isfinite(flux) & (flux > 0)
                    model_values = np.full(flux.shape, np.nan)
                    model_values[valid] = flux2mag(flux[valid])
                else:
                    model_values = flux

                fig.add_trace(
                    go.Scatter(
                        x=(model_times - model_start_time).tolist(),
                        y=model_values.tolist(),
                        mode="lines" if len(model_times) > 1 else "markers",
                        name=f"Model {name}",
                        legend=legend,
                        legendgroup=name,
                        legendrank=1,  # Group together the model trace legend entries.
                        line={"color": color, "dash": "dash"},
                        opacity=0.6,
                        hoverinfo="skip",
                    ),
                    row=row,
                    col=1,
                )

            # Plot the sampled observations for this filter.
            if plot_magnitudes:
                observations = observations[np.isfinite(observations["flux"]) & (observations["flux"] > 0)]
                y_values, y_errors = flux2mag(observations["flux"], observations["fluxerr"])
                observation_hover = "Magnitude: %{y:.3f} mag<br>Magnitude error: %{customdata[0]:.3f} mag"
            else:
                y_values = observations["flux"]
                y_errors = observations["fluxerr"]
                observation_hover = "Flux: %{y:.3f} nJy<br>Flux error: %{customdata[0]:.3f} nJy"

            fig.add_trace(
                go.Scatter(
                    x=(observations["mjd"] - model_start_time).tolist(),
                    y=y_values.tolist(),
                    customdata=np.array([y_errors, (observations["mjd"])]).T.tolist(),
                    error_y={"type": "data", "array": y_errors.tolist(), "visible": True},
                    mode="markers",
                    name=f"Obs {name}",
                    legend=legend,
                    legendgroup=name,
                    legendrank=0,  # Group together the observation trace legend entries.
                    marker={"color": color},
                    hovertemplate=(
                        f"%{{fullData.name}}<br>MJD: %{{customdata[1]:.4f}}"
                        f"<br>{observation_hover}<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )

    # Add an overall title for the x-axis and y-axis.
    fig.update_xaxes(
        title_text=f"Days Since First Observation (MJD={model_start_time})",
        nticks=10,
        row=len(survey_data),
        col=1,
    )
    if plot_magnitudes:
        fig.update_yaxes(title_text="Magnitude (AB)", autorange="reversed")
    else:
        fig.update_yaxes(title_text="Flux (nJy)")
    fig.update_layout(
        showlegend=True,
        dragmode="zoom",
        hoverlabel=dict(bgcolor="white", font_color="black"),
        height=400 * len(survey_data),  # Scale height with the number of surveys.
        margin=dict(l=60, r=30, t=40, b=50),
    )

    return fig


def _is_internal_node(node_name):
    return node_name.startswith("_") or any(name in node_name for name in _INTERNAL_MATH_NODES)


def _display_parameters(graph_state, parameters_output, hide_internal):
    """Display parameter value tables grouped by node in the given output widget.

    Parameters
    ----------
    graph_state : object
        The current state of the graph containing node parameters.
    parameters_output : ipywidgets.Output
        The output widget where the parameters will be displayed.
    hide_internal : bool
        Whether to hide internal nodes from the display.
    """
    with parameters_output:
        parameters_output.clear_output(wait=True)
        print("Parameters:")

        if graph_state is None:  # pragma: no cover
            print("No graph state available.")
            return

        # Assemble the accordion sections for each node's parameters.
        children = []
        node_names = []
        for node_name, node_params in graph_state.states.items():
            if hide_internal and _is_internal_node(node_name):
                continue

            node_output = widgets.Output()
            with node_output:
                display(
                    pd.DataFrame(
                        list(node_params.items()),
                        columns=["Parameter", "Value"],
                        dtype=object,
                    )
                )
            children.append(node_output)
            node_names.append(node_name)

        if children:
            accordion = widgets.Accordion(children=children, selected_index=None)
            for index, node_name in enumerate(node_names):
                accordion.set_title(index, node_name)
            display(accordion)


def results_explorer_dashboard(results, *, model=None, survey_info=None):
    """Create a notebook widget for exploring simulation results.

    Enter an object's zero-based row position to see its metadata and light
    curve(s) side by side. A sky map between the shows the selected position
    (when right ascension and declination are available). Saved
    parameters, if available, are shown in expandable sections by node.

    Plotly supports hovering, zooming, panning, and toggling filters from the
    legend. A checkbox switches the light curves between flux and AB magnitude.

    Notes
    -----
    This feature is experimental and may change or be removed in future releases.

    Parameters
    ----------
    results : nested_pandas.NestedFrame
        Nonempty simulation results containing a ``lightcurve`` column. Each
        light curve must have ``mjd``, ``filter``, ``flux``, and ``fluxerr``
        columns; fluxes and errors are in nJy. Optional ``ra`` and ``dec``
        columns give positions in degrees.
    model : BasePhysicalModel, optional
        The model used for the simulation. If supplied, evaluate and plot
        noise-free curves using the selected row's saved ``params``.
    survey_info : SurveyInfo or list of SurveyInfo, optional
        The surveys used for the simulation, in their original order. Required
        with ``model``. Multiple surveys are shown in vertically stacked plots
        with linked time axes, even when a survey has no observations.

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
            raise  # pragma: no cover
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc  # pragma: no cover

    # Do basic validation of the input results.
    num_results = len(results)
    if num_results == 0:
        raise ValueError("Cannot explore empty simulation results.")  # pragma: no cover
    if "lightcurve" not in results.columns:
        raise ValueError("Simulation results must contain a 'lightcurve' column.")  # pragma: no cover
    if model is not None and "params" not in results.columns:
        raise ValueError("Saved 'params' are required when a model is provided.")  # pragma: no cover
    if model is not None and survey_info is None:
        raise ValueError("Survey info is required when a model is provided.")  # pragma: no cover

    # Output will have two columns: metadata on the left and plots on the right.
    metadata_output = widgets.Output(layout=widgets.Layout(width="100%", min_width="0"))
    plot_output = widgets.Output(layout=widgets.Layout(width="100%", min_width="0", overflow="auto"))
    position_output = widgets.Output()

    # Add controls to select the object and configure the display.
    selector = widgets.BoundedIntText(
        value=0,
        min=0,
        max=num_results - 1,
        description=f"Result (0 - {num_results - 1}):",
        continuous_update=False,
        style={"description_width": "initial"},
        layout=widgets.Layout(width="280px"),
    )
    hide_internal = widgets.Checkbox(
        value=True,
        description="Hide Internal Nodes",
        indent=False,
        style={"description_width": "initial"},
    )
    has_positions = "ra" in results.columns and "dec" in results.columns
    plot_mag = widgets.Checkbox(
        value=False,
        description="Use Magnitudes",
        indent=False,
        style={"description_width": "initial"},
    )
    parameters_output = widgets.Output()
    graph_state = None

    def show_positions_func():
        with position_output:
            position_output.clear_output()
            if has_positions:
                fig = _sky_figure(results, selector.value)
                fig.show()

    def show_lightcurve(position):
        with plot_output:
            plot_output.clear_output(wait=True)

            lightcurve = results["lightcurve"].iloc[position]
            if lightcurve is None or lightcurve is pd.NA or lightcurve.empty:
                lightcurve = pd.DataFrame(columns=["mjd", "flux", "fluxerr", "filter"])

            display(
                _lightcurve_figure(
                    lightcurve,
                    model=model,
                    graph_state=graph_state,
                    survey_info=survey_info,
                    plot_magnitudes=plot_mag.value,
                )
            )

    # Create the actual dashboard layout and interaction logic.
    def show_object(position):
        nonlocal graph_state

        # On the left column, we include the object metadata and parameter values.
        with metadata_output:
            metadata_output.clear_output(wait=True)
            metadata_df = _extract_meta_data(results, position)
            display(metadata_df)

        # Display saved parameters grouped by node, whether or not a model is provided.
        params = results["params"].iloc[position] if "params" in results.columns else None
        graph_state = GraphState.from_dict(params) if params is not None else None
        _display_parameters(graph_state, parameters_output, hide_internal.value)

        # Refresh the sky map and light curve plot(s).
        show_positions_func()
        show_lightcurve(position)

    # Handle changes to the UI elements (selector, checkbox, etc.)
    selector.observe(lambda change: show_object(change["new"]), names="value")
    hide_internal.observe(
        lambda change: _display_parameters(graph_state, parameters_output, change["new"]), names="value"
    )
    plot_mag.observe(lambda change: show_lightcurve(selector.value), names="value")
    show_object(selector.value)

    # Build the overall layout of the dashboard.
    left_children = [metadata_output, position_output]
    if "params" in results.columns:
        left_children.extend([hide_internal, parameters_output])
    left_column = widgets.VBox(left_children, layout=widgets.Layout(width="35%", min_width="0"))
    right_column = widgets.VBox(
        [plot_mag, plot_output],
        layout=widgets.Layout(width="65%", min_width="0"),
    )
    return widgets.VBox([selector, widgets.HBox([left_column, right_column])])


def spatial_explorer_dashboard(results):
    """Create a notebook widget for the spatial plotting of results only.

    Enter an object's zero-based row position to see its metadata and position
    on the sky map.

    Plotly supports hovering, zooming, panning, and toggling filters from the
    legend. A checkbox switches the light curves between flux and AB magnitude.

    Notes
    -----
    This feature is experimental and may change or be removed in future releases.

    Parameters
    ----------
    results : nested_pandas.NestedFrame
        Nonempty simulation results containing a ``lightcurve`` column. Each
        light curve must have ``mjd``, ``filter``, ``flux``, and ``fluxerr``
        columns; fluxes and errors are in nJy. Optional ``ra`` and ``dec``
        columns give positions in degrees.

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
            raise  # pragma: no cover
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc  # pragma: no cover

    # Do basic validation of the input results.
    num_results = len(results)
    if num_results == 0:
        raise ValueError("Cannot explore empty simulation results.")  # pragma: no cover
    if "ra" not in results.columns or "dec" not in results.columns:
        raise ValueError("Simulation results must contain 'ra' and 'dec' columns.")  # pragma: no cover

    # Output will have two columns: metadata on the left and skymap on the right.
    metadata_output = widgets.Output(layout=widgets.Layout(width="100%", min_width="0"))
    position_output = widgets.Output()

    # Add controls to select the object.
    selector = widgets.BoundedIntText(
        value=0,
        min=0,
        max=num_results - 1,
        description=f"Result (0 - {num_results - 1}):",
        continuous_update=False,
        style={"description_width": "initial"},
        layout=widgets.Layout(width="280px"),
    )

    def show_positions_func():
        with position_output:
            position_output.clear_output()
            fig = _sky_figure(
                results,
                selector.value,
                width=700,
                height=400,
            )
            fig.show()

    # Create the actual dashboard layout and interaction logic.
    def show_object(position):
        # On the left column, we include the object metadata and parameter values.
        with metadata_output:
            metadata_output.clear_output(wait=True)
            metadata_df = _extract_meta_data(results, position)
            display(metadata_df)

        # Refresh the sky map and light curve plot(s).
        show_positions_func()

    # Handle changes to the UI elements (selector, checkbox, etc.)
    selector.observe(lambda change: show_object(change["new"]), names="value")
    show_object(selector.value)

    # Build the overall layout of the dashboard.
    left_column = widgets.VBox([metadata_output], layout=widgets.Layout(width="30%", min_width="0"))
    right_column = widgets.VBox(
        [position_output],
        layout=widgets.Layout(width="70%", min_width="0"),
    )
    return widgets.VBox([selector, widgets.HBox([left_column, right_column])])


def parameter_explorer_dashboard(results, *, model=None):
    """Create a notebook widget for exploring sampled parameter values.

    The first parameter is shown as a one-dimensional histogram. Selecting a
    second parameter also displays a two-dimensional histogram or scatter plot.
    Parameters must have one scalar value per result.

    Notes
    -----
    This feature is experimental and may change or be removed in future releases.

    Parameters
    ----------
    results : nested_pandas.NestedFrame
        Nonempty simulation results containing a ``params`` column.
    model : lightcurvelynx.Model, optional
        The model used to build the dependency graph. If None, no dependency graph
        is constructed.

    Returns
    -------
    ipywidgets.VBox
        Display the returned widget in a live Jupyter notebook.

    Raises
    ------
    ValueError
        If the results are empty or do not contain a params column.
    ImportError
        If the optional notebook dashboard dependencies are not installed.
    """
    try:
        import ipywidgets as widgets
        import plotly.graph_objects as go
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets" and exc.name != "plotly":
            raise  # pragma: no cover
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc  # pragma: no cover

    # Extract the graph state from the results.
    if "params" not in results or results["params"].empty:
        raise ValueError("The results do not contain a params column.")
    graph_state = GraphState.from_list(results["params"])
    dependency_graph = model.build_dependency_graph() if model is not None else None

    # Create the UI controls for selecting nodes and parameters for the histogram axes.
    # Node 0 (x-axis) can be any node. Node 1 (y-axis) can be any node or None.
    scatter_plot = widgets.Checkbox(description="Scatter Plot", value=False, disabled=True)
    depth_slider = widgets.IntSlider(
        description="Max depth:",
        min=0,
        max=0,
        value=0,
        disabled=True,
        continuous_update=False,
        tooltip="Maximum number of dependency steps from the selected parameter.",
    )
    nodes = [widgets.Dropdown(description="Node:") for _ in (1, 2)]
    all_nodes = list(graph_state.states.keys())
    if "-None-" in all_nodes:
        raise KeyError("The node name '-None-' is reserved and cannot be used.")
    nodes[0].options = all_nodes
    nodes[1].options = ["-None-"] + all_nodes
    parameters = [widgets.Dropdown(description="Parameter:") for _ in (1, 2)]

    # Pre-build a dictionary of all parameters for each node to populate the
    # parameter dropdowns efficiently.
    all_params = {node: [param for param in graph_state.states[node]] for node in all_nodes}
    all_params["-None-"] = []

    # Create section labels and text.
    instructions = widgets.HTML(
        "<b>Instructions:</b> Select a node and parameter to view its histogram. "
        "Select a second node and parameter for a 2D histogram or scatter plot. "
    )
    column_labels = [
        widgets.HTML(value="<b>Parameter Selection</b>"),
        widgets.HTML(value="<b>Secondary Parameter (y-axis)</b>"),
    ]

    # Create the sections for the summary tables and plot output widgets for each column.
    summaries = [widgets.HTML() for _ in (1, 2)]
    plot_outputs = [
        widgets.Output(layout=widgets.Layout(width="100%", min_width="0", overflow="auto")) for _ in (1, 2)
    ]

    # Create the output widget for the dependency graph.
    dependency_output = widgets.Output(layout=widgets.Layout(width="100%", overflow="auto"))

    # Use flags to indicate that the selectors are being updated programmatically
    # to avoid triggering multiple redraws.
    updating = False
    updating_depth = False
    graph_selection = None

    def _scalar_values(node, param):
        """Extract scalar values for a given node and parameter while performing basic validation.
        This is needed because the nodes can store a variety of values.
        """
        sampled = graph_state.states[node][param]
        sampled = [sampled] if graph_state.num_samples == 1 else sampled
        if len(sampled) != graph_state.num_samples or not all(
            pd.api.types.is_scalar(value) for value in sampled
        ):
            return None
        return [None if value is pd.NA else value for value in sampled]

    def update_summary(index):
        """Update the summary table for the given column index (right or left)."""
        node, param = nodes[index].value, parameters[index].value
        if node is None or node == "-None-" or param is None:
            summaries[index].value = ""
            return

        values = _scalar_values(node, param)
        stats = ["N/A"] * 4
        message = ""
        if values is None:
            message = "Statistics require scalar values."
        else:
            values = pd.Series(values).dropna()
            if values.empty:
                message = "No numeric values available."
            elif not all(isinstance(value, Number) for value in values):
                message = "Statistics only available for numeric values."
            else:
                values = pd.to_numeric(values)
                stats = [values.min(), values.max(), values.mean(), values.median()]

        rows = "".join(
            f"<tr><th>{name}</th><td>{escape(str(value))}</td></tr>"
            for name, value in zip(("Min", "Max", "Mean", "Median"), stats, strict=True)
        )
        summaries[index].value = f"<center><table>{rows}</table><div>{message}</div></center>"

    def show_dependency_graph(force=False):
        # Check if the selected node for the dependency graph has changed.
        # If not, we don't need to update the dependency graph.
        nonlocal graph_selection
        nonlocal updating_depth
        selection = (nodes[0].value, parameters[0].value)
        selection_changed = selection != graph_selection
        if not selection_changed and not force:
            return
        graph_selection = selection

        with dependency_output:
            dependency_output.clear_output(wait=True)

            # Test all the reasons we might not be able to plot the dependency graph.
            if dependency_graph is None:
                depth_slider.disabled = True
                print("Provide a model to display parameter dependencies.")
                return
            node, param = selection
            if node is None or param is None:
                depth_slider.disabled = True
                print("Select a parameter to display its dependencies.")
                return
            param_name = GraphState.extended_param_name(node, param)
            if param_name not in dependency_graph:
                depth_slider.disabled = True
                print(f"{param_name} is not in the model's dependency graph.")
                return

            # Build a subgraph for just the incoming dependencies of the selected parameter
            # and compute their distances from the selected parameter.
            subgraph = dependency_graph.build_subgraph(param_name, incoming=True, outgoing=False)
            depths = subgraph.compute_depths()
            max_depth = max(depths.values())
            distances = {key: max_depth - value for key, value in depths.items()}

            # Update the depth slider if the parameter selection (and max depth) has changed.
            if selection_changed:
                updating_depth = True
                try:
                    depth_slider.max = max_depth
                    depth_slider.value = depth_slider.max
                    depth_slider.disabled = depth_slider.max == 0
                finally:
                    updating_depth = False

            # Build positions level by level for all the nodes up to the selected depth.
            labels = subgraph._make_readable_graph_labels()
            positions = {}
            max_layer_size = 0
            for curr_dist in range(depth_slider.value + 1):
                layer = [name for name, value in distances.items() if value == curr_dist]
                for index, name in enumerate(layer):
                    positions[name] = (
                        depth_slider.value - curr_dist,  # x-coordinate based on depth
                        (len(layer) - 1) / 2 - index + 10,  # y-coordinate based on layer and index
                    )
                max_layer_size = max(max_layer_size, len(layer))

            # Plot each parameter as a node in the graph.
            fig = go.Figure(
                go.Scatter(
                    x=[positions[name][0] for name in positions],
                    y=[positions[name][1] for name in positions],
                    text=[escape(labels[name]) for name in positions],
                    mode="markers+text",
                    textposition="top center",
                    marker={"size": 20, "color": "lightgray", "line": {"color": "gray", "width": 1}},
                    hoverinfo="text",
                )
            )

            # Plot each dependency as an arrow between nodes.
            for target in positions:
                for source in subgraph.incoming[target]:
                    if source not in positions:
                        continue
                    fig.add_annotation(
                        x=positions[target][0],
                        y=positions[target][1],
                        ax=positions[source][0],
                        ay=positions[source][1],
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1,
                        arrowwidth=1,
                        arrowcolor="gray",
                        standoff=10,
                        startstandoff=10,
                    )
            fig.update_layout(
                height=max(300, 70 * max_layer_size) + 50,
                margin={"l": 40, "r": 40, "t": 70, "b": 40},
                xaxis={"visible": False, "range": [-0.5, depth_slider.value + 0.5]},
                yaxis={"visible": False},
                showlegend=False,
            )
            display(fig)

    def show_all_output():
        for index in range(2):
            update_summary(index)
        show_dependency_graph()

        # Plot the 1-D histogram for the first node's parameter.
        with plot_outputs[0]:
            plot_outputs[0].clear_output(wait=True)
            node, param = nodes[0].value, parameters[0].value
            if node is None or param is None:
                print("No parameters available for the first node.")
                x_values = None
            else:
                x_values = _scalar_values(node, param)
                if x_values is None:
                    print(f"Cannot plot {node}.{param}: histogram values must be scalar per result.")
                else:
                    x_label = f"{node}.{param}"
                    fig = go.Figure(go.Histogram(x=x_values))
                    fig.update_layout(xaxis_title=x_label, yaxis_title="Count")
                    display(fig)

        # If the second parameter is available, plot a 2-D histogram or scatter with the first
        # parameter's values.
        with plot_outputs[1]:
            plot_outputs[1].clear_output()
            node, param = nodes[1].value, parameters[1].value
            if x_values is None or node is None or node == "-None-" or param is None:
                return
            y_values = _scalar_values(node, param)
            if y_values is None:
                print(f"Cannot plot {node}.{param}: plot values must be scalar per result.")
                return
            if scatter_plot.value:
                fig = go.Figure(go.Scatter(x=x_values, y=y_values, mode="markers"))
            else:
                fig = go.Figure(go.Histogram2d(x=x_values, y=y_values, colorbar={"title": "Count"}))
            fig.update_layout(xaxis_title=x_label, yaxis_title=f"{node}.{param}")
            display(fig)

    def update_selectors(_change=None):
        """Update the parameter options after a node selection changes."""
        nonlocal all_params
        nonlocal updating
        if updating:
            return

        updating = True
        try:
            for node_selector, param_selector in zip(nodes, parameters, strict=True):
                node = node_selector.value
                previous_param = param_selector.value

                param_options = all_params.get(node, [])
                param_selector.options = param_options
                if previous_param in param_options:
                    # Keep the previously selected parameter if it is still available.
                    param_selector.value = previous_param
                elif param_options:
                    # Select the first available parameter from the new list.
                    param_selector.value = next(
                        (param for param in param_options if _scalar_values(node, param) is not None),
                        param_options[0],
                    )

            # Disable the second parameter selector if the second node is not selected.
            parameters[1].disabled = nodes[1].value is None or nodes[1].value == "-None-"
            scatter_plot.disabled = parameters[1].disabled
        finally:
            updating = False
        show_all_output()

    def update_all_output(_change):
        if not updating:
            show_all_output()

    def update_depth(_change):
        if not updating_depth:
            show_dependency_graph(force=True)

    # Handle changes to the node and parameter selectors.
    for node_select in nodes:
        node_select.observe(update_selectors, names="value")
    for param_select in parameters:
        param_select.observe(update_all_output, names="value")
    scatter_plot.observe(update_all_output, names="value")
    depth_slider.observe(update_depth, names="value")
    update_selectors()

    def aligned_row(left, right):
        return widgets.HBox(
            [
                widgets.VBox([item], layout=widgets.Layout(width="50%", min_width="0"))
                for item in (left, right)
            ]
        )

    return widgets.VBox(
        [
            instructions,
            aligned_row(*column_labels),
            aligned_row(*nodes),
            aligned_row(*parameters),
            aligned_row(widgets.HTML(), scatter_plot),
            aligned_row(*summaries),
            aligned_row(*plot_outputs),
            widgets.VBox(
                [widgets.HTML(value="<b>Parameter dependencies</b>"), depth_slider, dependency_output]
            ),
        ]
    )
