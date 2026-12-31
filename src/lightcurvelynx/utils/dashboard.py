"""Notebook dashboards for interactively exploring a table of simulated
light curves. These widgets require the optional dashboard dependencies,
which can be installed with:
`
    pip install 'lightcurvelynx[dashboard]'

This feature is experimental and may change (or be removed) in future releases.
"""

import ast
import html
import warnings

import ipywidgets as widgets
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import to_hex

from lightcurvelynx.astro_utils.mag_flux import flux2mag
from lightcurvelynx.graph_state import GraphState
from lightcurvelynx.math_nodes import _INTERNAL_MATH_NODES
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.utils.plotting import _build_colormap


def _extract_meta_data(results, position, *, custom_params=None):
    """Get the object metadata for a given position in the results DataFrame.

    Parameters
    ----------
    results : nested_pandas.NestedFrame
        The results DataFrame.
    position : int
        The index of the selected object in the results DataFrame.
    custom_params : list, optional
        A list of custom parameter names (in node.parameter format) to include in
        the metadata.
        Default is None.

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
            metadata["Num. Saturated"] = lc["is_saturated"].sum()

    # Check if the data has spectra and, if so, count the number of unique
    # observation times.
    num_spectra = 0
    if "spectra" in results.columns:
        spec = results["spectra"].iloc[position]
        if spec is not None and len(spec) > 0:
            num_spectra = len(np.unique(spec["mjd"]))
    metadata["Num. Spectra"] = num_spectra

    # Add custom parameters from the "params" column if specified.
    if custom_params is not None and "params" in results.columns:
        params_dict = results["params"].iloc[position]
        if params_dict is not None:
            for param_name in custom_params:
                metadata[param_name] = params_dict.get(param_name, "Not Found")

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
    plot_error_bars=True,
    t0=None,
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
    plot_error_bars : bool, optional
        Whether to plot error bars for the flux measurements. Default is True.
    t0 : float, optional
        The reference time to plot as a vertical line. If None then no vertical
        line is plotted. Default is None.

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
                    customdata=np.array(
                        [
                            y_errors,
                            (observations["mjd"]),
                            observations["filter"],
                            observations["is_saturated"],
                        ]
                    ).T.tolist(),
                    error_y={"type": "data", "array": y_errors.tolist(), "visible": plot_error_bars},
                    mode="markers",
                    name=f"Obs {name}",
                    legend=legend,
                    legendgroup=name,
                    legendrank=0,  # Group together the observation trace legend entries.
                    marker={
                        "color": color,
                        "symbol": np.where(observations["is_saturated"], "x", "circle").tolist(),
                    },
                    hovertemplate=(
                        f"<b>%{{fullData.name}}</b><br>MJD: %{{customdata[1]:.4f}}"
                        f"<br>{observation_hover}"
                        f"<br>Filter: %{{customdata[2]}}"
                        f"<br>Saturated: %{{customdata[3]}}<br><extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )

            # If we have a t0, plot it.
            if t0 is not None:
                fig.add_vline(
                    x=t0 - model_start_time,
                    line=dict(color="black", dash="solid"),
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
            if hide_internal and (
                node_name.startswith("_") or any(name in node_name for name in _INTERNAL_MATH_NODES)
            ):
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


def results_explorer_dashboard(
    results,
    *,
    model=None,
    survey_info=None,
    custom_params=None,
):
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
    custom_params : list of str, optional
        Custom parameter names to display for each object. Use dot notation for nested
        parameters, e.g., ``node.param1``. If None, no custom parameters are displayed.
        Default is None.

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

    plot_mag = widgets.Checkbox(
        value=False,
        description="Plot Magnitudes",
        indent=False,
        style={"description_width": "initial"},
    )
    plot_error_bars = widgets.Checkbox(
        value=True,
        description="Plot Error Bars",
        indent=False,
        style={"description_width": "initial"},
    )
    plot_t0 = widgets.Checkbox(
        value=True,
        description="Plot t0 Line",
        indent=False,
        disabled="t0" not in results.columns,
        style={"description_width": "initial"},
    )
    parameters_output = widgets.Output()
    graph_state = None

    has_positions = "ra" in results.columns and "dec" in results.columns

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
                lightcurve = pd.DataFrame(
                    columns=["mjd", "flux", "fluxerr", "filter", "is_saturated"],
                )

            # Determine whether we are plotting the t0 line.
            if plot_t0.value and "t0" in results.columns:
                t0 = results["t0"].iloc[position]
            else:
                t0 = None

            display(
                _lightcurve_figure(
                    lightcurve,
                    model=model,
                    graph_state=graph_state,
                    survey_info=survey_info,
                    plot_magnitudes=plot_mag.value,
                    t0=t0,
                    plot_error_bars=plot_error_bars.value,
                )
            )

    # Create the actual dashboard layout and interaction logic.
    def show_object(position):
        nonlocal graph_state

        # On the left column, we include the object metadata and parameter values.
        with metadata_output:
            metadata_output.clear_output(wait=True)
            metadata_df = _extract_meta_data(results, position, custom_params=custom_params)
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
    plot_t0.observe(lambda change: show_lightcurve(selector.value), names="value")
    plot_error_bars.observe(lambda change: show_lightcurve(selector.value), names="value")
    show_object(selector.value)

    # Build the overall layout of the dashboard.
    # The left column contains the metadata, position information, and (optional) parameter controls.
    left_children = [metadata_output, position_output]
    if "params" in results.columns:
        left_children.extend([hide_internal, parameters_output])
    left_column = widgets.VBox(left_children, layout=widgets.Layout(width="35%", min_width="0"))

    # The right column contains the plot controls followed by the plot output.
    control_box = widgets.VBox(
        [
            widgets.HTML("<b>Light Curve Plotting Controls:</b>"),
            widgets.HBox(
                [
                    widgets.VBox([plot_mag, plot_t0]),
                    widgets.VBox([plot_error_bars]),
                ]
            ),
        ],
        layout=widgets.Layout(margin="0 0 0 40px"),
    )
    right_column = widgets.VBox(
        [control_box, plot_output],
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


def parameter_explorer_dashboard(model, survey_info):
    """Create a notebook widget for manually exploring the parameter space
    of a model.

    The dashboard samples one graph state and displays its parameters by node.
    Apply edits to recompute dependent parameters and simulate the survey light
    curve. Unrelated sampled values are retained. The checkbox hides internal
    nodes without discarding their edits. Reset resamples all parameters and
    displays the resulting light curve.

    Strings, booleans, integers, floats, and None can be edited. Other values
    are displayed as read-only. Each Apply generates a new noisy survey light
    curve. Plot controls switch between flux and magnitude and show or hide t0
    and error bars without resimulating the light curve.

    Parameters
    ----------
    model : BasePhysicalModel
        The model used for the simulation.
    survey_info : SurveyInfo or list of SurveyInfo
        The surveys used for the simulation.

    Returns
    -------
    ipywidgets.VBox
        Display the returned widget in a live Jupyter notebook.
    """
    try:
        import ipywidgets as widgets
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets":
            raise  # pragma: no cover
        raise ImportError(
            "Install the dashboard dependencies with pip install 'lightcurvelynx[dashboard]'."
        ) from exc  # pragma: no cover

    # Sample a single graph state from the model to initialize the dashboard.
    graph_state = model.sample_parameters(num_samples=1)
    surveys = survey_info if isinstance(survey_info, list) else [survey_info]
    dependency_graph = model.build_dependency_graph()

    # Create the dashboard controls and outputs.
    plot_mag = widgets.Checkbox(
        value=False,
        description="Plot Magnitudes",
        indent=False,
        style={"description_width": "initial"},
    )
    plot_error_bars = widgets.Checkbox(
        value=True,
        description="Plot Error Bars",
        indent=False,
        style={"description_width": "initial"},
    )
    plot_t0 = widgets.Checkbox(
        value=True,
        description="Plot t0 Line",
        indent=False,
        style={"description_width": "initial"},
    )
    hide_internal = widgets.Checkbox(value=True, description="Hide Internal Nodes", indent=False)
    apply_button = widgets.Button(description="Apply")
    reset_button = widgets.Button(description="Reset/Resample")
    status = widgets.HTML()
    plot_output = widgets.Output()
    controls = {}
    original_text = {}
    node_widgets = {}
    plotted_results = None
    plotted_state = None

    def _is_editable(name, value):
        """Determine if a value is editable in the dashboard. We only
        allow strings, booleans, integers, floats, and None to be edited.
        Arrays and other types are read-only. Also prevents editing of the
        "function_node_result" parameter.
        """
        if name == "function_node_result":
            return False
        return value is None or (
            not isinstance(value, np.ndarray)
            and isinstance(value, (str, bool, int, float, np.bool_, np.integer, np.floating))
        )

    def _parse_value(text, original):
        """Parse the text input into the appropriate type based on the original value.
        We only support strings, booleans, integers, floats, and None.
        """
        if isinstance(original, str):
            return text
        if isinstance(original, (bool, np.bool_)):
            value = ast.literal_eval(text)
            if not isinstance(value, bool):
                raise ValueError("Expected True or False.")
            return type(original)(value)
        if isinstance(original, (float, np.floating)):
            return type(original)(text)
        if isinstance(original, (int, np.integer)):
            return type(original)(text)
        raise ValueError("Expected a string, boolean, integer, float, or None.")

    # Format and create the parameter fields for each node in the model.
    for node_name, node_params in graph_state.states.items():
        fields = []
        for param_name, value in node_params.items():
            key = (node_name, param_name)
            editable = _is_editable(param_name, value)
            field = widgets.Text(
                value=str(value),
                description=param_name,
                disabled=not editable,
                tooltip=None if editable else "This value is read-only.",
                style={"description_width": "initial"},
                layout=widgets.Layout(width="100%"),
            )
            controls[key] = field
            original_text[key] = str(value)
            fields.append(field)
        node_widgets[node_name] = widgets.VBox([widgets.HTML(f"<b>{html.escape(node_name)}</b>"), *fields])

    def _update_visibility(_change=None):
        """Update the visibility of nodes based on the hide_internal toggle."""
        for node_name, node_widget in node_widgets.items():
            internal = node_name.startswith("_") or any(name in node_name for name in _INTERNAL_MATH_NODES)
            node_widget.layout.display = "none" if hide_internal.value and internal else ""

    def _redraw_lightcurve(_change=None):
        """Draw the light curves."""
        with plot_output:
            lightcurve = None if len(plotted_results) == 0 else plotted_results["lightcurve"].iloc[0]
            plot_output.clear_output(wait=True)
            if lightcurve is None or lightcurve is pd.NA or lightcurve.empty:
                display(widgets.HTML("No survey observations for this object."))
            else:
                t0 = plotted_results["t0"].iloc[0] if plot_t0.value and "t0" in plotted_results else None
                display(
                    _lightcurve_figure(
                        lightcurve,
                        model=model,
                        graph_state=plotted_state,
                        survey_info=surveys,
                        plot_magnitudes=plot_mag.value,
                        t0=t0,
                        plot_error_bars=plot_error_bars.value,
                    )
                )

    def _generate_lightcurve(state):
        """Run the simulation and display the lightcurve for the given state."""
        nonlocal plotted_results, plotted_state
        plotted_results = simulate_lightcurves(model, 1, surveys, graph_state=state, progress_bar=False)
        plotted_state = state
        _redraw_lightcurve()

    def _update_fields(state):
        """Update the UI fields (parameter text boxes) to reflect the current state."""
        for key, field in controls.items():
            node_name, param_name = key
            value = state.states[node_name][param_name]
            field.value = str(value)
            field.disabled = not _is_editable(param_name, value)
            field.tooltip = "This value is read-only." if field.disabled else None
            original_text[key] = str(value)
        status.value = ""

    def _apply_edits(_button):
        nonlocal graph_state
        edits = {}
        for (node_name, param_name), field in controls.items():
            if field.disabled or field.value == original_text[(node_name, param_name)]:
                continue
            try:
                edits[(node_name, param_name)] = _parse_value(
                    field.value, graph_state.states[node_name][param_name]
                )
            except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
                message = html.escape(f"{node_name}.{param_name}: {exc}")
                status.value = f"<span style='color: red'>{message}</span>"
                return

        with plot_output:
            if edits:
                # For every node in the edits dictionary, use the dependency graph to
                # find all affected parameters.
                affected = set()
                for node_name, param_name in edits:
                    name = GraphState.extended_param_name(node_name, param_name)
                    if name in dependency_graph:
                        affected.update(dependency_graph.build_subgraph(name, incoming=False).all_params)

                # Assemble a list of given arguments for the model, including both edited
                # and unaffected parameters.
                given_args = {}
                for node_name, params in graph_state.states.items():
                    for param_name, value in params.items():
                        key = (node_name, param_name)
                        name = GraphState.extended_param_name(node_name, param_name)
                        if key in edits or name not in affected:
                            given_args.setdefault(node_name, {})[param_name] = edits.get(key, value)

                # Create a new state by sampling parameters based on the given arguments.
                new_state = model.sample_parameters(given_args=given_args, num_samples=1)
            else:
                new_state = graph_state
            _generate_lightcurve(new_state)
            graph_state = new_state
            _update_fields(graph_state)

    def reset_parameters(_button):
        """Reset all parameters to a new sampled state."""
        nonlocal graph_state
        with plot_output:
            new_state = model.sample_parameters(num_samples=1)
            if new_state.num_samples != 1:
                raise ValueError("The parameter explorer requires a single sampled object.")
            _generate_lightcurve(new_state)
            graph_state = new_state
            _update_fields(graph_state)

    hide_internal.observe(_update_visibility, names="value")
    plot_mag.observe(_redraw_lightcurve, names="value")
    plot_t0.observe(_redraw_lightcurve, names="value")
    plot_error_bars.observe(_redraw_lightcurve, names="value")
    apply_button.on_click(_apply_edits)
    reset_button.on_click(reset_parameters)
    _update_visibility()
    with plot_output:
        _generate_lightcurve(graph_state)

    left_column = widgets.VBox(
        [hide_internal, widgets.HBox([apply_button, reset_button]), status, *node_widgets.values()],
        layout=widgets.Layout(width="35%", min_width="0"),
    )
    control_box = widgets.VBox(
        [
            widgets.HTML("<b>Light Curve Plotting Controls:</b>"),
            widgets.HBox(
                [
                    widgets.VBox([plot_mag, plot_t0]),
                    widgets.VBox([plot_error_bars]),
                ]
            ),
        ],
        layout=widgets.Layout(margin="0 0 0 40px"),
    )
    right_column = widgets.VBox(
        [control_box, plot_output],
        layout=widgets.Layout(width="65%", min_width="0"),
    )
    return widgets.VBox([widgets.HBox([left_column, right_column])])
