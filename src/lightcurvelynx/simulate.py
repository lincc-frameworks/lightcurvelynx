"""The core functions for running the LightCurveLynx simulation."""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from nested_pandas import NestedFrame
from tqdm import tqdm

from lightcurvelynx.astro_utils.spectrograph import Spectrograph
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils.parallelization_utils import JoblibExecutor, assert_safe_executor
from lightcurvelynx.utils.post_process_results import concat_results, results_drop_empty
from lightcurvelynx.utils.results_builder import SimulationResultBuilder

logger = logging.getLogger(__name__)


class SimulationInfo:
    """A class to hold all the information (data and configuration) for a simulation
    run. This includes the model, the surveys, the passbands, etc. This object
    is used so we have have a single object to pass around to multiprocessing functions.

    Attributes
    ----------
    model : BasePhysicalModel
        The model to draw from. This may have its own parameters which
        will be randomly sampled with each draw.
    num_samples : int
        The number of initially requested parameter sets for fresh sampling. Some nodes
        may produce more realized rows (e.g., strong lensing).
    survey_info : List of SurveyInfo
        The SurveyInfo objects from which to extract information for the samples.
    obs_time_window_offset : tuple(float, float), optional
        A tuple specifying the observer-frame time window offset (start, end) relative
        to t0 in days. This is used to filter the observations to only those within the
        specified observer-frame time window (t0 + start, t0 + end). If None or the model
        does not have a t0 specified, no time window is applied.
    rest_time_window_offset : tuple(float, float), optional
        A tuple specifying the rest-frame time window offset (start, end) relative
        to t0 in days. This is used to filter the observations to only those within the
        specified rest-frame time window (t0 + start, t0 + end). If None or the model
        does not have a t0 and redshift specified, no time window is applied.
    apply_saturation : bool
        Whether to apply saturation thresholds from the ObsTable.
    obstable_save_cols : list of str, optional
        A list of ObsTable columns to be saved as part of the results. This is used
        to save context information about how the light curves were generated. If the column
        is missing from one of the ObsTables, a null value such as None or NaN is used.
        If None, no additional columns are saved.
    param_cols : list of str, optional
        A list of the model's parameter columns to be saved as separate columns in
        the results (instead of just the full dictionary of parameters). These
        must be specified as strings in the node_name.param_name format.
        If None, no additional columns are saved.
    rng : numpy.random._generator.Generator, optional
        A given numpy random number generator to use for this computation. If not
        provided, the function uses the node's random number generator.
    sample_offset : int
        An offset to apply to the sample indices. This is used when splitting
        the simulation into multiple batches for multiprocessing.
    output_file_path : str or Path, optional
        The file path and name of where to save the results. If provided the results
        are saved to this file instead of being returned directly.
    save_full_filter_names : bool
        Whether to save the full filter names in the results (including survey prefix).
    progress_bar : bool
        Whether to show a progress bar during the simulation.
    drop_empty_rows : bool
        Whether to drop rows that have no observations after applying the filters.
    graph_state : GraphState, optional
        The predefined graph state to use to replay a previous simulation. If None,
        a new graph state is sampled.
    kwargs : dict
        Additional keyword arguments to pass to the simulation function.
    """

    def __init__(
        self,
        model,
        num_samples,
        survey_info,
        *,
        obstable_save_cols=None,
        param_cols=None,
        obs_time_window_offset=None,
        rest_time_window_offset=None,
        apply_saturation=True,
        sample_offset=0,
        rng=None,
        output_file_path=None,
        save_full_filter_names=False,
        progress_bar=True,
        drop_empty_rows=False,
        graph_state=None,
        **kwargs,
    ):
        self.model = model
        self.num_samples = num_samples
        if not isinstance(survey_info, list):
            survey_info = [survey_info]
        self.survey_info = survey_info
        self.obs_time_window_offset = obs_time_window_offset
        self.rest_time_window_offset = rest_time_window_offset
        self.apply_saturation = apply_saturation
        self.obstable_save_cols = obstable_save_cols
        self.param_cols = param_cols
        self.sample_offset = sample_offset
        self.rng = rng
        self.kwargs = kwargs
        self.output_file_path = None
        self.save_full_filter_names = save_full_filter_names
        self.progress_bar = progress_bar
        self.drop_empty_rows = drop_empty_rows

        if self.num_samples <= 0:
            raise ValueError("Number of samples must be a positive integer.")

        # Link the graph state if one is provided.
        if graph_state is not None and graph_state.num_samples != self.num_samples:
            raise ValueError(
                f"Graph state has {graph_state.num_samples} samples, but simulation is set to "
                f"{self.num_samples} samples."
            )
        self.graph_state = graph_state

        # If an output file path is provided, check that the directory exists.
        if output_file_path is not None:
            self.output_file_path = Path(output_file_path)
            if not self.output_file_path.parent.exists():
                raise ValueError(f"Output file directory {self.output_file_path.parent} does not exist.")

    def split(self, num_batches=None, batch_size=None):
        """Split the simulation info into multiple batches for parallel processing.

        Parameters
        ----------
        num_batches : int, optional
            The number of batches to split the simulation into. If None, batch_size
            must be provided.
        batch_size : int, optional
            The size of each batch. If None, num_batches must be provided.

        Returns
        -------
        batches : list of SimulationInfo
            A list of SimulationInfo objects, one for each batch.
        """
        if num_batches is None and batch_size is None:
            raise ValueError("Either num_batches or batch_size must be provided.")
        if num_batches is not None and batch_size is not None:
            raise ValueError("Either num_batches or batch_size must be provided, but not both.")

        if num_batches is not None:
            if num_batches <= 0:
                raise ValueError("num_batches must be a positive integer.")
            if num_batches > self.num_samples:
                num_batches = self.num_samples
            batch_size = np.ceil(self.num_samples / num_batches).astype(int)
        else:
            if batch_size <= 0:
                raise ValueError("batch_size must be a positive integer.")
            num_batches = np.ceil(self.num_samples / batch_size).astype(int)

        # Get overall RNG for this simulation. If we do not have one, use the default.
        global_rng = self.rng if self.rng is not None else np.random.default_rng()

        batches = []
        end_idx = 0
        for batch_idx in range(num_batches):
            # Compute the bounds of the batch.
            start_idx = end_idx
            end_idx = min(start_idx + batch_size, self.num_samples)
            batch_num_samples = end_idx - start_idx
            if batch_num_samples <= 0:
                break

            # Make sure we create a unique RNG for each batch. Even if we do not have a global
            # RNG, we do not want to use the ones created with the nodes because they will be
            # correlated across batches.
            seed = global_rng.integers(0, 2**32 - 1)
            batch_rng = np.random.default_rng(seed)

            # If we are saving to a file, modify the output file path for this batch.
            if self.output_file_path is not None:
                batch_output_file_path = (
                    self.output_file_path.parent
                    / f"{self.output_file_path.stem}_part{batch_idx}{self.output_file_path.suffix}"
                )
            else:
                batch_output_file_path = None

            # If we have a graph state, take a slice for this batch.
            if self.graph_state is not None:
                batch_graph_state = self.graph_state.extract_slice(start_idx, end_idx)
            else:
                batch_graph_state = None

            # Create a subset of the batch. Most information is the same (references to the
            # same objects), except for the number of samples and the RNG.
            batch_info = SimulationInfo(
                model=self.model,
                num_samples=batch_num_samples,
                survey_info=self.survey_info,
                obstable_save_cols=self.obstable_save_cols,
                param_cols=self.param_cols,
                obs_time_window_offset=self.obs_time_window_offset,
                rest_time_window_offset=self.rest_time_window_offset,
                apply_saturation=self.apply_saturation,
                sample_offset=self.sample_offset + start_idx,
                rng=batch_rng,
                output_file_path=batch_output_file_path,
                save_full_filter_names=self.save_full_filter_names,
                progress_bar=False,  # Don't show per-batch progress bars.
                drop_empty_rows=self.drop_empty_rows,
                graph_state=batch_graph_state,
                **self.kwargs,
            )
            batches.append(batch_info)
        return batches


def get_time_windows(
    t0,
    z,
    obs_time_window_offset,
    rest_time_window_offset,
    *,
    first_survey_time=None,
    last_survey_time=None,
):
    """Get the time windows for each sample state based on the time window offset.

    Parameters
    ----------
    t0 : float or np.ndarray, optional
        The reference time (t0) for the time windows.
    z : float or np.ndarray, optional
        The redshift for the time windows.
    obs_time_window_offset : tuple(float, float), optional
        A tuple specifying the observer-frame time window offset (start, end) relative
        to t0 in days. If None, no time window is applied.
    rest_time_window_offset : tuple(float, float), optional
        A tuple specifying the rest-frame time window offset (start, end) relative
        to t0 in days. If None, no time window is applied.
    first_survey_time : float or None optional
        The time of the first survey in the observer frame. This is used to check
        for samples that have no observations in the range. If not provided, no such
        check is performed.
    last_survey_time : float or None, optional
        The time of the last survey in the observer frame. This is used to check
        for samples that have no observations in the range. If not provided, no such
        check is performed.

    Returns
    -------
    start_times : np.ndarray or None
        The start times for each sample (t0 + an offset) in the observer frame.
        If a before time is given, this is always returned as an array (even if t0 is a scalar).
        None returned if there is no start time.
    end_times : np.ndarray or None
        The end times for each sample (t0 + an offset) in the observer frame.
        If an after time is given, this is always returned as an array (even if t0 is a scalar).
        None returned if there is no end time.
    """
    if rest_time_window_offset is not None and obs_time_window_offset is not None:
        raise ValueError("Only one of obs_time_window_offset or rest_time_window_offset can be provided.")

    # If the model did not have a t0 or we do not have a time offsets (in either frame),
    # we cannot apply a time window.
    if t0 is None or (obs_time_window_offset is None and rest_time_window_offset is None):
        return None, None

    # If we have a rest-frame time window, convert it to observer-frame.
    if rest_time_window_offset is not None:
        if z is None:
            raise ValueError("Redshift must be provided when using rest_time_window_offset.")
        elif np.isscalar(t0):
            if not np.isscalar(z):
                raise ValueError("If t0 is a scalar, z must also be a scalar.")
        else:
            # t0 is an array, so we need to make sure z we can broadcast z to the same shape.
            try:
                z = np.broadcast_to(z, len(t0))
            except ValueError:
                raise ValueError("Length of redshift array must match length of t0 array.") from None

        if len(rest_time_window_offset) != 2:
            raise ValueError("rest_time_window_offset must be a tuple of (before, after) in days.")

        before = rest_time_window_offset[0]
        if before is not None:
            before = before * (1 + z)

        after = rest_time_window_offset[1]
        if after is not None:
            after = after * (1 + z)
    else:
        # We are using observer-frame time windows.
        if len(obs_time_window_offset) != 2:
            raise ValueError("obs_time_window_offset must be a tuple of (before, after) in days.")
        before, after = obs_time_window_offset

    # If t0 is a scalar, apply the offset directly.
    if np.isscalar(t0):
        t0 = np.array([t0])
    start_times = t0 + before if before is not None else None
    end_times = t0 + after if after is not None else None

    # If we have survey bounds, check and warn if objects are outside of that range.
    if last_survey_time is not None and start_times is not None:
        count = np.sum(start_times > last_survey_time)
        total = len(start_times)
        if count > 0:
            print("Should warn.")
            warnings.warn(
                f"{count} of the {total} restricted time windows start after the "
                f"last survey time ({last_survey_time}). These object will have no "
                f"observations within the survey bounds."
            )
    if first_survey_time is not None and end_times is not None:
        count = np.sum(end_times < first_survey_time)
        total = len(end_times)
        if count > 0:
            print("Should warn.")
            warnings.warn(
                f"{count} of the {total} restricted time windows end before the "
                f"first survey time ({first_survey_time}). These object will have no "
                f"observations within the survey bounds."
            )

    return start_times, end_times


def _simulate_lightcurves_batch(simulation_info):
    """Generate a number of simulations of the given model and information
    from one or more surveys.

    This is a very large function, but the vast majority of the code is just tracking
    the results in three different dictionaries to assemble the final NestedFrame.

    Parameters
    ----------
    simulation_info : SimulationInfo
        The information needed to perform simulate a single batch of results.

    Returns
    -------
    lightcurves : nested_pandas.NestedFrame or Path
        If no output_file_path is specified in simulation_info, a NestedFrame with a row
        for each object. Otherwise the NestedFrame is saved to a file and the function
        returns that file's path.
    """
    sample_offset = simulation_info.sample_offset
    logger.info(f"Starting batch at {sample_offset} with {simulation_info.num_samples} samples.")

    # Extract the parameters from the SimulationInfo that are used repeated
    # (so we have shorter names).
    model = simulation_info.model
    requested_num_samples = simulation_info.num_samples
    obstable = [info.obstable for info in simulation_info.survey_info]
    passbands = [info.passbands for info in simulation_info.survey_info]
    obstable_save_cols = simulation_info.obstable_save_cols
    rng = simulation_info.rng
    num_surveys = len(obstable)

    # Sample the parameter space of this model if it is not already provided. We do this once for
    # all surveys, so each object uses the same parameters across all observations.
    if requested_num_samples <= 0:
        raise ValueError(f"Invalid number of samples requested {requested_num_samples}.")
    if simulation_info.graph_state is not None:
        logger.info("Using provided graph state to sample parameters.")
        sample_states = simulation_info.graph_state
    else:
        logger.info(f"Sampling {requested_num_samples} parameter sets from the model.")
        sample_states = model.sample_parameters(
            num_samples=requested_num_samples,
            rng_info=rng,
            sample_offset=sample_offset,
        )

    # Check the actual number of samples realized. This may be different from the requested number of
    # samples if the model has a state expansion (e.g., strong lensing) or any type of filtering.
    realized_num_samples = sample_states.num_samples
    if realized_num_samples != requested_num_samples:
        logger.info(f"Sampled {requested_num_samples} sources into {realized_num_samples} rows.")

    # Create the data structure to track all of the simulation information and add the
    # standard top-level columns from the model (e.g., ra, dec, t0, redshift).
    logger.info("Setting up result data structures.")
    ra = np.atleast_1d(model.get_param(sample_states, "ra"))
    dec = np.atleast_1d(model.get_param(sample_states, "dec"))
    t0 = np.atleast_1d(model.get_param(sample_states, "t0"))
    redshift = np.atleast_1d(model.get_param(sample_states, "redshift"))
    results_builder = SimulationResultBuilder(ra, dec, t0, redshift)

    # Add any parameters the user wants to save.
    if simulation_info.param_cols is not None:
        for col in simulation_info.param_cols:
            results_builder.add_param_column(col, sample_states)

    # Add any obstable_save_cols to the light curves nested dictionary (note the
    # base columns are already added).
    if obstable_save_cols is None:
        obstable_save_cols = []
    for col in obstable_save_cols:
        results_builder.add_per_observation_column(col, obs_table_list=obstable)
    if simulation_info.save_full_filter_names:
        results_builder.add_per_observation_column("full_filter_name", dtype=str)

    # Add any extra per-observation outputs of the noise models (e.g. uncorrected flux errors).
    # Surveys whose noise model does not produce a column are filled with NaN.
    noise_extra_col_names = []
    for info in simulation_info.survey_info:
        for col in getattr(info.noise_model, "extra_output_columns", []):
            if col not in noise_extra_col_names:
                noise_extra_col_names.append(col)
                results_builder.add_per_observation_column(col, dtype=float)

    # Determine which of the of the simulated positions match the pointings from each
    # ObsTable. We warn if any of the time windows fall completely outside the surveys.
    first_start = np.min([np.min(obstable[i]["time"]) for i in range(num_surveys)])
    last_end = np.max([np.max(obstable[i]["time"]) for i in range(num_surveys)])
    logger.info(
        f"Performing range searches to find matching observations and comparing "
        f"with the survey time range [{first_start}, {last_end}]."
    )
    start_times, end_times = get_time_windows(
        model.get_param(sample_states, "t0"),
        model.get_param(sample_states, "redshift"),
        simulation_info.obs_time_window_offset,
        simulation_info.rest_time_window_offset,
        first_survey_time=first_start,
        last_survey_time=last_end,
    )

    # Do the range searches to find matching observations for each object in each survey.
    all_obs_matches = [
        obstable[i].range_search(ra, dec, t_min=start_times, t_max=end_times) for i in range(num_surveys)
    ]

    # Get all times and all filters as numpy arrays so we can do easy subsets.
    all_times = [obstable[i]["time"].to_numpy(dtype=float) for i in range(num_surveys)]
    all_filters = [obstable[i]["filter"].to_numpy(dtype=str) for i in range(num_surveys)]

    # We loop over objects first, then surveys. This allows us to generate a single block
    # of data for the object over all surveys.
    logger.info("Simulating light curves for each object.")
    for idx, state in tqdm(
        enumerate(sample_states),
        total=realized_num_samples,
        desc="Simulating",
        unit="obj",
        disable=not simulation_info.progress_bar,
    ):
        # Start the data accumulation for observation data for this object (over all surveys).
        results_builder.start_new_object(idx)

        for survey_idx in range(num_surveys):
            # Find the indices, times, and filters where the current model is seen. Skip any
            # surveys where the model is not seen at all.
            obs_index = np.asarray(all_obs_matches[survey_idx][idx])
            if len(obs_index) == 0:
                continue
            obs_times = all_times[survey_idx][obs_index]
            obs_filters = all_filters[survey_idx][obs_index]

            # Check for duplicate observation times in the same survey.
            nobs = len(obs_times)
            if len(np.unique(obs_times)) != nobs:
                warnings.warn(
                    "Found duplicate observation times in a single survey. "
                    "This may be due to the ObsTable providing ccd level info,"
                    "or may indicate an issue with the ObsTable."
                )

            # Split on whether we are evaluating bandfluxes or spectra.
            if isinstance(passbands[survey_idx], Spectrograph):
                # This is a spectrograph, so we compute the spectra for the spectra column.
                query_waves = passbands[survey_idx].query_waves

                sed = model.evaluate_sed(obs_times, query_waves, state, rng_info=rng)
                measured_flux_perfect = passbands[survey_idx].evaluate(sed)

                # Simulate spectrograph noise.
                noise_model = simulation_info.survey_info[survey_idx].noise_model
                if noise_model is None:
                    measured_flux = np.copy(measured_flux_perfect)
                    measured_flux_error = np.zeros_like(measured_flux_perfect)
                else:
                    measured_flux, measured_flux_error = noise_model.apply_noise(
                        measured_flux_perfect,
                        obs_table=obstable[survey_idx],
                        indices=obs_index,
                        rng=rng,
                        sed=sed,
                    )

                # We append each spectral as a separate entry in the spectra nested dictionary.
                for obs_idx, obs_time in enumerate(obs_times):
                    # Because we are processing one observation at a time, we can save the extra columns
                    # as individual values.
                    extra_cols = {
                        col: obstable[survey_idx].get_value_per_row(col, indices=obs_index, default=None)[0]
                        for col in obstable_save_cols
                    }
                    for col in noise_extra_col_names:
                        extra_cols[col] = np.nan
                    results_builder.add_spectra_observations(
                        mjd=obs_time,
                        waves=passbands[survey_idx].bin_centers,
                        measured_flux_perfect=measured_flux_perfect[obs_idx],
                        measured_flux=measured_flux[obs_idx],
                        measured_flux_error=measured_flux_error[obs_idx],
                        instrument=passbands[survey_idx].instrument,
                        **extra_cols,
                    )
            else:
                # This is a PassbandGroup integrator, so we compute the bandfluxes for the lightcurves column.
                # Compute the bandfluxes and errors over just the given filters.
                bandfluxes_perfect = model.evaluate_bandfluxes(
                    passbands[survey_idx],
                    obs_times,
                    obs_filters,
                    state,
                    rng_info=rng,
                )

                # Simulate bandflux noise.
                noise_model = simulation_info.survey_info[survey_idx].noise_model
                noise_extra_cols = {}
                if noise_model is None:
                    bandfluxes = np.copy(bandfluxes_perfect)
                    bandfluxes_error = np.zeros_like(bandfluxes_perfect)
                else:
                    bandfluxes, bandfluxes_error, noise_extra_cols = noise_model.apply_noise_with_extras(
                        bandfluxes_perfect,
                        obs_table=obstable[survey_idx],
                        indices=obs_index,
                        rng=rng,
                    )

                # Apply saturation thresholds from the ObsTable if they are requested.
                if simulation_info.apply_saturation:
                    bandfluxes, bandfluxes_error, saturation_flags = obstable[survey_idx].compute_saturation(
                        bandfluxes, bandfluxes_error, obs_index
                    )
                else:
                    saturation_flags = [False] * nobs

                # Create a dictionary of the extra columns to be added.
                extra_cols = {
                    col: obstable[survey_idx].get_value_per_row(col, indices=obs_index, default=None)
                    for col in obstable_save_cols
                }
                if simulation_info.save_full_filter_names:
                    obs_filters = np.asarray(obs_filters)
                    full_filter_names = np.empty_like(obs_filters, dtype=object)
                    for filter_name in np.unique(obs_filters):
                        pb_obj = passbands[survey_idx][filter_name]
                        full_filter_names[obs_filters == filter_name] = pb_obj.full_name
                    extra_cols["full_filter_name"] = full_filter_names.tolist()

                # Add any extra per-observation outputs of the noise model (e.g. uncorrected errors).
                for col in noise_extra_col_names:
                    extra_cols[col] = noise_extra_cols.get(col, np.full(nobs, np.nan))

                # Save the values for this set of observations, including any extra columns.
                results_builder.add_light_curve_observations(
                    mjd=obs_times,
                    filter=obs_filters,
                    flux_perfect=bandfluxes_perfect,
                    flux=bandfluxes,
                    fluxerr=bandfluxes_error,
                    survey_idx=[survey_idx] * nobs,
                    obs_idx=obs_index,
                    is_saturated=saturation_flags,
                    **extra_cols,
                )

        # Finish this object and append it to the main results.
        results_builder.append_current_object()

    # Create the nested frame and either save it to a file or return it directly.
    logger.info("Compiling results.")
    results = results_builder.build_results(state=sample_states)

    # Drop any rows that have neither lightcurve nor spectra data.
    if simulation_info.drop_empty_rows:
        results = results_drop_empty(results)

    # If we are writing the subsets out to files, write this subset.
    if simulation_info.output_file_path is not None:
        results.to_parquet(simulation_info.output_file_path)
        return simulation_info.output_file_path
    return results


def _simulate_lightcurves_parallel(simulation_info, executor, batch_size=1_000):
    """Generate a number of simulations of the given model and information
    from one or more surveys.

    Parameters
    ----------
    simulation_info : SimulationInfo
        The information needed to perform simulate a single batch of results.
    executor : concurrent.futures.Executor
        The executor object to use for parallel processing.
    batch_size : int, optional
        The number of samples to process in each batch when using multiprocessing.
        Default is 1000.

    Returns
    -------
    lightcurves : list of nested_pandas.NestedFrame or Path
        If no output_file_path is specified in simulation_info, a NestedFrame with a row
        for each object. Otherwise the NestedFrame is saved to a file and the function
        returns that file's path.
    """
    # Check that the executor settings are safe for LightCurveLynx models.
    assert_safe_executor(executor)

    # Perform the simulation in parallel batches (with a single progress bar) and
    # combine the results. Since different frameworks may return either Future
    # objects or direct results from the map function, we check for both.
    batches = simulation_info.split(batch_size=batch_size)
    result_list = [None] * len(batches)
    with tqdm(
        total=simulation_info.num_samples,
        desc="Simulating",
        unit="obj",
        disable=not simulation_info.progress_bar,
    ) as progress_bar:
        futures_or_results = executor.map(_simulate_lightcurves_batch, batches)
        for batch_idx, res in enumerate(futures_or_results):
            if hasattr(res, "result") and callable(res.result):  # A Future
                result_list[batch_idx] = res.result()
            else:  # A direct result
                result_list[batch_idx] = res
            progress_bar.update(batches[batch_idx].num_samples)
    return result_list


def simulate_lightcurves(
    model,
    num_samples,
    survey_info,
    *,
    obstable_save_cols=None,
    param_cols=None,
    obs_time_window_offset=None,
    rest_time_window_offset=None,
    apply_saturation=True,
    output_file_path=None,
    rng=None,
    executor=None,
    num_jobs=None,
    batch_size=100_000,
    save_full_filter_names=False,
    drop_empty_rows=False,
    progress_bar=True,
    graph_state=None,
):
    """Generate a number of simulations of the given model and information
    from one or more surveys. The result data can either be returned directly
    (as a single nested data frame) or saved to file(s).

    The columns in the return NestedFrame can include a mix of default information
    from the source object (e.g., ra, dec, t0, redshift), a nested lightcurve table,
    a saved parameters data block (with all the model's parameters), and any additional
    user-specified values.

    Parameters
    ----------
    model : BasePhysicalModel
        The model to draw from. This may have its own parameters which will be randomly
        sampled with each draw. This object's parameters (e.g., ra, dec) will be saved
        to the result columns.
    num_samples : int
        The number of initially requested parameter sets for fresh sampling. Some nodes
        may produce more realized rows (e.g., strong lensing). For replay this must
        match the number of samples in the ``graph_state``.
    survey_info : SurveyInfo, ObsTable, List of SurveyInfo, or List of ObsTable
        The SurveyInfo object(s) from which to extract information for the samples. If ObsTables
        are passed instead, they will be converted to SurveyInfo objects internally using
        the default passband group and noise model information. This functionality is provided for
        API backwards compatibility and will be removed in a future version.
    obs_time_window_offset : tuple(float, float), optional
        A tuple specifying the observer-frame time window offset (start, end) relative
        to t0 in days. This is used to filter the observations to only those within the
        specified observer-frame time window (t0 + start, t0 + end). If None or the model
        does not have a t0 specified, no time window is applied. May not be used together
        with rest_time_window_offset.
    rest_time_window_offset : tuple(float, float), optional
        A tuple specifying the rest-frame time window offset (start, end) relative
        to t0 in days. This is used to filter the observations to only those within the
        specified rest-frame time window (t0 + start, t0 + end). If None or the model
        does not have a t0 and redshift specified, no time window is applied. May not be used
        together with obs_time_window_offset.
    apply_saturation : bool
        Whether to apply saturation thresholds from the ObsTable.
    obstable_save_cols : list of str, optional
        A list of ObsTable columns to be saved as part of the results. This is used
        to save context information about how the light curves were generated. If the column
        is missing from one of the ObsTables, a null value such as None or NaN is used.
        If None, no additional columns are saved.
    param_cols : list of str, optional
        A list of the model's parameter columns to be saved as separate columns in
        the results (instead of just the full dictionary of parameters). These
        must be specified as strings in the node_name.param_name format.
        If None, no additional columns are saved.
    output_file_path : str or Path, optional
        The file path and name of where to save the results. If provided the results
        are saved to this file instead of being returned directly. If the simulation
        is run in parallel, multiple files are created with a _partN suffix.
    rng : numpy.random._generator.Generator, optional
        A given numpy random number generator to use for this computation. If not
        provided, the function uses the node's random number generator.
    executor : concurrent.futures.Executor, optional
        The executor object that to use for parallel processing. This can be any object that
        supports concurrent.futures's map() function, returning either Future objects or
        direct results. If None, the function runs in serial.
    num_jobs : int, optional
        If provided (and no executor is provided) creates a process pool (ProcessPoolExecutor)
        with the given number of workers to process the results.
    drop_empty_rows : bool, optional
        Whether to drop rows that have no observations. Default is False.
    batch_size : int, optional
        The number of samples to process in each batch. This applies both to serial and parallel
        execution so that users can apply in-place filtering and file checkpoints during processing.
        Default is 100_000.
    save_full_filter_names : bool
        Whether to save the full filter names in the results (including survey prefix).
    progress_bar : bool
        Whether to show a progress bar during the simulation.
    graph_state : GraphState, optional
        The predefined graph state to use to replay a previous simulation. If None,
        a new graph state is sampled.

    Returns
    -------
    lightcurves : nested_pandas.NestedFrame or list of Path
        If output_file_path is None, a NestedFrame with a row for each object. Otherwise
        the file(s) are saved and the function returns a list of Paths to the saved files.
    """
    if output_file_path is not None:
        output_file_path = Path(output_file_path)
        output_file_path.parent.mkdir(parents=True, exist_ok=True)

    # Check the type of the survey_info argument and ensure it contains only SurveyInfo objects.
    if not isinstance(survey_info, list):
        survey_info = [survey_info]
    for idx, obj in enumerate(survey_info):
        if not isinstance(obj, SurveyInfo):
            raise ValueError(
                f"Invalid object in survey_info list at index {idx}. "
                f"Expected SurveyInfo, but got {type(obj)}. Note that passing "
                "ObsTable objects directly is no longer supported."
            )

    # Create the simulation info wrapper.
    simulation_info = SimulationInfo(
        model=model,
        num_samples=num_samples,
        survey_info=survey_info,
        rng=rng,
        obs_time_window_offset=obs_time_window_offset,
        rest_time_window_offset=rest_time_window_offset,
        apply_saturation=apply_saturation,
        obstable_save_cols=obstable_save_cols,
        param_cols=param_cols,
        output_file_path=output_file_path,
        save_full_filter_names=save_full_filter_names,
        drop_empty_rows=drop_empty_rows,
        progress_bar=progress_bar,
        graph_state=graph_state,
    )

    # Compute the number of batches that will be needed, based on the batch size
    # and number of samples.
    if num_jobs is None:
        num_jobs = 1  # Do this in serial.
    elif num_jobs <= 0:  # pragma: no cover
        raise ValueError("num_jobs must be a positive integer.")
    batch_size = np.min([batch_size, np.ceil(num_samples / num_jobs).astype(int)])
    num_batches = np.ceil(num_samples / batch_size).astype(int)
    logger.info(f"Using num_jobs={num_jobs} and batch_size={batch_size} a total of {num_batches} batches.")

    # Run the simulations.
    if executor is not None:
        # If we have an executor, use that regardless of the other settings.
        result_list = _simulate_lightcurves_parallel(simulation_info, executor, batch_size=batch_size)
    elif num_batches == 1:
        # We only have a single batch, so we can run it in serial.
        result_list = [_simulate_lightcurves_batch(simulation_info)]
    elif num_jobs == 1:
        # We have multiple batches, but only one job, so we run them serially.
        batches_list = simulation_info.split(batch_size=batch_size)
        result_list = [_simulate_lightcurves_batch(batch) for batch in batches_list]
    else:
        # We want to run in parallel, but did not provide and executor. We create a
        # joblib executor with the specified number of jobs.
        try:
            from joblib import Parallel
        except ImportError as err:
            raise ImportError("joblib is required for parallel execution with JoblibExecutor.") from err

        with Parallel(n_jobs=num_jobs, mmap_mode="c") as parallel:
            result_list = _simulate_lightcurves_parallel(
                simulation_info,
                JoblibExecutor(parallel),
                batch_size=batch_size,
            )

    # If we returned the results directly, concatenate them into a single NestedFrame.
    # If we saved them to file, return the list of file paths.
    if len(result_list) == 1:
        results = result_list[0]
    elif output_file_path is None:
        results = concat_results(result_list)
    else:
        results = result_list
    return results


def compute_single_noise_free_lightcurve(
    model,
    graph_state,
    passbands,
    *,
    rest_frame_phase_min=-50.0,
    rest_frame_phase_max=50.0,
    rest_frame_phase_step=2.0,
):
    """Compute the noise-free light curve for a single object.

    This is a helper function for compute_noise_free_lightcurves.

    Parameters
    ----------
    model : BasePhysicalModel
        The model object to use for generating the light curves.
    graph_state : GraphState
        The state of the graph for the simulation. Must be a single state
        (num_samples=1).
    passbands : PassbandGroup
        The passbands to use for generating the bandfluxes.
    rest_frame_phase_min : float or np.ndarray
        The minimum rest-frame phase (in days) at which to evaluate the light curve.
        If an array is given, it must match the number of samples in graph_state.
        Default is -50.0 days.
    rest_frame_phase_max : float or np.ndarray
        The maximum rest-frame phase (in days) at which to evaluate the light curve.
        If an array is given, it must match the number of samples in graph_state.
        Default is 50.0 days.
    rest_frame_phase_step : float or np.ndarray
        The step size (in days) between rest-frame phases at which to evaluate the light curve.
        If an array is given, it must match the number of samples in graph_state.
        Default is 2.0 days.

    Returns
    -------
    lightcurves : dict
        A dictionary mapping each filter name to the corresponding array of bandfluxes (in nJy),
        with an additional keys "times" (in MJD) and "rest_phase" (in days relative to t0).
    """
    if graph_state.num_samples != 1:
        raise ValueError("graph_state must have num_samples=1.")

    # Generate the rest-frame times at which to evaluate the light curve.
    rest_phase = np.arange(rest_frame_phase_min, rest_frame_phase_max, step=rest_frame_phase_step)
    times = rest_phase.copy()

    # Compute the observed-frame times (MJD) if needed.
    redshift = model.get_param(graph_state, "redshift")
    if redshift is not None and redshift > 0:
        times = times * (1 + redshift)

    t0 = model.get_param(graph_state, "t0")
    if t0 is not None:
        times += t0

    # Compute the light curve without noise for each time in each filter.
    lightcurves = {"times": times, "rest_phase": rest_phase}
    for filter in passbands.filters:
        filters_array = np.full(len(times), filter)
        bandfluxes = model.evaluate_bandfluxes(passbands, times, filters_array, graph_state)
        lightcurves[filter] = bandfluxes
    return lightcurves


def compute_noise_free_lightcurves(
    model,
    graph_state,
    passbands,
    *,
    rest_frame_phase_min=-50.0,
    rest_frame_phase_max=50.0,
    rest_frame_phase_step=2.0,
):
    """Compute the noise-free light curves for a given model and one more more states
    at given times (in either MJD or rest-frame phase).

    This function simulates the light curves without adding any noise, allowing
    for the analysis of the underlying model behavior.

    Parameters
    ----------
    model : BasePhysicalModel
        The model object to use for generating the light curves.
    graph_state : GraphState
        The state of the graph for the simulation.
    passbands : PassbandGroup
        The passbands to use for generating the bandfluxes.
    rest_frame_phase_min : float or np.ndarray
        The minimum rest-frame phase (in days) at which to evaluate the light curve.
        If an array is given, it must match the number of samples in graph_state.
        Default is -50.0 days.
    rest_frame_phase_max : float or np.ndarray
        The maximum rest-frame phase (in days) at which to evaluate the light curve.
        If an array is given, it must match the number of samples in graph_state.
        Default is 50.0 days.
    rest_frame_phase_step : float or np.ndarray
        The step size (in days) between rest-frame phases at which to evaluate the light curve.
        If an array is given, it must match the number of samples in graph_state.
        Default is 2.0 days.

    Returns
    -------
    lightcurves : nested_pandas.NestedFrame
        A NestedFrame with a row for each object that contains a "lightcurve" column
        with a dictionary mapping each filter name to the corresponding array of
        bandfluxes (in nJy), with an additional nested columns "times" (in MJD) and
        "rest_phase" (in days relative to t0).
    """
    # Expand any scalar inputs to arrays.
    num_samples = graph_state.num_samples
    if np.isscalar(rest_frame_phase_min):
        rest_frame_phase_min = np.full(num_samples, rest_frame_phase_min)
    if np.isscalar(rest_frame_phase_max):
        rest_frame_phase_max = np.full(num_samples, rest_frame_phase_max)
    if np.isscalar(rest_frame_phase_step):
        rest_frame_phase_step = np.full(num_samples, rest_frame_phase_step)

    # Set up the per-model dictionary.
    results_dict = {
        "id": np.arange(num_samples).tolist(),
        "ra": np.atleast_1d(model.get_param(graph_state, "ra")).tolist(),
        "dec": np.atleast_1d(model.get_param(graph_state, "dec")).tolist(),
        "z": np.atleast_1d(model.get_param(graph_state, "redshift")).tolist(),
    }

    # Set up the nested dictionary with the light curve information.
    all_filters = passbands.filters
    nested_index = []
    nested_dict = {"times": [], "rest_phase": []}
    for filter in all_filters:
        nested_dict[filter] = []

    # Compute each light curve.
    for idx, state_i in enumerate(graph_state):
        lc = compute_single_noise_free_lightcurve(
            model,
            state_i,
            passbands,
            rest_frame_phase_min=rest_frame_phase_min[idx],
            rest_frame_phase_max=rest_frame_phase_max[idx],
            rest_frame_phase_step=rest_frame_phase_step[idx],
        )

        # Append the light curve data onto the nested dictionary.
        for key in nested_dict:
            nested_dict[key].extend(list(lc[key]))
        nested_index.extend([idx] * len(lc["times"]))

    # Create the nested results frame.
    results = NestedFrame(data=results_dict, index=list(range(num_samples)))
    nested_frame = pd.DataFrame(data=nested_dict, index=nested_index)
    results = results.join_nested(nested_frame, "lightcurve")
    return results
