"""Model that generate the SED or bandflux of a source based on given predefined observer frame
SED curves at given wavelengths.

Note: If you are interested in generating light curves from band-level curves, use
the LightcurveTemplateModel in src/lightcurvelynx/models/lightcurve_template_model.py
instead.
"""

import logging
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import yaml
from citation_compass import cite_inline
from scipy.interpolate import RectBivariateSpline, interp1d
from tqdm import tqdm

from lightcurvelynx.astro_utils.unit_utils import flam_to_fnu
from lightcurvelynx.math_nodes.given_sampler import GivenValueSampler
from lightcurvelynx.models.physical_model import SEDModel

logger = logging.getLogger(__name__)


class SEDTemplate:
    """A class to hold a grid of SED data over time and wavelength, and provide
    interpolation capabilities. The quantities can use whichever units are desired.

    Attributes
    ----------
    wavelengths : np.ndarray
        A length W array of the wavelengths for the SED.
    times : np.ndarray
        A length T array of the times for the SED relative to the reference epoch.
    interp : scipy.interpolate object
        The type of interpolation to use. One of 'linear' or 'cubic'.
    baseline_interp : scipy.interpolate object or None
        The interpolation object for the baseline SED values, if provided. None if no baseline is used.
    period : float or None
        The period of this data, if it is periodic. Default is None.

    Parameters
    ----------
    grid_data : np.ndarray
        The data for the template. This can either be a 2D "component" matrix of shape (N x 3)
        containing columns for phases, wavelengths, and fluxes. Or, if the phases and wavelength
        arrays are provided, the data can be a 2D "value" matrix of shape (T x W) containing
        the fluxes for each time and wavelength combination.
    times : np.ndarray, optional
        A length T array of the phases (times relative to the reference epoch) for the SED.
        Required if grid_data is a 2D "value" matrix.
    wavelengths : np.ndarray, optional
        A length W array of the wavelengths for the SED. Required if grid_data is a 2D "value" matrix.
    sed_data_t0 : float, optional
        The reference epoch of the input SED template. This is the time stamp of the input
        array that will correspond to t0 in the model. Default is 0.0.
    interpolation_type : str, optional
        The type of interpolation to use. One of 'linear' or 'cubic'. Default is 'linear'.
    periodic : bool, optional
        Whether the SED template is periodic. Default is False.
    baseline : np.ndarray or None, optional
        A length W array of baseline SED values for each wavelength. This is only used
        for non-periodic SED templates when they are not active. Default is None.
    **kwargs : dict
        Additional keyword arguments that are ignored.
    """

    def __init__(
        self,
        grid_data,
        times=None,
        wavelengths=None,
        *,
        sed_data_t0=0.0,
        interpolation_type="linear",
        periodic=False,
        baseline=None,
        **kwargs,
    ):
        if (wavelengths is None) != (times is None):
            raise ValueError("wavelengths and phases must either both be provided or both be None.")
        if wavelengths is None or times is None:
            # Extract the grid data from the three-column input (phase, wavelength, flux) such that
            # the times and wavelengths are in sorted order.
            grid_data = np.asarray(grid_data)
            if grid_data.ndim != 2 or grid_data.shape[1] != 3:
                raise ValueError(
                    "If wavelengths and times are not provided, grid_data must be a 2D array with "
                    f"shape (N x 3). Got {grid_data.shape} instead."
                )
            self.phases, self.wavelengths, sed_values = SEDTemplate._three_column_to_matrix(grid_data)
        else:
            self.phases = np.asarray(times)
            self.wavelengths = np.asarray(wavelengths)
            sed_values = np.asarray(grid_data)

        # Check that the data has enough elements to define a valid SED template.
        if len(self.phases) < 2:
            raise ValueError("Times array must have at least two elements.")
        if not all(np.isfinite(self.phases)):
            raise ValueError("Input times contain NaNs or infinite values.")
        if not np.all(np.diff(self.phases) > 0):
            raise ValueError("The times must be monotonically increasing.")

        if len(self.wavelengths) < 2:
            raise ValueError("You must provide at least two wavelengths.")
        if not all(np.isfinite(self.wavelengths)):
            raise ValueError("Input wavelengths contain NaNs or infinite values.")
        if not np.all(np.diff(self.wavelengths) > 0):
            raise ValueError("Wavelengths must be monotonically increasing.")

        # Check the dimensions of the SED values match the phases and wavelengths.
        if sed_values.shape != (len(self.phases), len(self.wavelengths)):
            raise ValueError(
                f"grid_data shape {sed_values.shape} must match (len(phases), len(wavelengths)) "
                f"= ({len(self.phases)}, {len(self.wavelengths)})."
            )
        if not np.all(np.isfinite(sed_values)):
            raise ValueError("Input SED values contain NaNs or infinite values.")

        # Apply the sed_data_t0 offset to the phases to get the times.
        self.times = self.phases - sed_data_t0

        # Validate the baseline data.
        if baseline is not None:
            baseline = np.asarray(baseline)
            if baseline.shape != (len(self.wavelengths),):
                raise ValueError(
                    f"baseline shape {baseline.shape} must match wavelengths shape {self.wavelengths.shape}."
                )
        self.baseline = baseline

        # If the SED template is periodic, validate the input data and compute the period.
        if periodic:
            if len(self.times) < 2:
                raise ValueError("At least two time points are required for periodic SED templates.")
            if not np.isclose(self.times[0], 0.0):
                self.times = self.times - self.times[0]
            if not np.allclose(sed_values[0, :], sed_values[-1, :]):
                raise ValueError(
                    "For periodic SED templates, the first and last SED values for "
                    "each wavelength must match."
                )
            self.period = self.times[-1] - self.times[0]
        else:
            self.period = None

        # Set up the interpolation object for this SED.
        self._interpolation_type = interpolation_type
        interp_degree = 3 if interpolation_type == "cubic" else 1
        self.interp = RectBivariateSpline(
            self.times,
            self.wavelengths,
            sed_values,
            kx=interp_degree,
            ky=interp_degree,
        )

        if self.baseline is not None:
            self.baseline_interp = interp1d(
                self.wavelengths,
                self.baseline,
                kind=self._interpolation_type,
                bounds_error=False,
                fill_value=0.0,
            )
        else:
            self.baseline_interp = None

    @property
    def is_periodic(self):
        """Whether this SED template is periodic."""
        return self.period is not None

    @classmethod
    def from_file(cls, file_path, **kwargs):
        """Create a SEDTemplate from a file containing three-column data:
        times, wavelengths, and fluxes.

        Parameters
        ----------
        file_path : str or Path
            The path to the file containing the SED data.
        **kwargs : dict
            Additional keyword arguments to pass to the SEDTemplate constructor.

        Returns
        -------
        SEDTemplate
            The created SEDTemplate instance.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"SED data file not found: {file_path}.")

        data = np.loadtxt(file_path, comments="#")
        return cls(data, **kwargs)

    @classmethod
    def from_components(cls, times, wavelengths, sed_values, **kwargs):
        """Create a SEDTemplate from separate time, wavelength, and SED value arrays. This is
        a convenience method that packs the data into (and then later unpacks the data from) the
        required three-column format.

        Notes
        -----
        This function is deprecated and will be removed in a future version. Users can now
        directly use the SEDTemplate constructor with the appropriate arguments.

        Parameters
        ----------
        times : np.ndarray
            A length T array of times.
        wavelengths : np.ndarray
            A length W array of wavelengths.
        sed_values : np.ndarray
            A 2D array of shape (T x W) containing the SED values.
        **kwargs : dict
            Additional keyword arguments to pass to the SEDTemplate constructor.
        """
        warnings.warn(
            (
                "from_components is deprecated and will be removed in a future version. "
                "Please use the SEDTemplate constructor directly with the appropriate arguments."
            ),
            DeprecationWarning,
        )

        return cls(
            sed_values,
            times=times,
            wavelengths=wavelengths,
            **kwargs,
        )

    def evaluate_sed(self, times, wavelengths):
        """Evaluate the SED at the given times and wavelengths.

        Parameters
        ----------
        times : np.ndarray
            A length T array of times (in the given units) at which to evaluate the SED
            (relative to t0).
        wavelengths : np.ndarray
            A length W array of wavelengths (in the given units) at which to evaluate the SED.

        Returns
        -------
        sed_values : np.ndarray
            A (T x W) matrix of SED values (in the given units) at the given times and wavelengths.
        """
        sed_values = np.zeros((len(times), len(wavelengths)))

        if self.period is None:
            # Check which times and wavelengths are in range and only evaluate those.
            time_in_range = (times >= self.times[0]) & (times <= self.times[-1])
            wave_in_range = (wavelengths >= self.wavelengths[0]) & (wavelengths <= self.wavelengths[-1])
            query_waves = wavelengths[wave_in_range]

            sed_values[np.ix_(time_in_range, wave_in_range)] = self.interp(
                times[time_in_range], query_waves, grid=True
            )

            # Outside the time range use the (wavelength-interpolated) baseline value.
            if self.baseline_interp is not None:
                baseline_values = self.baseline_interp(query_waves)
                sed_values[np.ix_(~time_in_range, wave_in_range)] = baseline_values
        else:
            # Create the modulo times for periodic evaluation and an inverse mapping to original order.
            times = np.mod(times, self.period)
            argsort_idx = np.argsort(times)
            inv_idx = np.empty_like(argsort_idx)
            inv_idx[argsort_idx] = np.arange(len(times))

            # Check which wavelengths are in range and only evaluate those.
            wave_in_range = (wavelengths >= self.wavelengths[0]) & (wavelengths <= self.wavelengths[-1])
            query_waves = wavelengths[wave_in_range]

            partial_sed_values = self.interp(times[argsort_idx], query_waves, grid=True)
            sed_values[np.ix_(np.arange(len(times)), wave_in_range)] = partial_sed_values[inv_idx, :]
        return sed_values

    @staticmethod
    def _three_column_to_matrix(data):
        """Convert 3-column SED data to a matrix form.

        Parameters
        ----------
        data : np.ndarray
            A 2D array of shape (N x 3) containing phases, wavelengths, and fluxes.

        Returns
        -------
        unique_phases : np.ndarray
            A length T array of unique phases sorted by time.
        unique_wavelengths : np.ndarray
            A length W array of unique wavelengths sorted by wavelength.
        sed_matrix : np.ndarray
            A 2D array of shape (T x W) with fluxes.

        Warns
        -----
        UserWarning
            If there are duplicate phase/wavelength pairs; the first value is kept.
            Also if phase/wavelength combinations are missing; these values are set to zero.
        """
        phases = data[:, 0]
        wavelengths = data[:, 1]
        fluxes = data[:, 2]

        # Find the (sorted) unique phases and wavelengths (unique sorts by default) and
        # create an empty T x W matrix for the SED values.
        unique_wavelengths = np.unique(wavelengths)
        unique_phases = np.unique(phases)
        sed_matrix = np.zeros((len(unique_phases), len(unique_wavelengths)))

        # For each phase and wavelength find the matrix index where it should go,
        # allowing for out of order arrays.
        wave_idx = np.searchsorted(unique_wavelengths, wavelengths)
        phase_idx = np.searchsorted(unique_phases, phases)

        # Use a flat index to check for duplicate phase/wavelength pairs. If a
        # duplicate is found, warn the user and only keep the first occurrence.
        flat_idx = phase_idx * len(unique_wavelengths) + wave_idx
        unique_flat_idx, first_idx = np.unique(flat_idx, return_index=True)
        if len(flat_idx) != len(unique_flat_idx):
            warnings.warn(
                "Duplicate phase/wavelength pairs found; keeping the first value.",
                UserWarning,
            )
            phase_idx = phase_idx[first_idx]
            wave_idx = wave_idx[first_idx]
            fluxes = fluxes[first_idx]
        sed_matrix[phase_idx, wave_idx] = fluxes

        missing_count = sed_matrix.size - len(unique_flat_idx)
        if missing_count:
            warnings.warn(
                f"SED grid is missing {missing_count} phase/wavelength combinations. "
                "Using 0.0 for the missing combinations."
            )

        return unique_phases, unique_wavelengths, sed_matrix

    def plot(self, *, t0=None):
        """Plot the SED template as a surface over time and wavelength.

        Parameters
        ----------
        t0 : float, optional
            The reference time for the zero phase that is used to shift the
            phases to MJD. If not provided, the plot will be in phase space.
            Default: None (plot in phase space if not provided)
        """
        import matplotlib.pyplot as plt

        times, wavelengths = np.meshgrid(self.times, self.wavelengths, indexing="ij")
        fluxes = self.interp(self.times, self.wavelengths)
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")

        if t0 is None:
            ax.plot_surface(times, wavelengths, fluxes, cmap="viridis")
            ax.set_xlabel("Phase (Days)")
        else:
            ax.plot_surface(times + t0, wavelengths, fluxes, cmap="viridis")
            ax.set_xlabel("Time (MJD)")
        ax.set_ylabel("Wavelength (Å)")
        ax.set_zlabel("Flux (nJy)")
        ax.set_title("SED Template")


class SEDTemplateModel(SEDModel):
    """A model that generates either the SED or bandflux of a source based on
    SED values at given times and wavelengths.

    SEDTemplateModel supports both periodic and non-periodic data. If the template
    is not periodic then the given values will be interpolated during the time range
    of the template. Values outside the time range (before and after) will be set to
    the baseline value for that wavelength (0.0 by default).

    The values for all wavelengths outside the range of the data will be zero.

    Parameterized values include:

    * dec - The object's declination in degrees.
    * ra - The object's right ascension in degrees.
    * t0 - The t0 of the zero phase (if applicable), date.

    Note
    ----
    If you are interested in generating light curves from band-level curves, use
    the LightcurveTemplateModel in src/lightcurvelynx/models/lightcurve_template_model.py
    instead.

    Attributes
    ----------
    template : SEDTemplate
        The data for the SED, including the times and bandfluxes in each filter.

    Parameters
    ----------
    template : numpy.ndarray or SEDTemplate
        The SED template information can be passed as either:

        1) a SEDTemplate instance, or
        2) a numpy array of shape (T, 3) array where the first column is phase (in days), the
           second column is wavelength (in Angstroms), and the third column is the SED
           value (in nJy).
        3) a (T x W) numpy array containing the fluxes for each time and wavelength combination
           (both times and wavelengths must be given).
    times : np.ndarray or None, optional
        A length T array of phases (times relative to t0) corresponding to the rows of the flux array.
        This is only required if the template is passed as a (T x W) numpy array. Default is None.
    wavelengths : np.ndarray or None, optional
        A length W array of wavelengths corresponding to the columns of the flux array. This is only required
        if the template is passed as a (T x W) numpy array. Default is None.
    sed_data_t0 : float or None, optional
        The reference epoch of the input template. This is the time stamp of the input
        array that will correspond to t0 in the model. This is only required if the template
        is passed as a numpy array. Default is None.
    interpolation_type : str, optional
        The type of interpolation to use. One of 'linear' or 'cubic'. Default is 'linear'.
    periodic : bool, optional
        Whether the template is periodic. Default is False.
    baseline : np.ndarray or None, optional
        A length W array of baseline SED values for each wavelength. This is only used
        for non-periodic templates when they are not active. Default is None.
    """

    def __init__(
        self,
        template,
        *,
        times=None,
        wavelengths=None,
        sed_data_t0=None,
        interpolation_type="linear",
        periodic=False,
        baseline=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Store the template data, parsing out different formats if needed.
        if isinstance(template, SEDTemplate):
            self.template = template
        else:
            if sed_data_t0 is None:
                raise ValueError("sed_data_t0 must be provided when template is not a SEDTemplate instance.")
            self.template = SEDTemplate(
                template,
                times=times,
                wavelengths=wavelengths,
                sed_data_t0=sed_data_t0,
                periodic=periodic,
                baseline=baseline,
                interpolation_type=interpolation_type,
            )

        # Check that t0 is set.
        if "t0" not in kwargs or kwargs["t0"] is None:
            raise ValueError("SED template models require a t0 parameter.")

    @classmethod
    def from_file(cls, file_path, **kwargs):
        """Create a SEDTemplateModel from a file containing three-column data.

        Parameters
        ----------
        file_path : str or Path
            The path to the file containing the SED data.
        **kwargs : dict
            Additional keyword arguments to pass to the SEDTemplateModel constructor.

        Returns
        -------
        SEDTemplateModel
            The created SEDTemplateModel instance.
        """
        template = SEDTemplate.from_file(file_path, **kwargs)
        return cls(template, **kwargs)

    @property
    def times(self):
        """The times of the template data (in days)."""
        return self.template.times

    @property
    def wavelengths(self):
        """The wavelengths of the template data (in Angstroms)."""
        return self.template.wavelengths

    def minwave(self, **kwargs):
        """Get the minimum supported wavelength of the model.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        minwave : float or None
            The minimum wavelength of the model (in angstroms) or None
            if the model does not have a defined minimum wavelength.
        """
        return self.wavelengths[0]

    def maxwave(self, **kwargs):
        """Get the maximum supported wavelength of the model.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        maximum : float or None
            The maximum wavelength of the model (in angstroms) or None
            if the model does not have a defined maximum wavelength.
        """
        return self.wavelengths[-1]

    def minphase(self, **kwargs):
        """Get the minimum supported phase of the model in days.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        minphase : float or None
            The minimum phase of the model (in days) or None
            if the model does not have a defined minimum phase.
        """
        if self.template.is_periodic or self.template.baseline is not None:
            return None
        return self.times[0]

    def maxphase(self, **kwargs):
        """Get the maximum supported phase of the model in days.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        maximum : float or None
            The maximum phase of the model (in days) or None
            if the model does not have a defined maximum phase.
        """
        if self.template.is_periodic or self.template.baseline is not None:
            return None
        return self.times[-1]

    def compute_sed(self, times, wavelengths, graph_state):
        """Draw effect-free observer frame flux densities.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        wavelengths : numpy.ndarray, optional
            A length N array of observer frame wavelengths (in angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of observer frame SED values (in nJy).
        """
        shifted_times = times - self.get_param(graph_state, "t0")
        return self.template.evaluate_sed(shifted_times, wavelengths)

    def plot(self, *, graph_state=None):
        """Plot the SED template as a 3D surface.

        Parameters
        ----------
        graph_state : GraphState, optional
            An object mapping graph parameters to their values. If None, the curve
            is plotted in phase space.
        """
        if graph_state is None:
            t0 = 0.0
        elif graph_state.num_samples != 1:
            raise ValueError("Graph state must have exactly one sample for plotting.")
        else:
            t0 = self.get_param(graph_state, "t0")
        self.template.plot(t0=t0)


class MultiSEDTemplateModel(SEDModel):
    """A MultiSEDTemplateModel randomly selects a SED template at each evaluation
    computes the flux from that source at given times and wavelengths.

    MultiSEDTemplateModel supports both periodic and non-periodic templates. See the
    SEDTemplate documentation for details on how each template is handled.

    Parameterized values include:

    * dec - The object's declination in degrees.
    * ra - The object's right ascension in degrees.
    * t0 - The t0 of the zero phase (if applicable), date.

    Attributes
    ----------
    templates : list of SEDTemplate
        The data for the templates, such as the times and bandfluxes in each filter.

    Parameters
    ----------
    templates : list of SEDTemplate
        The data for the templates, such as the times and bandfluxes in each filter.
    weights : numpy.ndarray, optional
        A length N array indicating the relative weight from which to select
        a template at random. If None, all templates will be weighted equally.
    """

    def __init__(
        self,
        templates,
        *,
        weights=None,
        **kwargs,
    ):
        # Validate the input templates.
        for tmp in templates:
            if not isinstance(tmp, SEDTemplate):
                raise TypeError("Each template must be an instance of SEDTemplate.")
        self.templates = templates

        super().__init__(**kwargs)

        all_inds = list(range(len(templates)))
        self._sampler_node = GivenValueSampler(all_inds, weights=weights)
        self.add_parameter(
            "selected_template",
            value=self._sampler_node,
            allow_gradient=False,
            description="Index of the SED template selected for sampling.",
        )

    def __len__(self):
        """Get the number of SED templates."""
        return len(self.templates)

    def minwave(self, graph_state=None):
        """Get the minimum wavelength of the model.

        Parameters
        ----------
        graph_state : GraphState, optional
            An object mapping graph parameters to their values. If provided,
            the function will use the graph state to compute the minimum wavelength.

        Returns
        -------
        minwave : float, list of float, or None
            The minimum wavelength of the model (in angstroms) or None
            if the model does not have a defined minimum wavelength.
        """
        if graph_state is None or graph_state.num_samples != 1:
            raise ValueError("A 1 sample graph_state must be provided to determine wavelength bounds.")
        template_id = self.get_param(graph_state, "selected_template")
        return self.templates[template_id].wavelengths[0]

    def maxwave(self, graph_state=None):
        """Get the maximum wavelength of the model.

        Parameters
        ----------
        graph_state : GraphState, optional
            An object mapping graph parameters to their values. If provided,
            the function will use the graph state to compute the maximum wavelength.

        Returns
        -------
        maxwave : float or None
            The maximum wavelength of the model (in angstroms) or None
            if the model does not have a defined maximum wavelength.
        """
        if graph_state is None or graph_state.num_samples != 1:
            raise ValueError("A 1 sample graph_state must be provided to determine wavelength bounds.")
        template_id = self.get_param(graph_state, "selected_template")
        return self.templates[template_id].wavelengths[-1]

    def minphase(self, graph_state=None):
        """Get the minimum phase of the model in days.

        Parameters
        ----------
        graph_state : GraphState, optional
            An object mapping graph parameters to their values. If provided,
            the function will use the graph state to compute the minimum phase.

        Returns
        -------
        minphase : float or None
            The minimum phase of the model (in days) or None
            if the model does not have a defined minimum phase.
        """
        if graph_state is None or graph_state.num_samples != 1:
            raise ValueError("A 1 sample graph_state must be provided to determine time bounds.")
        template_id = self.get_param(graph_state, "selected_template")
        template = self.templates[template_id]
        if template.is_periodic or template.baseline is not None:
            return None
        return template.times[0]

    def maxphase(self, graph_state=None):
        """Get the maximum phase of the model in days.

        Parameters
        ----------
        graph_state : GraphState, optional
            An object mapping graph parameters to their values. If provided,
            the function will use the graph state to compute the maximum phase.

        Returns
        -------
        maxphase : float or None
            The maximum phase of the model (in days) or None
            if the model does not have a defined maximum phase.
        """
        if graph_state is None or graph_state.num_samples != 1:
            raise ValueError("A 1 sample graph_state must be provided to determine time bounds.")
        template_id = self.get_param(graph_state, "selected_template")
        template = self.templates[template_id]
        if template.is_periodic or template.baseline is not None:
            return None
        return template.times[-1]

    def compute_sed(self, times, wavelengths, graph_state):
        """Draw effect-free observer frame flux densities.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        wavelengths : numpy.ndarray, optional
            A length N array of observer frame wavelengths (in angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of observer frame SED values (in nJy). These are generated
            from non-overlapping box-shaped SED basis functions for each filter and
            scaled by the light curve values.
        """
        # Use the light curve selected by the sampler node to compute the flux density.
        model_ind = self.get_param(graph_state, "selected_template")
        shifted_times = times - self.get_param(graph_state, "t0")
        return self.templates[model_ind].evaluate_sed(shifted_times, wavelengths)


class SIMSEDModel(MultiSEDTemplateModel):
    """Generate fluxes from SIMSED-formated data.

    Parameterized values include:

    * dec - The object's declination in degrees.
    * distance - The object's luminosity distance in pc.
    * ra - The object's right ascension in degrees.
    * t0 - The t0 of the zero phase (if applicable), date.

    Attributes
    ----------
    templates : list of SEDTemplate
        The data for the templates, such as the times and bandfluxes in each filter.
    flux_scale : float
        A scale factor to apply to all fluxes read from the SIMSED data files.

    Parameters
    ----------
    templates : list of SEDTemplate
        The data for the templates, such as the times and bandfluxes in each filter.
    flux_scale : float, optional
        A scale factor to apply to all fluxes read from the SIMSED data files.
        Default: 1.0
    """

    def __init__(self, templates, flux_scale=1.0, **kwargs):
        self.flux_scale = flux_scale
        super().__init__(templates, **kwargs)
        if not self.has_valid_param("distance"):
            raise ValueError(
                "SIMSEDModel requires a valid 'distance' parameter representing luminosity distance in pc. "
                "This can be specified as 'distance' directly or derived by a combination of the 'redshift' "
                "and 'cosmology' parameters."
            )

    @classmethod
    def from_dir(cls, simsed_dir, **kwargs):
        """Read SNANA-formatted data from a directory and create a SIMSEDModel.

        Parameters
        ----------
        simsed_dir : str or Path
            The directory containing the SIMSED-formatted data files.
        **kwargs : dict
            Additional keyword arguments to pass to the SIMSEDModel constructor.

        Returns
        -------
        SIMSEDModel
            The created SIMSEDModel instance.
        """
        simsed_dir = Path(simsed_dir)
        logger.debug(f"Reading SIMSED data from {simsed_dir}.")
        file_names, simsed_params = SIMSEDModel._read_simsed_info_file(simsed_dir)

        # Extract the parameters that we need.
        if "FLUX_SCALE" not in simsed_params:  # pragma: no cover
            warnings.warn("SIMSED SED.INFO file does not contain a FLUX_SCALE parameter. Using 1.0.")
            flux_scale = 1.0
        else:
            flux_scale = float(simsed_params["FLUX_SCALE"])

        # Read in each template file.
        templates = []
        for file_name in tqdm(file_names, total=len(file_names), desc="Loading", unit="file"):
            templates.append(SIMSEDModel._read_simsed_data_file(simsed_dir / file_name))

        # Add a citation for this data file.
        cite_inline(
            "SIMSED Data",
            f"SIMSED data files from {simsed_dir}. Check the SED.INFO file for citation information.",
        )

        return cls(templates, flux_scale=flux_scale, **kwargs)

    @staticmethod
    def _read_simsed_info_file(simsed_dir):
        """Read the SED.INFO file to get the list of template files and their properties.

        Parameters
        ----------
        simsed_dir : Path
            The directory containing the SIMSED-formatted data files.

        Returns
        -------
        file_names : list of Path
            A list of paths to the template files.
        parameters : dict
            A dictionary of parameters read from the SED.INFO file.
        """
        info_file = simsed_dir / "SED.INFO"
        if not info_file.exists():  # pragma: no cover
            raise FileNotFoundError(f"SED.INFO file not found in {simsed_dir}.")
        logger.debug(f"Reading SIMSED data from {info_file}.")

        parameters = {}
        file_names = []
        with open(info_file, "r") as f:
            # Read the header as YAML data.
            parameters = yaml.safe_load(f)

            # Reset the file pointer to read line by line for the file names,
            # because the YAML parser will only return the first one.
            f.seek(0)
            for line in f:
                line = line.strip()
                if line and line.upper().startswith("SED:"):
                    tokens = line.split()
                    file_names.append(simsed_dir / tokens[1].strip())
        return file_names, parameters

    @staticmethod
    def _read_simsed_data_file(file_path):
        """Read a simsed data file to get an individual template.

        Parameters
        ----------
        file_path : Path
            The path to the SIMSED-formatted data file.

        Returns
        -------
        SEDTemplate
            The SED template data extracted from the file.
        """
        if not file_path.exists() and file_path.suffix != ".gz":
            # If the file is not found, check for a .gz version.
            file_path = file_path.with_suffix(file_path.suffix + ".gz")
        if not file_path.exists():  # pragma: no cover
            raise FileNotFoundError(f"SIMSED data file not found: {file_path}.")

        # Read in the data file.
        data = np.loadtxt(file_path, comments="#")
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError(
                f"SIMSED data file {file_path} must have three columns (phase, wavelength, flux)."
            )

        sed_data = SEDTemplate(
            data,
            sed_data_t0=0.0,
            interpolation_type="linear",
            periodic=False,
        )
        return sed_data

    def compute_sed(self, times, wavelengths, graph_state):
        """Draw effect-free observer frame flux densities.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        wavelengths : numpy.ndarray, optional
            A length N array of observer frame wavelengths (in angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of observer frame SED values (in nJy).
        """
        sed_values_flam = super().compute_sed(times, wavelengths, graph_state)

        # SIMSED data files provide flux in units of erg/cm²/s/Å at 10 pc (with a scale factor), so we
        # apply the scale factor, account for the actual distance, and convert it to fnu in nJy.
        luminosity_distance_pc = self.get_param(graph_state, "distance")
        if luminosity_distance_pc is None or luminosity_distance_pc <= 0:
            raise ValueError(
                f"Received invalid luminosity distance (pc) in SIMSED model {luminosity_distance_pc}."
            )
        sed_values_fnu = flam_to_fnu(
            flux_flam=sed_values_flam * self.flux_scale * (10 / luminosity_distance_pc) ** 2,
            wavelengths=wavelengths,
            wave_unit=u.AA,
            flam_unit=u.erg / u.s / u.cm**2 / u.AA,
            fnu_unit=u.nJy,
        )
        return sed_values_fnu
