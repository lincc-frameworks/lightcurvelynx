"""A wrapper for the semi-analytic transient models defined in MOSFiT.

https://github.com/guillochon/MOSFiT
https://mosfit.readthedocs.io/en/latest/

MOSFiT's own pipeline takes a model all the way to observed photometry: it redshifts
the SED, applies line-of-sight extinction, integrates through bandpasses and compares
against data. LightCurveLynx wants the opposite, so this wrapper builds on MOSFiT's
``mosfit.lynx.LynxSource``, which reports a model as a rest frame SED in nJy at 10 pc
with redshift, time dilation and extinction all pinned off. LightCurveLynx therefore
owns the redshift, the distance, the dust and the cadence, and MOSFiT supplies only
the intrinsic SED.

Requires MOSFiT >= 2.1, which is the first release to provide ``mosfit.lynx``.
"""

import json
import os
import tempfile
import weakref

import numpy as np
from citation_compass import CiteClass
from scipy.interpolate import RegularGridInterpolator

from lightcurvelynx.models.physical_model import SEDModel
from lightcurvelynx.utils.extrapolate import ZeroPadding

# The absolute flux convention used by MOSFiT's rest frame SED output, in pc.
MOSFIT_REFERENCE_DISTANCE_PC = 10.0


class MOSFiTWrapperModel(SEDModel, CiteClass):
    """A wrapper for the transient models defined in MOSFiT.

    The user provides the name of a MOSFiT model (such as ``"slsn"``) and setters for
    whichever of that model's free parameters they want to vary. Any free parameter that
    is not given a setter takes the midpoint of its MOSFiT prior, so a simulation can vary
    a handful of physical parameters without having to name the rest.

    Parameterized values include:

    * dec - The object's declination in degrees. [from BasePhysicalModel]
    * distance - The object's luminosity distance in pc. [from BasePhysicalModel]
    * ra - The object's right ascension in degrees. [from BasePhysicalModel]
    * redshift - The object's redshift. [from BasePhysicalModel]
    * t0 - The t0 of the zero phase, date. [from BasePhysicalModel]

    Additional parameterized values are used for the specific MOSFiT model, such as
    ``mejecta``, ``vejecta`` and ``Pspin`` for ``"slsn"``. The names are MOSFiT's own and
    are case sensitive; an unrecognized name raises an error listing the model's free
    parameters.

    Unlike ``RedbackWrapperModel``, the redshift is *not* applied by the wrapped package.
    MOSFiT returns a rest frame SED at 10 pc, so LightCurveLynx applies both the redshift
    and the distance dimming, and dust can be added with the usual ``EffectModel`` objects.

    References
    ----------
    * MOSFiT - https://ui.adsabs.harvard.edu/abs/2018ApJS..236....6G/abstract
    * Individual models require their own citations. See the model references in the
      MOSFiT documentation.

    Attributes
    ----------
    model_name : str
        The name of the MOSFiT model being wrapped.
    source_param_names : list of str
        The names of the MOSFiT parameters that this node sets.
    phases : numpy.ndarray
        The phase grid (in days since explosion) on which MOSFiT is evaluated.
    wavelengths : numpy.ndarray
        The rest frame wavelength grid (in angstroms) on which MOSFiT is evaluated.

    Parameters
    ----------
    model_name : str
        The name of the MOSFiT model to wrap, such as ``"slsn"`` or ``"magnetar"``.
    parameters : dict, optional
        A dictionary of parameter setters, keyed by MOSFiT parameter name, to pass
        through to the MOSFiT model. Values may be constants or other nodes.
    phases : array_like, optional
        The phase grid (in days since explosion) on which to evaluate MOSFiT. MOSFiT
        rebuilds its entire model stack when the grid changes, so the wrapper evaluates
        on this fixed grid and interpolates onto the queried times. Pass a grid that
        covers the phases you intend to simulate.
        Default: 100 points spanning [0, 200] days.
    wavelengths : array_like, optional
        The rest frame wavelength grid (in angstroms) on which to evaluate MOSFiT.
        Default: 100 points spanning [1000, 25000] angstroms, which covers the Rubin
        u through y range with room on either side for the caller's redshift.
    time_extrapolation : FluxExtrapolationModel or tuple, optional
        The extrapolation method to use for times outside the phase grid.
        If nothing is provided, then the code adds zero padding.
    source : object, optional
        An already-constructed ``mosfit.lynx.LynxSource`` (or any object providing a
        ``compute_sed(times=..., wavelengths=..., parameters=...)`` interface) to use
        instead of building one. The source must honor the requested phase and wavelength
        grids and return an array with shape ``(len(phases), len(wavelengths))``.
        Mostly useful for testing and for sharing a single expensive MOSFiT model
        between several LightCurveLynx nodes.
    parameter_ranges : dict, optional
        Overrides of MOSFiT's allowed range for individual free parameters, as a dictionary
        mapping the MOSFiT parameter name to a ``(min_value, max_value)`` tuple in the
        parameter's own units, such as ``{"lphoto": (0.0, 4.0)}``. Parameters that are not
        listed keep MOSFiT's range. Use this to simulate from parameters that were fit with
        different ranges than the installed MOSFiT's defaults (see the Note below).
    **kwargs : dict, optional
        Any additional keyword arguments, including those passed through to
        ``LynxSource``. One of these is ``parameter_path``, the path of a MOSFiT
        ``parameters.json`` file to use in place of the model's default one.

    Note
    ----
    Building the underlying MOSFiT model is expensive, so it is deferred until the first
    call to ``compute_sed`` and then reused. Because MOSFiT would rebuild that model for
    every new grid, this wrapper never re-grids: it evaluates on ``phases`` and
    ``wavelengths`` and linearly interpolates the result, returning zero outside them.

    Every free parameter of a MOSFiT model has an allowed range, set in the model's
    ``parameters.json`` file, and MOSFiT clips a value outside that range to the nearest
    bound. The ranges have changed between MOSFiT releases, so parameters from a fit made
    with an older release can fall outside the installed release's ranges. Simulating a
    clipped value would silently produce a different object than the one requested, so this
    wrapper raises a ``ValueError`` instead. Widen the range with ``parameter_ranges`` to
    simulate the value.
    """

    # Keyword arguments that are forwarded to LynxSource rather than to the superclass.
    _SOURCE_KWARGS = ("parameter_path", "quiet")

    def __init__(
        self,
        model_name,
        *,
        parameters=None,
        phases=None,
        wavelengths=None,
        time_extrapolation=None,
        source=None,
        parameter_ranges=None,
        **kwargs,
    ):
        # Check that the parameters passed in the dictionary and keyword arguments do not
        # overlap, so we only have one source of truth. This is needed for parameters like
        # `redshift` that overlap core parameters.
        if parameters is None:
            parameters = {}
        for key in parameters:
            if key in kwargs:
                raise ValueError(
                    f"Parameter '{key}' specified in both the parameters dictionary "
                    "and as a parameter itself. Please include it only in the dictionary."
                )

        # Pull out the arguments that belong to the MOSFiT source instead of to this node.
        self._source_kwargs = {key: kwargs.pop(key) for key in self._SOURCE_KWARGS if key in kwargs}

        # If no time extrapolation method is provided, we default to zero padding.
        if time_extrapolation is None:
            time_extrapolation = ZeroPadding()
        super().__init__(time_extrapolation=time_extrapolation, **kwargs)

        self.model_name = model_name

        # Use the parameter dictionary to create settable parameters for the model. Some of
        # these might have already been added by the superclass's constructor, so we just
        # change those instead of adding them a second time.
        self.source_param_names = []
        for key, value in parameters.items():
            if key in self.setters:
                self.set_parameter(key, value)
            else:
                self.add_parameter(key, value, description="Parameter for MOSFiT model.")
            self.source_param_names.append(key)

        # MOSFiT reports the SED at 10 pc, so we need a distance to scale it to.
        if not self.has_valid_param("distance"):
            raise ValueError(
                "MOSFiTWrapperModel requires a valid 'distance' parameter representing luminosity "
                "distance in pc. This can be specified as 'distance' directly or derived by a "
                "combination of the 'redshift' and 'cosmology' parameters."
            )

        # Save the grids on which MOSFiT will be evaluated.
        self.phases = np.linspace(0.0, 200.0, 100) if phases is None else np.asarray(phases, dtype=float)
        self.wavelengths = (
            np.linspace(1000.0, 25000.0, 100) if wavelengths is None else np.asarray(wavelengths, dtype=float)
        )
        for name, grid in (("phases", self.phases), ("wavelengths", self.wavelengths)):
            if grid.ndim != 1 or len(grid) < 2:
                raise ValueError(f"MOSFiTWrapperModel's {name} must be a 1-d grid with at least 2 points.")
            if np.any(np.diff(grid) <= 0.0):
                raise ValueError(f"MOSFiTWrapperModel's {name} must be strictly increasing.")

        # Check the overrides of MOSFiT's parameter ranges. They are applied when the source is built.
        self.parameter_ranges = {}
        for name, bounds in (parameter_ranges or {}).items():
            if np.size(bounds) != 2 or not bounds[0] < bounds[1]:
                raise ValueError(
                    f"parameter_ranges['{name}'] must be a (min_value, max_value) pair with "
                    f"min_value < max_value. Received {bounds}."
                )
            self.parameter_ranges[name] = (float(bounds[0]), float(bounds[1]))
        if self.parameter_ranges and source is not None:
            raise ValueError(
                "parameter_ranges cannot be applied to an already-constructed source. Build the "
                "source with the ranges you need, or let MOSFiTWrapperModel build it."
            )

        # The underlying MOSFiT source, built lazily on first use.
        self._source = source

        # The range MOSFiT allows for each of its free parameters, read from the source on first use.
        self._mosfit_ranges = None

        # A single entry cache of the interpolator for the last SED computed on the grid,
        # so that the repeated compute_sed() calls made during extrapolation neither re-run
        # MOSFiT nor rebuild the interpolator.
        self._cached_params = None
        self._cached_interpolator = None

    @property
    def param_names(self):
        """Return a list of the model's parameter names."""
        return self.source_param_names

    def minwave(self, **kwargs):
        """Get the minimum wavelength of the model.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        minwave : float
            The minimum wavelength of the model (in angstroms).
        """
        return float(self.wavelengths[0])

    def maxwave(self, **kwargs):
        """Get the maximum wavelength of the model.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        maxwave : float
            The maximum wavelength of the model (in angstroms).
        """
        return float(self.wavelengths[-1])

    def minphase(self, **kwargs):
        """Get the minimum supported phase of the model in days.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        minphase : float
            The minimum phase of the model (in days relative to t0).
        """
        return float(self.phases[0])

    def maxphase(self, **kwargs):
        """Get the maximum supported phase of the model in days.

        Parameters
        ----------
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        maxphase : float
            The maximum phase of the model (in days relative to t0).
        """
        return float(self.phases[-1])

    @property
    def source(self):
        """The underlying MOSFiT source object, building it on first access."""
        if self._source is None:
            try:
                from mosfit.lynx import LynxSource
            except ImportError as err:
                raise ImportError(
                    "The mosfit package is not installed by default. To use the MOSFiTWrapperModel, "
                    "please install MOSFiT >= 2.1, which is the first version to provide the "
                    "`mosfit.lynx` module. For example, you can install it with `pip install mosfit`."
                ) from err

            source_kwargs = dict(self._source_kwargs)
            if self.parameter_ranges:
                source_kwargs["parameter_path"] = self._write_parameter_file()
            self._source = LynxSource(
                model=self.model_name,
                phases=self.phases,
                wavelengths=self.wavelengths,
                **source_kwargs,
            )
        return self._source

    def _write_parameter_file(self):
        """Write a MOSFiT parameter file that applies ``parameter_ranges`` and return its path.

        MOSFiT reads a model's parameter ranges from a single ``parameters.json`` file, so the
        overrides are applied to a copy of the file MOSFiT would otherwise have read. The copy
        is a temporary file that is removed when this object is garbage collected. (MOSFiT
        reads the file again whenever it rebuilds the model, so it has to outlive this call.)

        Returns
        -------
        path : str
            The path of the temporary parameter file.
        """
        import mosfit

        # Find the parameter file the same way that MOSFiT does (see mosfit.model.Model).
        requested = self._source_kwargs.get("parameter_path", "parameters.json")
        model_dir = os.path.join(os.path.dirname(mosfit.__file__), "models", self.model_name)
        candidates = [
            requested,
            "parameters.json",
            os.path.join(model_dir, requested),
            os.path.join(model_dir, "parameters.json"),
        ]
        base_path = next((path for path in candidates if os.path.isfile(path)), None)
        if base_path is None:
            raise ValueError(f"No MOSFiT parameter file found for model '{self.model_name}'.")
        with open(base_path) as file:
            ranges = json.load(file)

        unknown = sorted(set(self.parameter_ranges) - set(ranges))
        if unknown:
            raise ValueError(
                f"parameter_ranges names parameters that have no range in MOSFiT model "
                f"'{self.model_name}': {', '.join(unknown)}. The parameters with ranges are: "
                f"{', '.join(sorted(ranges))}."
            )
        for name, (min_value, max_value) in self.parameter_ranges.items():
            ranges[name]["min_value"] = min_value
            ranges[name]["max_value"] = max_value

        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", prefix="lightcurvelynx_mosfit_", delete=False
        ) as file:
            json.dump(ranges, file)
        weakref.finalize(self, os.remove, file.name)
        return file.name

    def _check_parameter_ranges(self, values):
        """Raise an error if MOSFiT would clip any of the given parameter values.

        The ranges are the ones MOSFiT itself reports for the model it has built (through
        ``LynxSource.parameter_manifest``), which are the bounds it clips to. A source that
        does not report ranges is not checked.

        Parameters
        ----------
        values : dict
            A dictionary mapping MOSFiT parameter name to its value for this sample.

        Raises
        ------
        ValueError
            If a value is outside the range MOSFiT allows for that parameter.
        """
        if self._mosfit_ranges is None:
            self._mosfit_ranges = {}
            if hasattr(self.source, "parameter_manifest"):
                for entry in self.source.parameter_manifest(include_fixed=False):
                    if entry["min_value"] is not None and entry["max_value"] is not None:
                        self._mosfit_ranges[entry["task"]] = (entry["min_value"], entry["max_value"])

        for name, value in values.items():
            if name not in self._mosfit_ranges:
                continue
            min_value, max_value = self._mosfit_ranges[name]
            value = float(value)
            # The reported bounds have been through a log and an exp for logarithmic
            # parameters, so a value at a bound is compared with a tolerance.
            if min_value <= value <= max_value or np.isclose(value, [min_value, max_value], rtol=1e-9).any():
                continue
            new_range = (min(min_value, value), max(max_value, value))
            raise ValueError(
                f"The value {value:g} of MOSFiT parameter '{name}' is outside the range "
                f"[{min_value:g}, {max_value:g}] that MOSFiT model '{self.model_name}' allows. "
                f"MOSFiT would clip it to the nearest bound and so simulate a different object. "
                f"To simulate this value, widen the range with the parameter_ranges argument: "
                f"MOSFiTWrapperModel('{self.model_name}', parameter_ranges={{'{name}': "
                f"({new_range[0]!r}, {new_range[1]!r})}}, ...)."
            )

    def _grid_interpolator(self, graph_state):
        """Evaluate MOSFiT on the internal grid and return an interpolator over the result.

        Parameters
        ----------
        graph_state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        interpolator : scipy.interpolate.RegularGridInterpolator
            An interpolator over the len(phases) x len(wavelengths) matrix of rest frame
            SED values (in nJy) at the reference distance of 10 pc. Points outside the
            grid are zero rather than extrapolated; the model's bounds are reported by
            minphase(), etc., so the caller can set up an extrapolation model if they
            want something else there.
        """
        params = self.get_local_params(graph_state)
        fn_args = {name: params[name] for name in self.source_param_names}

        # Reuse the last result if the parameters have not changed. compute_sed() is called
        # more than once per sample when extrapolation is in play, and a MOSFiT evaluation
        # is far more expensive than the comparison.
        cache_key = tuple(float(fn_args[name]) for name in self.source_param_names)
        if self._cached_params is not None and cache_key == self._cached_params:
            return self._cached_interpolator

        # MOSFiT clips out-of-range values without raising an error, so check them first.
        self._check_parameter_ranges(fn_args)

        # Ask for the grids explicitly rather than relying on the ones the source was
        # built with, so that the requested grids and the shape check below are always
        # about the same thing. LynxSource rebuilds itself if it is handed a grid it was
        # not set up on, which also makes an externally supplied `source` safe to use.
        try:
            grid_sed = np.asarray(
                self.source.compute_sed(
                    times=self.phases,
                    wavelengths=self.wavelengths,
                    parameters=fn_args,
                ),
                dtype=float,
            )
        except Exception as err:
            raise RuntimeError(
                f"Error evaluating the MOSFiT model '{self.model_name}'. This is often due to a "
                "parameter value outside its MOSFiT prior range, or a parameter name that is not "
                "free in this model. Original error message: " + str(err)
            ) from err

        expected = (len(self.phases), len(self.wavelengths))
        if grid_sed.shape != expected:
            raise ValueError(
                f"MOSFiT model '{self.model_name}' returned an SED of shape {grid_sed.shape}, "
                f"but the wrapper is set up on a grid of shape {expected}."
            )

        self._cached_interpolator = RegularGridInterpolator(
            (self.phases, self.wavelengths),
            grid_sed,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        self._cached_params = cache_key
        return self._cached_interpolator

    def compute_sed(self, times, wavelengths, graph_state, **kwargs):
        """Draw effect-free observations for this object.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of rest frame timestamps (MJD).
        wavelengths : numpy.ndarray, optional
            A length N array of rest frame wavelengths (in angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.
        **kwargs : dict, optional
           Any additional keyword arguments.

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of rest frame SED values (in nJy).
        """
        interpolator = self._grid_interpolator(graph_state)

        # MOSFiT works in phases (days since explosion), so shift the query times by t0.
        t0 = self.get_param(graph_state, "t0")
        if t0 is None:
            t0 = 0.0
        phases = np.asarray(times, dtype=float) - t0
        wavelengths = np.asarray(wavelengths, dtype=float)

        # Interpolate the grid onto the queried points.
        query = np.stack(
            np.meshgrid(phases, wavelengths, indexing="ij"),
            axis=-1,
        )
        flux_density = interpolator(query)

        # MOSFiT reports the SED at 10 pc, so rescale it to the object's actual distance.
        distance_pc = self.get_param(graph_state, "distance")
        if distance_pc is None or distance_pc <= 0:
            raise ValueError(f"Received invalid luminosity distance (pc) in MOSFiT model {distance_pc}.")
        return flux_density * (MOSFIT_REFERENCE_DISTANCE_PC / distance_pc) ** 2
