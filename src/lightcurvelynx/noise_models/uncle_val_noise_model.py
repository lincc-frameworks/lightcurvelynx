"""A noise model that corrects the flux errors of another noise model using an
uncertainty-correction model trained with uncle-val.

The uncle-val project (https://github.com/lincc-frameworks/uncle-val) learns a
correction factor ``u`` for photometric uncertainties such that the actual scatter
of the flux measurements is ``u * err``, where ``err`` is the pipeline-reported
uncertainty. This module wraps any ``FluxNoiseModel`` (which provides ``err``) and
applies such a correction stored as an ONNX file.
"""

import json
import logging
from pathlib import Path

import numpy as np
from citation_compass import CiteClass

from lightcurvelynx import _LIGHTCURVELYNX_DOWNLOAD_DATA_DIR
from lightcurvelynx.noise_models.base_noise_models import FluxNoiseModel
from lightcurvelynx.obstable.lsst_obstable import _lsstcam_gain
from lightcurvelynx.utils.data_download import download_data_file_if_needed

logger = logging.getLogger(__name__)

_UNCLE_VAL_DEFAULT_MODEL_NAME = "2026-07-08_DP2_Object_ForcedDiffSource"
"""The name of the default uncle-val model (Rubin DP2, Object forced photometry on difference images)."""

_UNCLE_VAL_DEFAULT_MODEL_COMMIT = "3865c53117117800294cc8f3cb6f0333a25b5faf"
"""The uncle-val git commit from which the default model is downloaded (pinned for reproducibility)."""

_UNCLE_VAL_DEFAULT_MODEL_URL = (
    "https://github.com/lincc-frameworks/uncle-val/raw/"
    f"{_UNCLE_VAL_DEFAULT_MODEL_COMMIT}/models/{_UNCLE_VAL_DEFAULT_MODEL_NAME}/MLPModel.onnx"
)
"""The URL of the default uncle-val ONNX model."""

_UNCLE_VAL_DEFAULT_MODEL_PATH = (
    _LIGHTCURVELYNX_DOWNLOAD_DATA_DIR / "uncle_val" / _UNCLE_VAL_DEFAULT_MODEL_NAME / "MLPModel.onnx"
)
"""The local path where the default uncle-val ONNX model is cached."""

_LSSTCAM_TYPICAL_DETECTOR_RHO_MM = 210.0
"""A typical radial distance (mm) of an LSSTCam detector center from the focal plane center.
This is the mean radius (2/3 R) of a uniform disk with R ~ 315 mm (~1.75 deg field radius
at ~20 arcsec/mm), used when the detector position is unknown."""

_DEFAULT_FEATURE_VALUES = {
    "extendedness": 0.0,  # Point source
    "detector_rho": _LSSTCAM_TYPICAL_DETECTOR_RHO_MM,  # mm
    "detector_cos_phi": 1.0,
    "detector_sin_phi": 0.0,
}
"""Default values for model features that are usually not available in an ObsTable."""

_DETECTOR_FEATURES = ("detector_rho", "detector_cos_phi", "detector_sin_phi")


def _import_onnxruntime():
    """Import onnxruntime, raising an informative error if it is not installed."""
    try:
        import onnxruntime
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "UncleValCorrectedNoiseModel requires the onnxruntime package. "
            "Install it with `pip install onnxruntime` or `pip install 'lightcurvelynx[all]'`."
        ) from err
    return onnxruntime


class UncleValCorrectedNoiseModel(FluxNoiseModel, CiteClass):
    """A noise model that corrects the flux errors computed by another noise model
    using an uncertainty-correction model trained with uncle-val.

    The base noise model computes the (pipeline-like) flux error ``err``. The uncle-val
    model then predicts a correction factor ``u`` from ``err``, the measured flux, and the
    observing conditions, such that the actual scatter is ``u * err``. Noise is applied as::

        normal = rng.normal(loc=0.0, scale=1.0)        # a single draw shared by both steps
        f0 = bandflux_perfect + err * normal             # flux measured with the base error
        u, _ = uncle_val_model(f0, err, observing conditions)
        flux = bandflux_perfect + u * err * normal
        flux_err = u * err

    Some uncle-val models also output a flux shift ``s``. According to uncle-val, ``s``
    should be 0, so it is ignored when applying noise.

    Evaluating ``u`` on the noisy flux mirrors the training setup, where the model input
    is a measured flux.

    The model inputs are read from the ``input_names`` metadata of the ONNX file, so any
    uncle-val model exported with ``save_onnx`` can be used. Inputs are given in physical
    units (normalization is part of the ONNX graph) and are resolved as follows:

    - ``x``: the noisy flux ``f0`` (nJy).
    - ``err``: the base flux error (nJy).
    - ``psfFlux``: the PSF flux (nJy). This is ``f0`` (i.e., no host contribution) unless
      mapped to an ObsTable column with ``input_col_map``.
    - ``expTime``: the ``exptime`` column (seconds).
    - ``seeing``: the ``seeing`` column (arcseconds FWHM).
    - ``skyBg``: the sky background (ADU per pixel) from the ``sky_bg_adu`` column, otherwise
      ``sky_bg_e / gain`` (``gain`` defaults to the LSSTCam gain).
    - ``detector_rho``, ``detector_cos_phi``, ``detector_sin_phi``: the polar coordinates of the
      detector center in the focal plane (mm) from columns of the same name, otherwise computed
      from ``focal_plane_x`` and ``focal_plane_y`` (mm), otherwise the defaults.
    - ``is_{band}_band``: one-hot encoding of the ``filter`` column.
    - Any other input: the ObsTable column of the same name.

    Any input (other than ``x`` and ``err``) can be redirected to a different ObsTable column with
    ``input_col_map``. Inputs that cannot be found in the ObsTable fall back to ``feature_defaults``
    (``extendedness=0`` and a typical LSSTCam detector position by default).

    References
    ----------
    * Malanchev et al. 2026, "Photometric Uncertainty Correction for Time-Domain Surveys:
      Vera C. Rubin Data Preview 2 Case Study", https://arxiv.org/abs/2611.33419
    * Code and models: https://github.com/lincc-frameworks/uncle-val
    * Zenodo: https://doi.org/10.5281/zenodo.23924873

    Attributes
    ----------
    base_model : FluxNoiseModel
        The noise model used to compute the uncorrected flux error.
    model_path : pathlib.Path
        The path to the ONNX file of the uncle-val model.
    input_names : list of str
        The names of the model inputs (in order), read from the ONNX metadata.
    has_shift : bool
        Whether the model also outputs a flux shift ``s``. Note that, according to uncle-val,
        ``s`` should be 0, so it is ignored when applying noise.
    feature_defaults : dict
        The default values for features not found in the ObsTable.
    input_col_map : dict
        A mapping from model input names to ObsTable column names.
    output_uncorrected_err : bool
        If True, ``apply_noise_with_extras`` also returns the uncorrected flux error
        (saved as ``fluxerr_uncorrected`` in the simulation results).

    Parameters
    ----------
    base_model : FluxNoiseModel
        The noise model used to compute the uncorrected flux error, e.g. ``PoissonFluxNoiseModel()``.
    model_path : str or pathlib.Path, optional
        The path to an uncle-val ONNX model file. If None (default), the
        ``2026-07-08_DP2_Object_ForcedDiffSource`` model is downloaded (if needed) and used.
    feature_defaults : dict, optional
        Default values for model inputs that are not found in the ObsTable. These are
        merged over the built-in defaults (``extendedness``, ``detector_rho``,
        ``detector_cos_phi``, and ``detector_sin_phi``).
    input_col_map : dict, optional
        A mapping from model input names to ObsTable column names, overriding the
        default resolution of those inputs.
    output_uncorrected_err : bool, optional
        If True, also output the uncorrected flux error as an extra result column
        ``fluxerr_uncorrected``. Default is False.
    providers : list of str, optional
        The onnxruntime execution providers to use. Default is ``["CPUExecutionProvider"]``.
    """

    def __init__(
        self,
        base_model,
        *,
        model_path=None,
        feature_defaults=None,
        input_col_map=None,
        output_uncorrected_err=False,
        providers=None,
    ):
        if not isinstance(base_model, FluxNoiseModel):
            raise TypeError("base_model must be a FluxNoiseModel.")
        self.base_model = base_model

        if model_path is None:
            model_path = _UNCLE_VAL_DEFAULT_MODEL_PATH
            if not download_data_file_if_needed(model_path, _UNCLE_VAL_DEFAULT_MODEL_URL):
                raise RuntimeError(
                    f"Unable to download the uncle-val model from {_UNCLE_VAL_DEFAULT_MODEL_URL}"
                )
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"uncle-val model file not found: {self.model_path}")

        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.feature_defaults = _DEFAULT_FEATURE_VALUES | dict(feature_defaults or {})
        self.input_col_map = dict(input_col_map or {})
        self.output_uncorrected_err = output_uncorrected_err

        # Load the model and extract its input names and output dimensionality.
        self._session = None
        session = self.session  # The session property (not _session) lazily creates the session.
        metadata = session.get_modelmeta().custom_metadata_map
        if "input_names" not in metadata:
            raise ValueError(
                f"The ONNX model {self.model_path} has no 'input_names' metadata. "
                "Models must be exported with uncle-val's save_onnx()."
            )
        self.input_names = list(json.loads(metadata["input_names"]))
        if "x" not in self.input_names or "err" not in self.input_names:
            raise ValueError("The uncle-val model must have 'x' and 'err' inputs.")
        for name in ("x", "err"):
            if name in self.input_col_map:
                raise ValueError(f"Model input '{name}' is computed by the noise model and cannot be mapped.")

        self._input_name = session.get_inputs()[0].name
        num_outputs = session.get_outputs()[0].shape[-1]
        if num_outputs not in (1, 2):
            raise ValueError(f"Expected the uncle-val model to have 1 or 2 outputs, found {num_outputs}.")
        self.has_shift = num_outputs == 2

    @property
    def session(self):
        """The onnxruntime InferenceSession (created lazily, e.g. after unpickling)."""
        if self._session is None:
            ort = _import_onnxruntime()
            self._session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        return self._session

    def __getstate__(self):
        # The InferenceSession cannot be pickled, so we drop it and recreate it on demand.
        state = self.__dict__.copy()
        state["_session"] = None
        return state

    @property
    def extra_output_columns(self):
        """List of names of the extra per-observation columns returned by ``apply_noise_with_extras``."""
        return ["fluxerr_uncorrected"] if self.output_uncorrected_err else []

    @property
    def required_values(self):
        """List of column names that must be present in the ObsTable for this noise model to work."""
        # Only list columns that are strictly needed. Inputs with alternative sources
        # (psfFlux, skyBg, detector position) or defaults are checked in check_compatibility.
        required = list(self.base_model.required_values)
        for name in self.input_names:
            if name in self.input_col_map:
                col = self.input_col_map[name]
            elif name.startswith("is_") and name.endswith("_band"):
                col = "filter"
            elif name in ("x", "err", "psfFlux", "skyBg") or name in self.feature_defaults:
                continue
            else:
                col = {"expTime": "exptime"}.get(name, name)
            if col not in required:
                required.append(col)
        return required

    def check_compatibility(self, obs_table, fail_on_incompatible=False):
        """Check if the noise model is compatible with the given ObsTable.

        Parameters
        ----------
        obs_table : ObsTable
            The observation table to check for compatibility.
        fail_on_incompatible : bool, optional
            If True, raise a ValueError if the noise model is not compatible with the ObsTable.
            If False, simply return False in that case. Default is False.

        Returns
        -------
        bool
            True if the noise model is compatible with the ObsTable, False otherwise.
        """
        if not self.base_model.check_compatibility(obs_table, fail_on_incompatible=fail_on_incompatible):
            return False

        # Try to resolve every model input (other than the computed flux and error).
        num_rows = len(obs_table)
        dummy = np.ones(num_rows)
        for name in self.input_names:
            if name in ("x", "err"):
                continue
            try:
                values = self._get_feature(name, dummy, obs_table, None)
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Found invalid values for uncle-val model input '{name}'")
            except ValueError as err:
                if fail_on_incompatible:
                    raise ValueError(
                        f"Noise model {self.__class__.__name__} is not compatible with "
                        f"the given ObsTable: {err}"
                    ) from err
                return False
        return True

    def _get_column(self, col, obs_table, indices):
        """Get a column from the ObsTable as floats, or None if it is not present."""
        if col not in obs_table:
            return None
        values = obs_table.get_value_per_row(col, indices=indices)
        if values is None or (len(values) > 0 and values[0] is None):
            return None
        return np.asarray(values, dtype=float)

    def _get_default(self, name, num_rows):
        """Get the default value of a feature, raising a ValueError if there is none."""
        if name not in self.feature_defaults:
            raise ValueError(
                f"Unable to find values for uncle-val model input '{name}'. Add the needed ObsTable "
                "column, map it with input_col_map, or give a value with feature_defaults."
            )
        return np.full(num_rows, float(self.feature_defaults[name]))

    def _get_feature(self, name, flux, obs_table, indices):
        """Get the values of a single model input (other than ``err``).

        Parameters
        ----------
        name : str
            The name of the model input.
        flux : numpy.ndarray
            The measured flux (nJy), used for the ``x`` and ``psfFlux`` inputs.
        obs_table : ObsTable
            The table with the observation parameters.
        indices : array_like of int or None
            The indices of the observations in the ObsTable.

        Returns
        -------
        values : numpy.ndarray
            The values of the input for each observation, in the units the model expects.
        """
        num_rows = len(flux)
        if name == "x":
            return np.asarray(flux, dtype=float)

        # An explicit column mapping takes precedence over everything else.
        if name in self.input_col_map:
            col = self.input_col_map[name]
            values = self._get_column(col, obs_table, indices)
            if values is None:
                raise ValueError(
                    f"Column '{col}' (mapped from model input '{name}') not found in the ObsTable."
                )
            return values

        if name.startswith("is_") and name.endswith("_band"):
            band = name[3:-5]
            if "filter" not in obs_table:
                raise ValueError(f"Model input '{name}' requires the 'filter' column.")
            filters = np.asarray(obs_table.get_value_per_row("filter", indices=indices))
            return (filters == band).astype(float)

        if name == "psfFlux":
            return np.asarray(flux, dtype=float)

        if name == "skyBg":
            values = self._get_column("sky_bg_adu", obs_table, indices)
            if values is not None:
                return values
            sky_bg_e = self._get_column("sky_bg_e", obs_table, indices)
            if sky_bg_e is not None:
                gain = self._get_column("gain", obs_table, indices)
                if gain is None:
                    gain = np.full(num_rows, _lsstcam_gain)
                return sky_bg_e / gain
        elif name in _DETECTOR_FEATURES:
            values = self._get_column(name, obs_table, indices)
            if values is not None:
                return values
            fp_x = self._get_column("focal_plane_x", obs_table, indices)
            fp_y = self._get_column("focal_plane_y", obs_table, indices)
            if fp_x is not None and fp_y is not None:
                if name == "detector_rho":
                    return np.hypot(fp_x, fp_y)
                angle = np.arctan2(fp_y, fp_x)
                return np.cos(angle) if name == "detector_cos_phi" else np.sin(angle)
        else:
            col = {"expTime": "exptime", "seeing": "seeing"}.get(name, name)
            values = self._get_column(col, obs_table, indices)
            if values is not None:
                return values

        return self._get_default(name, num_rows)

    def _build_features(self, flux, err, obs_table, indices):
        """Build the input array for the uncle-val model.

        Parameters
        ----------
        flux : numpy.ndarray
            The measured flux (nJy).
        err : numpy.ndarray
            The uncorrected flux error (nJy).
        obs_table : ObsTable
            The table with the observation parameters.
        indices : array_like of int or None
            The indices of the observations in the ObsTable.

        Returns
        -------
        features : numpy.ndarray
            A (N, num_inputs) array of float32 input values.
        """
        features = np.empty((len(flux), len(self.input_names)), dtype=np.float32)
        for idx, name in enumerate(self.input_names):
            if name == "err":
                features[:, idx] = err
            else:
                features[:, idx] = self._get_feature(name, flux, obs_table, indices)
        return features

    def compute_correction(self, flux, err, *, obs_table=None, indices=None):
        """Compute the uncle-val correction for the given flux measurements and errors.

        Parameters
        ----------
        flux : array_like of float
            The measured flux (nJy).
        err : array_like of float
            The uncorrected flux error (nJy).
        obs_table : ObsTable
            The table with the observation parameters.
        indices : array_like of int, optional
            The indices of the observations in the ObsTable.

        Returns
        -------
        u : numpy.ndarray
            The multiplicative correction factor for the flux error. Set to 1.0 for
            rows with non-positive or non-finite error.
        s : numpy.ndarray
            The flux shift in units of the corrected error (zeros if the model does not output it).
        """
        flux = np.asarray(flux, dtype=float)
        err = np.asarray(err, dtype=float)
        u = np.ones_like(err)
        s = np.zeros_like(err)

        valid = np.isfinite(err) & (err > 0) & np.isfinite(flux)
        if not np.any(valid):
            return u, s
        if obs_table is None:
            raise ValueError("ObsTable must be provided for UncleValCorrectedNoiseModel.")

        valid_indices = None if indices is None else np.asarray(indices)[valid]
        if indices is None and not np.all(valid):
            valid_indices = np.flatnonzero(valid)
        features = self._build_features(flux[valid], err[valid], obs_table, valid_indices)
        output = self.session.run(None, {self._input_name: features})[0]
        u[valid] = output[:, 0]
        if self.has_shift:
            s[valid] = output[:, 1]
        return u, s

    def compute_flux_error(self, bandflux, *, obs_table=None, indices=None, **kwargs):
        """Compute the corrected flux error for the given (noise-free) bandflux.

        Note that ``apply_noise`` evaluates the correction on the noisy flux, so this
        method (which uses the noise-free flux) is provided for reference only.

        Parameters
        ----------
        bandflux : array_like of float
            Source bandflux in nJy.
        obs_table : ObsTable
            Table containing the observation parameters needed to compute the noise.
        indices : array_like of int
            Indices of the observations in the ObsTable for which to compute the noise.
        **kwargs
            Additional parameters passed to the base noise model.

        Returns
        -------
        flux_err : numpy.ndarray
            The corrected standard deviation of the bandflux measurement error (in nJy)
        """
        err = np.asarray(
            self.base_model.compute_flux_error(bandflux, obs_table=obs_table, indices=indices, **kwargs),
            dtype=float,
        )
        u, _ = self.compute_correction(bandflux, err, obs_table=obs_table, indices=indices)
        return u * err

    def apply_noise_with_extras(self, bandflux, *, obs_table=None, indices=None, rng=None, **kwargs):
        """Apply the corrected noise to the input bandflux and return extra outputs.

        Parameters
        ----------
        bandflux : array_like of float
            Source bandflux in nJy.
        obs_table : ObsTable
            Table containing the observation parameters.
        indices : array_like of int, optional
            Indices of the observations in the ObsTable to which noise should be applied.
        rng : np.random.Generator, optional
            The random number generator to use for applying noise.
        **kwargs
            Additional parameters passed to the base noise model.

        Returns
        -------
        flux : numpy.ndarray
            The noisy bandflux (nJy).
        flux_err : numpy.ndarray
            The corrected bandflux error ``u * err`` (nJy).
        extras : dict
            ``{"fluxerr_uncorrected": err}`` if ``output_uncorrected_err`` is True, otherwise empty.
        """
        rng = np.random.default_rng(rng)
        bandflux = np.asarray(bandflux, dtype=float)

        err = self.base_model.compute_flux_error(
            bandflux,
            obs_table=obs_table,
            indices=indices,
            rng=rng,
            **kwargs,
        )
        err = np.broadcast_to(np.asarray(err, dtype=float), bandflux.shape)

        # Measure the flux with the uncorrected error, correct the error, and rescale the noise.
        normal = rng.standard_normal(size=bandflux.shape)
        measured = bandflux + err * normal
        # The flux shift s is ignored (treated as 0), following uncle-val.
        u, _ = self.compute_correction(measured, err, obs_table=obs_table, indices=indices)
        flux_err = u * err
        noisy_bandflux = bandflux + flux_err * normal

        extras = {"fluxerr_uncorrected": np.array(err)} if self.output_uncorrected_err else {}
        return noisy_bandflux, flux_err, extras

    def apply_noise(self, bandflux, *, obs_table=None, indices=None, rng=None, **kwargs):
        """Apply the corrected noise to the input bandflux.

        Parameters
        ----------
        bandflux : array_like of float
            Source bandflux in nJy.
        obs_table : ObsTable
            Table containing the observation parameters.
        indices : array_like of int, optional
            Indices of the observations in the ObsTable to which noise should be applied.
        rng : np.random.Generator, optional
            The random number generator to use for applying noise.
        **kwargs
            Additional parameters passed to the base noise model.

        Returns
        -------
        flux : numpy.ndarray
            The noisy bandflux (nJy).
        flux_err : numpy.ndarray
            The corrected bandflux error ``u * err`` (nJy).
        """
        flux, flux_err, _ = self.apply_noise_with_extras(
            bandflux, obs_table=obs_table, indices=indices, rng=rng, **kwargs
        )
        return flux, flux_err
