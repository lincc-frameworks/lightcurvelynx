"""Test the RedbackWrapperModel."""

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest
from citation_compass import find_in_citations

from lightcurvelynx.math_nodes.given_sampler import GivenValueList
from lightcurvelynx.models.redback_models import RedbackWrapperModel
from lightcurvelynx.utils.extrapolate import ConstantPadding


class _ToySNModel:
    """A toy model that mimics the data structure of a RedbackTimeSeriesSource,
    but we can control.

    Attributes
    ----------
    self.height : float
        The height of the toy model peak.
    self.width : float
        The width of the toy model peak.
    """

    def __init__(self, height, width, min_phase=None, max_phase=None):
        self.height = height
        self.width = width
        self._min_phase = min_phase
        self._max_phase = max_phase

    def minwave(self):
        """Get the minimum wavelength of the model."""
        # The value of 5.0 is arbitrary. We just need something that provides
        # a tighter lower bound than the wrapper model.
        return 5.0

    def maxwave(self):
        """Get the maximum wavelength of the model."""
        return np.inf

    def minphase(self):
        """Get the minimum phase of the model."""
        return None  # The model does not know its own phase bounds (like redback kilonova).

    def maxphase(self):
        """Get the maximum phase of the model."""
        return None  # The model does not know its own phase bounds (like redback kilonova).

    def get_flux_density(self, times, wavelengths):
        """A toy flux function that depends on time and wave.
        Peaks at t=0 and decreases with wave.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of rest frame timestamps.
        wavelengths : numpy.ndarray
            A length N array of wavelengths (in angstroms).

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of SED values (in nJy).
        """
        if self._min_phase is not None and (times < self._min_phase).any():
            raise ValueError("Times are out of bounds for this model.")
        if self._max_phase is not None and (times > self._max_phase).any():
            raise ValueError("Times are out of bounds for this model.")

        lightcurve = self.height * np.exp(-(times**2) / (self.width**2))
        flux_density = lightcurve[:, np.newaxis] * (1000.0 / wavelengths[np.newaxis, :])
        return flux_density


def _toy_redback_model(times, height, width, **kwargs):
    """Create and return the toy model."""
    return _ToySNModel(height, width)


def _toy_redback_model_with_bounds(times, height, width, **kwargs):
    """Create and return the toy model with bounds."""
    return _ToySNModel(height, width, min_phase=0.0, max_phase=10.0)


# Fake the appending of a citation to the model function.
_toy_redback_model.citation = "TEST_CITATION_2025"


def test_redback_models_toy() -> None:
    """Test that we can create and evaluate a simple model."""
    # Define static parameters.
    t0 = 64350.0
    parameters = {
        "height": 1000.0,
        "width": 10.0,
    }

    # Create the model.
    model = RedbackWrapperModel(
        _toy_redback_model,
        parameters=parameters,  # Set ALL the redback model parameters
        ra=0.0,  # Set other parameters
        dec=-10.0,
        t0=t0,
        phase_bounds=(None, None),  # No phase bounds for this test
        node_label="source",
    )
    assert set(model.source_param_names) == {"height", "width"}

    state = model.sample_parameters()
    assert state["source"]["height"] == 1000.0
    assert state["source"]["width"] == 10.0
    assert state["source"]["t0"] == 64350.0

    times = np.array([-10.0, 0.5, 10.0]) + t0
    waves_ang = np.array([1000.0, 2000.0])
    fluxes = model.evaluate_sed(times, waves_ang, graph_state=state)

    # Check that the fluxes spike around t0.
    assert fluxes.shape == (3, 2)
    assert np.all(fluxes[0, :] < fluxes[1, :])
    assert np.all(fluxes[1, :] > fluxes[2, :])

    # Check that the fluxes are different at different wavelengths.
    assert np.all(fluxes[:, 0] != fluxes[:, 1])

    # Check that we can recover the citations
    rb_citations = find_in_citations("RedbackWrapperModel")
    assert len(rb_citations) >= 1
    for citation in rb_citations:
        assert "https://ui.adsabs.harvard.edu/abs/2024MNRAS.531.1203S/abstract" in citation
    rb_model_citations = find_in_citations("redback model")
    assert len(rb_model_citations) >= 1
    for citation in rb_model_citations:
        assert "TEST_CITATION_2025" in citation


def test_redback_models_fail_toy() -> None:
    """Test that we can create, but fail to evaluate a model if we don't have the parameters we need."""
    # Create a model with a missing parameter.
    t0 = 64350.0
    model = RedbackWrapperModel(
        _toy_redback_model,
        parameters={"height": 1000.0},  # Missing "width"
        phase_bounds=(1e-3, None),
        t0=t0,
        node_label="source",
    )
    assert set(model.source_param_names) == {"height"}

    state = model.sample_parameters()
    times = np.array([1.0, 5.0, 6.5, 10.0])
    waves_ang = np.array([1000.0, 2000.0])

    # We fail with a missing parameter error since "width" is required by the model function.
    with pytest.raises(RuntimeError):
        _ = model.evaluate_sed(times, waves_ang, graph_state=state)

    # Fail if we give it the same parameter in two different ways (repeat redshift).
    with pytest.raises(ValueError):
        _ = RedbackWrapperModel(
            "one_component_kilonova_model",
            parameters={"height": 1000.0, "width": 10.0, "redshift": 0.05},
            phase_bounds=(1e-3, None),
            redshift=0.1,
            node_label="toy",
        )

    # Fail if we don't provide required phase bounds.
    with pytest.raises(ValueError):
        _ = RedbackWrapperModel(
            _toy_redback_model,
            parameters={"height": 1000.0, "width": 10.0},
            t0=t0,
            node_label="source",
        )


def test_redback_models_bounded_toy() -> None:
    """Test that we can create and evaluate a model with phase bounds."""
    t0 = 64350.0
    parameters = {
        "height": 1000.0,
        "width": 10.0,
    }

    # Create the model.
    model = RedbackWrapperModel(
        _toy_redback_model_with_bounds,
        parameters=parameters,  # Set ALL the redback model parameters
        t0=t0,
        phase_bounds=(None, None),
        node_label="source",
    )
    assert set(model.source_param_names) == {"height", "width"}

    # Despite the underlying model having bounds, the wrapper model does not know about them yet.
    assert model.minphase() is None
    assert model.maxphase() is None
    assert model.minwave() is None
    assert model.maxwave() is None

    # We can evaluate the model.
    state = model.sample_parameters()
    times = np.array([-10.0, -5.0, 0.5, 10.0, 15.0]) + t0
    waves_ang = np.array([1000.0, 2000.0])

    # We fail when evaluating outside the phase bounds of the model.
    with pytest.raises(ValueError):
        _ = model.evaluate_sed(times, waves_ang, graph_state=state)

    # We can create a "safe" model with predefined bounds that will just return 0.0 outside the bounds.
    safe_model = RedbackWrapperModel(
        _toy_redback_model_with_bounds,
        parameters=parameters,  # Set ALL the redback model parameters
        t0=t0,
        phase_bounds=(0.0, 10.0),
        wave_bounds=(10.0, 10000.0),
        time_extrapolation=(ConstantPadding(0.0), ConstantPadding(0.0)),
        node_label="source",
    )
    assert safe_model.minphase() == 0.0
    assert safe_model.maxphase() == 10.0
    assert safe_model.minwave() == 10.0
    assert safe_model.maxwave() == 10000.0

    safe_fluxes = safe_model.evaluate_sed(times, waves_ang, graph_state=state)
    assert safe_fluxes.shape == (5, 2)
    assert np.all(safe_fluxes[0:2, :] == 0.0)  # out of bounds on the left
    assert np.all(safe_fluxes[2:4, :] > 0.0)  # in bounds
    assert np.all(safe_fluxes[4, :] == 0.0)  # out of bounds on the right


@dataclass(frozen=True)
class _ToyModelMetadata:
    max_time_days: float | None = None


def test_redback_models_phase_from_metadata() -> None:
    """Test that we can derive the phase bounds from the metadata."""
    t0 = 64350.0
    parameters = {
        "height": 1000.0,
        "width": 10.0,
    }

    # Create the model.
    model = RedbackWrapperModel(
        _toy_redback_model_with_bounds,
        parameters=parameters,  # Set ALL the redback model parameters
        t0=t0,
        phase_bounds=None,
        wave_bounds=(10.0, 10000.0),
        node_label="source",
        model_metadata=_ToyModelMetadata(max_time_days=10.0),
    )

    # Check that we extracted the phase bounds from the metadata.
    assert model.minphase() == pytest.approx(0.001)
    assert model.maxphase() == pytest.approx(10.0)

    # We can evaluate the model.
    state = model.sample_parameters()
    times = np.array([-10.0, -5.0, 0.5, 10.0, 15.0]) + t0
    waves_ang = np.array([1000.0, 2000.0])
    fluxes = model.evaluate_sed(times, waves_ang, graph_state=state)
    assert fluxes.shape == (5, 2)
    assert np.all(fluxes[0:2, :] == 0.0)  # out of bounds on the left
    assert np.all(fluxes[2:4, :] > 0.0)  # in bounds
    assert np.all(fluxes[4, :] == 0.0)  # out of bounds on the right


def test_redback_models_chained_toy() -> None:
    """Test that we can create and evaluate a model with chained parameters."""
    t0 = 64350.0
    parameters = {
        "height": GivenValueList([500.0, 1000.0, 1500.0], stateful=False),
        "width": 10.0,
    }

    # Create the model.
    model = RedbackWrapperModel(
        _toy_redback_model,
        parameters=parameters,  # Set ALL the redback model parameters
        t0=t0,
        phase_bounds=(1e-6, None),
        node_label="source",
    )
    assert set(model.source_param_names) == {"height", "width"}

    state = model.sample_parameters(num_samples=3)
    times = np.array([t0 + 0.5])
    waves_ang = np.array([1000.0])
    fluxes = model.evaluate_sed(times, waves_ang, graph_state=state)

    # The returned fluxes should all be different since height is changing.
    assert fluxes.shape == (3, 1, 1)
    assert len(np.unique(fluxes)) == 3


def _toy_redback_function(times, param1=None, param2=None, output_format=None, **kwargs):
    """A no-op function that mimics the signature of a redback model function."""
    sncosmo = pytest.importorskip("sncosmo")
    assert output_format == "sncosmo_source"

    # The model is only defined on times -5.0 to 10.0 and wavelengths 4000 to 8000 A.
    eval_phase = np.arange(-5.0, 10.0, 1.0)
    eval_waves = np.arange(4000.0, 8000.0, 1000.0)
    source = sncosmo.models.TimeSeriesSource(
        eval_phase,
        eval_waves,
        np.zeros((len(eval_phase), len(eval_waves))),  # flux is not important
    )

    # Attach a get_flux_density method to mimic the RedbackTimeSeriesSource.
    def _get_flux_density(times, wavelengths):
        return np.zeros((len(times), len(wavelengths)))

    source.get_flux_density = _get_flux_density

    return source


def test_redback_model_extrapolation() -> None:
    """Test that we can create a RedbackWrapperModel from a function
    and extrapolate for points outside the wavelength or phase bounds."""
    t0 = 64350.0
    model = RedbackWrapperModel(
        _toy_redback_function,
        parameters={"param1": 1.0, "param2": 2.0},
        t0=t0,
        phase_bounds=(None, None),  # No predefined bounds (we use model's bounds)
        node_label="source",
        wave_extrapolation=(ConstantPadding(1.0), ConstantPadding(2.0)),
        time_extrapolation=(ConstantPadding(3.0), ConstantPadding(4.0)),
    )
    assert model.source_name == "_toy_redback_function"
    assert set(model.source_param_names) == {"param1", "param2"}
    assert model.minwave() is None
    assert model.maxwave() is None
    assert model.minphase() is None
    assert model.maxphase() is None

    state = model.sample_parameters(num_samples=1)
    assert state["source"]["param1"] == 1.0
    assert state["source"]["param2"] == 2.0

    times = np.array([-10.0, 1.0, 2.0, 20.0]) + t0
    waves_ang = np.array([3000.0, 5000.0, 6000.0, 7000.0, 9000.0])
    fluxes = model.evaluate_sed(times, waves_ang, state)
    assert fluxes.shape == (4, 5)

    # Time is extrapolated after wavelength, so we start with everything in bounds
    # and move outward through the layers of extrapolation.
    assert np.all(fluxes[1:3, 1:4] == 0.0)  # in bounds
    assert np.all(fluxes[1:3, 0] == 1.0)  # wavelength extrapolation on the left
    assert np.all(fluxes[1:3, 4] == 2.0)  # wavelength extrapolation on the right
    assert np.all(fluxes[0, :] == 3.0)  # time extrapolation on the left
    assert np.all(fluxes[3, :] == 4.0)  # time extrapolation on the right

    # If we call compute_sed directly, the code raises an error.
    with pytest.raises(RuntimeError):
        _ = model.compute_sed(times, waves_ang, state)


def test_redback_toy_model_patch() -> None:
    """Test that we can load the toy redback model from its name string."""

    # Create a mock Redback import to patch the actual import.
    def _mock_try_import_redback():
        class MockRedback:
            class model_library:  # noqa: N801
                all_models_dict = {"toy_rb_model": _toy_redback_model}

                @staticmethod
                def get_model_metadata(model_name, *, default=None):
                    return None

        return MockRedback()

    # Try loading from a string with the patched Redback import.
    with patch(
        "lightcurvelynx.models.redback_models.try_import_redback",
        side_effect=_mock_try_import_redback,
    ):
        model = RedbackWrapperModel(
            "toy_rb_model",
            parameters={"height": 1000.0, "width": 10.0},
            t0=64350.0,
            phase_bounds=(None, None),  # No predefined bounds (we use model's bounds)
            node_label="source",
        )

        # Check that the model has been created correctly.
        assert set(model.source_param_names) == {"height", "width"}


@pytest.mark.filterwarnings("ignore")
def test_redback_kilonova_model_bounds() -> None:
    """Test that we can create a RedbackWrapperModel from a function
    that has bounds, and that the wrapper model correctly infers the bounds."""
    redback = pytest.importorskip("redback")

    # Load a kilonova model from redback's model library.
    model_fn = redback.model_library.all_models_dict["one_component_kilonova_model"]

    # Set the parameters that are needed by the redback model.
    parameters = {
        "mej": 0.0474626158082385,
        "redshift": 0.04149890084774436,
        "temperature_floor": 3000,
        "kappa": 1,
        "vej": 0.2,
    }

    # Create the model itself.
    t0 = 64483.0
    source = RedbackWrapperModel(
        model_fn,
        parameters=parameters,  # Set ALL the redback model parameters
        ra=0.0,
        dec=0.0,
        t0=t0,
        node_label="source",
        phase_bounds=(0.1, None),
    )

    # Try with all times after t0.
    waves = np.array([5000.0, 6000.0, 7000.0])
    fluxes = source.evaluate_sed(t0 + np.array([1.0, 2.0]), waves)
    assert fluxes.shape == (2, 3)
    assert np.all(fluxes > 0.0)  # The model should return positive fluxes in bounds.

    # Try with a single invalid time (before t0). This should be set to zero.
    fluxes = source.evaluate_sed(t0 + np.array([-1.0, 1.0, 10.0, 20.0]), waves)
    assert np.all(fluxes[0, :] == 0.0)  # The flux for the invalid time should be zero.
    assert np.all(fluxes[1, :] > 0.0)  # The flux for the valid time should be positive.

    # Try with only invalid times. This should all be set to zero.
    fluxes = source.evaluate_sed(t0 + np.array([-2.0, -1.0]), waves)
    assert np.all(fluxes == 0.0)

    # Try with just t0=0.0. This falls outside the bounds.
    fluxes = source.evaluate_sed(np.array([t0]), waves)
    assert np.all(fluxes == 0.0)
