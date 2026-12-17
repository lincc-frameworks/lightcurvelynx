"""Tests for the LFBOT model"""

import warnings

import numpy as np
import pytest
from astropy import constants as const
from astropy.cosmology import Planck18
from citation_compass import find_in_citations

from lightcurvelynx.models.lfbot_model import LFBOTModel

# The test values with known output. first, no sampling
wavelengths = np.linspace(1000, 12000, 700)
ti, tf = 1e3 / 86400.0, 1.2e3
times = np.logspace(np.log10(ti), np.log10(tf), 800)


def check_if_monotonic(values_array):
    """
    checks whether an array of values is monotonic

    Parameters
    ----------
    values_array : np.nparray
        the array of values to check

    Returns Bool
    """
    return np.all(np.diff(values_array) > 0) | np.all(np.diff(values_array) < 0)


def test_lfbot_model_with_assigned_inputs():
    """
    Test the functions involved in creating and sampling an LFBOTModel object.

    Using specific inputs and making sure the values are what we expect
    (Not sampling from parameter distributions)
    """

    WR_mass = 10
    BH_mass = 10
    t0 = 0
    times_s = times * 86400.0

    model = LFBOTModel(
        WR_mass=WR_mass,
        BH_mass=BH_mass,
        t0=t0,
        distance=1,
    )
    state = model.sample_parameters()

    assert (model._lum_acc(times_s[0], state) < 1e46) & (model._lum_acc(times_s[0], state) > 1e43)
    assert (model._lum_acc(times_s[-1], state) < 1e38) & (model._lum_acc(times_s[-1], state) > 1e35)
    assert (model._lum_shock(times_s[0], state) < 1e47) & (model._lum_shock(times_s[0], state) > 1e39)
    assert np.isclose(model._lum_shock(times_s[-1], state), 0)

    Rs, Ls = model._fbot_luminosity(times_s, state)

    # radius should always expand, never contract
    assert check_if_monotonic(Rs[0])
    assert check_if_monotonic(Rs[1])

    # Luminosity should peak and decline
    assert not check_if_monotonic(Ls[0])
    assert not check_if_monotonic(Ls[1])

    Ls = np.maximum(Ls, 1e-30)
    T_slow = (Ls[0] / (4 * np.pi * (Rs[0] ** 2) * const.sigma_sb.cgs.value)) ** 0.25
    T_fast = (Ls[1] / (4 * np.pi * (Rs[1] ** 2) * const.sigma_sb.cgs.value)) ** 0.25

    assert (max(T_slow) > 1e4) & (max(T_slow) < 1e6)
    assert (max(T_fast) > 1e4) & (max(T_fast) < 1e6)

    state = model.sample_parameters(num_samples=1)
    fluxes = model.evaluate_sed(times, wavelengths, state)

    assert fluxes.shape == (800, 700)


def test_lfbot_model_change():
    """
    A change detector test where we check if the model's outputs match a previous
    run. This is included to verify a refactoring and should not be used to
    validate scientific correctness.
    """
    model = LFBOTModel(
        WR_mass=20,
        BH_mass=10,
        t0=0,
        distance=1,
    )
    state = model.sample_parameters(num_samples=1)

    # Use only a small subset of times and wavelengths.
    subset_times = times[5:10]
    subset_waves = np.array([4000, 5000, 6000])
    expected = np.array(
        [
            [5.02094382e18, 3.60096918e18, 2.69314312e18],
            [5.16820956e18, 3.70658677e18, 2.77213394e18],
            [5.31979459e18, 3.81530213e18, 2.85344157e18],
            [5.47582559e18, 3.92720610e18, 2.93713394e18],
            [5.63643295e18, 4.04239220e18, 3.02328101e18],
        ]
    )

    fluxes = model.evaluate_sed(subset_times, subset_waves, state)
    assert np.allclose(fluxes, expected)


def test_lfbot_model_parameter_sampling():
    """Test the sampling from parameter distributions for MDwarfFlareModel objects."""

    model = LFBOTModel(t0=0, node_label="model")
    state = model.sample_parameters(num_samples=1)

    # parameters should all be positive
    assert state["model"]["WR_mass"] > 0
    assert state["model"]["BH_mass"] > 0
    assert state["model"]["alpha"] > 0
    assert state["model"]["theta0"] > 0
    assert state["model"]["p"] > 0
    assert state["model"]["eta"] > 0
    assert state["model"]["Mslow"] > 0
    assert state["model"]["vslow"] > 0
    assert state["model"]["kap_slow"] > 0
    assert state["model"]["Mfast"] > 0
    assert state["model"]["kap_fast"] > 0
    assert state["model"]["phi0"] > 0
    assert state["model"]["N_orb"] > 0
    # vfast - make sure it is a fraction
    assert state["model"]["vfast"] < 1
    assert state["model"]["vfast"] > 0

    # Check that the citations include Metzger 2022
    assert len(find_in_citations("Metzger (2022)")) > 0


def test_lfbot_flare_model_warnings():
    """
    Test we get a warning if we do not provide distance but provide
    redshift and cosmology.
    """
    with pytest.warns(UserWarning):  # Redshift with no cosmology
        _ = LFBOTModel(
            t0=0,
            redshift=0.01,
        )
    with pytest.warns(UserWarning):  # Redshift and distance provided
        _ = LFBOTModel(
            t0=0,
            redshift=0.01,
            distance=10.0,  # 10 parsec
            cosmology=Planck18,
        )

    with warnings.catch_warnings():
        # Treat all warnings inside this block as errors
        warnings.simplefilter("error")

        _ = LFBOTModel(
            t0=0,
            distance=10.0,  # 10 parsec
        )


def test_lfbot_peak_fluxes():
    """Check that we find peaks in each band."""
    model = LFBOTModel(
        WR_mass=10,
        BH_mass=10,
        t0=50,
        redshift=0.1,
        cosmology=Planck18,
    )
    state = model.sample_parameters()

    # Use the default LSST bandpasses.
    results = model.peak_fluxes(state)
    assert set(results.keys()) == {"u", "g", "r", "i", "z", "y"}

    for band_results in results.values():
        assert band_results["flux_nJy"] > 0
        assert band_results["t_peak_rest"] > 0
        assert band_results["t_peak_obs"] > band_results["t_peak_rest"]
        assert not band_results["at_edge"]


@pytest.mark.parametrize("redshift", [0.0, 0.25, 0.5, 1.0])
def test_lfbot_peak_fluxes_given(redshift, monkeypatch):
    """Check that we find peaks in each band given a fixed SED."""
    model = LFBOTModel(
        WR_mass=10,
        BH_mass=10,
        t0=50,
        redshift=redshift,
        cosmology=Planck18,
    )
    state = model.sample_parameters()

    # Monkeypatch the SED to a fixed list of values for each of the wavelengths.
    _given_bandfluxes = {
        "u": np.array([1.0, 1.0, 1.1, 1.2, 1.4, 1.5, 2.0, 1.6, 1.3, 1.0]),
        "g": np.array([0.0, 0.0, 0.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0]),
        "r": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0]),
        "i": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "z": np.array([10.0, 10.0, 10.1, 9.9, 9.0, 9.5, 9.4, 9.2, 9.1, 9.0]),
        "y": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0]),
    }

    def fixed_bandfluxes(passbands, times, filters, state):
        if len(times) != 10:
            raise ValueError("Expected 10 time points")

        unique_filters = np.unique(filters)
        if len(unique_filters) != 1:
            raise ValueError("Expected a single filter")
        filter = unique_filters[0]

        return _given_bandfluxes[filter]

    monkeypatch.setattr(model, "evaluate_bandfluxes", fixed_bandfluxes)

    # Compute the times that the peak_fluxes method will sample.
    tmin_days = 0.1
    tmax_days = 1.0
    n_times = 10
    sampled_rest_times = np.geomspace(tmin_days, tmax_days, n_times)

    # Use the default LSST bandpasses.
    results = model.peak_fluxes(
        state,
        tmin_days=tmin_days,
        tmax_days=tmax_days,
        n_times=n_times,
    )
    assert len(results) == 6  # LSST bands: u, g, r, i, z, y

    for band, flux in _given_bandfluxes.items():
        max_idx = np.argmax(flux)
        assert results[band]["flux_nJy"] == flux[max_idx]
        assert results[band]["t_peak_rest"] == pytest.approx(sampled_rest_times[max_idx])
        assert results[band]["t_peak_obs"] == pytest.approx(sampled_rest_times[max_idx] * (1 + redshift))
        assert results[band]["at_edge"] == (band == "y" or band == "i")
