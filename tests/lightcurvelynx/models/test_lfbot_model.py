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


def test_peak_fluxes_grid_and_edges():
    """Check that we find peaks in each band and correctly handle at_edge."""
    model = LFBOTModel(WR_mass=10, BH_mass=10, t0=50, distance=10)
    state = model.sample_parameters()

    # We use 3 rest-frame wavelengths for the test.
    bands = {"a": 4000, "b": 5000, "c": 6000}
    results = model.peak_fluxes(
        state,
        band_wavelengths=bands,
        observer_frame_result=False,
    )

    # Check that each band has a corresponding peak.
    for band in bands:
        assert results[band]["t_peak_days"] > 0
        assert results[band]["flux_nJy"] > 0
        assert not results[band]["at_edge"]

    # If we use a short end time, we should have everything fall at the edge.
    results = model.peak_fluxes(
        state,
        band_wavelengths=bands,
        tmax_days=0.2,
        n_times=10,
        observer_frame_result=False,
    )
    for band in bands:
        assert results[band]["at_edge"]
