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
    model = LFBOTModel(WR_mass=10, BH_mass=10, t0=50, redshift=0.01, cosmology=Planck18)
    state = model.sample_parameters()

    # We use 3 observer-frame wavelengths for the test.
    bands = {"a": 4000, "b": 5000, "c": 6000}
    results = model.peak_fluxes(
        state,
        band_wavelengths=bands,
    )

    # Check that each band has a corresponding peak. The observer-frame values should
    # all be greater than their rest-frame counterparts due to redshift. This includes flux
    # which is scaled up because it is in f_nu units instead of f_lambda units.
    for band in bands:
        assert results[band]["t_peak_rest"] > 0
        assert results[band]["flux_nJy_rest"] > 0
        assert results[band]["wave_rest"] > 0
        assert results[band]["wave_obs"] > results[band]["wave_rest"]
        assert results[band]["t_peak_obs"] > results[band]["t_peak_rest"]
        assert results[band]["flux_nJy_obs"] > results[band]["flux_nJy_rest"]
        assert not results[band]["at_edge"]

    # If we use a short end time, we should have everything fall at the edge.
    results = model.peak_fluxes(
        state,
        band_wavelengths=bands,
        tmax_days=0.2,
        n_times=10,
    )
    for band in bands:
        assert results[band]["at_edge"]


def test_peak_fluxes_vs_evaluate_sed():
    """Do a manual comparison vs evaluate_sed (which handles the redshift internally)."""
    t0 = 50
    redshift = 0.25
    model = LFBOTModel(
        WR_mass=10,
        BH_mass=10,
        t0=t0,
        redshift=redshift,
        cosmology=Planck18,
    )
    state = model.sample_parameters()

    # Use a series of observer-frame wavelengths for the test.
    wavelengths = np.arange(4_000, 10_000, 50)
    bands = {f"wave_{wl}": wl for wl in wavelengths}

    # Manually define the rest times and convert them back to observer-frame times.
    # We use a lot of sample points to accurately capture the peak fluxes.
    tmin_days = 0.01
    tmax_days = 80.0
    n_times = 10_000
    times_rest = np.geomspace(tmin_days, tmax_days, n_times)
    time_obs = times_rest * (1 + redshift)

    # Compute the fluxes via evaluate_sed for each band and time. This takes the observer
    # frame times and wavelengths and returns the corresponding observer-frame fluxes.
    fluxes = model.evaluate_sed(
        times=time_obs + t0,  # Sample times in observer-frame MJD
        wavelengths=wavelengths,
        graph_state=state,
    )

    # Compute the peak fluxes using the peak_fluxes method for comparison.
    results = model.peak_fluxes(
        state,
        band_wavelengths=bands,
        tmin_days=tmin_days,  # Time bounds in rest-frame phase
        tmax_days=tmax_days,  # Time bounds in rest-frame phase
        n_times=n_times,
    )

    # Check that for each band the peak flux and time both match the
    # maximum values from evaluate_sed.
    for idx, wavelength in enumerate(wavelengths):
        band = f"wave_{wavelength}"
        peak_flux = results[band]["flux_nJy_obs"]
        max_flux = np.max(fluxes[:, idx])
        assert np.isclose(peak_flux, max_flux, rtol=1e-5)

        # Also check that the peak occurs at the correct time.
        peak_time = results[band]["t_peak_obs"]
        max_flux_idx = np.argmax(fluxes[:, idx])
        expected_peak_time = time_obs[max_flux_idx]
        assert np.isclose(peak_time, expected_peak_time, rtol=1e-5)


def test_peak_fluxes_no_redshift():
    """Check that we find peaks in each band and correctly handle at_edge."""
    model = LFBOTModel(WR_mass=10, BH_mass=10, t0=50, distance=1.0, node_label="model")
    state = model.sample_parameters()
    assert state["model"]["redshift"] is None  # Redshift parameter exists and is None

    # We use 3 observer-frame wavelengths for the test.
    bands = {"a": 4000, "b": 5000, "c": 6000}
    results = model.peak_fluxes(state, band_wavelengths=bands)

    # Check that each band has a corresponding peak.
    for band in bands:
        assert results[band]["t_peak_rest"] > 0
        assert results[band]["flux_nJy_rest"] > 0
        assert results[band]["wave_rest"] == results[band]["wave_obs"]
        assert results[band]["wave_obs"] == results[band]["wave_rest"]
        assert results[band]["t_peak_obs"] == results[band]["t_peak_rest"]
        assert results[band]["flux_nJy_obs"] == results[band]["flux_nJy_rest"]
        assert not results[band]["at_edge"]


def test_peak_fluxes_given(monkeypatch):
    """Check that we find peaks in each band given a fixed SED."""
    model = LFBOTModel(WR_mass=10, BH_mass=10, t0=50, redshift=0.5, cosmology=Planck18)
    state = model.sample_parameters()

    # Monkeypatch the SED to a fixed list of values for each of the wavelengths.
    # The first has a peak on the 7th day and the second on the 4th day.
    def fixed_sed(times, wavelength, state):
        fluxes = np.array(
            [
                [1.0, 1.0, 1.1, 1.2, 1.4, 1.5, 2.0, 1.6, 1.3, 1.0],
                [0.0, 0.0, 0.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        return fluxes.T

    monkeypatch.setattr(model, "compute_sed", fixed_sed)

    # Compute the times that the peak_fluxes method will sample.
    tmin_days = 0.1
    tmax_days = 1.0
    n_times = 10
    sampled_times = np.geomspace(tmin_days, tmax_days, n_times)

    # We use 2 observer-frame wavelength for the test.
    bands = {"w": 5000, "x": 6000}
    results = model.peak_fluxes(
        state,
        band_wavelengths=bands,
        tmin_days=tmin_days,
        tmax_days=tmax_days,
        n_times=n_times,
    )
    assert len(results) == 2
    assert results["w"]["flux_nJy_rest"] == 2.0
    assert results["w"]["flux_nJy_obs"] == 2.0 * 1.5
    assert results["w"]["t_peak_rest"] == pytest.approx(sampled_times[6])
    assert results["w"]["t_peak_obs"] == pytest.approx(sampled_times[6] * 1.5)
    assert results["w"]["wave_rest"] == pytest.approx(5000 / 1.5)
    assert results["w"]["wave_obs"] == 5000.0
    assert not results["w"]["at_edge"]

    assert results["x"]["flux_nJy_rest"] == 0.2
    assert results["x"]["flux_nJy_obs"] == 0.2 * (1 + 0.5)
    assert results["x"]["t_peak_rest"] == pytest.approx(sampled_times[3])
    assert results["x"]["t_peak_obs"] == pytest.approx(sampled_times[3] * 1.5)
    assert results["x"]["wave_rest"] == pytest.approx(6000 / 1.5)
    assert results["x"]["wave_obs"] == 6000.0
    assert not results["x"]["at_edge"]
