"""Tests for the m dwarf flare model"""

import warnings

import numpy as np
import pytest
from astropy import units as u
from astropy.cosmology import Planck18

from lightcurvelynx.astro_utils.passbands import check_connect_to_svo
from lightcurvelynx.math_nodes.given_sampler import GivenValueList
from lightcurvelynx.math_nodes.single_value_node import SingleVariableNode
from lightcurvelynx.models.mdwarf_flare_model import (
    MDwarfFlareModel,
    MDwarfSamplerKowalski2013,
)

# The test values with known output. first, no sampling
wavelengths = np.linspace(3000, 12000, 4000)
times = np.linspace(0, 20, 201)  # want peak time to actually be in times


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


def test_mdwarf_flare_model_with_assigned_inputs():
    """
    Test the functions involved in creating and sampling an MDwarfFlareModel object.

    Using specific inputs and making sure the values are what we expect
    (Not sampling from parameter distributions)
    """
    if not check_connect_to_svo():
        pytest.skip("Skipping test if we cannot connect to the SVO service.")

    star_temp = 4000
    star_radius = 0.09 * u.R_sun.to(u.cm)
    flare_fwhm = 0.1
    flare_amplitude = 0.03
    t0 = 10

    model = MDwarfFlareModel(
        star_temp=star_temp,
        star_radius=star_radius,
        flare_fwhm=flare_fwhm,
        flare_amplitude=flare_amplitude,
        t0=t0,
        distance=100 * u.parsec,
    )

    assert np.isclose(
        model._quiescent_flux_no_distance(star_temp, wavelengths)[0].value,
        9.133526742251799e-08,
    )
    assert np.isclose(
        model._quiescent_flux_no_distance(star_temp, model._tess_waves)[0].value,
        4.24870522231194e-06,
    )

    assert np.isclose(model._build_spectrum_bb_with_balmer(wavelengths)[0].value, 0.00014342158215047032)
    assert np.isclose(
        model._build_spectrum_bb_with_balmer(model._tess_waves)[0].value, 0.00013805179319227408
    )

    I_lam_star_for_tess = model._quiescent_flux_no_distance(star_temp, wavelengths=model._tess_waves)
    assert np.isclose(model._tess_band_integrate(I_lam_star_for_tess), 8.070721970058228e-06)

    I_lam_flare_for_tess = model._build_spectrum_bb_with_balmer(model._tess_waves, temp_low=9000)
    assert np.isclose(model._tess_band_integrate(I_lam_flare_for_tess), 0.0001229577732360932)

    sample = model.sample_parameters()
    values = model.evaluate_sed(times, wavelengths, sample)
    assert check_if_monotonic(values[0])  # should be no flare
    # that may not be a good check if the wavelength range is crazy but should work for normal ranges
    assert not check_if_monotonic(values[100])  # when flare should exist

    # check that the peak amp of the flare is the same as the amplitude that we put in
    norm_shape = model._flare_model(times, t0, flare_fwhm) * flare_amplitude
    I_flare_full = model._build_spectrum_bb_with_balmer(wavelengths)
    I_star_full = model._quiescent_flux_no_distance(star_temp, wavelengths)
    integral_flare = model._tess_band_integrate(I_lam_flare_for_tess)
    integral_star = model._tess_band_integrate(I_lam_star_for_tess)
    constants = np.pi * star_radius**2 * u.sr * u.cm**2

    flux_flare_no_distance = (
        constants * (integral_star / integral_flare) * norm_shape[None, :] * I_flare_full[:, None]
    )
    q_no_distance = I_star_full * constants

    idx_peak = np.argmin(np.abs(times - t0))
    peak_flare_tess = np.trapezoid(flux_flare_no_distance[:, idx_peak])
    star_tess = np.trapezoid(q_no_distance)

    assert np.isclose(peak_flare_tess / star_tess, flare_amplitude, atol=0.005)

    # test that compute_sed runs/has the shape we expect
    state = model.sample_parameters(num_samples=1)
    fluxes = model.evaluate_sed(times, wavelengths, state)

    assert fluxes.shape == (201, 4000)


def test_mdwarf_flare_model_with_bad_inputs():
    """
    Test that we fail creation if we don't provide the correct parameters to the model.
    """
    # Try droppping each of the required parameters (either all 4 should be None or
    # all 4 should be provided).
    required_params = {
        "flare_amplitude": 0.03,
        "flare_fwhm": 0.1,
        "star_radius": 0.09 * u.R_sun.to(u.cm),
        "star_temp": 4000,
    }
    for param in required_params:
        params_copy = required_params.copy()
        params_copy.pop(param)
        with pytest.raises(ValueError):
            MDwarfFlareModel(t0=10, **params_copy)


def test_mdwarf_flare_model_parameter_sampling():
    """Test the sampling from parameter distributions for MDwarfFlareModel objects."""
    if not check_connect_to_svo():
        pytest.skip("Skipping test if we cannot connect to the SVO service.")

    model = MDwarfFlareModel(t0=10, node_label="model")
    state = model.sample_parameters(num_samples=1)
    assert state["model"]["distance"] > 0
    assert state["model"]["ra"] >= 0
    assert state["model"]["ra"] <= 360
    assert state["model"]["dec"] >= -90
    assert state["model"]["dec"] <= 90
    # star temp
    assert state["model"]["star_temp"] > 0
    # star radius - to make sure it's not in solar radii i assert >100
    assert state["model"]["star_radius"] > 100
    # flare_fwhm
    assert state["model"]["flare_fwhm"] > 0
    # flare_amp
    assert state["model"]["flare_amplitude"] > 0


def test_mdwarf_flare_model_warnings():
    """
    Test we get a warning if we do not provide distance but provide redshift and cosmology.
    """
    if not check_connect_to_svo():
        pytest.skip("Skipping test if we cannot connect to the SVO service.")

    with pytest.warns(UserWarning):
        _ = MDwarfFlareModel(
            star_temp=4000,
            star_radius=0.09 * u.R_sun.to(u.cm),
            flare_fwhm=0.1,
            flare_amplitude=0.03,
            redshift=0.01,
            cosmology=Planck18,
            t0=10,
        )

    with warnings.catch_warnings():
        # Treat all warnings inside this block as errors
        warnings.simplefilter("error")

        _ = MDwarfFlareModel(
            star_temp=4000,
            star_radius=0.09 * u.R_sun.to(u.cm),
            flare_fwhm=0.1,
            flare_amplitude=0.03,
            t0=10,
            distance=10.0,  # 10 parsec
        )


def test_mdwarf_flare_model_with_balmer_jump():
    """
    Test that we can set a Balmer jump ratio for the flare spectrum.
    """
    if not check_connect_to_svo():
        pytest.skip("Skipping test if we cannot connect to the SVO service.")

    model = MDwarfFlareModel(
        star_temp=4000,
        star_radius=0.09 * u.R_sun.to(u.cm),
        flare_fwhm=0.1,
        flare_amplitude=0.03,
        flare_temp=5000,
        balmer_jump_ratio=GivenValueList([1.0, 2.0, 2.0, 3.0, 1.0], stateful=False),
        t0=10,
        distance=100 * u.parsec,
    )

    # test that compute_sed runs/has the shape we expect
    states = model.sample_parameters(num_samples=5)
    fluxes = model.evaluate_sed(times, wavelengths, states)
    assert fluxes.shape == (5, 201, 4000)

    # Check that the flux_perfect should be the same when the Balmer jump ratio
    # is the same and different otherwise.
    assert np.allclose(fluxes[0], fluxes[4])  # first and last should be the same
    assert np.allclose(fluxes[1], fluxes[2])  # second and third should be the same
    assert not np.allclose(fluxes[0], fluxes[1])
    assert not np.allclose(fluxes[0], fluxes[2])
    assert not np.allclose(fluxes[0], fluxes[3])
    assert not np.allclose(fluxes[1], fluxes[3])
    assert not np.allclose(fluxes[1], fluxes[4])
    assert not np.allclose(fluxes[2], fluxes[3])
    assert not np.allclose(fluxes[2], fluxes[4])
    assert not np.allclose(fluxes[3], fluxes[4])


def test_mdwarf_sampler_kowalski2013():
    """
    Test the MDwarfSamplerKowalski2013 class.
    """
    rng = np.random.default_rng(100)
    sampler = MDwarfSamplerKowalski2013(node_label="test_node")
    states = sampler.sample_parameters(num_samples=100, rng_info=rng)

    assert len(np.unique(states["test_node.t_peak"])) > 80
    assert np.all(states["test_node.t_peak"] > 0)
    assert np.all(states["test_node.t_peak"] < 20000)

    assert len(np.unique(states["test_node.balmer_jump_ratio"])) > 80
    assert np.all(states["test_node.balmer_jump_ratio"] >= 1.03)
    assert np.all(states["test_node.balmer_jump_ratio"] <= 2.04)

    # Test that we can chain it with a simple model.
    node = SingleVariableNode("t_peak", sampler.t_peak, node_label="sv")
    sv_states = node.sample_parameters(num_samples=100, rng_info=rng)
    assert len(np.unique(sv_states["sv.t_peak"])) > 80
