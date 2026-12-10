import astropy.constants as const
import numpy as np
import pytest
from astropy import units as u
from astropy.modeling.physical_models import BlackBody
from scipy.integrate import trapezoid

from lightcurvelynx.astro_utils.black_body import (
    black_body_luminosity_density_per_solid,
    eval_blackbody_aa_k,
)


@pytest.mark.parametrize("temp", [1000, 3100, 5500, 6003, 8050, 9000])
def test_eval_blackbody(temp):
    """Test that eval_blackbody function returns the same values as we would
    get from astropy's BlackBody class.
    """
    waves = np.linspace(1000, 12000, 201)

    # Compute AstroPy's version of the SED.
    bb = BlackBody(temperature=temp * u.K)
    sed_astropy = bb(waves * u.AA)

    # Compute our custom implementation of the SED.
    sed_custom = eval_blackbody_aa_k(temp, waves)

    # Compare the two SEDs.
    assert np.allclose(sed_custom, sed_astropy.value, rtol=1e-6)


def test_eval_blackbody_zero_temp():
    """Test that eval_blackbody function returns 0.0 for all wavelengths at 0K."""
    waves = np.linspace(1000, 10000, 101)

    # Compute our custom implementation of the SED.
    sed_custom = eval_blackbody_aa_k(0.0, waves)
    assert np.allclose(sed_custom, 0.0, rtol=1e-8)


def test_eval_blackbody_low_temp():
    """Test that eval_blackbody function returns the same values as we would
    get from AstroPy's BlackBody class with very low temperatures (0.01 to 100.0 K)
    """
    waves = np.linspace(1000, 9000, 201)

    # Compute an AstroPy baseline at 500. We can't go as low with AstroPy, because
    # it doesn't use the Wien approximation for very low temperatures and runs into
    # numerical issues.
    bb = BlackBody(temperature=500 * u.K)
    sed_baseline = bb(waves * u.AA).value

    # Try a range of low temperatures.
    last_sed = None
    for temp in [100.0, 50.0, 10.0, 1.0, 0.1]:
        # At low but non-zero temperature, the SED should be very small but
        # not exactly zero. It should be above the 500K baseline.
        sed_custom_low = eval_blackbody_aa_k(temp, waves)
        assert np.all(sed_custom_low >= 0.0)
        assert np.all(sed_custom_low <= sed_baseline)

        # Check that the SED is decreasing with decreasing temperature.
        if last_sed is not None:
            assert np.all(sed_custom_low <= last_sed)
        last_sed = sed_custom_low


def test_eval_blackbody_invalid_inputs():
    """Test that eval_blackbody_aa_k raises errors for invalid inputs."""
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(-100, np.array([1000]))
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(5000, np.array([-1000]))


def test_eval_blackbody_temp_array():
    """Test that eval_blackbody function returns the same values as we would
    get from astropy's BlackBody class when given an array of temperatures.
    """
    waves = np.linspace(1000, 10000, 101)
    temps = np.array([1000, 3100, 5500, 9000])

    # Compute astropy's version of the SED. For arrays of temperatures,
    # Astropy's Blackbody model requires both inputs to be 2D arrays, with
    # temperature a (T x 1) array and wavelengths to be a (1 x N) array,
    # for broadcasting.
    bb = BlackBody(temperature=np.expand_dims(temps, axis=1) * u.K)
    sed_astropy = bb(np.expand_dims(waves, axis=0) * u.AA)
    assert sed_astropy.shape == (len(temps), len(waves))

    # Compute our custom implementation of the SED. We can take 1D or 2D
    # arrays for both temperatures and wavelengths.
    sed_custom = eval_blackbody_aa_k(temps, waves)
    assert sed_custom.shape == (len(temps), len(waves))

    # Compare the two SEDs.
    assert np.allclose(sed_custom, sed_astropy.value, rtol=1e-6)

    # We can pass the same 2D arrays as we did for AstroPy's BlackBody model.
    sed_custom_2d = eval_blackbody_aa_k(
        np.expand_dims(temps, axis=1),
        np.expand_dims(waves, axis=0),
    )
    assert sed_custom_2d.shape == (len(temps), len(waves))
    assert np.allclose(sed_custom_2d, sed_astropy.value, rtol=1e-6)

    # We fail on invalid temperature array shapes.
    sq_data = np.array([[1000, 2000], [1000, 2000]])
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(sq_data, waves)
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(temps, sq_data)
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(np.array([]), waves)
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(np.array([[]]), waves)
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(temps, np.array([]))
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(temps, np.array([[]]))

    # We fail with a negative temperatures or wavelengths.
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(np.array([-100, 10.0]), waves)
    with pytest.raises(ValueError):
        eval_blackbody_aa_k(temps, np.array([-100, 1000]))


def test_bolometric_luminosity():
    """Test that integral of black-body luminosity density is equal to the bolomertric luminosity"""
    speed_of_light = const.c.cgs.value
    bolometric_luminosity = const.L_sun.cgs.value
    radius = const.R_sun.cgs.value
    teff = (bolometric_luminosity / (4 * np.pi * radius**2 * const.sigma_sb.cgs.value)) ** 0.25

    # From 10 to 100,000 Angstroms, in cm
    wavelengths = np.geomspace(100_000, 10, 1001) * 1e-8
    frequencies = speed_of_light / wavelengths

    # Multiply dL_nu / d nu / d Omega by 4pi and integrate over frequency
    luminosity_density = 4 * np.pi * black_body_luminosity_density_per_solid(teff, radius, wavelengths)
    total_luminosity = trapezoid(y=luminosity_density, x=frequencies)

    np.testing.assert_allclose(total_luminosity, bolometric_luminosity, rtol=1e-3)
