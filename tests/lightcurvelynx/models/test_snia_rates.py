import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM

from lightcurvelynx.astro_utils.snia_utils import num_snia_per_redshift_bin, snia_volumetric_rates


def test_snia_volumetric_rates():
    """
    Test that the volumetric rates are correctly calculated.
    """

    z = np.array([0.0, 1.0])
    expected_rates = [2.27e-5, 7.375e-5]
    rates = snia_volumetric_rates(z)

    assert np.allclose(rates, expected_rates)


def test_num_snia_per_redshift_bin():
    """
    Test that the number of SN Ia calculated matches what it would be in a small bin without integration.
    """

    H0 = 70.0
    Omega_m = 0.3

    # zmean = 0.073
    zmin = 0.07
    zmax = 0.08
    znbins = 1
    nsn, z = num_snia_per_redshift_bin(zmin, zmax, znbins, H0=H0, Omega_m=Omega_m)

    cosmo = FlatLambdaCDM(H0=H0, Om0=Omega_m)

    expected_rate = 2.42e-5
    expected_nsn = expected_rate * (cosmo.comoving_volume(zmax) - cosmo.comoving_volume(zmin))
    expected_nsn = expected_nsn.value

    nsn_total = np.sum(nsn)

    assert z.size == znbins
    assert nsn.size == znbins
    assert np.allclose(nsn_total, expected_nsn, rtol=0.1)


def test_num_snia_per_redshift_bin_cosmology():
    """Test that the number of SN Ia can be computed with a given astropy cosmology."""
    zmin, zmax, znbins = 0.01, 1.0, 10

    # A Flatw0waCDM cosmology with w0=-1 and wa=0 is the same as the flat LambdaCDM cosmology.
    nsn_lcdm, z_lcdm = num_snia_per_redshift_bin(zmin, zmax, znbins, H0=70.0, Omega_m=0.3)
    nsn_w0wa, z_w0wa = num_snia_per_redshift_bin(
        zmin, zmax, znbins, cosmology=Flatw0waCDM(H0=70.0, Om0=0.3, w0=-1.0, wa=0.0)
    )
    assert np.allclose(z_lcdm, z_w0wa)
    assert np.allclose(nsn_lcdm, nsn_w0wa)

    # A different dark energy equation of state changes the comoving volume, and thus the counts.
    cosmo = Flatw0waCDM(H0=70.0, Om0=0.3, w0=-0.8, wa=-0.5)
    nsn_alt, _ = num_snia_per_redshift_bin(zmin, zmax, znbins, cosmology=cosmo)
    assert not np.allclose(nsn_lcdm, nsn_alt)

    # Compare with the expected number in a small bin (as in test_num_snia_per_redshift_bin).
    nsn, _ = num_snia_per_redshift_bin(0.07, 0.08, 1, cosmology=cosmo)
    expected_nsn = 2.42e-5 * (cosmo.comoving_volume(0.08) - cosmo.comoving_volume(0.07)).value
    assert np.allclose(np.sum(nsn), expected_nsn, rtol=0.1)

    # The rates are scaled by (H0 / 70)^3 using the cosmology's H0.
    nsn_h73, _ = num_snia_per_redshift_bin(
        zmin, zmax, znbins, cosmology=Flatw0waCDM(H0=73.0, Om0=0.3, w0=-1.0, wa=0.0)
    )
    nsn_h73_lcdm, _ = num_snia_per_redshift_bin(zmin, zmax, znbins, H0=73.0, Omega_m=0.3)
    assert np.allclose(nsn_h73, nsn_h73_lcdm)

    # We cannot give both a cosmology and H0 or Omega_m.
    with pytest.raises(ValueError):
        num_snia_per_redshift_bin(zmin, zmax, znbins, H0=70.0, cosmology=cosmo)
