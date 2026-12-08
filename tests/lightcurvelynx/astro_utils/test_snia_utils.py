import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM, Flatw0waCDM, w0waCDM
from citation_compass import CitationContext
from scipy.stats import norm

from lightcurvelynx.astro_utils.snia_utils import (
    DistModFromRedshift,
    HostmassX1Distr,
    HostmassX1Func,
    SNCoordGivenPhysicalSep,
    _resolve_cosmology,
)
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc


def test_resolve_cosmology():
    """Test the _resolve_cosmology function including that it adds the appropriate
    citation for our citation tracking.
    """
    # Test with just H0 and Omega_m. We expect a FlatLambdaCDM cosmology to be
    # created with the specified H0 and Omega_m values. It should also be
    # added to the citations.
    with CitationContext("context1") as cc1:
        resolved = _resolve_cosmology(H0=73, Omega_m=0.3)
        assert isinstance(resolved, FlatLambdaCDM)
        assert resolved.H0.value == 73
        assert resolved.Om0 == 0.3
        assert "FlatLambdaCDM" in cc1.get_citations()[0]

    # Test with a full cosmology object. We expect it to be returned as-is and
    # have the appropriate citation added.
    given_cosmo = Flatw0waCDM(H0=70.0, Om0=0.3, w0=-0.9, wa=-0.5)
    with CitationContext("context2") as cc2:
        resolved = _resolve_cosmology(cosmology=given_cosmo)
        assert resolved == given_cosmo
        assert "Flatw0waCDM" in cc2.get_citations()[0]


def test_hostmass_x1_distr():
    """Test that we can create and evaluate a hostmass to X1 distribution."""
    x1_vals = np.arange(-6.0, 6.0, 0.5)

    # At hostmass < 10.0, the distribution should be truncated at -5.0 and 5.0.
    expected = np.array(
        [
            0.0,
            0.0,
            0.0,
            2.5657549651628195e-14,
            1.5060607839169267e-11,
            4.175889141873483e-09,
            5.469335442591314e-07,
            3.383758018885159e-05,
            0.000988879045909292,
            0.01365105415030207,
            0.08901605491595148,
            0.2741887521763265,
            0.3989422804014327,
            0.3520653267642995,
            0.24197072451914337,
            0.12951759566589174,
            0.05399096651318806,
            0.01752830049356854,
            0.0044318484119380075,
            0.0008726826950457602,
            0.00013383022576488537,
            1.5983741106905478e-05,
            0.0,
            0.0,
        ]
    )
    for hostmass in np.arange(5.0, 9.0):
        dist = HostmassX1Distr(hostmass=hostmass)
        pdf_vals = dist.pdf(x1_vals)
        assert np.allclose(pdf_vals, expected)

    # At hostmass >= 10.0 the result should just be a normal with mean 0.0 and scale=1.0.
    expected2 = norm.pdf(x1_vals, loc=0, scale=1)
    for hostmass in np.arange(10.0, 12.0):
        dist = HostmassX1Distr(hostmass=hostmass)
        pdf_vals2 = dist.pdf(x1_vals)
        assert np.allclose(pdf_vals2, expected2)


def test_sample_hostmass_x1c():
    """Test that we can sample correctly from HostmassX1Func."""
    rng = np.random.default_rng(101)
    num_samples = 5

    hostmass = NumpyRandomFunc("uniform", low=7, high=12)
    hm_node1 = HostmassX1Func(hostmass=hostmass)
    states1 = hm_node1.sample_parameters(num_samples=num_samples, rng_info=rng)
    values1 = hm_node1.get_param(states1, "function_node_result")
    assert len(values1) == num_samples
    assert len(np.unique(values1)) == num_samples

    # If we are only querying a single sample, we get a float.
    states_single = hm_node1.sample_parameters(num_samples=1, rng_info=rng)
    values_single = hm_node1.get_param(states_single, "function_node_result")
    assert isinstance(values_single, float)

    # If we create a new node with the same hostmas and the same seeds, we get the
    # same results and the same hostmasses.
    rng2 = np.random.default_rng(101)
    hm_node2 = HostmassX1Func(hostmass=NumpyRandomFunc("uniform", low=7, high=12))
    states2 = hm_node2.sample_parameters(num_samples=num_samples, rng_info=rng2)
    values2 = hm_node2.get_param(states2, "function_node_result")
    assert np.allclose(values1, values2)
    assert np.allclose(
        hm_node1.get_param(states1, "hostmass"),
        hm_node2.get_param(states2, "hostmass"),
    )

    # If we use a different seed for the hostmass function only, we get
    # different results (i.e. the hostmass parameter is being resampled).
    rng3 = np.random.default_rng(102)
    hm_node3 = HostmassX1Func(hostmass=NumpyRandomFunc("uniform", low=7, high=12))
    states3 = hm_node3.sample_parameters(num_samples=num_samples, rng_info=rng3)
    values3 = hm_node3.get_param(states3, "function_node_result")
    assert not np.allclose(values1, values3)
    assert not np.allclose(
        hm_node1.get_param(states1, "hostmass"),
        hm_node3.get_param(states3, "hostmass"),
    )


def test_dist_mod_from_redshift():
    """Test the computation of dist_mod from the redshift."""
    redshifts = [0.01, 0.02, 0.05, 0.5]
    expected = [33.08419428, 34.60580484, 36.64346629, 42.17006132]

    for idx, z in enumerate(redshifts):
        node = DistModFromRedshift(redshift=z, H0=73.0, Omega_m=0.3)
        state = node.sample_parameters(num_samples=1)
        assert node.get_param(state, "function_node_result") == pytest.approx(expected[idx])

    # Both H0 and Omega_m must be constants.
    rand_node = NumpyRandomFunc("uniform", low=0.0, high=1.0)
    with pytest.raises(ValueError):
        DistModFromRedshift(redshift=0.3, H0=rand_node, Omega_m=0.3)
    with pytest.raises(ValueError):
        DistModFromRedshift(redshift=0.3, H0=73.0, Omega_m=rand_node)

    # The defaults are H0=73.0 and Omega_m=0.3.
    node = DistModFromRedshift(redshift=0.5)
    state = node.sample_parameters(num_samples=1)
    assert node.get_param(state, "function_node_result") == pytest.approx(expected[3])


def test_dist_mod_from_redshift_cosmology():
    """Test the computation of dist_mod from the redshift with a given astropy cosmology."""
    redshifts = np.array([0.01, 0.1, 0.5, 1.0])

    for cosmo in [
        Flatw0waCDM(H0=70.0, Om0=0.3, w0=-0.9, wa=-0.5),
        w0waCDM(H0=67.0, Om0=0.3, Ode0=0.65, w0=-1.1, wa=0.3),
    ]:
        node = DistModFromRedshift(redshift=redshifts, cosmology=cosmo)
        state = node.sample_parameters(num_samples=1)
        assert np.allclose(node.get_param(state, "function_node_result"), cosmo.distmod(redshifts).value)

    # The distance moduli differ from those of the default flat LambdaCDM cosmology.
    lcdm_node = DistModFromRedshift(redshift=1.0, H0=70.0, Omega_m=0.3)
    w0wa_node = DistModFromRedshift(redshift=1.0, cosmology=Flatw0waCDM(H0=70.0, Om0=0.3, w0=-0.7, wa=-1.0))
    lcdm_mu = lcdm_node.get_param(lcdm_node.sample_parameters(), "function_node_result")
    w0wa_mu = w0wa_node.get_param(w0wa_node.sample_parameters(), "function_node_result")
    assert abs(lcdm_mu - w0wa_mu) > 0.01

    # A Flatw0waCDM cosmology with w0=-1 and wa=0 matches the flat LambdaCDM cosmology.
    w0wa_lcdm_node = DistModFromRedshift(redshift=1.0, cosmology=Flatw0waCDM(H0=70.0, Om0=0.3))
    w0wa_lcdm_mu = w0wa_lcdm_node.get_param(w0wa_lcdm_node.sample_parameters(), "function_node_result")
    assert w0wa_lcdm_mu == pytest.approx(lcdm_mu)

    # We cannot give both a cosmology and H0 or Omega_m.
    cosmo = Flatw0waCDM(H0=70.0, Om0=0.3)
    with pytest.raises(ValueError):
        DistModFromRedshift(redshift=0.3, H0=70.0, cosmology=cosmo)
    with pytest.raises(ValueError):
        DistModFromRedshift(redshift=0.3, Omega_m=0.3, cosmology=cosmo)

    # The cosmology must be an astropy cosmology object.
    with pytest.raises(TypeError):
        DistModFromRedshift(redshift=0.3, cosmology="Planck18")


def test_sn_coord_given_physical_separation():
    """Test correct sn coor is returned."""

    host_ra = 0.0
    host_dec = 0.0
    physical_sep_kpc = 1.0
    redshift = 0.5
    H0 = 70.0
    Omega_m = 0.3

    sncoord = SNCoordGivenPhysicalSep(
        host_ra, host_dec, physical_sep_kpc, redshift, H0=H0, Omega_m=Omega_m, node_label="sncoord"
    )
    state = sncoord.sample_parameters()
    sn_ra = state["sncoord.ra"]
    sn_dec = state["sncoord.dec"]
    # calculate physical separation from host coord, sn coor, and redshift
    host = SkyCoord(host_ra * u.deg, host_dec * u.deg)
    sn = SkyCoord(sn_ra * u.deg, sn_dec * u.deg)

    sep = host.separation(sn)

    cosmo = FlatLambdaCDM(H0=H0, Om0=Omega_m)

    DA = cosmo.angular_diameter_distance(redshift).to(u.kpc).value

    calculated_physical_sep = sep.to(u.rad).value * DA

    assert np.isclose(calculated_physical_sep, physical_sep_kpc)


def test_sn_coord_given_physical_separation_cosmology():
    """Test correct sn coord is returned when given an astropy cosmology."""
    physical_sep_kpc = 1.0
    redshift = 0.5
    cosmo = Flatw0waCDM(H0=70.0, Om0=0.3, w0=-0.9, wa=-0.5)

    sncoord = SNCoordGivenPhysicalSep(
        0.0, 0.0, physical_sep_kpc, redshift, cosmology=cosmo, node_label="sncoord_cosmo"
    )
    state = sncoord.sample_parameters()
    host = SkyCoord(0.0 * u.deg, 0.0 * u.deg)
    sn = SkyCoord(state["sncoord_cosmo.ra"] * u.deg, state["sncoord_cosmo.dec"] * u.deg)

    DA = cosmo.angular_diameter_distance(redshift).to(u.kpc).value
    assert np.isclose(host.separation(sn).to(u.rad).value * DA, physical_sep_kpc)

    with pytest.raises(ValueError):
        SNCoordGivenPhysicalSep(0.0, 0.0, 1.0, 0.5, H0=70.0, cosmology=cosmo)


def test_sn_coord_given_physical_separation_fixed():
    """Test that we always get the same sn coor if we fix the position angle."""
    sncoord = SNCoordGivenPhysicalSep(
        0.0,  # host_ra
        0.0,  # host_dec
        1.0,  # physical_sep_kpc
        0.5,  # redshift
        pos_angle=1.0,
        H0=70.0,
        Omega_m=0.3,
        node_label="sncoord_fixed_pa",
    )
    state = sncoord.sample_parameters(num_samples=100)
    assert len(np.unique(state["sncoord_fixed_pa.ra"])) == 1
    assert len(np.unique(state["sncoord_fixed_pa.dec"])) == 1


def test_sn_coord_given_physical_separation_seeded():
    """Test that we can control the randomness with a seeded random number generator."""
    sncoord = SNCoordGivenPhysicalSep(
        0.0,  # host_ra
        0.0,  # host_dec
        1.0,  # physical_sep_kpc
        0.5,  # redshift
        H0=70.0,
        Omega_m=0.3,
        node_label="sncoord_fixed_pa",
    )

    # Given the same seed, we should get the same results.
    rng1 = np.random.default_rng(seed=234)
    state1 = sncoord.sample_parameters(num_samples=1000, rng_info=rng1)

    rng2 = np.random.default_rng(seed=234)
    state2 = sncoord.sample_parameters(num_samples=1000, rng_info=rng2)

    assert np.allclose(state1["sncoord_fixed_pa.ra"], state2["sncoord_fixed_pa.ra"])
    assert np.allclose(state1["sncoord_fixed_pa.dec"], state2["sncoord_fixed_pa.dec"])

    # Given a different seed, we should get different results.
    rng3 = np.random.default_rng(seed=235)
    state3 = sncoord.sample_parameters(num_samples=1000, rng_info=rng3)
    assert not np.allclose(state1["sncoord_fixed_pa.ra"], state3["sncoord_fixed_pa.ra"])
    assert not np.allclose(state1["sncoord_fixed_pa.dec"], state3["sncoord_fixed_pa.dec"])
