import importlib.util
import zipfile

import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u
from scipy.interpolate import RegularGridInterpolator

from lightcurvelynx.models import kasen_ia_companion
from lightcurvelynx.models.kasen_ia_companion import (
    KASEN_COMPANIONS,
    KasenIaCompanionModel,
    _load_kasen_companion_grid,
    _smooth_luminosity,
)
from lightcurvelynx.models.redback_models import try_import_redback

# A small fake grid in the format of the prestocolor per-angle spectrum files.
_FAKE_TIMES = np.array([0.05, 0.15, 0.25, 0.35])
_FAKE_WAVES = np.array([4000.0, 4100.0, 4200.0, 4300.0, 4400.0, 4500.0])
# Unsorted, as in the original angle list.
_FAKE_ANGLES = np.array([167.1616, 91.4326, 12.8386])


def _fake_file_values(companion_idx):
    """The fake luminosity column (in units of 1e36 erg/s/A) as a (T, W, A) array."""
    rng = np.random.default_rng(companion_idx)
    values = rng.uniform(1.0, 1000.0, (len(_FAKE_TIMES), len(_FAKE_WAVES), len(_FAKE_ANGLES)))
    # Round to five significant digits, as the "%.4e" format in the files.
    return np.array([[[float(f"{v:.4e}") for v in row] for row in block] for block in values])


@pytest.fixture
def kasen_data_dir(tmp_path):
    """Create a fake prestocolor archive in a temporary data directory."""
    prefix = "prestocolor-0123abcd/FastTrWP/models/companions"
    with zipfile.ZipFile(tmp_path / "prestocolor.zip", "w") as zf:
        for c_idx, companion in enumerate(KASEN_COMPANIONS):
            values = _fake_file_values(c_idx)
            for t_idx, time in enumerate(_FAKE_TIMES):
                for a_idx, angle in enumerate(_FAKE_ANGLES):
                    lines = [
                        f"{wave:.4f} {value:.4e}"
                        for wave, value in zip(_FAKE_WAVES, values[t_idx, :, a_idx], strict=True)
                    ]
                    name = f"{prefix}/companion_{companion}/optical_t{time:06.2f}_I3.spec.{angle:.4f}"
                    zf.writestr(name, "\n".join(lines) + "\n")
            # A file with a different naming scheme that must be ignored.
            zf.writestr(f"{prefix}/companion_{companion}/optical_t0-1_I3.spec.12", "garbage\n")
    return tmp_path


def test_load_kasen_companion_grid(tmp_path, kasen_data_dir, monkeypatch):
    """Test that we download the archive once, convert it, and remove it."""
    calls = []

    def _fake_download(data_path, data_url, force_download=False):
        calls.append(data_url)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        (kasen_data_dir / "prestocolor.zip").rename(data_path)
        return True

    monkeypatch.setattr(kasen_ia_companion, "download_data_file_if_needed", _fake_download)
    data_dir = tmp_path / "cache"
    for c_idx, companion in enumerate(KASEN_COMPANIONS):
        grid = _load_kasen_companion_grid(companion, data_dir=data_dir)
        np.testing.assert_allclose(grid["times"], _FAKE_TIMES)
        np.testing.assert_allclose(grid["wavelengths"], _FAKE_WAVES)
        np.testing.assert_allclose(grid["angles"], np.sort(_FAKE_ANGLES))

        # The luminosity is stored as (A, T, W) in units of 1e36 erg/s/A.
        expected = np.moveaxis(_fake_file_values(c_idx)[:, :, np.argsort(_FAKE_ANGLES)], -1, 0)
        assert grid["luminosity"].dtype == np.float32
        np.testing.assert_allclose(grid["luminosity"], expected, rtol=1e-7)

    assert calls == [kasen_ia_companion._PRESTOCOLOR_ZIP_URL]
    assert not (data_dir / "prestocolor.zip").exists()

    with pytest.raises(ValueError):
        _ = _load_kasen_companion_grid("a1e10", data_dir=data_dir)


def test_kasen_matches_regular_grid_interpolator(kasen_data_dir):
    """Test that the interpolation is identical to a RegularGridInterpolator in cos(angle)."""
    # Sort by the cosine of the angle, which is the interpolation coordinate.
    cos_angles = np.cos(np.radians(_FAKE_ANGLES))
    sort_idx = np.argsort(cos_angles)
    reference = RegularGridInterpolator(
        (_FAKE_TIMES, _FAKE_WAVES, cos_angles[sort_idx]),
        _fake_file_values(0)[:, :, sort_idx] * 1e36,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    model = KasenIaCompanionModel(
        "a5e11",
        viewing_angle=90.0,
        t0=0.0,
        components="kasen",  # Arnett (and redback) not needed for this test.
        wave_smoothing_aa=None,
        time_smoothing=None,
        data_dir=kasen_data_dir,
    )

    # Include the grid points and points outside of the grid in every dimension.
    rng = np.random.default_rng(100)
    times = np.concatenate([rng.uniform(-0.1, 0.5, 20), _FAKE_TIMES])
    waves = np.concatenate([rng.uniform(3900.0, 4600.0, 20), _FAKE_WAVES])
    tt, ww = np.meshgrid(times, waves, indexing="ij")
    for angle in np.concatenate([rng.uniform(5.0, 175.0, 10), _FAKE_ANGLES]):
        expected = reference((tt, ww, np.full_like(tt, np.cos(np.radians(angle)))))
        # The tolerance accounts for the float32 storage of the grid.
        np.testing.assert_allclose(model._compute_kasen_luminosity(times, waves, angle), expected, rtol=1e-7)


@pytest.mark.parametrize("wave_smoothing_aa", [100.0, 500.0])
def test_kasen_wave_smoothing_conserves_energy(kasen_data_dir, wave_smoothing_aa):
    """Test that the wavelength smoothing changes the grid but conserves the energy at every angle."""
    if importlib.util.find_spec("redback") is None:
        pytest.skip("redback is not installed, skipping test.")

    raw = KasenIaCompanionModel(
        "a2e13", t0=0.0, wave_smoothing_aa=None, time_smoothing=None, data_dir=kasen_data_dir
    )
    smoothed = KasenIaCompanionModel(
        "a2e13", t0=0.0, wave_smoothing_aa=wave_smoothing_aa, time_smoothing=None, data_dir=kasen_data_dir
    )
    assert not np.allclose(smoothed._luminosity, raw._luminosity)
    # The fake grid is uniform, so the energy is proportional to the sum over wavelength.
    np.testing.assert_allclose(smoothed._luminosity.sum(axis=2), raw._luminosity.sum(axis=2))


def test_kasen_time_smoothing():
    """Test the Gaussian time smoothing, zero-padded at both ends of the grid."""
    if importlib.util.find_spec("redback") is None:
        pytest.skip("redback is not installed, skipping test.")

    times = np.arange(0.05, 10.0, 0.1)
    waves = np.array([4000.0, 4100.0])
    sigma = 0.5  # days
    # The radius of the kernel, truncated at 4 sigma, in grid steps.
    radius = 20

    # A spike in the middle of the grid becomes a normalized Gaussian, truncated at 4 sigma.
    spike = np.zeros((1, len(times), len(waves)))
    spike[0, 50] = 1.0
    smoothed, smoothed_times = _smooth_luminosity(spike, times, waves, None, sigma)
    offsets = np.arange(len(smoothed_times)) - 50
    gaussian = np.where(np.abs(offsets) <= radius, np.exp(-0.5 * (0.1 * offsets / sigma) ** 2), 0.0)
    np.testing.assert_allclose(smoothed[0, :, 0], gaussian / gaussian.sum(), atol=1e-12)

    # The grid is extended after the last epoch by the radius of the kernel.
    np.testing.assert_allclose(smoothed_times, np.arange(len(times) + radius) * 0.1 + 0.05)

    # A constant light curve stays constant away from the ends, loses about half of the flux at
    # the first and the last epochs, and fades to zero after the last epoch.
    constant = np.ones((1, len(times), len(waves)))
    smoothed, _ = _smooth_luminosity(constant, times, waves, None, sigma)
    np.testing.assert_allclose(smoothed[0, radius : len(times) - radius], 1.0)
    assert 0.5 < smoothed[0, 0, 0] < 0.6
    assert 0.5 < smoothed[0, len(times) - 1, 0] < 0.6
    assert np.all(np.diff(smoothed[0, len(times) - 1 :, 0]) < 0.0)
    assert smoothed[0, -1, 0] < 1e-4


def test_kasen_compute_sed(kasen_data_dir):
    """Test that the SED adds the Kasen excess over the largest angle at the distance to the Arnett model."""
    if importlib.util.find_spec("redback") is None:
        pytest.skip("redback is not installed, skipping test.")

    t0 = 60000.0
    distance = 1.0e6  # pc
    model = KasenIaCompanionModel(
        "a2e12", viewing_angle=50.0, t0=t0, distance=distance, data_dir=kasen_data_dir
    )
    phases = np.array([0.05, 0.1, 0.2, 0.35, 1.0, 20.0])
    waves = np.array([4000.0, 4150.0, 4300.0, 4500.0])
    state = model.sample_parameters()
    sed = model.evaluate_sed(t0 + phases, waves, state)

    excess = np.clip(
        model._compute_kasen_luminosity(phases, waves, 50.0)
        - model._compute_kasen_luminosity(phases, waves, np.max(_FAKE_ANGLES)),
        0.0,
        np.inf,
    )
    flam = excess * u.erg / u.s / u.AA / (4.0 * np.pi * (distance * u.pc) ** 2)
    kasen = (flam * (waves * u.AA) ** 2 / const.c).to_value(u.nJy)
    expected = kasen + model._compute_arnett_sed(phases, waves, state)
    # The tolerance accounts for the rounding of the phases computed from MJD.
    np.testing.assert_allclose(sed, expected, rtol=1e-8)
    assert model.maxphase() == 3000.0

    # The flux is zero before the first epoch of the grid and after the maximum time.
    outside = model.evaluate_sed(t0 + np.array([-1.0, 0.01, 3000.5, 4000.0]), waves, state)
    np.testing.assert_array_equal(outside, 0.0)

    # At the largest viewing angle there is no excess, so the model is the Arnett model.
    state = model.sample_parameters(given_args={model.node_string: {"viewing_angle": np.max(_FAKE_ANGLES)}})
    np.testing.assert_allclose(
        model.evaluate_sed(t0 + phases, waves, state),
        model._compute_arnett_sed(phases, waves, state),
        rtol=1e-8,
    )

    # The Arnett model alone, which the full model reduces to, and the excess alone.
    for components, expected in [
        ("arnett", model._compute_arnett_sed(phases, waves, state)),
        ("excess", kasen),
    ]:
        partial = KasenIaCompanionModel(
            "a2e12",
            viewing_angle=50.0,
            t0=t0,
            distance=distance,
            components=components,
            data_dir=kasen_data_dir,
        )
        np.testing.assert_allclose(
            partial.evaluate_sed(t0 + phases, waves, partial.sample_parameters()), expected, rtol=1e-8
        )
    assert partial.maxphase() == partial._times[-1]


@pytest.mark.parametrize("components", ["kasen", "excess"])
def test_kasen_without_arnett(kasen_data_dir, monkeypatch, components):
    """Test that the Kasen grid alone and the excess alone cover only the grid and do not need redback."""

    def no_redback():
        raise ImportError("redback is not installed")

    monkeypatch.setattr(kasen_ia_companion, "try_import_redback", no_redback)

    t0 = 60000.0
    distance = 1.0e6  # pc
    model = KasenIaCompanionModel(
        "a2e12", viewing_angle=50.0, t0=t0, distance=distance, components=components, data_dir=kasen_data_dir
    )
    assert model.components == components
    # The grid is extended after its last epoch by the default time smoothing.
    assert model.maxphase() == model._times[-1]
    assert model.maxphase() > _FAKE_TIMES[-1]

    phases = np.array([0.05, 0.1, 0.2, 0.35, 1.0])
    waves = np.array([4000.0, 4150.0, 4300.0, 4500.0])
    state = model.sample_parameters()
    sed = model.evaluate_sed(t0 + phases, waves, state)

    lum = model._compute_kasen_luminosity(phases, waves, 50.0)
    if components == "excess":
        lum = np.clip(lum - model._compute_kasen_luminosity(phases, waves, np.max(_FAKE_ANGLES)), 0.0, np.inf)
    flam = lum * u.erg / u.s / u.AA / (4.0 * np.pi * (distance * u.pc) ** 2)
    expected = (flam * (waves * u.AA) ** 2 / const.c).to_value(u.nJy)
    np.testing.assert_allclose(sed, expected, rtol=1e-8)

    # The flux is zero after the end of the grid.
    after = model.evaluate_sed(t0 + model.maxphase() + np.array([0.5, 20.0]), waves, state)
    np.testing.assert_array_equal(after, 0.0)


def test_kasen_arnett_sed(kasen_data_dir):
    """Test that the Arnett SED integrates to the redback bolometric luminosity at the distance."""
    if importlib.util.find_spec("redback") is None:
        pytest.skip("redback is not installed, skipping test.")

    distance = 1.0e6  # pc
    model = KasenIaCompanionModel(
        "a2e13", t0=0.0, distance=distance, nickel_mass=0.5, temperature_floor=5000.0, data_dir=kasen_data_dir
    )
    state = model.sample_parameters()
    params = model.get_local_params(state)

    phases = np.array([-1.0, 1.0, 10.0, 25.0])
    waves = np.geomspace(10.0, 1e7, 20_000)
    fnu = model._compute_arnett_sed(phases, waves, state) * u.nJy
    # There is no light before the explosion.
    assert np.all(fnu[0] == 0.0)

    # Integrate F_nu over frequency, dnu = c / lambda^2 dlambda.
    flux = np.trapezoid(fnu * const.c / (waves * u.AA) ** 2, waves * u.AA, axis=1)
    lbol = (4.0 * np.pi * (distance * u.pc) ** 2 * flux).to_value(u.erg / u.s)
    velocity = np.sqrt(
        10.0 * params["kinetic_energy"] / (3.0 * params["ejecta_mass"] * const.M_sun.cgs.value)
    )
    redback = try_import_redback()
    expected = redback.transient_models.supernova_models.arnett_bolometric(
        phases[1:],
        f_nickel=params["nickel_mass"] / params["ejecta_mass"],
        mej=params["ejecta_mass"],
        vej=velocity / 1e5,
        kappa=params["kappa"],
        kappa_gamma=params["kappa_gamma"],
    )
    np.testing.assert_allclose(lbol[1:], expected, rtol=1e-4)


def test_kasen_invalid(kasen_data_dir):
    """Test that we raise errors for invalid inputs."""
    if importlib.util.find_spec("redback") is None:
        pytest.skip("redback is not installed, skipping test.")

    with pytest.raises(ValueError):
        _ = KasenIaCompanionModel("a2e13", viewing_angle=90.0, distance=10.0, data_dir=kasen_data_dir)
    with pytest.raises(ValueError):
        _ = KasenIaCompanionModel(
            "a2e13", viewing_angle=90.0, t0=0.0, components="no", data_dir=kasen_data_dir
        )

    # A model without a distance cannot compute fluxes.
    model = KasenIaCompanionModel("a2e13", viewing_angle=90.0, t0=0.0, data_dir=kasen_data_dir)
    with pytest.raises(ValueError):
        _ = model.evaluate_sed(np.array([0.2]), np.array([4200.0]))
