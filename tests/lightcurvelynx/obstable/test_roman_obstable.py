import warnings

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

from lightcurvelynx import _LIGHTCURVELYNX_TEST_DATA_DIR
from lightcurvelynx.astro_utils.detector_footprint import DetectorFootprint
from lightcurvelynx.obstable.roman_obstable import (
    ROMAN_PIXEL_SCALE,
    RomanObsTable,
    RomanPoissonFluxNoiseModel,
    _roman_detector_radius,
)

# The center of the first detector in the made-up detector-level tables (in degrees).
DETECTOR_RA = 250.4
DETECTOR_DEC = 36.3


def make_random_apt_table():
    """Make random APT table for testing."""
    table = {
        "RA": 0.0,
        "DEC": 0.0,
        "PA": 0.0,
        "BANDPASS": "F129",
        "MA_TABLE_NUMBER": 1001,
        "DURATION": 100,
        "PLAN": 1,
        "PASS": 1,
        "SEGMENT": 1,
        "OBSERVATION": 1,
        "VISIT": 1,
        "EXPOSURE": 1,
        "EXPOSURE_TIME": 60.0,
    }
    return pd.DataFrame(table, index=[0])


def test_roman_obstable_init():
    """Test initializing RomanObsTable."""
    apt_table = make_random_apt_table()
    roman_obstable = RomanObsTable(apt_table)

    assert {"zp", "N_Eff_Pix", "zodi_countrate_min", "thermal_countrate"}.issubset(roman_obstable.columns)


def test_calculate_skynoise():
    """Test calculate_skynoise function."""
    apt_table = make_random_apt_table()
    roman_obstable = RomanObsTable(
        apt_table,
        mat_table_path=_LIGHTCURVELYNX_TEST_DATA_DIR
        / "roman_characterization/roman_wfi_imaging_multiaccum_tables_with_exptime.csv",
    )

    zodi_scale = [1.0, 10.0]
    zodi_countrate = [0.0, 0.1]
    thermal_countrate = [0.1, 0.0]
    exptime = 10.0
    expected_skyvariance = [1.0, 10.0]
    skyvariance = roman_obstable.calculate_skynoise(exptime, zodi_scale, zodi_countrate, thermal_countrate)

    np.testing.assert_allclose(skyvariance, expected_skyvariance)


def test_noise_calculation():
    """Test that the noise calucation returns the right range."""
    apt_table = make_random_apt_table()
    # The Roman exposure time calculator (PSF fit) gives SNR=10 for a point source with
    # mag=24.5 in F129 at zodi level 2.0 for an exposure time of 73 seconds.
    apt_table["EXPOSURE_TIME"] = 73.0
    roman_obstable = RomanObsTable(
        apt_table,
        mat_table_path=_LIGHTCURVELYNX_TEST_DATA_DIR
        / "roman_characterization/roman_wfi_imaging_multiaccum_tables_with_exptime.csv",
    )
    noise_model = RomanPoissonFluxNoiseModel()
    roman_obstable.survey_values["zodi_level"] = 2.0

    mag = np.array([24.5])
    expected_magerr = np.array([0.1])

    flux_nJy = np.power(10.0, -0.4 * (mag - 31.4))

    flux_new, fluxerr_nJy = noise_model.apply_noise(
        flux_nJy,
        obs_table=roman_obstable,
        indices=[0],
    )
    assert not np.any(flux_new == flux_nJy)
    assert np.all(fluxerr_nJy > 0.0)

    magerr = 1.086 * fluxerr_nJy / flux_nJy
    np.testing.assert_allclose(magerr, expected_magerr, rtol=0.2)

    # Test that we can scale the error by a factor of 2.0
    noise_model2 = RomanPoissonFluxNoiseModel(err_scale=2.0)
    _, fluxerr_nJy2 = noise_model2.apply_noise(
        flux_nJy,
        obs_table=roman_obstable,
        indices=[0],
    )
    assert np.allclose(fluxerr_nJy2, 2.0 * fluxerr_nJy)


def offset_from_detector(angle, separation):
    """Compute the (RA, dec) of a point offset from the center of the first detector. This uses
    astropy directly, so it is independent of the DetectorFootprint code.

    Parameters
    ----------
    angle : float
        The position angle of the offset in degrees east of north.
    separation : float
        The size of the offset in arcseconds.

    Returns
    -------
    ra, dec : float, float
        The coordinates of the point in degrees.
    """
    center = SkyCoord(ra=DETECTOR_RA, dec=DETECTOR_DEC, unit="deg")
    point = center.directional_offset_by(angle * u.deg, separation * u.arcsec)
    return float(point.ra.deg), float(point.dec.deg)


def make_detector_table(rotation=0.0):
    """Make a detector-level table with one exposure of two neighboring detectors. The second
    detector is 500 arcseconds away along the x axis of the first. Since each detector is
    ~450.6 arcseconds wide, there is a gap of ~49.4 arcseconds between them.
    """
    ra2, dec2 = offset_from_detector(rotation + 90.0, 500.0)
    return pd.DataFrame(
        {
            "RA": [DETECTOR_RA, ra2],
            "DEC": [DETECTOR_DEC, dec2],
            "rotation": rotation,
            "BANDPASS": "F146",
            "EXPOSURE_TIME": 66.4,
            "PASS": 1,
            "detector": ["WFI01", "WFI02"],
            "mjd_start": 61348.0,
            "mjd_mid": 61348.0004,
        }
    )


def test_from_detector_table():
    """Test the default values when loading a detector-level table."""
    table = make_detector_table()
    original = table.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        obstable = RomanObsTable.from_detector_table(table)

    assert len(obstable) == 2
    assert obstable.uses_footprint()
    assert obstable.survey_values["ccd_pixel_width"] == 4096
    assert obstable.survey_values["ccd_pixel_height"] == 4096
    assert {"zp", "N_Eff_Pix", "zodi_countrate_min", "thermal_countrate"}.issubset(obstable.columns)
    np.testing.assert_allclose(obstable["time"], 61348.0)

    # We use the radius of a single detector (with a small padding from the footprint).
    assert obstable.radius >= _roman_detector_radius
    np.testing.assert_allclose(obstable.radius, _roman_detector_radius, rtol=0.01)
    assert obstable.radius < RomanObsTable(table.copy()).radius

    # The input table is unchanged.
    pd.testing.assert_frame_equal(table, original)


@pytest.mark.parametrize("rotation", [0.0, 30.0, 178.67])
def test_from_detector_table_footprint(rotation):
    """Test that the footprint has the correct size and orientation. The rotation is the position
    angle of the detector's y axis (east of north), such as "pa_aperture" in the MAST metadata.
    """
    obstable = RomanObsTable.from_detector_table(make_detector_table(rotation))
    assert list(obstable.range_search(DETECTOR_RA, DETECTOR_DEC)) == [0]

    # The detector extends 225.3 arcseconds from its center along each axis.
    for axis in [0.0, 90.0, 180.0, 270.0]:
        assert 0 in obstable.range_search(*offset_from_detector(rotation + axis, 215.0))
        assert 0 not in obstable.range_search(*offset_from_detector(rotation + axis, 235.0))

    # The detector extends 318.6 arcseconds from its center toward each corner.
    for corner in [45.0, 135.0, 225.0, 315.0]:
        assert 0 in obstable.range_search(*offset_from_detector(rotation + corner, 300.0))


def test_from_detector_table_rotation_sign():
    """Test that the detector is not rotated in the opposite direction."""
    obstable = RomanObsTable.from_detector_table(make_detector_table(30.0))
    assert 0 in obstable.range_search(*offset_from_detector(45.0 + 30.0, 300.0))
    assert 0 not in obstable.range_search(*offset_from_detector(45.0 - 30.0, 300.0))


def test_from_detector_table_neighbors():
    """Test that points match a single detector and that points in the gap match none."""
    obstable = RomanObsTable.from_detector_table(make_detector_table(30.0))
    for separation, expected in [(200.0, [0]), (250.0, []), (300.0, [1])]:
        ra, dec = offset_from_detector(30.0 + 90.0, separation)
        assert list(obstable.range_search(ra, dec)) == expected


def test_from_detector_table_no_rotation():
    """Test that we warn and use a rotation of zero if there is no rotation column."""
    table = make_detector_table(0.0)
    expected = RomanObsTable.from_detector_table(table)
    with pytest.warns(UserWarning, match="No 'rotation' column"):
        obstable = RomanObsTable.from_detector_table(table.drop(columns="rotation"))

    for angle in np.arange(0.0, 360.0, 15.0):
        for separation in [215.0, 235.0, 300.0]:
            ra, dec = offset_from_detector(angle, separation)
            assert list(obstable.range_search(ra, dec)) == list(expected.range_search(ra, dec))


def test_from_detector_table_no_footprint():
    """Test that we warn and only use the radius if there is no footprint."""
    with pytest.warns(UserWarning, match="Not using a detector footprint"):
        obstable = RomanObsTable.from_detector_table(make_detector_table(), make_detector_footprint=False)

    assert not obstable.uses_footprint()
    assert obstable.radius == _roman_detector_radius
    assert 0 in obstable.range_search(*offset_from_detector(0.0, 235.0))
    assert 0 not in obstable.range_search(*offset_from_detector(0.0, 325.0))


def test_from_detector_table_custom_footprint():
    """Test that we can provide a footprint, but only if we do not also make the default one."""
    table = make_detector_table()
    footprint = DetectorFootprint.from_pixel_rect(1000, 1000, pixel_scale=ROMAN_PIXEL_SCALE)
    with pytest.raises(ValueError, match="Cannot provide a detector footprint"):
        RomanObsTable.from_detector_table(table, detector_footprint=footprint)

    # The custom footprint extends 55 arcseconds from its center along each axis.
    obstable = RomanObsTable.from_detector_table(
        table, make_detector_footprint=False, detector_footprint=footprint
    )
    assert obstable.uses_footprint()
    assert 0 in obstable.range_search(*offset_from_detector(0.0, 50.0))
    assert 0 not in obstable.range_search(*offset_from_detector(0.0, 60.0))


def test_from_detector_table_overrides():
    """Test that we can override the column mapping and survey values."""
    colmap = {
        "ra": "RA",
        "dec": "DEC",
        "filter": "BANDPASS",
        "time": "mjd_mid",
        "exptime": "EXPOSURE_TIME",
        "zp": "zp_nJy",
    }
    obstable = RomanObsTable.from_detector_table(
        make_detector_table(),
        colmap=colmap,
        radius=0.2,
        ccd_pixel_width=1000,
        ccd_pixel_height=2000,
    )
    np.testing.assert_allclose(obstable["time"], 61348.0004, rtol=0.0, atol=1e-8)
    assert obstable.radius == 0.2

    # The detector extends 55 arcseconds along the x axis and 110 arcseconds along the y axis.
    assert 0 in obstable.range_search(*offset_from_detector(0.0, 100.0))
    assert 0 not in obstable.range_search(*offset_from_detector(0.0, 120.0))
    assert 0 in obstable.range_search(*offset_from_detector(90.0, 50.0))
    assert 0 not in obstable.range_search(*offset_from_detector(90.0, 60.0))
