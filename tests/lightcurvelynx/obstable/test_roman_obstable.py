import datetime
import warnings

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from lightcurvelynx import _LIGHTCURVELYNX_TEST_DATA_DIR
from lightcurvelynx.astro_utils.detector_footprint import DetectorFootprint
from lightcurvelynx.obstable.roman_obstable import (
    ROMAN_PIXEL_SCALE,
    RomanObsTable,
    RomanPoissonFluxNoiseModel,
    _mast_time_criterion,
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
    """Test that the noise calculation returns the right range."""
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
    angle of the detector's y axis (east of north), such as "roll_ref" + "v3yangle" in the MAST metadata.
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


def make_mast_table():
    """Make a made-up MAST metadata table with two imaging exposures of two detectors
    each and one spectroscopic exposure. MAST gives some times without fractional seconds.
    """
    return pd.DataFrame(
        {
            "fileSetName": [
                "r0105502001001001001_0001_wfi01_f146",
                "r0105502001001001001_0001_wfi02_f146",
                "r0105502001001001001_0002_wfi01_f146",
                "r0105502001001001001_0002_wfi02_f146",
                "r0105502001001002001_0001_wfi01_grism",
            ],
            "visit_id": ["0105502001001001001"] * 4 + ["0105502001001002001"],
            "detector": ["WFI01", "WFI02", "WFI01", "WFI02", "WFI01"],
            "exposure_type": ["WFI_IMAGE"] * 4 + ["WFI_SPECTRAL"],
            "optical_element": ["F146"] * 4 + ["GRISM"],
            "ra": [250.4, 250.6, 250.4, 250.6, 250.4],
            "dec": [36.3, 36.4, 36.3, 36.4, 36.3],
            # The rotations are roll_ref + v3yangle: 178.5 for WFI01 and 178.6 for WFI02.
            "roll_ref": [238.95, 238.85, 238.95, 238.85, 238.95],
            "v3yangle": [-60.45, -60.25, -60.45, -60.25, -60.45],
            "pa_v3": [238.9] * 5,
            "pointing_engineering_source": ["CALCULATED"] * 5,
            "ma_table_number": [1049] * 5,
            "exposure_time": [66.4] * 5,
            "exposure_start_time": [
                "2026-11-04T12:00:00.0000000",
                "2026-11-04T12:00:00.0000000",
                "2026-11-04T12:01:00",
                "2026-11-04T12:01:00",
                "2026-11-04T13:00:00.0000000",
            ],
            "exposure_end_time": [
                "2026-11-04T12:00:10.0000000",
                "2026-11-04T12:00:10.0000000",
                "2026-11-04T12:01:10.5000000",
                "2026-11-04T12:01:10.5000000",
                "2026-11-04T13:01:00.0000000",
            ],
        }
    )


def test_from_mast_table():
    """Test that we can build a RomanObsTable from MAST metadata."""
    table = make_mast_table()
    original = table.copy()
    with pytest.warns(UserWarning, match="1 rows that are not imaging exposures"):
        obstable = RomanObsTable.from_mast_table(table)
    pd.testing.assert_frame_equal(table, original)

    assert len(obstable) == 4
    assert obstable.uses_footprint()
    assert obstable.radius < 0.1
    np.testing.assert_allclose(obstable["ra"], [250.4, 250.6, 250.4, 250.6])
    np.testing.assert_allclose(obstable["dec"], [36.3, 36.4, 36.3, 36.4])
    np.testing.assert_allclose(obstable["rotation"], [178.5, 178.6, 178.5, 178.6])
    np.testing.assert_allclose(obstable["PA"], 238.9)
    np.testing.assert_allclose(obstable["exptime"], 66.4)
    assert list(obstable["filter"]) == ["F146"] * 4
    assert list(obstable["detector"]) == ["WFI01", "WFI02", "WFI01", "WFI02"]
    assert list(obstable["EXPOSURE"]) == [1, 1, 2, 2]
    assert list(obstable["visit_id"]) == ["0105502001001001001"] * 4
    assert list(obstable["pointing"]) == ["measured"] * 4
    for col, value in [
        ("PROGRAM", 1055),
        ("PLAN", 2),
        ("PASS", 1),
        ("SEGMENT", 1),
        ("OBSERVATION", 1),
        ("VISIT", 1),
    ]:
        assert list(obstable[col]) == [value] * 4

    # The time is the middle of the exposure (in MJD). 2026-11-04 is MJD 61348.
    seconds = np.array([5.0, 5.0, 65.25, 65.25])
    np.testing.assert_allclose(obstable["mjd_start"], 61348.5 + np.array([0.0, 0.0, 60.0, 60.0]) / 86400.0)
    np.testing.assert_allclose(obstable["time"], 61348.5 + seconds / 86400.0, rtol=0.0, atol=1e-8)
    assert 0 in obstable.range_search(250.4, 36.3)

    # We can use a different column for the time.
    colmap = {**RomanObsTable._default_colnames, "time": "mjd_start"}
    with pytest.warns(UserWarning, match="not imaging exposures"):
        obstable = RomanObsTable.from_mast_table(table, colmap=colmap)
    np.testing.assert_allclose(obstable["time"], obstable["mjd_start"])


def test_from_mast_table_invalid_rows():
    """Test how we handle MAST rows that are incomplete, duplicated, or only have planned pointings."""
    table = make_mast_table().iloc[:4].copy()

    planned = table.copy()
    planned.loc[1, "pointing_engineering_source"] = "PLANNED"
    with pytest.warns(UserWarning, match="1 of 4 rows only have a planned pointing"):
        obstable = RomanObsTable.from_mast_table(planned)
    assert len(obstable) == 4
    assert list(obstable["pointing"]) == ["measured", "planned", "measured", "measured"]

    incomplete = table.copy()
    incomplete.loc[2, "v3yangle"] = np.nan
    with pytest.warns(UserWarning, match="Dropping 1 rows without a rotation"):
        obstable = RomanObsTable.from_mast_table(incomplete)
    assert len(obstable) == 3

    # ObsTable itself drops the rows without a time.
    no_time = table.copy()
    no_time.loc[3, "exposure_end_time"] = None
    with pytest.warns(UserWarning, match="NaN values in required column 'time'"):
        obstable = RomanObsTable.from_mast_table(no_time)
    assert len(obstable) == 3

    with pytest.raises(ValueError, match="more than one row for the same detector"):
        RomanObsTable.from_mast_table(pd.concat([table, table.iloc[[0]]], ignore_index=True))
    with pytest.raises(KeyError, match="roll_ref"):
        RomanObsTable.from_mast_table(table.drop(columns="roll_ref"))
    with pytest.raises(ValueError, match="No imaging exposures"), pytest.warns(UserWarning):
        RomanObsTable.from_mast_table(make_mast_table().iloc[[4]])


def test_mast_time_criterion():
    """Test the MAST search criteria for the date limits."""
    assert _mast_time_criterion() is None
    assert _mast_time_criterion("2026-11-04", "2026-11-05") == (
        "2026-11-04T00:00:00..2026-11-05T23:59:59.999999"
    )
    assert _mast_time_criterion(start_date=datetime.date(2026, 11, 4)) == ">=2026-11-04T00:00:00"
    assert _mast_time_criterion(end_date="2026-11-04") == "<=2026-11-04T23:59:59.999999"
    assert _mast_time_criterion("2026-11-04", "2026-11-04") == (
        "2026-11-04T00:00:00..2026-11-04T23:59:59.999999"
    )

    with pytest.raises(ValueError, match="after end_date"):
        _mast_time_criterion("2026-11-05", "2026-11-04")
    for bad_date in ["2026-11-04T12:00", "2026-11-4", "20261104", "2026-02-30", "Nov 4 2026"]:
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            _mast_time_criterion(start_date=bad_date)
    for bad_date in [61348.0, 61348, datetime.datetime(2026, 11, 4), pd.Timestamp("2026-11-04")]:
        with pytest.raises(TypeError):
            _mast_time_criterion(end_date=bad_date)


class FakeMastMissions:
    """A stand-in for astroquery's MastMissions that returns rows from a given table.

    Parameters
    ----------
    table : pandas.core.frame.DataFrame
        The rows to return.
    total : int, optional
        The number of rows to report for a count query. Defaults to the length of the table.
    """

    def __init__(self, table, total=None):
        self.table = table
        self.calls = []
        self.total = len(table) if total is None else total

    def __call__(self, mission):
        """Mimic the MastMissions constructor."""
        assert mission == "roman_wfi"
        return self

    def query_criteria(
        self, count_only=False, select_cols=None, limit=None, offset=0, sort_by=None, **criteria
    ):
        """Mimic MastMissions.query_criteria."""
        self.calls.append({"count_only": count_only, "limit": limit, "offset": offset, **criteria})
        if count_only:
            return self.total
        return Table.from_pandas(self.table[select_cols].iloc[offset : offset + limit])


@pytest.fixture
def fake_mast(monkeypatch):
    """Replace MastMissions with a FakeMastMissions that returns the rows of a given table."""
    import astroquery.mast.missions

    def _make(table, total=None):
        fake = FakeMastMissions(table, total=total)
        monkeypatch.setattr(astroquery.mast.missions, "MastMissions", fake)
        return fake

    return _make


def test_query_mast_table(fake_mast):
    """Test that we query MAST repeatedly and combine the results."""
    table = make_mast_table()
    fake = fake_mast(table)
    metadata = RomanObsTable.query_mast_table(
        program_ids=1055,
        start_date="2026-11-04",
        end_date="2026-11-05",
        query_limit=2,
    )
    assert len(metadata) == 5
    assert list(metadata["fileSetName"]) == list(table["fileSetName"])
    np.testing.assert_allclose(metadata["roll_ref"], table["roll_ref"])
    np.testing.assert_allclose(metadata["v3yangle"], table["v3yangle"])

    # One count query, then three queries of (at most) two rows.
    assert [call["offset"] for call in fake.calls] == [0, 0, 2, 4]
    assert fake.calls[0]["count_only"]
    for call in fake.calls:
        assert call["program"] == 1055
        assert call["dataset_category"] == "detector"
        assert call["exposure_start_time"] == "2026-11-04T00:00:00..2026-11-05T23:59:59.999999"

    # Without dates, we do not limit the exposure times.
    fake = fake_mast(table)
    RomanObsTable.query_mast_table(program_ids=1055)
    assert "exposure_start_time" not in fake.calls[0]

    # Several programs are queried together, without duplicates. One program in a list
    # is queried as a single number.
    fake = fake_mast(table)
    RomanObsTable.query_mast_table(program_ids=[1055, np.int64(1084), 1055])
    assert all(call["program"] == [1055, 1084] for call in fake.calls)
    fake = fake_mast(table)
    RomanObsTable.query_mast_table(program_ids=(1055,))
    assert all(call["program"] == 1055 for call in fake.calls)


def test_query_mast_table_errors(fake_mast):
    """Test that we raise errors for invalid queries and incomplete results."""
    table = make_mast_table()
    fake_mast(table.iloc[:0])
    with pytest.raises(ValueError, match="no Roman WFI detector data"):
        RomanObsTable.query_mast_table(program_ids=1055)

    fake_mast(table, total=7)
    with pytest.raises(RuntimeError, match="Expected 7 unique datasets"):
        RomanObsTable.query_mast_table(program_ids=1055)

    fake_mast(pd.concat([table, table.iloc[[0]]], ignore_index=True))
    with pytest.raises(RuntimeError, match="unique"):
        RomanObsTable.query_mast_table(program_ids=1055)

    fake = fake_mast(table)
    with pytest.raises(TypeError):
        RomanObsTable.query_mast_table(1055)
    for bad in ["1055", 1055.0, True, [1055, "1084"], [1055, True], {1055}]:
        with pytest.raises(TypeError, match="program_ids"):
            RomanObsTable.query_mast_table(program_ids=bad)
    with pytest.raises(ValueError, match="at least one program"):
        RomanObsTable.query_mast_table(program_ids=[])
    with pytest.raises(ValueError, match="query_limit"):
        RomanObsTable.query_mast_table(program_ids=1055, query_limit=0)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        RomanObsTable.query_mast_table(program_ids=1055, start_date="2026-11-04T12:00")
    assert fake.calls == []


def test_from_mast_query(fake_mast):
    """Test that we can query MAST and build a RomanObsTable in one call."""
    fake = fake_mast(make_mast_table())
    with pytest.warns(UserWarning, match="not imaging exposures"):
        obstable = RomanObsTable.from_mast_query(
            program_ids=1055,
            start_date=datetime.date(2026, 11, 4),
            end_date=datetime.date(2026, 11, 4),
            radius=0.2,
        )
    assert len(obstable) == 4
    assert obstable.radius == 0.2
    assert fake.calls[0]["exposure_start_time"] == "2026-11-04T00:00:00..2026-11-04T23:59:59.999999"

    with pytest.raises(TypeError):
        RomanObsTable.from_mast_query(1055)


def test_roman_obstable_rebuild(tmp_path):
    """Test that a RomanObsTable can be saved and reloaded, and resampled to new times."""
    with pytest.warns(UserWarning, match="not imaging exposures"):
        obstable = RomanObsTable.from_mast_table(make_mast_table())
    cols = ["ra", "dec", "filter", "time", "exptime", "zp", "N_Eff_Pix", "zodi_countrate_min"]

    filename = tmp_path / "roman.parquet"
    obstable.write_parquet(filename)
    loaded = RomanObsTable.from_parquet(filename)
    assert isinstance(loaded, RomanObsTable)
    pd.testing.assert_frame_equal(loaded._table[cols], obstable._table[cols], check_categorical=False)

    # The noise values are recomputed for the new filter when resampling.
    resampled = obstable.make_resampled_table(np.array([61400.0, 61401.0]), filter="F062", seed=1)
    assert isinstance(resampled, RomanObsTable)
    np.testing.assert_allclose(resampled["time"], [61400.0, 61401.0])
    assert list(resampled["filter"]) == ["F062", "F062"]
    assert np.all(resampled["zp"] != obstable["zp"].iloc[0])
    assert np.all(resampled["N_Eff_Pix"] < obstable["N_Eff_Pix"].iloc[0])


def test_roman_obstable_columns():
    """Test that the input table is unchanged and that we can use other column names."""
    table = make_random_apt_table()
    table["mjd_start"] = 61400.0
    original = table.copy()
    obstable = RomanObsTable(table)
    pd.testing.assert_frame_equal(table, original)
    assert obstable["SURVEY_COMPONENT"].iloc[0] == "PC"

    renamed = table.rename(columns={"BANDPASS": "band"}).drop(columns="PASS")
    colmap = {**RomanObsTable._default_colnames, "filter": "band"}
    other = RomanObsTable(renamed, colmap=colmap)
    np.testing.assert_allclose(other["zp"], obstable["zp"])
    np.testing.assert_allclose(other["N_Eff_Pix"], obstable["N_Eff_Pix"])
    assert other["SURVEY_COMPONENT"].iloc[0] == "NA"

    with pytest.raises(ValueError, match="filter 'F999'"):
        RomanObsTable(table.assign(BANDPASS="F999"))


def make_hltds_apt_table():
    """Make an APT table without times that covers each HLTDS survey component in the
    north and south fields: PC passes 1 and 2, EC1 pass 17, CC pass 23, and EC2 passes 31 and 32.
    """
    passes = [1, 2, 17, 23, 31, 32]
    table = pd.concat([make_random_apt_table()] * (2 * len(passes)), ignore_index=True)
    table["PASS"] = passes + passes
    table["DEC"] = [10.0] * len(passes) + [-10.0] * len(passes)
    return table


def test_roman_obstable_hltds_times():
    """Test that we assign the HLTDS times if the table does not have times."""
    with pytest.warns(UserWarning, match="estimated from the HLTDS survey design"):
        obstable = RomanObsTable(make_hltds_apt_table())

    # Each component starts after the previous one: its number of passes times its cadence,
    # plus a delay of 100 days. The south field is 0.5 days after the north field.
    pc, ec1, cc, ec2 = 61406.0, 61406.0 + 2 * 20 + 100, 61546.0 + 120 + 100, 61766.0 + 5 + 100
    expected = [pc, pc + 20.0, ec1, cc, ec2, ec2 + 120.0]
    np.testing.assert_allclose(obstable["time"], expected + [t + 0.5 for t in expected])
    assert list(obstable["SURVEY_COMPONENT"][:6]) == ["PC", "PC", "EC1", "CC", "EC2", "EC2"]

    # A second table does not reuse the start times of the first table.
    later = RomanObsTable(make_hltds_apt_table(), survey_start_time=62000.0)
    np.testing.assert_allclose(later["time"], obstable["time"] + 594.0)
    assert RomanObsTable._additional_survey_values["component_start_time"] == {}

    # We can change the survey values and update the times.
    obstable.infer_component_start_time(field_time_offset=[0.0, 1.0])
    obstable.update_time()
    np.testing.assert_allclose(obstable["time"], expected + [t + 1.0 for t in expected])

    # We can give the start times of each component.
    start_times = {"PC": 0.0, "EC1": 100.0, "CC": 200.0, "EC2": 300.0}
    given = RomanObsTable(
        make_hltds_apt_table(),
        component_start_time={"North": start_times, "South": start_times},
    )
    np.testing.assert_allclose(given["time"][:6], [0.0, 20.0, 100.0, 200.0, 300.0, 420.0])
