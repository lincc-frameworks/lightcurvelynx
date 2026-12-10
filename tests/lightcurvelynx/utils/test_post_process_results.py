import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from nested_pandas import NestedFrame

from lightcurvelynx.astro_utils.mag_flux import flux2mag
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.obstable.fake_obs_table import FakeObsTable
from lightcurvelynx.utils.post_process_results import (
    augment_single_lightcurve,
    concat_results,
    lightcurve_compute_mag,
    lightcurve_compute_snr,
    load_results_from_files,
    results_append_obstable_data,
    results_append_param_as_col,
    results_augment_lightcurves,
    results_drop_empty,
    results_use_full_filter_names,
)


def test_concat_results():
    """Test the concat_results function."""
    # Create two NestedFrames to concatenate.
    outer_dict_1 = {
        "id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, 0.0, 10.0],
        "nobs": [3, 2, 1],
        "z": [0.1, 0.2, 0.3],
    }
    inner_dict_1 = {
        "mjd": [59000, 59001, 59002, 59000, 59001, 59000],
        "flux": [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
        "fluxerr": [1.0, 1.0, 1.0, 1.5, 1.5, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_inds_1 = [0, 0, 0, 1, 1, 2]
    res1 = NestedFrame(data=outer_dict_1, index=[0, 1, 2])
    nested_1 = pd.DataFrame(data=inner_dict_1, index=nested_inds_1)
    res1 = res1.join_nested(nested_1, "lightcurve")

    outer_dict_2 = {
        "id": [3, 4],
        "ra": [40.0, 50.0],
        "dec": [-40.0, -50.0],
        "nobs": [1, 2],
        "z": [0.4, 0.5],
    }
    inner_dict_2 = {
        "mjd": [59000, 59001, 59001],
        "flux": [20.0, 22.0, 21.0],
        "fluxerr": [2.0, 2.0, 2.0],
        "filter": ["g", "r", "i"],
    }
    nested_inds_2 = [0, 1, 1]
    res2 = NestedFrame(data=outer_dict_2, index=[0, 1])
    nested_2 = pd.DataFrame(data=inner_dict_2, index=nested_inds_2)
    res2 = res2.join_nested(nested_2, "lightcurve")

    # Concatenate the results.
    results = concat_results([res1, res2])
    assert len(results) == 5
    assert results.columns.tolist() == ["id", "ra", "dec", "nobs", "z", "lightcurve"]

    # Check the outer columns.
    assert results["id"].tolist() == [0, 1, 2, 3, 4]
    assert np.array_equal(results["ra"], [10.0, 20.0, 30.0, 40.0, 50.0])
    assert np.array_equal(results["dec"], [-10.0, 0.0, 10.0, -40.0, -50.0])
    assert np.array_equal(results["z"], [0.1, 0.2, 0.3, 0.4, 0.5])

    # Check one of the inner columns.
    assert results["lightcurve"].nest.columns == ["mjd", "flux", "fluxerr", "filter"]
    assert np.allclose(results["lightcurve"][0]["flux"], [10.0, 12.0, 11.0])
    assert np.allclose(results["lightcurve"][1]["flux"], [15.0, 14.0])
    assert np.allclose(results["lightcurve"][2]["flux"], [13.0])
    assert np.allclose(results["lightcurve"][3]["flux"], [20.0])
    assert np.allclose(results["lightcurve"][4]["flux"], [22.0, 21.0])


def test_concat_results_with_empty_lightcurves():
    """Test that concat_results keeps the nested column when one batch has no observations."""
    # A batch where no object matched any observation. Building the nested frame from
    # empty lists (as the simulation does) gives every nested column a float dtype.
    outer_dict_1 = {"id": [0, 1], "ra": [10.0, 20.0], "nobs": [0, 0]}
    inner_dict_1 = {"mjd": [], "flux": [], "filter": [], "obs_idx": []}
    res1 = NestedFrame(data=outer_dict_1, index=[0, 1])
    res1 = res1.join_nested(pd.DataFrame(data=inner_dict_1, index=[]), "lightcurve")

    outer_dict_2 = {"id": [0], "ra": [30.0], "nobs": [2]}
    inner_dict_2 = {"mjd": [59000.0, 59001.0], "flux": [20.0, 22.0], "filter": ["g", "r"], "obs_idx": [4, 7]}
    res2 = NestedFrame(data=outer_dict_2, index=[0])
    res2 = res2.join_nested(pd.DataFrame(data=inner_dict_2, index=[0, 0]), "lightcurve")

    results = concat_results([res1, res2])
    assert len(results) == 3
    assert results.columns.tolist() == ["id", "ra", "nobs", "lightcurve"]
    assert results["id"].tolist() == [0, 1, 2]
    assert results.nested_columns == ["lightcurve"]
    assert results["lightcurve"].dtype == res2["lightcurve"].dtype
    assert results["lightcurve.filter"].tolist() == ["g", "r"]
    assert results["lightcurve.obs_idx"].tolist() == [4, 7]
    assert np.allclose(results["lightcurve.flux"], [20.0, 22.0])


def test_concat_results_all_empty_lightcurves():
    """Test that concat_results leaves the nested column as is when no batch has observations."""
    inner_dict = {"mjd": [], "flux": [], "filter": []}
    res1 = NestedFrame(data={"id": [0, 1], "nobs": [0, 0]}, index=[0, 1])
    res1 = res1.join_nested(pd.DataFrame(data=inner_dict, index=[]), "lightcurve")
    res2 = NestedFrame(data={"id": [0], "nobs": [0]}, index=[0])
    res2 = res2.join_nested(pd.DataFrame(data=inner_dict, index=[]), "lightcurve")

    results = concat_results([res1, res2])
    assert len(results) == 3
    assert results["id"].tolist() == [0, 1, 2]
    assert results.nested_columns == ["lightcurve"]
    assert results["lightcurve"].dtype == res1["lightcurve"].dtype
    assert results["lightcurve"].nest.flat_length == 0


def test_concat_results_empty():
    """Test the concat_results function on an empty list."""
    with pytest.raises(
        ValueError,
        match="The results need to be provided in a non-empty list.",
    ):
        concat_results([])

    with pytest.raises(
        ValueError,
        match="The results need to be provided in a non-empty list.",
    ):
        concat_results("direct_path")


def test_concat_results_single():
    """Test the concat_results function on list with one element."""
    # Create one NestedFrame to test single element concatenation.
    outer_dict_1 = {
        "id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, 0.0, 10.0],
        "nobs": [3, 2, 1],
        "z": [0.1, 0.2, 0.3],
    }
    inner_dict_1 = {
        "mjd": [59000, 59001, 59002, 59000, 59001, 59000],
        "flux": [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
        "fluxerr": [1.0, 1.0, 1.0, 1.5, 1.5, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_inds_1 = [0, 0, 0, 1, 1, 2]
    res1 = NestedFrame(data=outer_dict_1, index=[0, 1, 2])
    nested_1 = pd.DataFrame(data=inner_dict_1, index=nested_inds_1)
    res1 = res1.join_nested(nested_1, "lightcurve")

    # Concatenate the results.
    results = concat_results([res1])
    assert len(results) == 3
    assert results.columns.tolist() == ["id", "ra", "dec", "nobs", "z", "lightcurve"]


def test_load_results_from_files():
    """Test that we can load >=1 result from files."""
    # Create two NestedFrames to concatenate.
    outer_dict_1 = {
        "id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, 0.0, 10.0],
        "nobs": [3, 2, 1],
        "z": [0.1, 0.2, 0.3],
    }
    inner_dict_1 = {
        "mjd": [59000, 59001, 59002, 59000, 59001, 59000],
        "flux": [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
        "fluxerr": [1.0, 1.0, 1.0, 1.5, 1.5, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_inds_1 = [0, 0, 0, 1, 1, 2]
    res1 = NestedFrame(data=outer_dict_1, index=[0, 1, 2])
    nested_1 = pd.DataFrame(data=inner_dict_1, index=nested_inds_1)
    res1 = res1.join_nested(nested_1, "lightcurve")

    outer_dict_2 = {
        "id": [3, 4],
        "ra": [40.0, 50.0],
        "dec": [-40.0, -50.0],
        "nobs": [1, 2],
        "z": [0.4, 0.5],
    }
    inner_dict_2 = {
        "mjd": [59000, 59001, 59001],
        "flux": [20.0, 22.0, 21.0],
        "fluxerr": [2.0, 2.0, 2.0],
        "filter": ["g", "r", "i"],
    }
    nested_inds_2 = [0, 1, 1]
    res2 = NestedFrame(data=outer_dict_2, index=[0, 1])
    nested_2 = pd.DataFrame(data=inner_dict_2, index=nested_inds_2)
    res2 = res2.join_nested(nested_2, "lightcurve")

    expected_cols = set(["id", "ra", "dec", "nobs", "z", "lightcurve"])

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path1 = Path(tmpdir) / "res1.parquet"
        res1.to_parquet(file_path1)

        file_path2 = Path(tmpdir) / "res2.parquet"
        res2.to_parquet(file_path2)

        # We can load a single file.
        results = load_results_from_files(file_path1)
        assert len(results) == 3
        assert expected_cols.issubset(set(results.columns.tolist()))

        # Load the combined results from both files.
        results = load_results_from_files([file_path1, file_path2])
        assert len(results) == 5
        assert expected_cols.issubset(set(results.columns.tolist()))

        # Check the outer columns.
        assert results["id"].tolist() == [0, 1, 2, 3, 4]
        assert np.array_equal(results["ra"], [10.0, 20.0, 30.0, 40.0, 50.0])
        assert np.array_equal(results["dec"], [-10.0, 0.0, 10.0, -40.0, -50.0])
        assert np.array_equal(results["z"], [0.1, 0.2, 0.3, 0.4, 0.5])

        # Check one of the inner columns.
        assert results["lightcurve"].nest.columns == ["mjd", "flux", "fluxerr", "filter"]
        assert np.allclose(results["lightcurve"][0]["flux"], [10.0, 12.0, 11.0])
        assert np.allclose(results["lightcurve"][1]["flux"], [15.0, 14.0])
        assert np.allclose(results["lightcurve"][2]["flux"], [13.0])
        assert np.allclose(results["lightcurve"][3]["flux"], [20.0])
        assert np.allclose(results["lightcurve"][4]["flux"], [22.0, 21.0])


def test_results_append_param_as_col():
    """Test the results_append_param_as_col function."""
    # Create two NestedFrames to concatenate.
    outer_dict = {
        "id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, 0.0, 10.0],
        "nobs": [3, 2, 1],
        "z": [0.1, 0.2, 0.3],
        "params": [
            {"salt2.c": 0.1, "salt2.x1": 0.5},
            {"salt2.c": 0.2, "salt2.x1": 0.6},
            {"salt2.c": 0.3, "salt2.x1": 0.7},
        ],
    }
    inner_dict = {
        "mjd": [59000, 59001, 59002, 59000, 59001, 59000],
        "flux": [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
        "fluxerr": [1.0, 1.0, 1.0, 1.5, 1.5, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_inds = [0, 0, 0, 1, 1, 2]
    res1 = NestedFrame(data=outer_dict, index=[0, 1, 2])
    nested = pd.DataFrame(data=inner_dict, index=nested_inds)
    res1 = res1.join_nested(nested, "lightcurve")

    assert "salt2_c" not in res1.columns
    assert "salt2_x1" not in res1.columns

    res1 = results_append_param_as_col(res1, "salt2.c")
    assert "salt2_c" in res1.columns
    assert np.array_equal(res1["salt2_c"], [0.1, 0.2, 0.3])
    assert "salt2_x1" not in res1.columns

    # We warn if we are overwriting an existing column.
    with pytest.warns(UserWarning):
        res1 = results_append_param_as_col(res1, "salt2.c")


def test_results_append_obstable_data():
    """Test the results_append_param_as_col function."""
    # Create two NestedFrames to concatenate.
    outer_dict = {
        "id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, 0.0, 10.0],
        "nobs": [3, 2, 1],
        "z": [0.1, 0.2, 0.3],
        "params": [
            {"salt2.c": 0.1, "salt2.x1": 0.5},
            {"salt2.c": 0.2, "salt2.x1": 0.6},
            {"salt2.c": 0.3, "salt2.x1": 0.7},
        ],
    }
    inner_dict = {
        "mjd": [59000, 59001, 59002, 59000, 59001.5, 59003],
        "flux": [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
        "fluxerr": [1.0, 1.0, 1.0, 1.5, 1.5, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
        "survey_idx": [0, 0, 0, 1, 0, 1],
        "obs_idx": [0, 1, 3, 0, 2, 3],
    }
    nested_inds = [0, 0, 0, 1, 1, 2]
    res1 = NestedFrame(data=outer_dict, index=[0, 1, 2])
    nested = pd.DataFrame(data=inner_dict, index=nested_inds)
    res1 = res1.join_nested(nested, "lightcurve")
    assert "test_col" not in res1.columns
    assert "test_col" not in res1["lightcurve"].nest.columns

    # Create two FakeObsTable instances with a test column to add.
    bandflux_error = {"g": 26.0, "r": 27.0, "i": 28.0}
    ops_data_1 = {
        "time": np.array([59000.0, 59001.0, 59001.5, 59002.0, 59003.0]),
        "ra": np.array([10.0, 10.0, 20.0, 10.0, 10.0]),
        "dec": np.array([-10.0, -10.0, 0.0, -10.0, -10.0]),
        "filter": np.array(["g", "r", "g", "i", "g"]),
        "test_col": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
    }
    ops_table_1 = FakeObsTable(
        pd.DataFrame(ops_data_1),
        bandflux_error=bandflux_error,
        fwhm_px=2.0,
        sky_bg_electrons=100.0,
    )

    ops_data_2 = {
        "time": np.array([59000.0, 59001.0, 59002.0, 59003.0]),
        "ra": np.array([20.0, 20.0, 30.0, 30.0]),
        "dec": np.array([0.0, 0.0, 0.0, 10.0]),
        "filter": np.array(["r", "g", "r", "i"]),
        "test_col": np.array([11.0, 12.0, 13.0, 14.0]),
    }
    ops_table_2 = FakeObsTable(
        pd.DataFrame(ops_data_2),
        bandflux_error=bandflux_error,
        fwhm_px=2.0,
        sky_bg_electrons=100.0,
    )

    res1 = results_append_obstable_data(res1, "test_col", [ops_table_1, ops_table_2])
    assert "test_col" in res1["lightcurve"].nest.columns
    assert np.array_equal(res1["lightcurve.test_col"][0], [1.0, 2.0, 4.0])
    assert np.array_equal(res1["lightcurve.test_col"][1], [11.0, 3.0])
    assert np.array_equal([res1["lightcurve.test_col"][2]], [14.0])


def _allclose(a, b, rtol=1e-05, atol=1e-08):
    """Helper function to compare two arrays, treating NaNs and Nones as equal.

    Parameters
    ----------
    a : array-like
        First array to compare.
    b : array-like
        Second array to compare.
    rtol : float, optional
        Relative tolerance. Default is 1e-5.
    atol : float, optional
        Absolute tolerance. Default is 1e-8.
    """
    a = np.ma.asarray(a)
    b = np.ma.asarray(b)

    # Check whether the same entries are None.
    a_valid = (a is not None) & (a is not np.ma.masked)
    b_valid = (b is not None) & (b is not np.ma.masked)
    if not np.array_equal(a_valid, b_valid):
        return False

    a_float = a[a_valid].astype(float)
    b_float = b[b_valid].astype(float)
    return np.allclose(a_float, b_float, rtol=rtol, atol=atol, equal_nan=True)


def test_results_drop_empty():
    """Test the results_drop_empty function."""
    # Create a NestedFrame with some empty lightcurves.
    source_data = {
        "object_id": [0, 1, 2, 3, 4],
        "ra": [10.0, 20.0, 30.0, 40.0, 50.0],
        "dec": [-10.0, -20.0, -30.0, -40.0, -50.0],
        "nobs": [3, 0, 1, 2, 0],
        "z": [0.1, 0.2, 0.3, 0.4, 0.5],
    }
    results = NestedFrame(data=source_data, index=[0, 1, 2, 3, 4])

    # Create a nested DataFrame with lightcurves, some of which are empty.
    nested_data = {
        "mjd": [59000, 59001, 59002, 59003, 59004, 59005],
        "flux": [10.0, 12.0, 11.0, 20.0, 22.0, 30.0],
        "fluxerr": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[0, 0, 0, 2, 3, 3])

    # Add the nested DataFrame to the results.
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 5
    assert results["object_id"].tolist() == [0, 1, 2, 3, 4]

    # Apply the drop_empty function.
    filtered_results = results_drop_empty(results)
    assert len(filtered_results) == 3
    assert filtered_results["object_id"].tolist() == [0, 2, 3]

    # Check that we have the correct light curves. Since we reset the indices,
    # we need to check using the new indices (old index is preserved in the
    # object_id column).
    assert len(filtered_results["lightcurve"][0]) == 3
    assert np.allclose(filtered_results["lightcurve"][0]["flux"], [10.0, 12.0, 11.0])
    assert len(filtered_results["lightcurve"][1]) == 1
    assert np.allclose(filtered_results["lightcurve"][1]["flux"], [20.0])
    assert len(filtered_results["lightcurve"][2]) == 2
    assert np.allclose(filtered_results["lightcurve"][2]["flux"], [22.0, 30.0])

    # Try a nested frame with only spectra (no light curves).
    results2 = NestedFrame(data=source_data, index=[0, 1, 2, 3, 4])
    spectra_frame = pd.DataFrame(
        data={"mjd": [59000, 59001, 59001, 59002, 59005]},
        index=[0, 0, 2, 2, 4],
    )
    results2 = results2.join_nested(spectra_frame, "spectra")
    assert len(results2) == 5
    assert results2["object_id"].tolist() == [0, 1, 2, 3, 4]

    # Apply the drop_empty function to the spectra only results.
    filtered_results2 = results_drop_empty(results2)
    assert len(filtered_results2) == 3
    assert filtered_results2["object_id"].tolist() == [0, 2, 4]

    # Try a nested frame with both lightcurves (rows 0, 2, and 3) and
    # spectra (rows 0, 2, and 4).
    results3 = NestedFrame(data=source_data, index=[0, 1, 2, 3, 4])
    results3 = results3.join_nested(nested_frame, "lightcurve")
    results3 = results3.join_nested(spectra_frame, "spectra")
    assert len(results3) == 5
    assert results3["object_id"].tolist() == [0, 1, 2, 3, 4]

    # Apply the drop_empty function to the spectra + light curve results.
    filtered_results3 = results_drop_empty(results3)
    assert len(filtered_results3) == 4
    assert filtered_results3["object_id"].tolist() == [0, 2, 3, 4]


def test_lightcurve_compute_snr():
    """Test the lightcurve_compute_snr function."""
    flux = [10.0, 12.0, 0.1, 0.2, 5.0, 6.0, -1.0, 1.0, 10.0]
    fluxerr = [1.0, 1.0, 1.0, 20.0, 2.0, 1.0, 1.0, -1.0, 0.0]
    snr = lightcurve_compute_snr(flux, fluxerr)
    assert _allclose(snr, [10.0, 12.0, 0.1, 0.01, 2.5, 6.0, None, None, None])


def test_lightcurve_compute_mag():
    """Test the lightcurve_compute_mag function."""
    flux = [10.0, 12.0, 0.1, 0.2, 5.0, 6.0, -1.0, 0.0]
    fluxerr = [1.0, 1.0, 1.0, 20.0, 2.0, 1.0, 1.0, 10.0]
    mag, magerr = lightcurve_compute_mag(flux, fluxerr)
    assert _allclose(mag, [flux2mag(f) for f in flux[:-2]] + [None, None])
    assert _allclose(
        magerr,
        [(2.5 / np.log(10)) * (f_err / f_val) for f_val, f_err in zip(flux[:-2], fluxerr[:-2], strict=False)]
        + [None, None],
    )


def test_results_augment_lightcurves():
    """Test the results_augment_lightcurves function."""
    # Create a NestedFrame with some empty lightcurves.
    source_data = {
        "object_id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, -20.0, -30.0],
        "nobs": [3, 0, 1],
        "z": [0.1, 0.2, 0.3],
    }
    results = NestedFrame(data=source_data, index=[0, 1, 2])

    with pytest.raises(ValueError):
        # Ensure that the function raises an error if 'lightcurve' is not present.
        results_augment_lightcurves(results, min_snr=5)

    # Create a nested DataFrame with lightcurves, some of which are empty.
    nested_data = {
        "mjd": [59000, 59001, 59002, 59003, 59004, 59005],
        "flux": [10.0, 12.0, 0.1, 0.2, 5.0, 6.0],
        "fluxerr": [1.0, 1.0, 1.0, 20.0, 2.0, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[0, 0, 1, 1, 2, 2])

    # Add the nested DataFrame to the results.
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 3
    assert "snr" not in results["lightcurve"].nest.columns
    assert "detection" not in results["lightcurve"].nest.columns
    assert "mag" not in results["lightcurve"].nest.columns
    assert "magerr" not in results["lightcurve"].nest.columns
    assert results["object_id"].tolist() == [0, 1, 2]

    # Augmenting the lightcurves should add the new columns. The results object is modified in place,
    # but check that it also returns a reference for chaining.
    res2 = results_augment_lightcurves(results, min_snr=5)
    assert res2 is results
    assert len(results) == 3

    # Check the SNR and detection markings.
    assert "snr" in results["lightcurve"].nest.columns
    assert _allclose(results["lightcurve.snr"][0].to_numpy(), [10.0, 12.0])
    assert _allclose(results["lightcurve.snr"][1].to_numpy(), [0.1, 0.01])
    assert _allclose(results["lightcurve.snr"][2].to_numpy(), [2.5, 6.0])

    assert "detection" in results["lightcurve"].nest.columns
    assert results["lightcurve.detection"][0].tolist() == [True, True]
    assert results["lightcurve.detection"][1].tolist() == [False, False]
    assert results["lightcurve.detection"][2].tolist() == [False, True]

    # Check the AB magnitudes and magnitude errors.
    assert "mag" in results["lightcurve"].nest.columns
    assert _allclose(results["lightcurve.mag"][0].to_numpy(), [flux2mag(10.0), flux2mag(12.0)])
    assert _allclose(results["lightcurve.mag"][1].to_numpy(), [flux2mag(0.1), flux2mag(0.2)])
    assert _allclose(results["lightcurve.mag"][2].to_numpy(), [flux2mag(5.0), flux2mag(6.0)])

    assert "magerr" in results["lightcurve"].nest.columns
    for i in range(3):
        assert _allclose(
            results["lightcurve.magerr"][i].to_numpy(),
            (2.5 / np.log(10)) * 1.0 / results["lightcurve.snr"][i].to_numpy(),
        )

    # Without providing a t0, we do not compute relative time.
    assert "time_rel" not in results["lightcurve"].nest.columns

    # If we provide an array with None, we do not compute relative time.
    results["t0"] = np.array([None, None, None])
    results_augment_lightcurves(results, min_snr=5)
    assert "time_rel" not in results["lightcurve"].nest.columns

    # Try with a valid array of t0.
    results["t0"] = np.array([59000, 59001, 59002])
    results_augment_lightcurves(results, min_snr=5)
    assert "time_rel" in results["lightcurve"].nest.columns
    assert _allclose(results["lightcurve.time_rel"][0].to_numpy(), [0, 1])
    assert _allclose(results["lightcurve.time_rel"][1].to_numpy(), [1, 2])
    assert _allclose(results["lightcurve.time_rel"][2].to_numpy(), [2, 3])

    # Test that we can still write out a file.
    with tempfile.TemporaryDirectory() as tmpdir:
        filename = Path(tmpdir) / "test_results_augment_lightcurves.parquet"
        assert not filename.exists()

        results.to_parquet(filename)
        assert filename.exists()


def test_results_augment_lightcurves_invalid():
    """Test the results_augment_lightcurves function with invalid inputs."""
    # Create a NestedFrame with some empty lightcurves.
    source_data = {
        "object_id": [0, 1, 2],
        "ra": [10.0, 20.0, 30.0],
        "dec": [-10.0, -20.0, -30.0],
        "nobs": [3, 0, 1],
        "z": [0.1, 0.2, 0.3],
    }
    results = NestedFrame(data=source_data, index=[0, 1, 2])

    # Create a nested DataFrame with lightcurves, some of which have
    # negative flux/fluxerr.
    nested_data = {
        "mjd": [59000, 59001, 59002, 59003, 59004, 59005],
        "flux": [10.0, 12.0, 0.1, 0.2, 5.0, -6.0],
        "fluxerr": [1.0, 1.0, 1.0, -20.0, 2.0, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[0, 0, 1, 1, 2, 2])
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 3

    # Augmenting the lightcurves should add the new columns.
    results_augment_lightcurves(results, min_snr=5)

    # Check the SNR and detection markings.
    assert "snr" in results["lightcurve"].nest.columns
    assert _allclose(results["lightcurve.snr"][0].to_numpy(), [10.0, 12.0])
    assert _allclose(results["lightcurve.snr"][1].to_numpy(), [0.1, None])
    assert _allclose(results["lightcurve.snr"][2].to_numpy(), [2.5, None])

    assert "detection" in results["lightcurve"].nest.columns
    assert results["lightcurve.detection"][0].tolist() == [True, True]
    assert results["lightcurve.detection"][1].tolist() == [False, False]
    assert results["lightcurve.detection"][2].tolist() == [False, False]

    # Test that we can still write out a file.
    with tempfile.TemporaryDirectory() as tmpdir:
        filename = Path(tmpdir) / "test_results_augment_lightcurves.parquet"
        assert not filename.exists()

        results.to_parquet(filename)
        assert filename.exists()


def test_results_augment_lightcurves_empty():
    """Test the results_augment_lightcurves function with a completely empty frame."""
    # Create an empty NestedFrame.
    source_data = {
        "object_id": [],
        "ra": [],
        "dec": [],
        "nobs": [],
        "z": [],
    }
    results = NestedFrame(data=source_data, index=[])

    nested_data = {
        "mjd": [],
        "flux": [],
        "fluxerr": [],
        "filter": [],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[])
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 0

    # Augmenting the lightcurves should add the new columns.
    results_augment_lightcurves(results, min_snr=5)
    assert len(results) == 0
    assert "snr" in results["lightcurve"].nest.columns
    assert "detection" in results["lightcurve"].nest.columns
    assert "mag" in results["lightcurve"].nest.columns
    assert "magerr" in results["lightcurve"].nest.columns


def test_results_augment_lightcurves_single():
    """Test the results_augment_lightcurves function with a non-nested frame."""
    # Create a DataFrame with a lightcurve.
    source_data = {
        "mjd": [59000, 59001, 59002, 59003, 59004, 59005, 59006],
        "flux": [10.0, 12.0, 0.1, 0.2, 5.0, 6.0, -1.0],
    }
    results = pd.DataFrame(data=source_data)

    with pytest.raises(ValueError):
        # Ensure that the function raises an error if 'flux' or 'fluxerr' is not present.
        results_augment_lightcurves(results, min_snr=5)

    # Create a nested DataFrame with lightcurves, some of which are empty.
    results["fluxerr"] = [1.0, 1.0, 1.0, 20.0, 2.0, 1.0, 1.0]

    # Add the nested DataFrame to the results.
    assert "snr" not in results.columns
    assert "detection" not in results.columns
    assert "mag" not in results.columns
    assert "magerr" not in results.columns
    assert "time_rel" not in results.columns

    # Augmenting the lightcurves should add the new columns.
    augment_single_lightcurve(results, min_snr=5)

    # Check we have added the columns.
    assert "snr" in results.columns
    assert "detection" in results.columns
    assert "mag" in results.columns
    assert "magerr" in results.columns
    assert "time_rel" not in results.columns
    assert _allclose(results["snr"].to_numpy(), [10.0, 12.0, 0.1, 0.01, 2.5, 6.0, None])
    assert np.array_equal(results["detection"].to_numpy(), [True, True, False, False, False, True, False])
    assert _allclose(
        results["mag"].to_numpy(),
        [flux2mag(10.0), flux2mag(12.0), flux2mag(0.1), flux2mag(0.2), flux2mag(5.0), flux2mag(6.0), None],
    )
    assert _allclose(
        results["magerr"].to_numpy()[:6], (2.5 / np.log(10)) * (1.0 / results["snr"].to_numpy()[:6])
    )

    # Try with a t0.
    augment_single_lightcurve(results, min_snr=5, t0=59000)
    assert "time_rel" in results.columns
    assert _allclose(results["time_rel"].to_numpy(), [0, 1, 2, 3, 4, 5, 6])

    # We fail if the lightcurve doesn't have flux or fluxerr columns.
    results_invalid = results.drop(columns=["flux", "fluxerr"])
    with pytest.raises(ValueError):
        augment_single_lightcurve(results_invalid, min_snr=5)


def test_results_augment_lightcurves_single_empty():
    """Test the results_augment_lightcurves function with an empty non-nested frame."""
    # Create a DataFrame with a lightcurve.
    source_data = {
        "mjd": [],
        "flux": [],
        "fluxerr": [],
    }
    results = pd.DataFrame(data=source_data)

    # Augmenting the lightcurves should add the new columns.
    augment_single_lightcurve(results, min_snr=5)
    assert "snr" in results.columns
    assert "detection" in results.columns
    assert "mag" in results.columns
    assert "magerr" in results.columns


def test_results_augment_lightcurves_single_invalid():
    """Test the results_augment_lightcurves function with only invalid entries."""
    # Create a DataFrame with a lightcurve.
    source_data = {
        "mjd": [1.0, 2.0, 3.0],
        "flux": [-1.0, -1.0, 1.0],
        "fluxerr": [-1.0, 1.0, -1.0],
    }
    results = pd.DataFrame(data=source_data)

    # Augmenting the lightcurves should add the new columns.
    augment_single_lightcurve(results, min_snr=5)
    assert "snr" in results.columns
    assert "detection" in results.columns
    assert "mag" in results.columns
    assert "magerr" in results.columns


def test_results_augment_after_drop_empty():
    """Test that we can call results_augment_lightcurves after dropping rows with the
    results_drop_empty function.
    """
    # Create a NestedFrame with some empty lightcurves.
    source_data = {
        "object_id": [0, 1, 2, 3, 4],
        "ra": [10.0, 20.0, 30.0, 40.0, 50.0],
        "dec": [-10.0, -20.0, -30.0, -40.0, -50.0],
        "nobs": [3, 0, 1, 2, 0],
        "z": [0.1, 0.2, 0.3, 0.4, 0.5],
        "t0": [59000, 59001, 59002, 59003, 59004],
    }
    results = NestedFrame(data=source_data, index=[0, 1, 2, 3, 4])

    # Create a nested DataFrame with lightcurves, some of which are empty.
    nested_data = {
        "mjd": [59005, 59006, 59007, 59008, 59009, 59010],
        "flux": [10.0, 12.0, 11.0, 20.0, 22.0, 30.0],
        "fluxerr": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[0, 0, 0, 2, 3, 3])

    # Add the nested DataFrame to the results.
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 5
    assert results["object_id"].tolist() == [0, 1, 2, 3, 4]

    # Apply the drop_empty function.
    filtered_results = results_drop_empty(results)
    assert len(filtered_results) == 3
    assert filtered_results["object_id"].tolist() == [0, 2, 3]

    # Augment the light curves (with a t)
    augmented_results = results_augment_lightcurves(filtered_results, min_snr=0.0001)
    assert "time_rel" in augmented_results["lightcurve"].nest.columns
    assert np.allclose(
        augmented_results["lightcurve.time_rel"].tolist(),
        [5.0, 6.0, 7.0, 6.0, 6.0, 7.0],
    )


def test_augment_lightcurves_with_existing_detection_column():
    """Check that we have fixed the error from Issue 638. This failed before the fix."""
    # Create a results data frame with some invalid flux/fluxerr entries.
    data = {
        "id": [0, 1],
        "t0": [59000.0, 59001.0],
    }
    results = NestedFrame(data=data, index=[0, 1])

    nested_data = {
        "mjd": [59000.0, 59001.0, 59002.0, 59003.0, 59004.0, 59005.0],
        "flux": [100.0, 200.0, -50.0, 150.0, 0.0, 180.0],
        "fluxerr": [10.0, 15.0, 5.0, 0.0, 10.0, 12.0],
    }
    nested_index = [0, 0, 0, 1, 1, 1]
    nested_df = pd.DataFrame(data=nested_data, index=nested_index)
    results = results.join_nested(nested_df, "lightcurve")

    # Pre-populate the detection column with None/null values to set up PyArrow null type
    # This simulates a scenario where the column exists but has no data
    results["lightcurve.detection"] = None

    # Run the augmentation function, which previously failed
    results_augment_lightcurves(results, min_snr=5.0)


def test_results_use_full_filter_names():
    """Test the results_use_full_filter_names function."""
    # Create a NestedFrame with some empty lightcurves.
    source_data = {
        "object_id": [0, 1],
        "ra": [10.0, 20.0],
        "dec": [-10.0, -20.0],
        "nobs": [3, 0],
        "z": [0.1, 0.2],
    }
    results = NestedFrame(data=source_data, index=[0, 1])

    table_vals = np.array([[4000, 0.5], [5000, 0.75], [6000, 0.5]])
    passbands1 = PassbandGroup([Passband(table_vals, "survey1", "r"), Passband(table_vals, "survey1", "g")])
    passbands2 = PassbandGroup([Passband(table_vals, "survey2", "r"), Passband(table_vals, "survey2", "g")])

    with pytest.raises(ValueError):
        # Ensure that the function raises an error if 'lightcurve' is not present.
        results_use_full_filter_names(results, [passbands1, passbands2])

    # Create a nested DataFrame with lightcurves, some of which are empty.
    nested_data = {
        "mjd": [59000, 59001, 59002, 59003, 59004, 59005],
        "flux": [10.0, 12.0, 0.1, 0.2, 5.0, 6.0],
        "fluxerr": [1.0, 1.0, 1.0, 20.0, 2.0, 1.0],
        "filter": ["g", "r", "g", "g", "r", "r"],
        "survey_idx": [0, 0, 1, 1, 0, 1],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[0, 0, 1, 1, 1, 1])

    # Add the nested DataFrame to the results.
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 2
    assert np.array_equal(results["lightcurve.filter"][0].tolist(), ["g", "r"])
    assert np.array_equal(results["lightcurve.filter"][1].tolist(), ["g", "g", "r", "r"])

    # Transform to full filter names. The results object is modified in place,
    # but check that it also returns a reference for chaining.
    res2 = results_use_full_filter_names(results, [passbands1, passbands2])
    assert res2 is results
    assert len(results) == 2
    assert np.array_equal(
        results["lightcurve.filter"][0].tolist(),
        ["survey1_g", "survey1_r"],
    )
    assert np.array_equal(
        results["lightcurve.filter"][1].tolist(),
        ["survey2_g", "survey2_g", "survey1_r", "survey2_r"],
    )

    # Test that we can still write out a file.
    with tempfile.TemporaryDirectory() as tmpdir:
        filename = Path(tmpdir) / "test_results_full_filter_names.parquet"
        assert not filename.exists()

        results.to_parquet(filename)
        assert filename.exists()


def test_results_use_full_filter_names_no_survey():
    """Test the results_use_full_filter_names function when there is no lightcurve.survey_idx."""
    # Create a NestedFrame with some empty lightcurves.
    source_data = {
        "object_id": [0, 1],
        "ra": [10.0, 20.0],
        "dec": [-10.0, -20.0],
        "nobs": [3, 0],
        "z": [0.1, 0.2],
    }
    results = NestedFrame(data=source_data, index=[0, 1])

    # Create the nested DataFrame for the lightcurves without a survey_idx.
    nested_data = {
        "mjd": [59000, 59001, 59002, 59003, 59004, 59005],
        "flux": [10.0, 12.0, 0.1, 0.2, 5.0, 6.0],
        "fluxerr": [1.0, 1.0, 1.0, 20.0, 2.0, 1.0],
        "filter": ["g", "r", "g", "g", "r", "r"],
    }
    nested_frame = pd.DataFrame(data=nested_data, index=[0, 0, 1, 1, 1, 1])
    results = results.join_nested(nested_frame, "lightcurve")
    assert len(results) == 2
    assert np.array_equal(results["lightcurve.filter"][0].tolist(), ["g", "r"])
    assert np.array_equal(results["lightcurve.filter"][1].tolist(), ["g", "g", "r", "r"])

    # Create the passband groups for the test.
    table_vals = np.array([[4000, 0.5], [5000, 0.75], [6000, 0.5]])
    passbands1 = PassbandGroup([Passband(table_vals, "survey1", "r"), Passband(table_vals, "survey1", "g")])
    passbands2 = PassbandGroup([Passband(table_vals, "survey2", "r"), Passband(table_vals, "survey2", "g")])

    # Transform to full filter names. All lightcurves should default to the first survey (survey1)
    # since there is no survey_idx.
    res2 = results_use_full_filter_names(results, [passbands1, passbands2])
    assert res2 is results
    assert len(results) == 2
    assert np.array_equal(
        results["lightcurve.filter"][0].tolist(),
        ["survey1_g", "survey1_r"],
    )
    assert np.array_equal(
        results["lightcurve.filter"][1].tolist(),
        ["survey1_g", "survey1_g", "survey1_r", "survey1_r"],
    )
