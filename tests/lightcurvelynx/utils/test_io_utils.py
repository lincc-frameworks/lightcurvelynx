import logging

import numpy as np
import pandas as pd
import pytest

from lightcurvelynx.utils.io_utils import (
    SquashLogging,
    SquashOutput,
    read_grid_data,
    read_lclib_data,
    read_numpy_data,
    read_snana_spectrograph_data,
    read_sqlite_table,
    write_numpy_data,
    write_results_as_hats,
)


def test_squash_output(capfd):
    """Test that we can squash output from a block of code."""
    with SquashOutput():
        print("This is a test.")
        print("This should be squashed.")

    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""

    # Output not squashed.
    print("This is a test.")
    captured = capfd.readouterr()
    assert "This is a test." in captured.out


def test_squash_output_stdout_to_log(capfd, caplog):
    """Test that stdout can be redirected to debug logging."""
    logger = logging.getLogger("lightcurvelynx.tests.squash")

    with caplog.at_level(logging.DEBUG, logger=logger.name):
        with SquashOutput(stdout_to_log=True, logger=logger):
            print("This should go to debug log")

    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert "This should go to debug log" in caplog.text


def test_squash_logging(caplog):
    """Test that SquashLogging suppresses lower-level logs and restores the logger level."""
    logger = logging.getLogger("lightcurvelynx.tests.squash_logging")
    logger.setLevel(logging.INFO)
    assert logger.level == logging.INFO

    with caplog.at_level(logging.DEBUG, logger=logger.name):
        logger.info("before context")
        with SquashLogging(logger=logger, level=logging.ERROR):
            assert logger.level == logging.ERROR
            logger.info("suppressed info")
            logger.error("kept error")
        logger.info("after context")

    assert "before context" in caplog.text
    assert "after context" in caplog.text
    assert "kept error" in caplog.text
    assert "suppressed info" not in caplog.text
    assert logger.level == logging.INFO

    # Check that if we use a different logger, its output is not squashed.
    other_logger = logging.getLogger("lightcurvelynx.tests.squash_logging_other")
    other_logger.setLevel(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger=other_logger.name):
        assert other_logger.level == logging.DEBUG

        with SquashLogging(logger=logger, level=logging.ERROR):
            assert other_logger.level == logging.DEBUG
            assert logger.level == logging.ERROR
            other_logger.info("kept debug")
            other_logger.info("kept info")
            other_logger.error("kept error")

    assert "kept debug" in caplog.text
    assert "kept info" in caplog.text
    assert "kept error" in caplog.text
    assert other_logger.level == logging.DEBUG
    assert logger.level == logging.INFO


def test_read_write_numpy_data(tmp_path):
    """Test reading and writing numpy data."""
    data = np.arange(100, dtype=float).reshape((25, 4))

    for fmt in [".npy", ".npz", ".csv", ".ecsv", ".txt"]:
        file_path = tmp_path / f"test{fmt}"
        assert not file_path.exists()

        write_numpy_data(file_path, data)
        assert file_path.exists()

        loaded_data = read_numpy_data(file_path)
        np.testing.assert_allclose(data, loaded_data)

    # Test a file that does not exist.
    with pytest.raises(FileNotFoundError):
        _ = read_numpy_data(tmp_path / "no_such_file_here.npy")

    # Test an unsupported file format.
    with pytest.raises(ValueError):
        write_numpy_data(tmp_path / "test.invalid", data)


def test_read_write_lsdb(tmp_path):
    """Test reading and writing HATS data via LSDB."""
    lsdb = pytest.importorskip("lsdb")
    from nested_pandas import NestedFrame

    outer_dict = {
        "id": [0, 1, 2],
        "ra": [10.0, 10.0001, 10.0002],
        "dec": [-10.0, -9.999, -10.0001],
        "nobs": [3, 2, 1],
        "z": [0.1, 0.2, 0.3],
    }
    inner_dict = {
        "mjd": [59000, 59001, 59002, 59000, 59001, 59000],
        "flux": [10.0, 12.0, 11.0, 15.0, 14.0, 13.0],
        "fluxerr": [1.0, 1.0, 1.0, 1.5, 1.5, 1.0],
        "filter": ["g", "r", "i", "g", "r", "i"],
    }
    nested_inds = [0, 0, 0, 1, 1, 2]
    results = NestedFrame(data=outer_dict, index=[0, 1, 2])
    nested_1 = pd.DataFrame(data=inner_dict, index=nested_inds)
    results = results.join_nested(nested_1, "lightcurve")

    # Write out the results to a temporary directory.
    out_dir = tmp_path / "lsdb_output"
    write_results_as_hats(out_dir, results, overwrite=True)
    assert out_dir.exists()

    # Check that we can read the data back in.
    loaded_results = lsdb.read_hats(out_dir).compute()
    assert len(loaded_results) == len(results)
    for i in range(len(results)):
        assert results["ra"].iloc[i] == loaded_results["ra"].iloc[i]
        assert results["dec"].iloc[i] == loaded_results["dec"].iloc[i]
        pd.testing.assert_frame_equal(results["lightcurve"].iloc[i], loaded_results["lightcurve"].iloc[i])


def test_read_grid_data_good(grid_data_good_file):
    """Test that we can read a well formatted grid data file."""
    x0, x1, values = read_grid_data(grid_data_good_file, format="ascii.csv")
    x0_expected = np.array([0.0, 1.0, 2.0])
    x1_expected = np.array([1.0, 1.5])
    values_expected = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

    np.testing.assert_allclose(x0, x0_expected, atol=1e-5)
    np.testing.assert_allclose(x1, x1_expected, atol=1e-5)
    np.testing.assert_allclose(values, values_expected, atol=1e-5)


def test_read_grid_data_bad(grid_data_bad_file):
    """Test that we correctly handle a badly formatted grid data file."""
    # We load without a problem is validation is off.
    x0, x1, values = read_grid_data(grid_data_bad_file, format="ascii")
    assert values.shape == (3, 2)

    with pytest.raises(ValueError):
        _, _, _ = read_grid_data(grid_data_bad_file, format="ascii", validate=True)

    # We fail when loading a nonexistent file.
    with pytest.raises(FileNotFoundError):
        _, _, _ = read_grid_data("no_such_file_here", format="ascii", validate=True)


def test_read_grid_data_validation_reports_first_mismatch(tmp_path):
    """Validation reports the earliest mismatch, even if a later row has an x0 mismatch."""
    input_file = tmp_path / "grid.csv"
    input_file.write_text(
        "x0,x1,value\n0,1,0\n1,1,1\n0,0,2\n1,0,3\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"Incorrect x1 ordering .* line=0"):
        read_grid_data(input_file, format="ascii.csv", validate=True)


def test_read_grid_data_validation_rejects_nan_coordinate(tmp_path):
    """NaN coordinates still fail validation because NaN is unequal to itself."""
    input_file = tmp_path / "grid_nan.csv"
    input_file.write_text(
        "x0,x1,value\n0,0,0\n0,1,1\n1,0,2\n1,1,3\nnan,0,4\nnan,1,5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"Incorrect x0 ordering .* line=4"):
        read_grid_data(input_file, format="ascii.csv", validate=True)


def test_read_lclib_data(test_data_dir):
    """Test reading a SNANA LCLIB data from a text file."""
    lc_file = test_data_dir / "test_lclib_data.TEXT"
    curves = read_lclib_data(lc_file)
    assert len(curves) == 3

    expected_cols = ["type", "time", "u", "g", "r", "i", "z"]
    expected_len = [20, 20, 15]
    expected_param = [
        {"TYPE": "1", "OTHER": "1"},
        {"TYPE": "1", "OTHER": "2"},
        {"TYPE": "6", "OTHER": "7"},
    ]
    for idx, curve in enumerate(curves):
        assert len(curve) == expected_len[idx]
        assert int(curve.meta["id"]) == idx
        assert curve.meta["RECUR_CLASS"] == "NON-RECUR"
        for key, value in expected_param[idx].items():
            assert curve.meta["PARVAL"][key] == value

        # We did not pick up anything in the documentation block.
        assert "PURPOSE" not in curve.meta

        # Check that the expected columns are present and type is "S" or "T"
        for col in expected_cols:
            assert col in curve.colnames
        assert np.all((curve["type"].data == "S") | (curve["type"].data == "T"))


def test_read_snana_spectrograph_data(test_data_dir):
    """Test reading a SNANA spectrograph data from a text file."""
    spec_file = test_data_dir / "fake_snana_spectrograph.dat"
    data = read_snana_spectrograph_data(spec_file)

    assert data["instrument"] == "FAKE_SPECTRO"
    assert np.allclose(data["magref"], [19.0, 23.0])
    assert np.allclose(data["texpose"], [120.0, 3600.0, 7200.0])
    assert data["other_meta"] == "hello"
    assert np.allclose(data["waves_min"], [4000.0, 4200.0, 4400.0, 4600.0, 4800.0, 5000.0, 5500.0, 7000.0])
    assert np.allclose(data["waves_max"], [4200.0, 4400.0, 4600.0, 4800.0, 5000.0, 5200.0, 6000.0, 7100.0])
    assert np.allclose(data["waves_sigma"], [0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38])

    assert data["snr"].shape == (8, 2, 3)  # W x M x T
    base_noise = np.array([[50.01, 100.8, 148.36], [3.14, 4.90, 6.55]])
    for w in range(8):
        assert np.allclose(data["snr"][w, :, :], base_noise + w * 0.001, atol=1e-8)

    # We have dropped some tags that we do not need.
    assert "documentation" not in data
    assert "magref_list" not in data
    assert "texpose_list" not in data


def test_read_sqlite_table(test_data_dir):
    """Test reading a table from an SQLite database."""
    table1 = read_sqlite_table(test_data_dir / "opsim_small.db", table_name="observations")
    assert not table1.empty
    assert "fieldRA" in table1.columns
    assert len(table1.columns) > 3

    table2 = read_sqlite_table(
        test_data_dir / "opsim_small.db",
        sql_query="SELECT fieldRA, fieldDec, filter FROM observations WHERE filter='g'",
    )
    assert not table2.empty
    assert all(table2["filter"] == "g")
    assert len(table2.columns) == 3

    with pytest.raises(ValueError):
        _ = read_sqlite_table(test_data_dir / "opsim_small.db")
    with pytest.raises(FileNotFoundError):
        _ = read_sqlite_table("no_such_file_here.db", table_name="observations")
