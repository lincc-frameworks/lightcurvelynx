import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lightcurvelynx.astro_utils.mag_flux import mag2flux
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.basic_models import StepModel
from lightcurvelynx.obstable.opsim import (
    _opsim_extinction_coeff,
    _opsim_zeropoint_per_sec_zenith,
)
from lightcurvelynx.utils.maf_api import MAFQueryTable, execute_maf_query


def test_create_maf_query_table():
    """Test that we can create a MAFQueryTable."""
    values = {
        "observationStartMJD": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        "fieldRA": np.array([15.0, 30.0, 15.0, 0.0, 60.0]),
        "fieldDec": np.array([-10.0, -5.0, 0.0, 5.0, 10.0]),
        "zp_mag": np.full(5, 19.0),
    }
    query_table = MAFQueryTable(values)
    assert len(query_table) == 5

    # We can query which columns the OpSim has by new or old name, using
    # the default OpSim column name mappings. The noise information (e.g., zp)
    # is also available.
    assert np.allclose(query_table["ra"], values["fieldRA"])
    assert np.allclose(query_table["dec"], values["fieldDec"])
    assert np.allclose(query_table["time"], values["observationStartMJD"])
    assert np.allclose(query_table["fieldRA"], values["fieldRA"])
    assert np.allclose(query_table["fieldDec"], values["fieldDec"])
    assert np.allclose(query_table["observationStartMJD"], values["observationStartMJD"])
    assert np.allclose(query_table["zp_mag"], values["zp_mag"])
    assert np.allclose(query_table["zp"], mag2flux(values["zp_mag"]))

    # We inherit the default survey values from OpSim.
    assert query_table.survey_values["dark_current"] == 0.2
    assert query_table.survey_values["ext_coeff"] == _opsim_extinction_coeff
    assert query_table.survey_values["pixel_scale"] == 0.2
    assert query_table.survey_values["radius"] == 1.75
    assert query_table.survey_values["read_noise"] == 8.8
    assert query_table.survey_values["zp_per_sec"] == _opsim_zeropoint_per_sec_zenith
    assert query_table.survey_values["survey_name"] == "LSST"

    # No spatial data is computed.
    assert query_table._spatial_data is None

    # Regardless of what we give for the spatial query, we should get all
    # the observations (this is how a MAFQueryTable is defined).
    all_inds = np.arange(5)
    query1 = query_table.range_search(0.0, 0.0)
    assert np.allclose(query1, all_inds)
    query2 = query_table.range_search(np.array([0.0, 15.0]), np.array([0.0, -10.0]))
    assert all(np.allclose(result, all_inds) for result in query2)

    # We can limit the range search by time.
    query3 = query_table.range_search(0.0, 0.0, t_min=0.9, t_max=3.1)
    assert np.allclose(query3, np.array([1, 2, 3]))

    query4 = query_table.range_search(0.0, 0.0, t_min=5.1, t_max=None)
    assert np.allclose(query4, np.array([]))

    query5 = query_table.range_search(0.0, 0.0, t_min=None, t_max=2.0)
    assert np.allclose(query5, np.array([0, 1, 2]))


def test_execute_maf_query():
    """Test that we can execute a MAF Query."""
    # Assemble the minimum information for a MAF query. Note that this
    # needs to include the information for our default noise model.
    maf_query_data = {
        "time": np.array([0.0, 1.0, 2.0, 3.0]),
        "ra": np.array([15.0, 15.0, 15.0, 15.0]),
        "dec": np.array([-10.0, -10.0, -10.0, -10.0]),
        "band": np.array(["r", "g", "r", "r"]),  # MAF queries use band column
        "zp": np.full(4, 1.0),
        "seeing": [1.12] * 4,
        "skybrightness": [20.0] * 4,
        "exptime": [29.2] * 4,
        "nexposure": [1] * 4,
    }

    # Create a toy model for the simulation.
    toy_model = StepModel(brightness=1000.0, ra=15.0, dec=-10.0, t0=0.5, t1=2.5)

    # Do the simulation. Check that we got expected results and parameters.
    result, params = execute_maf_query(toy_model, maf_query_data)
    assert len(result) == 4
    assert np.allclose(result["mjd"], maf_query_data["time"])
    assert np.allclose(result["flux_perfect"], [0.0, 1000.0, 1000.0, 0.0])
    assert np.all(result["fluxerr"] > 0.0)
    assert np.array_equal(result["filter"], maf_query_data["band"])
    assert not np.allclose(result["flux_perfect"], result["flux"])
    assert isinstance(params, dict)
    assert len(params) > 0

    # We can presample the graph and run the simulation with a predefined graph state.
    # We should get the same flux_perfect (model parameters), but see different noise.
    toy_model2 = StepModel(
        brightness=NumpyRandomFunc("uniform", low=10.0, high=2000.0),
        ra=15.0,
        dec=-10.0,
        redshift=1e-8,
        t0=0.5,
        t1=2.5,
    )

    state1 = toy_model2.sample_parameters(num_samples=1)
    result1, _ = execute_maf_query(toy_model2, maf_query_data, graph_state=state1)
    result2, _ = execute_maf_query(toy_model2, maf_query_data, graph_state=state1)
    assert len(result1) == 4
    assert np.allclose(result1["flux_perfect"], result2["flux_perfect"])
    assert not np.allclose(result1["flux"], result2["flux"])

    # We can write a file and load it back in.
    with tempfile.TemporaryDirectory() as tmpdir:
        output_file_path = Path(tmpdir) / "result.parquet"
        result2, params = execute_maf_query(
            toy_model2,
            maf_query_data,
            graph_state=state1,
            output_file_path=output_file_path,
        )

        # The file exists, but we have returned the resulting light curve(s)
        # in DataFrame with the correct columns.
        assert output_file_path.exists()
        assert isinstance(result2, pd.DataFrame)
        assert len(result2) == 4
        assert "mjd" in result2.columns
        assert "flux_perfect" in result2.columns
        assert "flux" in result2.columns
        assert "fluxerr" in result2.columns
        assert "filter" in result2.columns

    # We fail if we try to use a graph state with more than one sample.
    state3 = toy_model2.sample_parameters(num_samples=3)
    with pytest.raises(ValueError, match="The graph_state must have exactly one sample."):
        execute_maf_query(toy_model2, maf_query_data, graph_state=state3)


def test_execute_maf_query_empty_table():
    """Test that we fail if we provide an empty MAF query table."""
    # Test that we fail if we provide an empty MAF query table.
    empty_maf_query_data = {
        "time": np.array([]),
        "ra": np.array([]),
        "dec": np.array([]),
        "filter": np.array([]),
        "zp": np.array([]),
        "seeing": np.array([]),
        "skybrightness": np.array([]),
        "exptime": np.array([]),
        "nexposure": np.array([]),
    }
    toy_model = StepModel(brightness=1000.0, ra=15.0, dec=-10.0, t0=0.5, t1=2.5)

    with pytest.raises(ValueError, match="The MAF query table is empty."):
        execute_maf_query(toy_model, empty_maf_query_data)


def test_execute_maf_query_time_bounds():
    """Test that we can execute a MAF Query with time bounds."""
    # Assemble the minimum information for a MAF query. Note that this
    # needs to include the information for our default noise model.
    maf_query_data = {
        "time": np.arange(10),
        "ra": np.full(10, 15.0),
        "dec": np.full(10, -10.0),
        "band": np.array(["r"] * 10),
        "zp": np.full(10, 1.0),
        "seeing": [1.12] * 10,
        "skybrightness": [20.0] * 10,
        "exptime": [29.2] * 10,
        "nexposure": [1] * 10,
    }

    # Create a toy model for the simulation. Because we use a redshift of 1.0, the
    # end time of the model will be stretched in time by a factor of (1 + redshift).
    toy_model = StepModel(
        brightness=1000.0,
        ra=15.0,
        dec=-10.0,
        t0=5.0,
        t1=5.6,
        redshift=1.0,
    )

    # Do the simulation with a observer-frame time window. We should get
    # results at times [4.0, 5.0, 6.0].
    result, __import__ = execute_maf_query(
        toy_model,
        maf_query_data,
        obs_time_window_offset=(-1.0, 1.0),
    )
    assert len(result) == 3
    assert np.allclose(result["mjd"], [4.0, 5.0, 6.0])
    assert np.array_equal(result["flux_perfect"] > 0, [False, True, True])

    # Do the simulation with an observer-frame time window. Given the redshift of 1.0,
    # the observer-frame time window (-1.0, 1.0) should expand to (-2.0, 2.0).
    result_obs, _ = execute_maf_query(
        toy_model,
        maf_query_data,
        rest_time_window_offset=(-1.0, 1.0),
    )
    assert len(result_obs) == 5
    assert np.allclose(result_obs["mjd"], [3.0, 4.0, 5.0, 6.0, 7.0])
    assert np.array_equal(result_obs["flux_perfect"] > 0, [False, False, True, True, False])
