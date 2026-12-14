import json
import pickle

import numpy as np
import pytest

# Local helper class.
from lookup_only_obstable import LookupOnlyObsTable
from numpy.testing import assert_allclose

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.models.basic_models import ConstantSEDModel
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel, PoissonFluxNoiseModel
from lightcurvelynx.obstable.lsst_obstable import _lsstcam_gain
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from lightcurvelynx.noise_models.uncle_val_noise_model import (  # noqa: E402
    _DEFAULT_FEATURE_VALUES,
    UncleValCorrectedNoiseModel,
)

# The input names of the default DP2 uncle-val model.
_DP2_INPUT_NAMES = [
    "x",
    "err",
    "psfFlux",
    "extendedness",
    "skyBg",
    "seeing",
    "expTime",
    "detector_rho",
    "detector_cos_phi",
    "detector_sin_phi",
] + [f"is_{band}_band" for band in "ugrizy"]


def _make_linear_onnx(path, input_names, weights=None, bias=(2.0,)):
    """Write a linear ONNX model (output = input @ weights + bias) with uncle-val style
    metadata. With the default (zero) weights, the model outputs a constant."""
    from onnx import TensorProto, helper, numpy_helper

    num_in = len(input_names)
    bias = np.asarray(bias, dtype=np.float32)
    num_out = len(bias)
    if weights is None:
        weights = np.zeros((num_in, num_out), dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32).reshape(num_in, num_out)

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "W"], ["xw"]),
            helper.make_node("Add", ["xw", "b"], ["output"]),
        ],
        "uncle_test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch_size", num_in])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch_size", num_out])],
        initializer=[numpy_helper.from_array(weights, "W"), numpy_helper.from_array(bias, "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    helper.set_model_props(model, {"input_names": json.dumps(list(input_names))})
    onnx.save(model, path)
    return path


@pytest.fixture
def const_model_path(tmp_path):
    """An uncle-val-like model with the DP2 inputs that always returns u = 2."""
    return _make_linear_onnx(tmp_path / "const.onnx", _DP2_INPUT_NAMES)


def _make_obstable(num_rows=6):
    """Make a small lookup-only ObsTable with the columns used by the DP2 model."""
    return LookupOnlyObsTable(
        {
            "filter": np.array(list("ugrizy"))[np.arange(num_rows) % 6],
            "seeing": np.linspace(0.6, 1.2, num_rows),
            "exptime": np.full(num_rows, 30.0),
            "sky_bg_e": np.linspace(100.0, 600.0, num_rows),
        }
    )


def test_uncle_val_noise_model_init(const_model_path):
    """Test creating the noise model and reading the model metadata."""
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(10.0), model_path=const_model_path)
    assert model.input_names == _DP2_INPUT_NAMES
    assert not model.has_shift
    assert model.extra_output_columns == []
    assert set(model.required_values) == {"filter", "seeing", "exptime"}
    assert model.feature_defaults == _DEFAULT_FEATURE_VALUES

    with pytest.raises(TypeError):
        UncleValCorrectedNoiseModel("not a model", model_path=const_model_path)
    with pytest.raises(FileNotFoundError):
        UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(10.0), model_path="no_such_file.onnx")
    with pytest.raises(ValueError):
        UncleValCorrectedNoiseModel(
            ConstantFluxNoiseModel(10.0), model_path=const_model_path, input_col_map={"err": "my_err"}
        )


def test_uncle_val_noise_model_bad_onnx(tmp_path):
    """Test that models without the expected metadata or outputs are rejected."""
    path = _make_linear_onnx(tmp_path / "no_err.onnx", ["x", "seeing"])
    with pytest.raises(ValueError, match="'x' and 'err'"):
        UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=path)

    path = _make_linear_onnx(tmp_path / "three_out.onnx", ["x", "err"], bias=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="1 or 2 outputs"):
        UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=path)

    path = _make_linear_onnx(tmp_path / "no_meta.onnx", ["x", "err"])
    onnx_model = onnx.load(path)
    del onnx_model.metadata_props[:]
    onnx.save(onnx_model, path)
    with pytest.raises(ValueError, match="input_names"):
        UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=path)


def test_uncle_val_noise_model_apply_noise(const_model_path):
    """Test that the corrected error is u * err and that the noise is scaled accordingly."""
    noise_level = 10.0
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(noise_level), model_path=const_model_path)

    num_rows = 60_000
    obs_table = _make_obstable(num_rows)
    indices = np.arange(num_rows)
    bandflux = np.full(num_rows, 1000.0)

    flux, flux_err = model.apply_noise(bandflux, obs_table=obs_table, indices=indices, rng=100)
    assert_allclose(flux_err, 2.0 * noise_level, rtol=1e-6)
    assert np.std(flux - bandflux) == pytest.approx(2.0 * noise_level, rel=0.02)

    # The noise is the base noise draw scaled by u.
    z = np.random.default_rng(100).standard_normal(num_rows)
    assert_allclose(flux, bandflux + 2.0 * noise_level * z, rtol=1e-5)

    # The same seed gives the same results.
    flux2, flux_err2 = model.apply_noise(bandflux, obs_table=obs_table, indices=indices, rng=100)
    assert_allclose(flux, flux2)
    assert_allclose(flux_err, flux_err2)

    # The noise-free compute_flux_error gives the same corrected error.
    flux_err3 = model.compute_flux_error(bandflux, obs_table=obs_table, indices=indices)
    assert_allclose(flux_err3, 2.0 * noise_level, rtol=1e-6)


def test_uncle_val_noise_model_extras(const_model_path):
    """Test that the uncorrected error is returned if requested."""
    obs_table = _make_obstable()
    indices = np.arange(6)
    bandflux = np.full(6, 100.0)

    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(5.0), model_path=const_model_path)
    _, _, extras = model.apply_noise_with_extras(bandflux, obs_table=obs_table, indices=indices, rng=1)
    assert extras == {}

    model = UncleValCorrectedNoiseModel(
        ConstantFluxNoiseModel(5.0), model_path=const_model_path, output_uncorrected_err=True
    )
    assert model.extra_output_columns == ["fluxerr_uncorrected"]
    _, flux_err, extras = model.apply_noise_with_extras(bandflux, obs_table=obs_table, indices=indices, rng=1)
    assert_allclose(extras["fluxerr_uncorrected"], 5.0)
    assert_allclose(flux_err, 10.0, rtol=1e-6)

    # The base class returns no extras.
    base = ConstantFluxNoiseModel(5.0)
    assert base.extra_output_columns == []
    assert base.apply_noise_with_extras(bandflux, rng=1)[2] == {}


def test_uncle_val_noise_model_zero_error(const_model_path):
    """Test that rows with zero error are left without correction (or noise)."""
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(0.0), model_path=const_model_path)
    bandflux = np.array([1.0, 2.0, 3.0])
    flux, flux_err = model.apply_noise(bandflux, obs_table=_make_obstable(3), indices=np.arange(3), rng=1)
    assert_allclose(flux, bandflux)
    assert_allclose(flux_err, 0.0)


def test_uncle_val_noise_model_shift(tmp_path):
    """Test a model that also outputs a flux shift s, which is ignored."""
    path = _make_linear_onnx(tmp_path / "shift.onnx", ["x", "err"], bias=(3.0, 0.5))
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(2.0), model_path=path)
    assert model.has_shift

    bandflux = np.full(4, 50.0)
    flux, flux_err = model.apply_noise(bandflux, obs_table=_make_obstable(4), indices=np.arange(4), rng=5)
    z = np.random.default_rng(5).standard_normal(4)
    assert_allclose(flux_err, 6.0, rtol=1e-6)
    assert_allclose(flux, bandflux + 6.0 * z, rtol=1e-5)

    # The shift is still exposed by compute_correction.
    _, s = model.compute_correction(
        bandflux, np.full(4, 2.0), obs_table=_make_obstable(4), indices=np.arange(4)
    )
    assert_allclose(s, 0.5, rtol=1e-6)


def test_uncle_val_noise_model_feature_dependence(tmp_path):
    """Test that u is evaluated on the noisy flux and the correct feature columns."""
    input_names = ["x", "err", "seeing"]
    # u = 1 + 0.01 * x + 1.0 * seeing
    path = _make_linear_onnx(tmp_path / "lin.onnx", input_names, weights=[0.01, 0.0, 1.0], bias=(1.0,))
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=path)

    obs_table = LookupOnlyObsTable({"seeing": [0.5, 1.0, 2.0]})
    bandflux = np.array([100.0, 200.0, 300.0])
    flux, flux_err = model.apply_noise(bandflux, obs_table=obs_table, indices=np.array([0, 1, 2]), rng=7)

    z = np.random.default_rng(7).standard_normal(3)
    measured = bandflux + z
    expected_u = 1.0 + 0.01 * measured + np.array([0.5, 1.0, 2.0])
    assert_allclose(flux_err, expected_u, rtol=1e-5)
    assert_allclose(flux, bandflux + expected_u * z, rtol=1e-5)


def test_uncle_val_noise_model_build_features(const_model_path):
    """Test that the features are resolved from the ObsTable or defaults."""
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=const_model_path)
    obs_table = _make_obstable(6)
    flux = np.arange(6, dtype=float) + 100.0
    err = np.full(6, 3.0)
    features = model._build_features(flux, err, obs_table, np.arange(6))
    col = {name: features[:, i] for i, name in enumerate(model.input_names)}

    assert_allclose(col["x"], flux)
    assert_allclose(col["err"], err)
    assert_allclose(col["psfFlux"], flux)
    assert_allclose(col["extendedness"], 0.0)
    assert_allclose(col["skyBg"], np.linspace(100.0, 600.0, 6) / _lsstcam_gain, rtol=1e-6)
    assert_allclose(col["seeing"], np.linspace(0.6, 1.2, 6), rtol=1e-6)
    assert_allclose(col["expTime"], 30.0)
    assert_allclose(col["detector_rho"], _DEFAULT_FEATURE_VALUES["detector_rho"])
    assert_allclose(col["detector_cos_phi"], 1.0)
    assert_allclose(col["detector_sin_phi"], 0.0)
    for i, band in enumerate("ugrizy"):
        expected = np.zeros(6)
        expected[i] = 1.0
        assert_allclose(col[f"is_{band}_band"], expected)

    # Only a subset of rows.
    sub = model._build_features(flux[:2], err[:2], obs_table, np.array([4, 5]))
    assert_allclose(sub[:, model.input_names.index("is_z_band")], [1.0, 0.0])
    assert_allclose(sub[:, model.input_names.index("is_y_band")], [0.0, 1.0])


def test_uncle_val_noise_model_build_features_alternatives(const_model_path):
    """Test the alternative sources of features: direct columns, focal plane positions,
    column maps, and user defaults."""
    obs_table = LookupOnlyObsTable(
        {
            "filter": ["g", "r"],
            "fwhm": [0.7, 0.9],
            "exptime": [30.0, 15.0],
            "sky_bg_adu": [500.0, 800.0],
            "host_flux": [1000.0, 2000.0],
            "focal_plane_x": [0.0, 30.0],
            "focal_plane_y": [100.0, 40.0],
        },
        const_values={"extendedness": 1.0},
    )
    model = UncleValCorrectedNoiseModel(
        ConstantFluxNoiseModel(1.0),
        model_path=const_model_path,
        input_col_map={"seeing": "fwhm", "psfFlux": "host_flux"},
    )
    assert "fwhm" in model.required_values
    assert model.check_compatibility(obs_table)

    features = model._build_features(np.array([1.0, 2.0]), np.array([1.0, 1.0]), obs_table, None)
    col = {name: features[:, i] for i, name in enumerate(model.input_names)}
    assert_allclose(col["seeing"], [0.7, 0.9], rtol=1e-6)
    assert_allclose(col["psfFlux"], [1000.0, 2000.0])
    assert_allclose(col["skyBg"], [500.0, 800.0])
    assert_allclose(col["extendedness"], 1.0)
    assert_allclose(col["detector_rho"], [100.0, 50.0], rtol=1e-6)
    assert_allclose(col["detector_cos_phi"], [0.0, 0.6], atol=1e-6)
    assert_allclose(col["detector_sin_phi"], [1.0, 0.8], rtol=1e-6)

    # A gain column is used to convert electrons to ADU.
    obs_table2 = LookupOnlyObsTable(
        {"filter": ["g"], "seeing": [1.0], "exptime": [30.0], "sky_bg_e": [400.0]},
        const_values={"gain": 2.0},
    )
    model2 = UncleValCorrectedNoiseModel(
        ConstantFluxNoiseModel(1.0),
        model_path=const_model_path,
        feature_defaults={"detector_rho": 50.0},
    )
    features = model2._build_features(np.array([1.0]), np.array([1.0]), obs_table2, None)
    assert features[0, model2.input_names.index("skyBg")] == pytest.approx(200.0)
    assert features[0, model2.input_names.index("detector_rho")] == pytest.approx(50.0)


def test_uncle_val_noise_model_check_compatibility(const_model_path, tmp_path):
    """Test that missing inputs are reported."""
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=const_model_path)
    assert model.check_compatibility(_make_obstable())

    # Missing sky background.
    obs_table = LookupOnlyObsTable({"filter": ["g"], "seeing": [1.0], "exptime": [30.0]})
    assert not model.check_compatibility(obs_table)
    with pytest.raises(ValueError, match="skyBg"):
        model.check_compatibility(obs_table, fail_on_incompatible=True)
    with pytest.raises(ValueError, match="skyBg"):
        model.apply_noise(np.array([1.0]), obs_table=obs_table, indices=np.array([0]), rng=1)

    # Invalid values.
    obs_table = _make_obstable(2)
    obs_table.table_values.loc[0, "seeing"] = np.nan
    assert not model.check_compatibility(obs_table)

    # Missing mapped column.
    model = UncleValCorrectedNoiseModel(
        ConstantFluxNoiseModel(1.0), model_path=const_model_path, input_col_map={"seeing": "fwhm"}
    )
    with pytest.raises(ValueError, match="fwhm"):
        model.check_compatibility(_make_obstable(), fail_on_incompatible=True)

    # The base model's requirements are checked too.
    model = UncleValCorrectedNoiseModel(PoissonFluxNoiseModel(), model_path=const_model_path)
    assert not model.check_compatibility(_make_obstable())

    # Unknown model inputs come from the column of the same name.
    path = _make_linear_onnx(tmp_path / "custom.onnx", ["x", "err", "airmass"])
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(1.0), model_path=path)
    assert model.required_values == ["airmass"]
    assert model.check_compatibility(LookupOnlyObsTable({"airmass": [1.2]}))
    assert not model.check_compatibility(LookupOnlyObsTable({"seeing": [1.2]}))


def test_uncle_val_noise_model_pickle(const_model_path):
    """Test that the noise model can be pickled (needed for parallel simulations)."""
    model = UncleValCorrectedNoiseModel(ConstantFluxNoiseModel(3.0), model_path=const_model_path)
    model2 = pickle.loads(pickle.dumps(model))
    obs_table = _make_obstable(3)
    res1 = model.apply_noise(np.ones(3), obs_table=obs_table, indices=np.arange(3), rng=2)
    res2 = model2.apply_noise(np.ones(3), obs_table=obs_table, indices=np.arange(3), rng=2)
    assert_allclose(res1[0], res2[0])
    assert_allclose(res1[1], res2[1])


def test_simulate_with_uncle_val_noise_model(test_data_dir, const_model_path):
    """Test an end to end simulation with the corrected noise model."""
    opsim_db = OpSim.from_db(test_data_dir / "opsim_small.db")
    passband_group = PassbandGroup.from_preset(
        preset="LSST",
        table_dir=test_data_dir / "passbands",
        filters=["g", "r", "i", "z"],
    )
    noise_model = UncleValCorrectedNoiseModel(
        PoissonFluxNoiseModel(), model_path=const_model_path, output_uncorrected_err=True
    )
    survey_info = SurveyInfo(obstable=opsim_db, passbands=passband_group, noise_model=noise_model)

    source = ConstantSEDModel(
        brightness=1000.0,
        t0=0.0,
        ra=opsim_db["ra"].to_numpy()[0],
        dec=opsim_db["dec"].to_numpy()[0],
        redshift=0.0,
        node_label="source",
    )
    results = simulate_lightcurves(source, 1, survey_info, progress_bar=False)
    assert len(results) == 1

    lc = results["lightcurve"].iloc[0]
    assert len(lc) > 0
    assert "fluxerr_uncorrected" in lc.columns
    assert np.all(lc["fluxerr_uncorrected"] > 0)
    assert_allclose(lc["fluxerr"], 2.0 * lc["fluxerr_uncorrected"], rtol=1e-6)
