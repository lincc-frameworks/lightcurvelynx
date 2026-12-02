import warnings

import numpy as np
import pytest

from lightcurvelynx.utils.parameter_validators import RangeValidator


def test_range_validator():
    """Test a basic RangeValidator."""
    validator = RangeValidator(allow_nan=False, min_value=0.0, max_value=10.0)
    assert np.array_equal(
        validator.check_valid(np.array([1.0, 2.0, 11.0, 3.0, -1.0, 1.0, np.nan])),
        np.array([True, True, False, True, False, True, False]),
    )

    # No error when all values are within the valid range.
    validator(5.0)
    validator(np.array([1.0, 2.0, 3.0, 4.0]))
    validator([1.0, 9.0])

    # Check single values raise errors.
    with pytest.raises(ValueError):  # Single value > max
        validator(11.0)
    with pytest.raises(ValueError):  # Single value is NaN
        validator(np.nan)
    with pytest.raises(ValueError):  # Single value < min
        validator(-1.0)

    # Check that lists and arrays with invalid values raise errors.
    with pytest.raises(ValueError):  # As a list
        validator([1.0, 2.0, 11.0, 3.0, 1.0])
    with pytest.raises(ValueError):
        validator(np.array([1.0, 2.0, 3.0, -1.0, 1.0]))
    with pytest.raises(ValueError):
        validator(np.array([1.0, 2.0, np.nan]))


def test_range_validator_warn_only():
    """Test a basic RangeValidator in warn-only mode."""
    validator = RangeValidator(allow_nan=False, min_value=0.0, max_value=10.0, warn_only=True)

    # Check that there are no warnings when all values are within the valid range.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validator(5.0)
        validator(np.array([1.0, 2.0, 3.0, 4.0]))
        validator([1.0, 9.0])

    # Check single values raise errors.
    with pytest.warns(UserWarning):  # Single value > max
        validator(11.0)
    with pytest.warns(UserWarning):  # Single value is NaN
        validator(np.nan)
    with pytest.warns(UserWarning):  # Single value < min
        validator(-1.0)

    # Check that lists and arrays with invalid values raise errors.
    with pytest.warns(UserWarning):  # As a list
        validator([1.0, 2.0, 11.0, 3.0, 1.0])
    with pytest.warns(UserWarning):
        validator(np.array([1.0, 2.0, 3.0, -1.0, 1.0]))
    with pytest.warns(UserWarning):
        validator(np.array([1.0, 2.0, np.nan]))


def test_range_validator_one_sided():
    """Test a RangeValidator with only min or max specified."""
    # Check a min only validator.
    validator_min_only = RangeValidator(min_value=0.0)
    assert np.array_equal(
        validator_min_only.check_valid(np.array([1.0, 2.0, -1.0, 3.0, 100000.0])),
        np.array([True, True, False, True, True]),
    )
    with pytest.raises(ValueError):  # Single value < min
        validator_min_only(-1.0)
    with pytest.raises(ValueError):  # As a list
        validator_min_only([1.0, -1.0, 2.0])
    validator_min_only(np.array([1.0, 2.0, 3.0, 110.0]))  # No error when all values are valid

    # Check a max only validator.
    validator_max_only = RangeValidator(max_value=10.0)
    assert np.array_equal(
        validator_max_only.check_valid(np.array([1.0, 2.0, 11.0, 3.0, -1000.0])),
        np.array([True, True, False, True, True]),
    )
    with pytest.raises(ValueError):  # Single value > max
        validator_max_only(11.0)
    with pytest.raises(ValueError):  # As a list
        validator_max_only([1.0, 2.0, 11.0, 3.0])
    validator_max_only(np.array([-1.0, 1.0, 2.0, 3.0]))  # No error when all values are valid


def test_range_validator_with_nans():
    """Test a RangeValidator with NaN values."""
    validator = RangeValidator(allow_nan=True, min_value=0.0, max_value=10.0)
    # Check a min only validator.
    assert np.array_equal(
        validator.check_valid(np.array([1.0, np.nan, 2.0, -1.0, 3.0, 100000.0])),
        np.array([True, True, True, False, True, False]),
    )
    validator([np.nan])
