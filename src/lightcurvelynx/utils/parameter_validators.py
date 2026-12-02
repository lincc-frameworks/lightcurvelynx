"""Objects that perform parameter validation for model parameters.

Each validator is applied at sampling time and checked independently of other
parameters. Multi-parameter checks (either A exists or B exists) should be handled
in the modeling code itself.
"""

import abc
import warnings

import numpy as np


class ParameterValidator(abc.ABC):
    """Abstract base class for parameter validators.

    This class provides a common interface for all parameter validators. Subclasses should
    implement the check_valid method to perform the actual validation logic. The check_valid
    method should return a boolean mask indicating which values are valid.

    Parameters
    ----------
    warn_only : bool
        Whether to only issue a warning instead of raising an error when validation fails.
        Default: False
    """

    _default_message = "Invalid parameter value(s)"

    def __init__(self, *, warn_only=False):
        self.warn_only = warn_only
        self.error_message = self._default_message

    def __call__(self, values, param_name="Unknown parameter"):
        """Validate the given value.

        Parameters
        ----------
        values : any
            The value(s) to validate.
        param_name : str, optional
            The name of the parameter being validated. This is used in error messages.
            Default: "Unknown parameter"

        Raises
        ------
        ValueError
            If the value is not valid.
        """
        values = np.atleast_1d(values)
        invalid_mask = ~self.check_valid(values, param_name=param_name)
        if np.any(invalid_mask):
            output_message = f"{param_name}: {self.error_message} -> {values[invalid_mask]}"
            if self.warn_only:
                warnings.warn(output_message)
            else:
                raise ValueError(output_message)

    @abc.abstractmethod
    def check_valid(self, values, param_name="Unknown parameter"):
        """Check if the given values are valid.

        Parameters
        ----------
        values : np.ndarray
            The values to check.
        param_name : str, optional
            The name of the parameter being validated. This is used in error messages.
            Default: "Unknown parameter"

        Returns
        -------
        np.ndarray of bool
            A mask of boolean values indicating which elements are valid.
        """
        pass


class ExistsValidator(ParameterValidator):
    """Validator to check if values exist (are not None).

    Parameters
    ----------
    warn_only : bool
        Whether to only issue a warning instead of raising an error when validation fails.
        Default: False
    """

    def __init__(self, *, warn_only=False):
        super().__init__(warn_only=warn_only)
        self.error_message = "Values must exist (non-None)"

    def check_valid(self, values, param_name="Unknown parameter"):
        """Check if the given values exist (are not None).

        Parameters
        ----------
        values : np.ndarray
            The values to check.
        param_name : str, optional
            The name of the parameter being validated. This is used in error messages.
            Default: "Unknown parameter"

        Returns
        -------
        np.ndarray of bool
            A mask of boolean values indicating which elements are valid.
        """
        # We need to use == to do element-wise comparison with None.
        return values != None  # noqa


class RangeValidator(ParameterValidator):
    """Validator to check if values fall within a specified range.

    Parameters
    ----------
    min_value : float
        Minimum allowed value.
    max_value : float
        Maximum allowed value.
    warn_only : bool
        Whether to only issue a warning instead of raising an error when validation fails.
        Default: False
    """

    def __init__(self, *, min_value=None, max_value=None, warn_only=False):
        super().__init__(warn_only=warn_only)
        self.min_value = min_value if min_value is not None else -np.inf
        self.max_value = max_value if max_value is not None else np.inf
        self.error_message = f"Values must be between {self.min_value} and {self.max_value}"

    def check_valid(self, values, param_name="Unknown parameter"):
        """Check if the given values fall within the specified range and are not NaN.

        Parameters
        ----------
        values : np.ndarray
            The values to check.
        param_name : str, optional
            The name of the parameter being validated. This is used in error messages.
            Default: "Unknown parameter"

        Returns
        -------
        np.ndarray of bool
            A mask of boolean values indicating which elements are valid.
        """
        # We cast to float in case the input as Nones (which are then cast to NaN).
        try:
            values = values.astype(float)
        except Exception as e:
            raise TypeError(f"Values for '{param_name}' could not be cast to float in RangeValidator.") from e

        return (values >= self.min_value) & (values <= self.max_value) & ~np.isnan(values)
