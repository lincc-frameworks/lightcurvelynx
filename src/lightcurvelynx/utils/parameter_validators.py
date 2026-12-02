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
    implement the check_valid method to perform the actual validation logic.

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

    def __call__(self, values, param_name=None):
        """Validate the given value.

        Parameters
        ----------
        values : any
            The value(s) to validate.
        param_name : str, optional
            The name of the parameter being validated. This is used in error messages.
            Default: None

        Raises
        ------
        ValueError
            If the value is not valid.
        """
        # If we allow some of the values to be None, then we mask those out
        # before other checks are performed.
        values = np.atleast_1d(values)
        invalid_mask = ~self.check_valid(values)
        if np.any(invalid_mask):
            if param_name is None:
                param_name = "Unknown parameter"
            output_message = f"{param_name}: {self.error_message} -> {values[invalid_mask]}"

            if self.warn_only:
                warnings.warn(output_message)
            else:
                raise ValueError(output_message)

    @abc.abstractmethod
    def check_valid(self, values):
        """Check if the given values are valid.

        Parameters
        ----------
        values : np.ndarray
            The values to check.

        Returns
        -------
        np.ndarray of bool
            A mask of boolean values indicating which elements are valid.
        """
        pass


class RangeValidator(ParameterValidator):
    """Validator to check if values fall within a specified range.

    Parameters
    ----------
    min_value : float
        Minimum allowed value.
    max_value : float
        Maximum allowed value.
    allow_none : bool
        Whether to allow None as a valid value.
        Default: False
    warn_only : bool
        Whether to only issue a warning instead of raising an error when validation fails.
        Default: False
    """

    def __init__(self, *, min_value=None, max_value=None, allow_nan=False, warn_only=False):
        super().__init__(warn_only=warn_only)
        self.min_value = min_value if min_value is not None else -np.inf
        self.max_value = max_value if max_value is not None else np.inf
        self.allow_nan = allow_nan

        self.error_message = f"Values must be between {self.min_value} and {self.max_value}"
        if self.allow_nan:
            self.error_message += " or NaN"
        else:
            self.error_message += " and not NaN"

    def check_valid(self, values):
        """Check if the given values fall within the specified range and are not NaN.

        Parameters
        ----------
        values : np.ndarray
            The values to check.

        Returns
        -------
        np.ndarray of bool
            A mask of boolean values indicating which elements are valid.
        """
        invalid = (values < self.min_value) | (values > self.max_value)
        if not self.allow_nan:
            invalid |= np.isnan(values)
        return ~invalid
