import numpy as np
from astropy import constants as const
from astropy import units as u

# Precompute the scale factor to convert Angstrom to Hz. The full equation
# is freq = _SPEED_OF_LIGHT_AA_HZ / wavelength, where wavelength is in
# Angstroms and freq is in Hz.
_SPEED_OF_LIGHT_AA_HZ = const.c.to_value(u.Hz * u.AA)


def black_body_luminosity_density_per_solid(temperature, radius, wavelengths):
    """Calculate the black-body luminosity density per solid angle.

    It is L_nu / (4 pi) for a spherical isotropic source.

    Parameters
    ----------
    temperature : float
        The effective temperature of the star, in kelvins.
    radius : float
        The radius of the star, in cm.
    wavelengths : numpy.ndarray
        A length N array of wavelengths, in cm.

    Returns
    -------
    luminosity_density : numpy.ndarray
        A length N array of luminosity density values.
        Output is in CGS units of erg/s/Hz/steradian.

    Note
    ----
    lightcurvelynx adopts nJy as the unit of flux density, so the output of this
    function may need to be converted to compatible units,
    e.g. multiply by 10^32.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        intensity_per_freq = eval_blackbody_aa_k(
            temperature,  # Temperature is already in kelvins
            wavelengths * 1e8,  # Convert cm to Angstroms
        )  # In CGS units of erg/s/cm^2/Hz/steradian

    # In the Wien tail, finite-precision evaluation can overflow in intermediate
    # expm1 calculations; physically this corresponds to near-zero intensity.
    intensity_per_freq = np.nan_to_num(intensity_per_freq, nan=0.0, posinf=0.0, neginf=0.0)
    # Integral over solid angle, on surface of sphere
    surface_flux = intensity_per_freq * np.pi
    # Multiply to total area (4pi r^2) and divide by 4pi steradians,
    # e.g. multiply by r^2.
    surface_area_per_solid_angle = radius**2
    return surface_flux * surface_area_per_solid_angle


def eval_blackbody_aa_k(temp, wave):
    """Evaluate the blackbody flux density for a given temperature and at
    given wavelengths using the Planck function in terms of frequency.

    Note
    ----
    This function is faster than astropy's BlackBody evaluation, but requires
    the input to be in the correct units already (wavelengths in Angstroms
    and temperature in kelvins).

    Parameters
    ----------
    temp : float or np.ndarray
        The effective temperature of the blackbody, in kelvins.
    wave : numpy.ndarray
        A length N array of wavelengths, in Angstroms.

    Returns
    -------
    flux_density : numpy.ndarray
        If the input temperature was a scalar, the output will be a length N array.
        If the input temperature was an length T array, the output be a 2D array with
        shape (T, N), where N is the number of wavelengths.
        Output is in CGS units of erg/s/cm^2/Hz/steradian.
    """
    # Make the temperature a T x 1 array.
    scalar_temp = np.isscalar(temp)
    if scalar_temp:
        temp = np.array([[temp]])
    elif temp.ndim == 1:
        temp = temp[:, np.newaxis]
    elif temp.ndim != 2 or temp.shape[1] != 1:
        raise ValueError("Temperature array must be 1D or 2D with shape (T, 1).")

    # Make the wavelength a 1 x N array.
    if wave.ndim == 1:
        wave = wave[np.newaxis, :]
    elif wave.ndim != 2 or wave.shape[0] != 1:
        raise ValueError("Wavelength array must be 1D or 2D with shape (1, N).")

    # Add basic validation for input parameters.
    if temp.size == 0:
        raise ValueError("At least one temperature must be provided.")
    if np.any(temp < 0):
        raise ValueError("Temperature must be >= 0.")

    if wave.size == 0:
        raise ValueError("At least one wavelength must be provided.")
    if np.any(wave <= 0):
        raise ValueError("Wavelengths must be positive.")

    # Clip the temperature to be non-zero to avoid division by zero in the exponent.
    # This won't affect the physical correctness significantly, as temperatures this
    # low are effectively zero for the purposes of blackbody radiation.
    temp = np.clip(temp, 1e-10, None)

    # Compute the frequency corresponding to each wavelength in Angstroms in Hz.
    # (Hz * Angstrom) / Angstrom = Hz.
    freq_hz = _SPEED_OF_LIGHT_AA_HZ / wave

    # Evaluate the Planck function in terms of frequency with the following units:
    # frequency (freq_hz) is in Hz, temperature (temp) is in K, Planck constant (h)
    # is in erg s, Boltzmann constant (k_B) is in erg/K. The formula gives the output
    # in CGS units of erg/s/cm^2/Hz/steradian.
    exponent = const.h.cgs.value * freq_hz / (const.k_B.cgs.value * temp)

    # Compute the frequency factor = 2hν³/c² for all frequencies, broadcast
    # to match the shape of the exponent, so we can safely operate element-wise
    # with it.
    factor = 2.0 * const.h.cgs.value * freq_hz**3 / const.c.cgs.value**2
    factor = np.broadcast_to(factor, exponent.shape)

    # If the exponent is not large (< 100), we can safely use the standard Planck
    # function B_ν ≈ 2hν³/c² / (exp(hν/kT) - 1). Otherwise, we use the Wien
    # approximation (B_ν ≈ 2hν³/c² * exp(-hν/kT)) to avoid an overflow in expm1.
    plank_mask = exponent <= 100.0
    bb_cgs = np.zeros_like(exponent, dtype=float)
    bb_cgs[plank_mask] = factor[plank_mask] / np.expm1(exponent[plank_mask])
    if np.any(~plank_mask):
        bb_cgs[~plank_mask] = factor[~plank_mask] * np.exp(-exponent[~plank_mask])

    # If the input temperature was a scalar, flatten the output back to
    # a length N array, where N is the number of wavelengths.
    if scalar_temp:
        bb_cgs = bb_cgs.flatten()

    return bb_cgs
