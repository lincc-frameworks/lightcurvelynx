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
    temp : float
        The effective temperature of the blackbody, in kelvins.
    wave : numpy.ndarray
        A length N array of wavelengths, in Angstroms.

    Returns
    -------
    flux_density : numpy.ndarray
        A length N array of blackbody flux density values.
        Output is in CGS units of erg/s/cm^2/Hz/steradian.
    """
    # Add basic validation for input parameters.
    if temp < 0:
        raise ValueError("Temperature must be >= 0.")
    if temp == 0.0:
        return np.zeros_like(wave)
    if np.any(wave <= 0):
        raise ValueError("Wavelengths must be positive.")

    # Compute the frequency corresponding to each wavelength in Angstroms in Hz.
    # (Hz * Angstrom) / Angstrom = Hz.
    freq_hz = _SPEED_OF_LIGHT_AA_HZ / wave

    # Evaluate the Planck function in terms of frequency with the following units:
    # frequency (freq_hz) is in Hz, temperature (temp) is in K, Planck constant (h)
    # is in erg s, Boltzmann constant (k_B) is in erg/K. The formula gives the ouput
    # in CGS units of erg/s/cm^2/Hz/steradian.
    exponent = const.h.cgs.value * freq_hz / (const.k_B.cgs.value * temp)

    # Use Wien approximation (B_ν ≈ 2hν³/c² * exp(-hν/kT)) when exponent is large
    # (which can happen for very low wavelengths or temperatures) to avoid an overflow
    # in expm1.
    wien_threshold = 100.0
    wien_regime_mask = exponent > wien_threshold
    bb_cgs = np.zeros_like(exponent, dtype=float)

    # Rayleigh-Jeans and intermediate regimes: use expm1 for numerical stability.
    if np.any(~wien_regime_mask):
        inner_value = np.expm1(exponent[~wien_regime_mask])
        bb_cgs[~wien_regime_mask] = (
            2.0 * const.h.cgs.value * freq_hz[~wien_regime_mask] ** 3 / (const.c.cgs.value**2 * inner_value)
        )

    # Wien regime: use Wien approximation with direct exponential.
    if np.any(wien_regime_mask):
        bb_cgs[wien_regime_mask] = (
            2.0
            * const.h.cgs.value
            * freq_hz[wien_regime_mask] ** 3
            / const.c.cgs.value**2
            * np.exp(-exponent[wien_regime_mask])
        )

    return bb_cgs
