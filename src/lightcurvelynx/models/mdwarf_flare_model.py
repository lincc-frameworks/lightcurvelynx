"""Models to simulate M-Dwarf Flares."""

import warnings

import numpy as np
from astropy import units as u  # angstroms, nanojanskies for flux density
from citation_compass import CiteClass, cite_function
from scipy import special

from lightcurvelynx import _LIGHTCURVELYNX_BASE_DATA_DIR
from lightcurvelynx.astro_utils.black_body import eval_blackbody_aa_k
from lightcurvelynx.astro_utils.passbands import Passband
from lightcurvelynx.astro_utils.pzflow_node import PZFlowNode
from lightcurvelynx.base_models import ParameterizedNode
from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.math_nodes.ra_dec_sampler import MilkyWayCoordSampler
from lightcurvelynx.models.physical_model import SEDModel
from lightcurvelynx.utils.parameter_validators import RangeValidator


class MDwarfFlareModel(SEDModel):
    """An M-Dwarf Flare Model. The spectrum is modeled as a modified black body,
    where the flare is ~twice (or balmer_jump_ratio) as intense below the Balmer jump
    wavelength.

    The time evolution of the M-Dwarf is modeled as in Mendoza et al. (2022),
    with free parameters for amplitude and full width half max of the flare.
    The SED and time evolution are treated as independent, with the normalized amplitude
    of the flare from the Mendoza model multiplied by the flare's contribution to the SED
    (and added to the star's constant contribution).

    Parameterized values include:

    * dec - The object's declination in degrees. [from BasePhysicalModel]
    * distance - The object's luminosity distance in pc. [from BasePhysicalModel]
    * ra - The object's right ascension in degrees. [from BasePhysicalModel]
    * redshift - The object's redshift. [from BasePhysicalModel]
    * t0 - The t0 of the zero phase, date. [from BasePhysicalModel]
    * star_temp - The temperature of the star in kelvins.
    * star_radius - The radius of the star in cm.
    * flare_fwhm - The full width half max of the flare in time (days).
    * flare_temp - The temperature of the cold part of the flare in kelvins.
    * balmer_jump_ratio - the ratio of the spectral intensity`
        below the Balmer jump wavelength (3645Å) to above the Balmer jump wavelength

    Parameters
    ----------
    star_temp : parameter, optional
        The temperature of the star in Kelvins.
        If not provided, the model uses samples from the default pzflow model.
    star_radius : parameter, optional
        The radius of the star in cm.
        If not provided, the model uses samples from the default pzflow model.
    flare_fwhm : parameter, optional
        The full width half max of the flare in time (days).
        If not provided, the model uses samples from the default pzflow model.
    flare_amplitude: parameter, optional
        The maximum amplitude of the flare, relative to star flux.
        If not provided, the model uses samples from the default pzflow model.
    flare_temp : parameter, optional
        The temperature of the cold part of the flare in Kelvins.
        If not provided, uniform-randomly sampled between 9000 and 14000 K.
    balmer_jump_ratio : parameter, optional
        The ratio of the spectral intensity below the balmer jump to above the
        balmer line (3645Å). If not provided, the model uses a default of 2.0.
    """

    def __init__(
        self,
        *,
        star_temp=None,
        star_radius=None,
        flare_fwhm=None,
        flare_amplitude=None,
        flare_temp=None,
        balmer_jump_ratio=None,
        MOC=None,
        **kwargs,
    ):
        # Check for cases where distance will be auto-computed from redshift and cosmology.
        # This happens in the parent class if distance is not explicitly provided,
        # but redshift and cosmology are available.
        if (
            (kwargs.get("distance") is None)
            and (kwargs.get("redshift") is not None)
            and (kwargs.get("cosmology") is not None)
        ):
            warnings.warn(
                "Distance is not provided, but will be computed from redshift "
                "and cosmology. This may not match the expected distribution for "
                "Galactic m-dwarf flares."
            )
        if kwargs.get("MOC") is not None and kwargs.get("distance") is not None:
            warnings.warn(
                "MOC is provided, but will not be used. To use MOC, set distance, ra, and dec to None"
            )

        super().__init__(**kwargs)

        if star_temp is None or star_radius is None or flare_fwhm is None or flare_amplitude is None:
            # must have put in all or none of the params
            if (
                star_temp is not None
                or star_radius is not None
                or flare_fwhm is not None
                or flare_amplitude is not None
            ):
                raise ValueError(
                    "must enter all or none of star_temp, star_radius, flare_fwhm, and flare_amplitude"
                )
            try:
                from pzflow import Flow
            except ImportError as err:  # pragma: no cover
                raise ImportError(
                    "pzflow package is not installed by default. You can install it with "
                    "`pip install pzflow` or `conda install conda-forge::pzflow`."
                ) from err
            flow = Flow.from_file(_LIGHTCURVELYNX_BASE_DATA_DIR / "model_files/flare_flow.pzflow.pkl")
            node = PZFlowNode(flow)
            # the node has them in log space
            star_temp = BasicMathNode("10 ** log_teff", log_teff=node.logTeff)
            # converting from solar radii to cm
            star_radius = BasicMathNode("10 ** log_radius * 6.96e10", log_radius=node.logRadius)

            flare_fwhm = BasicMathNode("10 ** log_fwhm", log_fwhm=node.logFWHM)
            flare_amplitude = BasicMathNode("10 ** log_amp", log_amp=node.logAmp)

        if flare_temp is None:
            flare_temp = NumpyRandomFunc("uniform", low=9000, high=14000)  # default, Kelvin

        if balmer_jump_ratio is None:
            balmer_jump_ratio = 2  # default

        self.add_parameter(
            "star_temp",
            value=star_temp,
            validators=RangeValidator(min_value=0.0),  # Can't be negative
            description="The temperature of the star in Kelvins.",
        )

        self.add_parameter(
            "star_radius",
            value=star_radius,
            validators=RangeValidator(min_value=0.0),  # Can't be negative
            description="The radius of the star in cm.",
        )
        self.add_parameter(
            "flare_fwhm",
            value=flare_fwhm,
            validators=RangeValidator(min_value=1e-30),  # Can't be zero or negative
            description="The FWHM of the flare in days",
        )
        self.add_parameter(
            "flare_amplitude",
            value=flare_amplitude,
            description="The amplitude of the flare relative to the star.",
        )
        self.add_parameter(
            "balmer_jump_ratio",
            value=balmer_jump_ratio,
            validators=RangeValidator(min_value=0.0),  # Can't be negative
            description=(
                "The ratio of the spectral intensity below the Balmer jump "
                "wavelength (3645Å) to above the Balmer jump (which is a blackbody at "
                "flare_temp)"
            ),
        )
        self.add_parameter(
            "flare_temp",
            value=flare_temp,
            validators=RangeValidator(min_value=0.0),  # Can't be negative
            description="The temperature of the cold part of the flare in kelvins.",
        )
        if not self.has_valid_param("distance"):
            sampler = MilkyWayCoordSampler(survey_footprint=MOC)
            self.set_parameter("distance", value=sampler.distance_pc)
            if self.has_valid_param("ra") or self.has_valid_param("dec"):
                warnings.warn(
                    "Overwriting RA and Dec to match our distance distribution -\n"
                    "to avoid this, input all three values"
                )
            self.set_parameter("ra", value=sampler.ra)
            self.set_parameter("dec", value=sampler.dec)

        # Download the passband once to use later and extract the wavelengths.
        self._tess_band = Passband.from_svo("TESS/TESS.Red")
        self._tess_waves = self._tess_band.waves

        # The peak of the flare is the flare equation at time 0. Since it is
        # independent of the parameters, we can evaluate it once and cache it.
        self._peak_value = self._flare_eqn(np.array([0]))[0]

    @cite_function
    def _flare_eqn(self, time):
        """
        The equation that defines the shape for the Continuous Flare Model.
        From Tovar Mendoza et al. (2022) DOI 10.3847/1538-3881/ac6fe6
        Code adapted from https://github.com/lupitatovar/Llamaradas-Estelares under MIT License.

        Parameters
        ----------
        time : 1-d numpy.ndarray
            The time array to evaluate the flare over, in days relative to peak

        Returns
        -------
        flare : 1-d numpy.ndarray
            The flux of the flare model evaluated at each time

        References
        -----------
        Tovar Mendoza et al. (2022) DOI 10.3847/1538-3881/ac6fe6
        """
        # Values were fit & calculated using MCMC 256 walkers and 30000 steps
        A, B, C, D1, D2, f1 = [
            0.9687734504375167,
            -0.251299705922117,
            0.22675974948468916,
            0.15551880775110513,
            1.2150539528490194,
            0.12695865022878844,
        ]

        # We include the corresponding errors for each parameter from the MCMC analysis

        # A_err, B_err, C_err, D1_err, D2_err, f1_err = [
        #     0.007941622683556804,
        #     0.0004073709715788909,
        #     0.0006863488251125649,
        #     0.0013498012884345656,
        #     0.00453458098656645,
        #     0.001053149344530907,
        # ]

        f2 = 1 - f1

        eqn = (
            (1 / 2)
            * np.sqrt(np.pi)
            * A
            * C
            * f1
            * np.exp(-D1 * time + ((B / C) + (D1 * C / 2)) ** 2)
            * special.erfc(((B - time) / C) + (C * D1 / 2))
        ) + (
            (1 / 2)
            * np.sqrt(np.pi)
            * A
            * C
            * f2
            * np.exp(-D2 * time + ((B / C) + (D2 * C / 2)) ** 2)
            * special.erfc(((B - time) / C) + (C * D2 / 2))
        )
        return eqn

    @cite_function
    def _flare_model(self, time, tpeak, flare_fwhm, *, normalize=True):
        """
        The (peak-normalized) Continuous Flare Model evaluated for single-peak (classical)
        flare events. Assumes Kepler bandpass; later modified to use parameters from TESS.

        Code adapted from https://github.com/lupitatovar/Llamaradas-Estelares under
        the MIT License.

        References
        ----------
        Tovar Mendoza et al. (2022) DOI 10.3847/1538-3881/ac6fe6
        Davenport et al. (2014) http://arxiv.org/abs/1411.3723
        Jackman et al. (2018) https://arxiv.org/abs/1804.03377

        Parameters
        ----------
        time : 1-d numpy.ndarray
            The time array to evaluate the flare over (days)
        tpeak : float
            The center time of the flare peak (days)
        flare_fwhm : float
            The Full Width at Half Maximum, timescale of the flare
            (scaling of the time array)
        normalize : bool, optional
            Whether to normalize the flare to have a peak of 1.0 (default is True)

        Returns
        -------
        flare : 1-d numpy.ndarray
            The flux of the flare model evaluated at each time

            A continuous flare template whose shape is defined by
            the convolution of a Gaussian and double exponential
            and can be parameterized by three parameters: center time (tpeak), FWHM, and ampitude
        """
        # Shift and scale the times relative to tpeak and clip, so we avoid numerical issues
        # with extreme values
        t_new = (time - tpeak) / flare_fwhm
        t_new = np.maximum(t_new, -200)

        # Compute the flare equation and normalize if needed.
        flare = self._flare_eqn(t_new)
        if normalize:
            flare /= self._peak_value
        return flare

    def _build_spectrum_bb_with_balmer(self, wavelengths, temp_low=9000, balmer_jump_ratio=2):
        """
        Makes a spectrum for the flare temperature:
        Blackbody at 9000 K (default) where below the balmer jump,
        the intensity is twice (or balmer_jump_ratio) as high

        returns units: erg / (Hz s sr cm**2 )

        Parameters
        ----------
        wavelengths : np.ndarray
            Wavelength values in Angstroms.
        temp_low : float
            Temperature for the blackbody spectrum in Kelvin.
            default: 9000
        balmer_jump_ratio : float
            the multiplicative factor that the blackbody spectrum is multiplied by below
            the Balmer jump wavelength of 3645Å
            default: 2

        Returns
        -------
        Intensity : np.ndarray
            flare spectrum. units: erg / (Hz s sr cm**2 )
        """
        intensity = eval_blackbody_aa_k(temp_low, wavelengths)
        balmer_jump = 3645  # angstroms
        intensity[wavelengths < balmer_jump] *= balmer_jump_ratio
        return intensity * u.erg / u.s / u.cm**2 / u.Hz / u.steradian

    def _tess_band_integrate(self, spectrum):
        """
        Collapse a spectrum onto the TESS band: total_flux = integral of
        spectrum(lambda) * T(lambda) dlambda / lambda .

        Parameters
        ----------
        spectrum : numpy.ndarray
            Wavelength axis at `axis`. Should be in terms of frequency

        Returns
        -------
        Quantity
            The spectrum with the wavelength axis integrated out
            (tess's wavelengths) in units of erg/(Hz s sr cm^2)
        """
        return self._tess_band.fluxes_to_bandflux(np.r_[[spectrum]]).item()

    def _quiescent_flux_no_distance(self, temp_star, wavelengths):
        """
        Quiescent stellar spectral intensity. it's a blackbody

        Parameters
        ----------
        temp_star : float
            The temperature of the star in Kelvin.
        wavelengths : np.ndarray
            Wavelength values in Angstroms.

        Returns
        -------
        Quantity
            The spectrum in units of erg/(Hz s sr cm^2).
        """
        I_lam = eval_blackbody_aa_k(temp_star, wavelengths)
        return I_lam * u.erg / u.s / u.cm**2 / u.Hz / u.steradian

    def compute_sed(self, times, wavelengths, graph_state):
        """Draw effect-free observer frame flux densities.

        Reconstructs the flare's spectral flux F(lambda, t)
        from TESS-fit light-curve parameters,
        using the Tovar Mendoza (2022) time-domain shape
        and a blackbody+balmer jump spectral shape.

        equation : pi R_star**2 [(int of I_star P_tess dlam/lam) / (int of I_flare P_tess dlam/lam)]
        * lcmodel of t * I_flare

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        wavelengths : numpy.ndarray, optional
            A length N array of observer frame wavelengths (in angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of observer frame SED values (in nJy).
        """
        params = self.get_local_params(graph_state)  # has everything that was instantiated

        # adding the units for radius
        constants = np.pi * params["star_radius"] ** 2 * u.sr * (u.cm**2)

        # Compute the shape of the flare we are going to apply.
        norm_shape = self._flare_model(times, params["t0"], params["flare_fwhm"])
        norm_shape = norm_shape * params["flare_amplitude"]

        # Compute the flare spectrum in the TESS band and full wavelength range.
        I_flare_for_tess = self._build_spectrum_bb_with_balmer(
            wavelengths=self._tess_waves,
            temp_low=params["flare_temp"],
            balmer_jump_ratio=params["balmer_jump_ratio"],
        )
        I_flare_full = self._build_spectrum_bb_with_balmer(
            wavelengths=wavelengths,
            temp_low=params["flare_temp"],
            balmer_jump_ratio=params["balmer_jump_ratio"],
        )
        integral_flare = self._tess_band_integrate(I_flare_for_tess)

        # Compute the quiescent stellar flux in the TESS band and full wavelength range.
        I_star_for_tess = self._quiescent_flux_no_distance(
            params["star_temp"],
            wavelengths=self._tess_waves,
        )
        I_star_full = self._quiescent_flux_no_distance(
            params["star_temp"],
            wavelengths=wavelengths,
        )
        integral_star = self._tess_band_integrate(I_star_for_tess)

        flux_flare_no_distance = (
            constants * (integral_star / integral_flare) * norm_shape[:, None] * I_flare_full[None, :]
        )
        q_no_distance = I_star_full * constants

        total_no_distance = q_no_distance[None, :] + flux_flare_no_distance  # erg/s/AA, no D yet
        distance = params["distance"]
        if not isinstance(distance, u.Quantity):
            distance = distance * u.parsec

        total_flux_at_earth = total_no_distance / ((distance.to(u.cm)) ** 2)
        flux_density = (total_flux_at_earth).to(
            u.nJy, equivalencies=u.spectral_density(wavelengths[:, None] * u.AA)
        )
        return flux_density


class MDwarfSamplerKowalski2013(ParameterizedNode, CiteClass):
    """Sampler for M dwarf flare parameters based on Kowalski et al. (2013).

    This is a node that samples and generates values for the following parameters:

    * t_peak: Blackbody temperature of the flare component (in Kelvin). Estimated using a normal
      distribution with mean=11111 and standard deviation=1744 based on Table 7 of
      Kowalski et al. (2013).
    * balmer_jump_ratio: Balmer jump ratio of the flare component. Estimated using a uniform
      distribution with low=1.03 and high=2.04 based on Kowalski et al. (2013).

    References
    ----------
    Parameters sampled from Table 7 and 8 of Kowalski et al. (2013).
    DOI: 10.1088/0067-0049/207/1/15
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_parameter(
            "t_peak",
            NumpyRandomFunc("normal", loc=11111, scale=1744),
            description="Blackbody temperature of the flare component (in Kelvin).",
        )

        # Table 8 of Kowalski et al. (2013) gives a samples of HB flux/Total flux. If we
        # denote the extra Balmer flux as b and the base flux as a, then the given ratio
        # is r = b / (b + a). The Balmer jump ratio we need is R = (b + a) / a. We can
        # then express the Balmer jump ratio in terms of r as R = 1 / (1 - r) and use this
        # relation to convert the bounds from r in [0.03, 0.51] to the corresponding bounds
        # for R in (1.03, 2.04). Since Table 8 has too few points to reliably determine the
        # distribution, we just sample uniformly from this range.
        self.add_parameter(
            "balmer_jump_ratio",
            NumpyRandomFunc("uniform", low=1.03, high=2.04),
            description="Balmer jump ratio of the flare component.",
        )
