import warnings

import numpy as np
from astropy import constants as const
from astropy import units as u
from citation_compass import CiteClass
from scipy.integrate import solve_ivp

from lightcurvelynx.astro_utils.black_body import eval_blackbody_aa_k
from lightcurvelynx.astro_utils.redshift import rest_to_obs_flux
from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.physical_model import SEDModel

# Precompute constants that are used repeatedly in this model. Since solve_ivp
# calls the functions many times, the conversion from AstroPy units to cgs units
# may be done many times. Precomputing these constants in cgs units
# saves time during the integration process.
_C_CGS = const.c.cgs.value  # speed of light in cm/s
_G_CGS = const.G.cgs.value  # gravitational constant in cgs units
_M_SUN_CGS = const.M_sun.cgs.value  # solar mass in grams
_R_SUN_CGS = const.R_sun.cgs.value  # solar radius in cm
_SIGMA_SB_CGS = const.sigma_sb.cgs.value  # Stefan-Boltzmann constant in cgs units


class LFBOTModel(SEDModel, CiteClass):
    """A Luminous Fast Blue Optical Transient (LFBOT) Model.

    The time evolution of the LFBOT is as modeled in Metzger 2022,
    which models a LFBOT as a merger between a Wolf-Rayet star
    and a black hole. The energy produced in this merger comes from
    a slow, equatorial outflow of mass and a fast, polar outflow of
    mass, so there are a slow and fast component contributing to the
    luminosity.

    Parameterized values include:

    * dec - The object's declination in degrees. [from BasePhysicalModel]
    * distance - The object's luminosity distance in pc. [from BasePhysicalModel]
    * ra - The object's right ascension in degrees. [from BasePhysicalModel]
    * redshift - The object's redshift. [from BasePhysicalModel]
    * t0 - The time of the merger, date. [from BasePhysicalModel]
    * WR_mass - The mass of the progenitor Wolf-Rayet star in solar masses.
    * BH_mass - The mass of the progenitor black hole in solar masses.
    * alpha - The viscosity of the accretion disk.
    * theta0 - The aspect ratio of the accretion disk.
    * p - The outflow index which helps describe the mass loss rate
    * eta - Engine efficiency
    * Mslow - Mass of the slow outflow in solar masses
    * vslow - Velocity of the slow outflow in cm/s
    * kap_slow - Opacity of the slow outflow in cm^2/g
    * Mfast - Mass of the fast outflow in solar masses
    * vfast - Velocity of the fast outflow as a fraction of the speed of light c
    * kap_fast - Opacity of the fast outflow in cm^2/g
    * phi0 - Solid angle fraction of slow outflow
    * N_orb - The number of orbits before the Wolf-Rayet-black hole merger

    Parameters
    ----------
    WR_mass : parameter, optional
        The mass of the Wolf-Rayet progenitor in solar masses. If not provided,
        uniform-randomly sampled from the range 10-40 solar masses.
    BH_mass : parameter, optional
        The mass of the black hole progenitor in solar masses. If not provided,
        uniform-randomly sampled from the range 1-20 solar masses.
    alpha : parameter, optional
        The effective viscosity of the accretion disk.
        Defaults to 0.03.
    theta0 : parameter, optional
        The aspect ratio of the accretion disk.
        Defaults to 0.33.
    p : parameter, optional
        The outflow index, defining the exponential relationship
        between mass loss and radius: dM/dt ~ r^p
        Defaults to 0.6.
    eta: parameter, optional
        Efficiency of conversion of mass into energy of accreted matter
        in E_acc ~ eta*M_acc*c^2
        Defaults to 0.03.
    Mslow: parameter, optional
        The mass of the slow-moving equatorial outflow in solar masses.
        Defaults to 9.8 solar mass.
    vslow: parameter, optional
        The speed of the slow-moving equatorial outflow in cm/s
        Defaults to 3.0e8 cm/s.
    kap_slow: parameter, optional
        The opacity of the slow-moving equatorial outflow in cm^2/g
        Defaults to 0.03 cm^2/g.
    Mfast: parameter, optional
        The mass of the fast-moving polar outflow in solar masses,
        constrained to be less than or equal to 1 solar mass.
        Defaults to 0.1 solar mass.
    vfast: parameter, optional
        The speed of the fast-moving polar outflow as a fraction of
        the speed of light.
        Defaults to 0.2.
    kap_fast: parameter, optional
        The opacity of the fast-moving polar outflow in cm^2/g.
        Defaults to 0.2 cm^2/g.
    phi0: parameter, optional
        Solid angle fraction of the slow outflow.
        Defaults to 0.5
    N_orb: parameter, optional
        Number of orbits before merger.
        Defaults to 30.

    References
    ----------
    Brian D. Metzger (2022) DOI: 10.3847/1538-4357/ac6d59
    """

    def __init__(
        self,
        *,
        WR_mass=None,  # wolf-rayet star mass in solar masses
        BH_mass=None,  # in solar masses
        alpha=0.03,  # disk viscosity
        theta0=0.33,  # aspect ratio
        p=0.6,  # outflow index, Mdot(r) ~ r^p
        eta=0.03,  # engine efficiency
        Mslow=9.8,  # in Msun
        vslow=3.0e8,  # in cm/s
        kap_slow=0.03,  # cm2/g
        Mfast=0.1,  # in Msun
        vfast=0.2,  # fraction of c
        kap_fast=0.2,  # cm2/g
        phi0=0.5,  # solid-angle fraction of slow outflow
        N_orb=30,  # number of orbits before merger
        **kwargs,
    ):

        super().__init__(**kwargs)

        if WR_mass is None:
            WR_mass = NumpyRandomFunc("uniform", low=10, high=40)
        if BH_mass is None:
            BH_mass = NumpyRandomFunc("uniform", low=1, high=20)

        self.add_parameter(
            "WR_mass",
            value=WR_mass,
            description="The mass of the progenitor Wolf-Rayet star, in solar masses",
        )
        self.add_parameter(
            "BH_mass",
            value=BH_mass,
            description="The mass of the progenitor black hole, in solar masses",
        )
        self.add_parameter("alpha", value=alpha, description="Disk viscosity")
        self.add_parameter("theta0", value=theta0, description="Aspect ratio")
        self.add_parameter("p", value=p, description="Outflow index")
        self.add_parameter("eta", value=eta, description="Engine efficiency factor")
        self.add_parameter("Mslow", value=Mslow, description="Mass of 'slow' part of system")
        self.add_parameter("vslow", value=vslow, description="Velocity of slow outflow")
        self.add_parameter("kap_slow", value=kap_slow, description="Opacity of slow outflow")
        self.add_parameter("Mfast", value=Mfast, description="Mass of 'fast' outflow")
        self.add_parameter("vfast", value=vfast, description="Velocity of fast outflow")
        self.add_parameter("kap_fast", value=kap_fast, description="Opacity of fast outflow")
        self.add_parameter("phi0", value=phi0, description="Solid-angle fraction of slow outflow")
        self.add_parameter("N_orb", value=N_orb, description="Number of orbits before merger")
        self.add_parameter(
            "WR_R",
            value=BasicMathNode("0.8 * (WR_mass / 10) ** 0.58", WR_mass=WR_mass),
            description="Radius of the WR star (pre-merger)",
        )

        if kwargs.get("redshift") is not None and kwargs.get("distance") is not None:
            warnings.warn("Please provide only one of redshift or distance")
        if kwargs.get("redshift") is not None and kwargs.get("cosmology") is None:
            warnings.warn("Must provide a cosmology to go with your redshift!")

    def minphase(self, graph_state=None, **kwargs):
        """Get the minimum phase of the model (in days relative to t0).

        Parameters
        ----------
        graph_state : GraphState, optional
            An object mapping graph parameters to their values. If provided, the sncosmo
            model parameters will be updated based on this graph state before returning bounds.
        **kwargs : dict
            Additional keyword arguments, not used in this method.

        Returns
        -------
        minphase : float or None
            The minimum phase of the model (in days relative to t0). Always
            0.0 for this model.
        """
        return 0

    def _lum_acc(self, t, state):
        """
        The equation describing the luminosity of the fast-outflow disk
        resulting from the Wolf Rayet star-black hole merger.
        From Brian D. Metzger (2022) DOI: 10.3847/1538-4357/ac6d59

        Parameters
        ----------
        t : float
            The time at which to evaluate the luminosity, seconds
        state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        L_acc : float
            The luminosity from the fast outflow at time t in ergs/s
        """
        params = self.get_local_params(state)
        Rd0 = 2.6 * params["WR_R"] * _R_SUN_CGS / 2
        Rin = 6 * _G_CGS * params["BH_mass"] * _M_SUN_CGS / _C_CGS**2

        t_visc0 = (1 / (params["alpha"] * params["theta0"] ** 2)) * np.sqrt(
            Rd0**3 / (_G_CGS * params["BH_mass"] * _M_SUN_CGS)
        )

        tt = np.maximum(t, t_visc0)
        Mdot0 = params["WR_mass"] * _M_SUN_CGS / (t_visc0)

        Mdot_bh = (Mdot0 / 3) * (Rin / Rd0) ** params["p"] * (tt / t_visc0) ** (-4 * (params["p"] + 1) / 3)
        L_acc0 = params["eta"] * Mdot_bh * _C_CGS**2

        L_acc = L_acc0 * np.exp(-((tt / t_visc0) ** 0.28))
        return L_acc

    def _lum_shock(self, t, state):
        """
        The equation describing the luminosity from the shock interaction of
        the Wolf-Rayet ejecta and the CSM.
        From Brian D. Metzger (2022) DOI: 10.3847/1538-4357/ac6d59

        Parameters
        ----------
        t : float
            The time at which to evaluate the luminosity, seconds
        state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        L_sh : float
            The luminosity from the shock interaction at time t,
            ergs/s
        """
        params = self.get_local_params(state)

        a_rlof = 2.6 * params["WR_R"] * _R_SUN_CGS
        Mpre = 0.1 * params["WR_mass"] * _M_SUN_CGS
        vpre = 0.5 * params["vslow"]

        P_orb = (
            2 * np.pi * np.sqrt(a_rlof**3 / (_G_CGS * (params["WR_mass"] + params["BH_mass"]) * _M_SUN_CGS))
        )
        t_run = params["N_orb"] * P_orb

        L_sh = (
            0.5 * Mpre * params["vslow"] ** 3 / (vpre * t_run) * np.exp(-params["vslow"] * t / (vpre * t_run))
        )
        return L_sh

    def _rhs(self, lnt, y, state):
        """
        The right hand side of equation describing the gradient of thermal
        energy resulting from the merger.
        From Brian D. Metzger (2022) DOI: 10.3847/1538-4357/ac6d59

        Parameters
        ----------
        lnt : float
            The natural log of the time at which to evaluate the
            luminosity, seconds
        y : list
            The initial values of E_eq and E_pol
        state : GraphState
             An object mapping graph parameters to their values.

        Returns
        -------
        [t * dE_eq, t * dE_pol] : list
            Incremental change in thermal energy, from equatorial mass flow
            and polar mass flow.
            ergs * s

        References
        -----------
        Brian D. Metzger (2022) DOI: 10.3847/1538-4357/ac6d59
        """
        t = np.exp(lnt)
        E_eq, E_pol = y
        params = self.get_local_params(state)
        R = params["vslow"] * t
        kapX = 2 * params["kap_fast"]  # X-ray opacity
        tdiff = params["Mslow"] * _M_SUN_CGS * params["kap_slow"] / (4 * np.pi * R * _C_CGS)
        Lopt_sh = E_eq / (tdiff + R / _C_CGS)

        dE_eq = -E_eq / t - Lopt_sh + self._lum_shock(t, state)

        R = params["vfast"] * _C_CGS * t

        if params["Mfast"] > 1.0:
            raise ValueError("Mfast must be less than or equal to 1 solar mass.")

        tdiff = params["Mfast"] * _M_SUN_CGS * params["kap_fast"] / (4 * np.pi * R * _C_CGS)

        Lopt_rep = E_pol / (tdiff + R / _C_CGS)
        tauX = params["Mfast"] * _M_SUN_CGS * kapX / (4 * np.pi * R**2)
        lum = self._lum_acc(t, state)
        Lth = (1 - params["phi0"]) * (1 - np.exp(-tauX)) * lum + params["phi0"] * lum
        dE_pol = -E_pol / t - Lopt_rep + Lth
        return [t * dE_eq, t * dE_pol]

    def _fbot_luminosity(self, times, state):
        """
        Calculates FBOT luminosity by solving differential equation described
        in Metzger 2022 for thermal energy and luminosity.

        Parameters
        ----------
        times : 1-d numpy.ndarray
            The times at which to evaluate the luminosity, seconds.
            This is times since t0.
        state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        [R_slow, R_fast] : list
            Contains the length T lists of radii of the slow and fast outflow
            (in cm) where T is the number of times.
        [L_slow, L_fast] : list
            Contains the length T lists of luminosities of the slow and fast
            outflow (in ergs/s) where T is the number of times.
        """
        params = self.get_local_params(state)
        starttime = min(1e-9, times[0])  # avoid taking the log of 0
        sol = solve_ivp(
            self._rhs,
            [np.log(starttime), np.log(times[-1])],
            [0.0, 0.0],
            args=(state,),
            method="DOP853",
            rtol=1e-6,
            atol=1e30,
            dense_output=True,
        )

        R_slow, R_fast = params["vslow"] * times, params["vfast"] * _C_CGS * times

        E_eq, E_pol = sol.sol(np.log(times))

        L_slow = E_eq / (
            (params["Mslow"] * _M_SUN_CGS * params["kap_slow"] / (4 * np.pi * R_slow * _C_CGS))
            + (R_slow / _C_CGS)
        )

        L_fast = E_pol / (
            (params["Mfast"] * _M_SUN_CGS * params["kap_fast"] / (4 * np.pi * R_fast * _C_CGS))
            + (R_fast / _C_CGS)
        )
        return [R_slow, R_fast], [L_slow, L_fast]

    def compute_sed(self, times, wavelengths, graph_state):
        """
        Constructs the SED by finding the blackbody temperature from luminosities
        of the slow and fast outflows over the times in the times array and finding
        the flux for a blackbody at those temperatures and the distance of the model

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        wavelengths : numpy.ndarray, optional
            A length N array of observer frame wavelengths (in Angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.

        Returns
        -------
        tot_flux_array : 2-d numpy.ndarray
            A length T x N matrix of observer frame SED values (in nJy).
        """
        state = graph_state
        params = self.get_local_params(graph_state)

        times_new = np.array(times - params["t0"]) * 86400.0  # time from merger in days to seconds

        if np.any(times_new <= 0.0):
            raise ValueError("The FBOTModel is only defined for times > t0.")

        Rs, Ls = self._fbot_luminosity(times_new, state)

        # Clamp luminosity to positive values to avoid invalid power calculation
        # In the Wien tail and near edge cases, luminosity can become very small or slightly
        # negative due to numerical precision; physically these correspond to negligible flux
        Ls_clamped = np.maximum(Ls, 1e-30)

        T_slow = (Ls_clamped[0] / (4 * np.pi * (Rs[0] ** 2) * _SIGMA_SB_CGS)) ** 0.25
        T_fast = (Ls_clamped[1] / (4 * np.pi * (Rs[1] ** 2) * _SIGMA_SB_CGS)) ** 0.25

        # Extract the distance value in parsecs and convert once to cm
        # and compute the squared value for the equation below.
        distance_parsec = params["distance"] * u.parsec
        dist_cm_sq = distance_parsec.to(u.cm) ** 2

        # Compute the flux from the blackbody emission for both slow and fast components
        # B_* is a T x W array, Rs[0] and Rs[1] are length T arrays of radii for slow and
        # fast components respectively.
        B_slow = eval_blackbody_aa_k(T_slow, wavelengths) * u.erg / u.s / u.cm**2 / u.Hz / u.steradian
        R_slow = np.broadcast_to(Rs[0][:, np.newaxis], (len(Rs[0]), len(wavelengths)))
        F_slow = (np.pi * ((R_slow * u.cm) ** 2) / dist_cm_sq) * u.sr * B_slow

        B_fast = eval_blackbody_aa_k(T_fast, wavelengths) * u.erg / u.s / u.cm**2 / u.Hz / u.steradian
        R_fast = np.broadcast_to(Rs[1][:, np.newaxis], (len(Rs[1]), len(wavelengths)))
        F_fast = (np.pi * ((R_fast * u.cm) ** 2) / dist_cm_sq) * u.sr * B_fast

        tot_flux_array = F_slow + F_fast
        return tot_flux_array.to_value(u.nJy)

    def peak_fluxes(
        self,
        graph_state,
        *,
        band_wavelengths=None,
        tmin_days=0.001,
        tmax_days=None,
        n_times=300,
    ):
        """Estimate the peak time and peak flux in each band.

        Note
        ----
        The parameters mix rest frame and observer frame as needed. Please
        pay attention to the descriptions below.

        Parameters
        ----------
        graph_state : GraphState
            An object mapping graph parameters to their values.
        band_wavelengths : dict, optional
            Maps band name -> effective wavelength (Angstroms) in the observer frame.
            Observer frame is used to be consistent with the instrument's perspective.
            Defaults to LSST ugrizy.
        tmin_days : float, optional
            The start of the search window in days since t0 in the rest frame. Rest frame
            is used to be consistent with model's inherent timescales.
            Default: 0.001
        tmax_days : float, optional
            The end of the search window in days since t0 in the rest frame. If None, the
            end point is set to 2x the slow diffusion-time estimate, sqrt(kappa M / (4 pi v c)).
            The rest frame is used to be consistent with model's inherent timescales.
            Default: None
        n_times : int, optional
            Number of log-spaced grid points.
            Default: 300

        Returns
        -------
        peaks : dict
            Each band maps to a dictionary with the following keys:
            * t_peak_rest: The phase (time since t0) in days in the rest frame.
            * t_peak_obs: The phase (time since t0) in days in the observer frame.
            * flux_nJy_rest: The peak flux in nJy in the rest frame.
            * flux_nJy_obs: The peak flux in nJy in the observer frame.
            * wave_rest: The rest-frame wavelength (Angstroms) at which the peak flux
              was evaluated.
            * wave_obs: The observer-frame wavelength (Angstroms) at which the peak flux
              was evaluated.
            * at_edge: True if the peak landed on the grid boundary, meaning the search
              window should be widened.
        """
        if graph_state.num_samples != 1:
            raise ValueError("peak_fluxes currently only supports a single sample in graph_state.")
        params = self.get_local_params(graph_state)

        # Redshift is autoset to None if it isn't set, so we need to explicitly handle that case.
        redshift = params.get("redshift")
        if redshift is None:
            redshift = 0.0

        LSST_EFF_WAVELENGTHS = {  # approximate effective wavelengths, Angstroms
            "u": 3671.0,
            "g": 4827.0,
            "r": 6223.0,
            "i": 7546.0,
            "z": 8691.0,
            "y": 9712.0,
        }
        if band_wavelengths is None:
            band_wavelengths = LSST_EFF_WAVELENGTHS

        # Compute the bounds and time samples in phase (rest-frame relative to t0). We use rest frame
        # for the bounds because the computed max peak time is for the unstretched light curve.
        # We also compute the observer frame for the results.
        if tmax_days is None:
            t_slow = np.sqrt(
                (params["kap_slow"] * params["Mslow"] * _M_SUN_CGS) / (4 * np.pi * params["vslow"] * _C_CGS)
            )
            tmax_days = 2 * t_slow / 86400.0
        t_days_rest = np.geomspace(tmin_days, tmax_days, n_times)
        t_days_obs = t_days_rest * (1 + redshift)

        # Get the list of effective wavelengths (in observer frame) for each band. And
        # transform them to rest-frame wavelengths.
        names = list(band_wavelengths)
        wl_obs = np.array([band_wavelengths[b] for b in names])
        wl_rest = wl_obs / (1 + redshift)

        # Evaluate the ODE once with all times and wavelengths in the rest frame.
        # Also convert them to the observer frame.
        flux_rest = self.compute_sed(params["t0"] + t_days_rest, wl_rest, graph_state)
        flux_obs = rest_to_obs_flux(flux_rest, redshift)

        idx = np.argmax(flux_rest, axis=0)
        return {
            b: {
                "t_peak_rest": float(t_days_rest[j]),
                "t_peak_obs": float(t_days_obs[j]),
                "flux_nJy_rest": float(flux_rest[j, k]),
                "flux_nJy_obs": float(flux_obs[j, k]),
                "wave_rest": float(wl_rest[k]),
                "wave_obs": float(wl_obs[k]),
                "at_edge": bool(j in (0, n_times - 1)),
            }
            for k, (b, j) in enumerate(zip(names, idx, strict=False))
        }
