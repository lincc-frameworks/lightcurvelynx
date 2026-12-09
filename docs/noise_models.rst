Noise Models
========================================================================================

LightCurveLynx uses noise models to simulate atmospheric and sensor noise at the bandflux level for both band-level and spectra-level observations. 

The band-level noise models operate on individual bandflux measurements and are derived from the ``FluxNoiseModel`` base class. These noise models' ``apply_noise`` function take an array of observer frame bandflux measurements and an optional ``ObsTable`` (which can provide additional per-observation information about the noise). It then computes an updated bandflux measurements after applying the noise and an array of flux error values.

.. code-block:: python

    flux, fluxerr = noise_model.apply_noise(flux_perfect, obs_table=obs_table)

Similarly, spectra-level noise models operate on entire spectra and are derived from the ``SpectrographNoiseModel`` base class. These noise models' ``apply_noise`` function take array T by B matrix of observer frame spectra where T is the number of observations and B is the number of spectral bins. They also take an optional ``ObsTable`` (which can provide additional per-observation information about the noise). The function computes an updated spectra after applying the noise and an matrix of flux error values.

LightCurveLynx allows the user to select which noise model to use for the simulation, by including the corresponding noise model object (either a ``FluxNoiseModel`` or ``SpectrographNoiseModel`` object) within the ``SurveyInfo`` object passed to the simulator. As described below, different noise models can be applied by using different subclasses of these two base classes.

If no noise model is provided when creating the ``SurveyInfo`` object, the default noise model for that ``ObsTable`` subclass is used.


ConstantFluxNoiseModel (Bandflux)
--------------------------------------------------------------------------------

The ``ConstantFluxNoiseModel`` is a simple noise model that adds Gaussian noise to the bandflux measurements. The standard deviation of the noise is constant for all observations and is specified by the user when creating the noise model object.


PoissonFluxNoiseModel (Bandflux)
--------------------------------------------------------------------------------

The ``PoissonFluxNoiseModel`` is a noise model that adds Gaussian noise to the bandflux measurements based on Poisson photon statistics. It requires additional information from the ``ObsTable`` to compute the noise:

* ``dark_current``: Mean dark current (electrons per pixel per second).
* ``exptime``: The total exposure time for the observation (seconds).
* ``nexposure``: The number of exposures (optional, default is 1).
* ``psf_footprint``: Point spread function effective area (pixel^2).
* ``read_noise``: Standard deviation of the readout electrons per pixel per exposure.
* ``sky_bg_e``: Sky background (electrons / pixel^2).
* ``zp``: The photometric zero point (nJy / electron).
* ``zp_err_mag``: The uncertainty in the photometric zero point in magnitudes (optional, default is 0.0).

Each of these can either be provided as columns in the ``ObsTable`` or single values for the survey.

The noise is drawn from a Gaussian distribution with a standard deviation equal to the square root of the total variance:

.. code-block:: python

    source_variance = bandflux / zp
    sky_variance = sky_bg_e * psf_footprint
    readout_variance = read_noise**2 * psf_footprint * nexposure
    dark_variance = dark_current * exptime * psf_footprint
    zp_variance = (bandflux * zp_err_mag * np.log(10.0) / 2.5 / zp) ** 2
    total_variance = source_variance + sky_variance + readout_variance + dark_variance + zp_variance

    flux_err = np.sqrt(total_variance) * zp

This noise model is the default for most surveys.


GivenNoiseModel (Bandflux)
--------------------------------------------------------------------------------

The ``GivenNoiseModel`` is a noise model that uses a Gaussian distribution with the noise's standard deviation provided as a given column in the ``ObsTable``. This model does not compute any additional noise based on the bandflux measurements or other observation parameters.


FiveSigmaDepthNoiseModel (Bandflux)
--------------------------------------------------------------------------------

The ``FiveSigmaDepthNoiseModel`` is a simplified noise model that simulates photon noise from only the five-sigma depth information. It requires the ``five_sigma_depth`` column in the ``ObsTable`` (provided in AB magnitudes).

This model is less accurate than the ``PoissonFluxNoiseModel`` but can be used when only the five-sigma depth is available. The flux error is computed as:

.. code-block:: python

    five_sigma_bandflux = mag_to_flux(five_sigma_depth)
    flux_err = five_sigma_bandflux / 5.0 * err_scale

An optional ``err_scale`` parameter (default 1.0) allows for inflating or deflating reported uncertainties, useful for simulating mis-calibrated error budgets:

.. code-block:: python

    from lightcurvelynx.noise_models.base_noise_models import FiveSigmaDepthNoiseModel

    noise_model = FiveSigmaDepthNoiseModel(err_scale=1.0)


Learned Noise Models (Bandflux)
--------------------------------------------------------------------------------

Users can also train machine learning models to learn the noise characteristics of their observations and use these learned models as noise models in LightCurveLynx. The ``PZFlowNoiseModel`` provides one example of this approach, where a normalizing flow model is trained to learn the noise distribution from the data. The learned model can then be used to generate noise samples for new observations.


UncleValCorrectedNoiseModel (Bandflux)
--------------------------------------------------------------------------------

The ``UncleValCorrectedNoiseModel`` wraps another ``FluxNoiseModel`` and corrects its flux errors using an uncertainty-correction model trained with `uncle-val <https://github.com/lincc-frameworks/uncle-val>`_. The base noise model computes the (pipeline-like) flux error ``err``. The uncle-val model then predicts a factor ``u`` such that the actual scatter is ``u * err``:

.. code-block:: python

    normal = rng.normal(loc=0.0, scale=1.0)        # a single draw shared by both steps
    f0 = bandflux_perfect + err * normal             # flux measured with the base error
    u, s = uncle_val_model(f0, err, observing conditions)
    flux = bandflux_perfect + u * err * normal + s * u * err
    flux_err = u * err

where ``s`` is an optional flux shift output by some uncle-val models (zero otherwise).

By default the ``2026-07-08_DP2_Object_ForcedDiffSource`` model (trained on Rubin DP2 forced photometry on difference images) is downloaded and used. Any other uncle-val ONNX model can be used instead with ``model_path``. The model inputs are read from the ONNX file's metadata.

.. code-block:: python

    from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
    from lightcurvelynx.noise_models.uncle_val_noise_model import UncleValCorrectedNoiseModel

    noise_model = UncleValCorrectedNoiseModel(PoissonFluxNoiseModel())
    noise_model = UncleValCorrectedNoiseModel(PoissonFluxNoiseModel(), model_path="my_model.onnx")

The model inputs are taken from the ``ObsTable`` (``filter``, ``exptime``, ``seeing``, and ``sky_bg_adu`` or ``sky_bg_e``). Inputs that are usually not available, such as the source ``extendedness`` and the detector position in the focal plane, fall back to defaults that can be changed with ``feature_defaults``. Use ``input_col_map`` to read an input from a differently named column. Set ``output_uncorrected_err=True`` to also save the uncorrected error as a ``fluxerr_uncorrected`` light curve column.

This noise model requires the ``onnxruntime`` package.


ConstantSpectrographNoiseModel (Spectrograph)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``ConstantSpectrographNoiseModel`` is a simple noise model for testing purposes. It applies a constant standard deviation of Gaussian noise to all spectral bins across all observations:

.. code-block:: python

    from lightcurvelynx.noise_models.spectrograph_noise_models import ConstantSpectrographNoiseModel

    noise_model = ConstantSpectrographNoiseModel(noise_level=1e-15, spectrograph=spectrograph)


PoissonSpectrographNoiseModel (Spectrograph)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``PoissonSpectrographNoiseModel`` implements a Poisson noise model for spectrograph measurements based on data from SNANA spectrograph files. It models photon noise, sky noise, and read noise across the wavelength range of the spectrograph.

This model requires:

* ``exptime``: The exposure time for each observation (seconds), provided as a column in the ``ObsTable``.
* A SNANA spectrograph file containing calibrated zero points, sky background, and other instrument parameters.

The model extracts reference magnitudes, exposure times, zero points, and sky noise from the SNANA file and interpolates these values for the actual observations. By default, an error is raised if observations have exposure times outside the file's range, but this can be allowed with ``allow_texpose_extrapolation=True``:

.. code-block:: python

    from lightcurvelynx.noise_models.spectrograph_noise_models import PoissonSpectrographNoiseModel

    noise_model = PoissonSpectrographNoiseModel(
        snana_file="spectrograph.config",
        compute_smear=True,
        allow_texpose_extrapolation=False,
    )
