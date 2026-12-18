Survey Data
========================================================================================

To generate a simulation, the simulator needs to know where the telescope is pointing and the noise characteristics at the time of each observation. Available data and formats vary significantly from survey to survey (and even between data releases of the same survey). `LightCurveLynx` uses an object-based model to encapsulate the survey information and provide a common interface.

`LightCurveLynx` includes built-in support for a range of instruments and surveys. The characteristics of these
instruments and surveys are generally derived from published values and data releases (see comments in the code
for specific details). However, **users should always carefully validate the science outputs for their use case.**


SurveyInfo
-------------------------------------------------------------------------------

The ``SurveyInfo`` class is a data wrapper that holds all of the information needed to simulate a survey, including the pointing information (``ObsTable``), passbands (``PassbandGroup``), and noise model for each survey.


ObsTable
-------------------------------------------------------------------------------

The ``ObsTable`` parent class is the top-level interface for storing and manipulating survey data. At a minimum, it requires the pointing information (RA, Dec, and observation time). In addition, it can store a wide range of per-visit information (e.g., airmass, exposure time, and filter) and/or survey-specific constants (e.g., pixel scale and saturation magnitudes).

In addition to a common API, ``ObsTable`` includes common processing that is used across many different types of surveys, including:

    * Column name mapping (for users trying to load data from custom tables),
    * Filtering rows by index or mask (``filter_rows``),
    * Addition and querying of pixel-level detector footprints (e.g., ``set_detector_footprint``),
    * Construction and use of spatial data structures for fast search including built-in cone search (``range_search``)
    * Application of saturation thresholds,
    * Plotting the survey's footprint on the sky (``plot_footprint``),
    * Construction of a `multi-order coverage map (MOC) <https://www.ivoa.net/documents/MOC/>`__ of the survey (``build_moc``), 
    * Resampling the table (``make_resampled_table``), and
    * Writing the observation information to disk.

Users do not work with the ``ObsTable`` class directly, but instead use one of the child classes that are designed for specific surveys. We discuss some of these below.


LSST Data (LSSTObsTable)
-------------------------------------------------------------------------------

The ``LSSTObsTable`` class stores actual pointing and noise information from the Rubin Observatory data releases. It includes functions to read from the currently defined data formats, including:

    * `DP1 <https://sdm-schemas.lsst.io/dp1.html#CcdVisit>`__ and `DP2+ <https://sdm-schemas.lsst.io/lsstcam.html#CcdVisit>`__ as CCDVisit tables, using the ``from_ccdvisit_table`` method, and
    * `Science Validation <https://survey-strategy.lsst.io/progress/sv_status/sv_20250930.html>`__ as the released DB file, using the ``from_sv_visits_table`` method.

The survey-specific constants are set to `published values <https://lsstcam.lsst.io/index.html>`__.

See the (:doc:`Rubin CCDVisit Notebook <notebooks/pre_executed/rubin_ccdvisit>`) for an example of how to load Rubin data using the ``LSSTObsTable`` class.


OpSim Data (OpSim)
-------------------------------------------------------------------------------

The ``OpSim`` class stores pointing and noise information from the Rubin Observatory's simulated survey data (OpSim).  The survey-specific constants are set to `the values defined in the simulator <https://smtn-002.lsst.io/v/OPSIM-1171/index.html>`__.

See the (:doc:`Rubin OpSim Notebook <notebooks/opsim_notebook>`) for an example of how to load simulated Rubin data using the ``OpSim`` class. This notebook also provides an overview of the functionality of the ``ObsTable`` class.


Roman Simulated Data (RomanObsTable)
-------------------------------------------------------------------------------
The ``RomanObsTable`` class stores pointing and noise information from the `Nancy Grace Roman Space Telescope <https://roman.gsfc.nasa.gov>`__'s simulated survey data. The survey-specific constants are set to the values defined in the `Roman documentation <https://roman-docs.stsci.edu/>`__ and the `Roman GitHub repository <https://github.com/RomanSpaceTelescope>`__. 

The ``RomanObsTable.from_mast_query`` function builds a table of real observations from the `MAST <https://mast.stsci.edu>`__ archive, with one row per detector per imaging exposure::

    obstable = RomanObsTable.from_mast_query(program_ids=1055, start_date="2026-11-04", end_date="2026-11-05")

To include several programs, give a list such as ``program_ids=[1055, 1084]``; the ``PROGRAM`` column tells them apart. Each detector is a 4096 x 4096 pixel square, so a source near the edge of a detector is matched to the correct exposures. Large queries take a few minutes (about 3 minutes for 37,000 rows), so you may want to run the two steps separately and save the queried table for reuse::

    metadata = RomanObsTable.query_mast_table(program_ids=1055)
    metadata.to_parquet("roman1055_mast.parquet")
    obstable = RomanObsTable.from_mast_table(metadata)

Special preprocessing is needed to handle spectroscopic observations, as spectral simulation within LightCurveLynx is still in early testing. Please contact the LightCurveLynx team if you need help with this.


SkyMapper Data (SkyMapperObsTable)
-------------------------------------------------------------------------------
The ``SkyMapperObsTable`` class stores pointing and noise information from the `SkyMapper Southern Survey <https://skymapper.anu.edu.au/>`__.

See the (:doc:`SkyMapper Example Notebook <notebooks/pre_executed/skymapper_example>`) for an example of how to load SkyMapper data using the ``SkyMapperObsTable`` class.


ZTF Data (ZTFObsTable)
-------------------------------------------------------------------------------
The ``ZTFObsTable`` class stores pointing and noise information from the `Zwicky Transient Facility (ZTF) <https://www.ztf.caltech.edu/>`__ visit information.


Argus Data (ArgusObsTable)
-------------------------------------------------------------------------------
The ``ArgusObsTable`` class stores pointing and noise information from simulations of the upcoming `Argus Array <https://www.argusarray.org/>`__. This class is still being validated and may change. Please contact the LightCurveLynx team if you want to use this class or have suggestions for improvement.


All Sky Simulations
-------------------------------------------------------------------------------
The ``LocationFreeObsTable`` class allows users to simulate objects regardless of where they are in the sky. It only requires time and filter columns. It does not perform any spatial filtering. All objects are assumed to be viewed at each time. See the (:doc:`All-Sky ObsTable Notebook <notebooks/location_free_obstable>`) for an example of how to use the ``LocationFreeObsTable`` class.
