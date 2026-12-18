import copy
import datetime
import logging
import re
import warnings
from numbers import Integral
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from astropy.table import Table
from citation_compass import cite_function

from lightcurvelynx import _LIGHTCURVELYNX_BASE_DATA_DIR, _LIGHTCURVELYNX_DOWNLOAD_DATA_DIR
from lightcurvelynx.astro_utils.detector_footprint import DetectorFootprint
from lightcurvelynx.astro_utils.mag_flux import mag2flux
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.noise_models.noise_utils import poisson_bandflux_std
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.utils.data_download import download_data_file_if_needed

logger = logging.getLogger(__name__)

ROMAN_PIXEL_SCALE = 0.11
"""The pixel scale for Roman in arcseconds per pixel.
https://roman-docs.stsci.edu/roman-instruments-home/wfi-imaging-mode-user-guide/introduction-to-the-wfi/wfi-quick-reference
"""

_roman_dark_current = 0.0
"""The dark current for Roman in electrons per second per pixel.
< 0.005 e-/s/pix
https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors
"""

_roman_fov = 0.28
"""The Roman field of view in square degree
https://roman-docs.stsci.edu/roman-instruments-home/wfi-imaging-mode-user-guide/introduction-to-the-wfi/wfi-quick-reference
"""

_roman_detector_pixels = 4096
"""The width and height of a single Roman WFI detector (SCA) in pixels.
https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/wfi-detectors
"""

_roman_detector_radius = _roman_detector_pixels * ROMAN_PIXEL_SCALE / np.sqrt(2.0) / 3600.0
"""The angular radius of a single Roman WFI detector (in degrees), measured from its
center to its corner. This is used in range searches. More exact filtering is done with
the detector footprint.
"""

_roman_zodi_level_factor = 1.5
"""
Factor for calculating Zodiacal light intensity.

According to the WFI technical documentation:
https://roman.gsfc.nasa.gov/science/WFI_technical.html

- At high galactic latitudes, the Zodi intensity is typically ~1.5× the
  minimum.
- For observation into the galactic bulge, the Zodi intensity is typically 2.5-7x the minimum.
"""

_psf_url = "https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/refs/heads/main/roman_technical_information/data/WideFieldInstrument/Imaging/PointSpreadFunctions/SummaryPSFstats_center.ecsv"
_zp_url = "https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/refs/heads/main/roman_technical_information/data/WideFieldInstrument/Imaging/ZeroPoints/Roman_zeropoints_20240301.ecsv"
_thermal_url = "https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/refs/heads/main/roman_technical_information/data/WideFieldInstrument/Imaging/Backgrounds/internal_thermal_backgrounds.ecsv"
_zodiacal_url = "https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/refs/heads/main/roman_technical_information/data/WideFieldInstrument/Imaging/ZodiacalLight/zodiacal_light.ecsv"

# A mapping of the table name (string) to a tuple of data containing: the URL and
# any extra keyword params (or overrides) to use when loading. The file name is created
# automatically from the URL information.
_ROMAN_BASE_DIR = _LIGHTCURVELYNX_DOWNLOAD_DATA_DIR / "roman_data"
_roman_files_and_urls = {
    "psf_table": (_psf_url, {}),
    "zp_table": (_zp_url, {"delimiter": " "}),
    "thermal_table": (_thermal_url, {}),
    "zodiacal_min_table": (_zodiacal_url, {}),
}


hltds_pass_map = {
    "PC": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    "EC1": [17, 18, 19, 20, 21, 22],
    "EC2": [31, 32, 33, 34, 35, 36, 37, 38, 39, 40],
}


def _get_roman_char(force_download=False):
    """
    Create a dictionary of table names to Pandas DataFrames with the loaded information.

    Parameters
    ----------
    force_download : bool
        Force LightCurveLynx to redownload (and thus refresh) the data. Otherwise it uses
        a cached version.
        Default: False

    Returns
    -------
    tables_dict : dict
        A dictionary mapping each table name (string) to a Pandas DataFrame.
    """
    tables_dict = {}
    for name, info in _roman_files_and_urls.items():
        # Download the table to our data cache directory if it is not already there.
        url_str = info[0]
        filename = _ROMAN_BASE_DIR / urlparse(url_str).path.split("/")[-1]
        success = download_data_file_if_needed(
            filename,
            url_str,
            force_download=force_download,
            silent=True,
        )
        if not success:
            raise ValueError(f"Unable to access table {name} from URL {url_str}")

        # Load the table using astropy and convert it to Pandas.
        read_params = {"format": "csv", "comment": "#"}
        if len(info[1]) > 0:
            read_params.update(info[1])
        loaded_table = Table.read(filename, **read_params)
        tables_dict[name] = loaded_table.to_pandas()

    return tables_dict


def _get_ma_table(ma_table_path=None):
    if ma_table_path is None:
        ma_table_file = (
            _LIGHTCURVELYNX_BASE_DATA_DIR
            / "roman_characterization/roman_wfi_imaging_multiaccum_tables_with_exptime.csv"
        )
    ma_table = pd.read_csv(ma_table_file)

    return ma_table


_MAST_COLUMNS = [
    "fileSetName",
    "visit_id",
    "detector",
    "exposure_type",
    "optical_element",
    "ra",
    "dec",
    "roll_ref",
    "v3yangle",
    "pa_v3",
    "pointing_engineering_source",
    "ma_table_number",
    "exposure_time",
    "exposure_start_time",
    "exposure_end_time",
]
"""The columns of the MAST Roman WFI metadata that are used to build a detector-level table."""

_VISIT_ID_PARTS = {
    "PROGRAM": slice(0, 5),
    "PLAN": slice(5, 7),
    "PASS": slice(7, 10),
    "SEGMENT": slice(10, 13),
    "OBSERVATION": slice(13, 16),
    "VISIT": slice(16, 19),
}
"""The location of each part of a Roman visit ID (PPPPPCCAAASSSOOOVVV): program (PPPPP), plan (CC),
pass (AAA), segment, observation, and visit."""

_MJD_EPOCH = pd.Timestamp("1858-11-17")
"""The time at which the modified Julian date (MJD) is zero."""


def _parse_program_ids(program_ids):
    """Check the Roman program IDs for a MAST query and return them as a list.

    Parameters
    ----------
    program_ids : int or list of int
        One program ID or a list of program IDs.

    Returns
    -------
    program_ids : list of int
        The program IDs, without duplicates, in the order given.
    """
    if isinstance(program_ids, Integral) and not isinstance(program_ids, bool):
        return [int(program_ids)]
    if not isinstance(program_ids, (list, tuple, np.ndarray)):
        raise TypeError(f"program_ids must be an integer or a list of integers, got {program_ids!r}")

    result = []
    for value in program_ids:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"program_ids must be an integer or a list of integers, got {program_ids!r}")
        if int(value) not in result:
            result.append(int(value))
    if len(result) == 0:
        raise ValueError("program_ids must contain at least one program ID.")
    return result


def _parse_mast_date(value, name):
    """Check that a value is a calendar date.

    Parameters
    ----------
    value : str or datetime.date
        The date, either as a "YYYY-MM-DD" string or a datetime.date object.
    name : str
        The name of the parameter, used in error messages.

    Returns
    -------
    date : datetime.date
        The date.
    """
    # A datetime (including a pandas Timestamp) is also a date, so we check for it first.
    if isinstance(value, datetime.datetime):
        raise TypeError(f"{name} must be a date without a time of day, got {value!r}")
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, str):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
            try:
                return datetime.date.fromisoformat(value.strip())
            except ValueError:
                pass  # Raise the error below.
        raise ValueError(f"{name} must be a date in the form YYYY-MM-DD, got {value!r}")
    raise TypeError(f"{name} must be a 'YYYY-MM-DD' string or a datetime.date, got {type(value).__name__}")


def _mast_time_criterion(start_date=None, end_date=None):
    """Create the MAST search criterion for exposures that start between two dates.

    Parameters
    ----------
    start_date : str or datetime.date, optional
        The first date (UTC) to include, as a "YYYY-MM-DD" string or a datetime.date.
        If None, there is no lower limit.
    end_date : str or datetime.date, optional
        The last date (UTC) to include, as a "YYYY-MM-DD" string or a datetime.date.
        If None, there is no upper limit.

    Returns
    -------
    criterion : str or None
        The MAST search string for the exposure start time, or None if there are no limits.
    """
    start = None if start_date is None else _parse_mast_date(start_date, "start_date")
    end = None if end_date is None else _parse_mast_date(end_date, "end_date")
    if start is not None and end is not None and start > end:
        raise ValueError(f"start_date ({start}) is after end_date ({end})")

    # Both dates are inclusive, so we use the start of the first day and the end of the last day.
    start_str = None if start is None else f"{start.isoformat()}T00:00:00"
    end_str = None if end is None else f"{end.isoformat()}T23:59:59.999999"
    if start_str is not None and end_str is not None:
        return f"{start_str}..{end_str}"
    if start_str is not None:
        return f">={start_str}"
    if end_str is not None:
        return f"<={end_str}"
    return None


def _mast_to_detector_table(metadata):
    """Convert the MAST Roman WFI metadata into a detector-level table that can be
    used with RomanObsTable.from_detector_table.

    Parameters
    ----------
    metadata : pandas.core.frame.DataFrame
        The MAST metadata with one row per detector per exposure, including the
        columns in _MAST_COLUMNS.

    Returns
    -------
    table : pandas.core.frame.DataFrame
        The table with one row per detector per imaging exposure.
    """
    missing = [col for col in _MAST_COLUMNS if col not in metadata.columns]
    if missing:
        raise KeyError(f"MAST table is missing required columns: {missing}")

    # Only keep the imaging exposures.
    is_image = (metadata["exposure_type"] == "WFI_IMAGE").to_numpy()
    if not is_image.all():
        left_out = metadata.loc[~is_image, "exposure_type"].value_counts().to_dict()
        warnings.warn(f"Dropping {(~is_image).sum()} rows that are not imaging exposures: {left_out}")
    meta = metadata[is_image].reset_index(drop=True)

    # We use pandas instead of astropy.time to parse the times, because MAST mixes times
    # with and without fractional seconds.
    start = pd.to_datetime(meta["exposure_start_time"], format="ISO8601")
    end = pd.to_datetime(meta["exposure_end_time"], format="ISO8601")
    mid = start + (end - start) / 2

    visit_id = meta["visit_id"].astype(str)
    table = pd.DataFrame(
        {
            "RA": meta["ra"].astype(float),  # The center of the detector (degrees)
            "DEC": meta["dec"].astype(float),  # The center of the detector (degrees)
            # Position angle of the detector's y axis (east of north): the angle of the V3 axis at the
            # detector (roll_ref) plus the angle from the V3 axis to the detector's y axis (v3yangle).
            # MAST's "pa_aperture" is not used, because it is the same for all the detectors of an
            # exposure (the angle of the target aperture), which is off by up to ~1.5 degrees for others.
            "rotation": (meta["roll_ref"] + meta["v3yangle"]).astype(float),
            "PA": meta["pa_v3"].astype(float),  # Position angle of the spacecraft's V3 axis
            "BANDPASS": meta["optical_element"],
            "MA_TABLE_NUMBER": meta["ma_table_number"],
            "EXPOSURE_TIME": meta["exposure_time"].astype(float),  # seconds
            **{name: visit_id.str[part].astype(int) for name, part in _VISIT_ID_PARTS.items()},
            "EXPOSURE": meta["fileSetName"].astype(str).str.split("_").str[1].astype(int),
            "visit_id": visit_id,
            "detector": meta["detector"],
            "start_utc": start,
            "end_utc": end,
            "mjd_start": (start - _MJD_EPOCH) / pd.Timedelta(days=1),
            "mjd_mid": (mid - _MJD_EPOCH) / pd.Timedelta(days=1),
            "pointing": np.where(meta["pointing_engineering_source"] == "CALCULATED", "measured", "planned"),
        }
    )

    # ObsTable drops rows without a position or time, but rotation is not a required column.
    no_rotation = table["rotation"].isna()
    if no_rotation.any():
        warnings.warn(f"Dropping {no_rotation.sum()} rows without a rotation.")
        table = table[~no_rotation]
    if len(table) == 0:
        raise ValueError("No imaging exposures with a rotation in the MAST table.")
    if table.duplicated(["visit_id", "EXPOSURE", "detector"]).any():
        raise ValueError("Some exposures have more than one row for the same detector.")

    # Rows with a planned (instead of measured) pointing can be off by several arcminutes.
    num_planned = (table["pointing"] == "planned").sum()
    if num_planned > 0:
        warnings.warn(
            f"{num_planned} of {len(table)} rows only have a planned pointing, which can be off by "
            "several arcminutes. Use the 'pointing' column to filter them out."
        )

    return table.sort_values(["mjd_mid", "visit_id", "EXPOSURE", "detector"], ignore_index=True)


class RomanPoissonFluxNoiseModel(PoissonFluxNoiseModel):
    """A subclass of PoissonFluxNoiseModel for Roman survey data."""

    def __init__(self, err_scale=1.0, **kwargs):
        super().__init__(err_scale=err_scale, **kwargs)

    def compute_flux_error(self, bandflux, obs_table, indices, **kwargs):
        """Compute the flux error for the given bandflux and observation parameters.

        Parameters
        ----------
        bandflux : array_like of float
            Source bandflux in nJy.
        obs_table : ObsTable
            Table containing the observation parameters needed to compute the noise.
        indices : array_like of int
            Indices of the observations in the ObsTable for which to compute the noise.
        **kwargs
            Additional keyword arguments to pass to the noise computation function.

        Returns
        -------
        flux_err : numpy.ndarray
            The standard deviation of the bandflux measurement error (in nJy)
        """
        exptime = obs_table["exptime"].iloc[indices].to_numpy()
        sky = obs_table.calculate_skynoise(
            exptime,
            obs_table.safe_get_survey_value("zodi_level"),
            obs_table["zodi_countrate_min"].iloc[indices].to_numpy(),
            obs_table["thermal_countrate"].iloc[indices].to_numpy(),
        )

        base_flux_err = poisson_bandflux_std(
            bandflux,  # nJy
            total_exposure_time=exptime,  # seconds
            exposure_count=1,
            psf_footprint=obs_table["N_Eff_Pix"].iloc[indices].to_numpy(),
            sky=sky,
            zp=obs_table["zp"].iloc[indices].to_numpy() / exptime,  # (nJy/s * s)^-1
            readout_noise=obs_table.readnoise_func,  # e-/pixel
            dark_current=obs_table.safe_get_survey_value("dark_current"),
            zp_err_mag=obs_table.safe_get_survey_value("zp_err_mag"),
        )
        return base_flux_err * self.err_scale


class RomanObsTable(ObsTable):
    """A subclass for Roman exposure table.

    Parameters
    ----------
    table : dict or pandas.core.frame.DataFrame
        The table with all the observation information.
    colmap : dict
        A mapping of standard column names to a list of possible names in the input table.
        Each value in the dictionary can be a string or a list of strings.
        Defaults to the Roman APT column names, stored in _default_colnames.
    ma_table_path : str or pathlib.Path, optional
        The path to the Roman MultiAccum table CSV file. If not provided, a default table included
        with LightCurveLynx will be used.
    saturation_mags : dict, optional
        A dictionary mapping filter names to their saturation thresholds in magnitudes. The filters
        provided must match those in the table. If not provided, saturation effects will not be applied.
    force_download : bool, optional
        Force the code to redownload all the data files. If False, it will try to use the cached
        version (if they exist).
        Default: False
    **kwargs : dict
        Additional keyword arguments to pass to the ObsTable constructor. This includes overrides
        for survey parameters such as:

        - dark_current : The dark current for the camera in electrons per second per pixel.
        - gain: The CCD gain (in e-/ADU).
        - pixel_scale: The pixel scale for the camera in arcseconds per pixel.
        - radius: The angular radius of the observations (in degrees).
        - read_noise: The standard deviation of the count of readout electrons per pixel.
    """

    # Default column names for the ZTF survey data.
    _default_colnames = {
        "dec": "DEC",
        "filter": "BANDPASS",
        "ra": "RA",
        "zp": "zp_nJy",
        "time": "mjd_start",
        "exptime": "EXPOSURE_TIME",
    }

    # Default survey values.
    _default_survey_values = {
        "ccd_pixel_width": _roman_detector_pixels,
        "ccd_pixel_height": _roman_detector_pixels,
        "dark_current": _roman_dark_current,
        "pixel_scale": ROMAN_PIXEL_SCALE,
        "survey_name": "Roman",
        "radius": np.sqrt(_roman_fov / np.pi),
        "zodi_level": _roman_zodi_level_factor,
        "zp_err_mag": 0.0,
    }

    _additional_survey_values = {
        "survey_start_time": 61406.0,  # Jan 1 2027
        "cadence": {
            "PC": 20.0,
            "EC1": 120.0,
            "EC2": 120.0,
            "CC": 5.0,
        },
        "field_time_offset": [0.0, 0.5],
        "after_component_delay_time": {
            "PC": 100.0,
            "EC1": 100.0,
            "CC": 100.0,
        },
        "component_start_time": {},
    }

    def __init__(
        self,
        table,
        colmap=None,
        ma_table_path=None,
        saturation_mags=None,
        force_download=False,
        **kwargs,
    ):
        colmap = self._default_colnames if colmap is None else colmap

        # Load the Roman characterization tables. These are used by _derive_noise_columns,
        # which is called by the ObsTable constructor after the columns are renamed.
        self.ma_table = _get_ma_table(ma_table_path)
        roman_char = _get_roman_char(force_download=force_download)
        self.zp_table = roman_char["zp_table"]
        self.psf_table = roman_char["psf_table"]
        self.thermal_table = roman_char["thermal_table"]
        self.zodiacal_table = roman_char["zodiacal_min_table"]
        self.pass_map = hltds_pass_map

        # If the table does not have times (such as APT tables), we assign them below from the
        # HLTDS survey design. We add a placeholder column, because the ObsTable requires a time.
        table = pd.DataFrame(table) if isinstance(table, dict) else table
        if "time" in table.columns and colmap is not None and "time" in colmap:
            # The table already has standard times (such as a saved RomanObsTable, which also
            # keeps its original time columns), so we do not map another column to time.
            colmap = {key: value for key, value in colmap.items() if key != "time"}
        time_names = colmap.get("time", []) if colmap is not None else []
        time_names = [time_names] if isinstance(time_names, str) else list(time_names)
        estimate_time = not any(name in table.columns for name in ["time"] + time_names)
        if estimate_time:
            table = table.assign(time=0.0)

        super().__init__(
            table,
            colmap=colmap,
            saturation_mags=saturation_mags,
            **kwargs,
        )

        # Assign the times based on https://roman.gsfc.nasa.gov/science/High_Latitude_Time_Domain_Survey.html
        if estimate_time:
            for key, value in self._additional_survey_values.items():
                if self.survey_values.get(key) is None:
                    self.survey_values[key] = copy.deepcopy(value)
            if not self.survey_values["component_start_time"]:
                self.infer_component_start_time()
            self._assign_time()

    @classmethod
    def from_detector_table(cls, table, make_detector_footprint=True, **kwargs):
        """Construct a RomanObsTable object from a detector-level table, which has one row
        per detector (SCA) per exposure instead of one row per pointing.

        The table uses the same columns as the pointing-level APT table, except that the
        RA and DEC columns (in degrees) give the center of each detector.

        The footprint is oriented using the "rotation" column: the position angle of the
        detector's y axis in degrees, as defined in `DetectorFootprint`. Tables from MAST
        (see `from_mast_table`) fill it from MAST's "roll_ref" + "v3yangle" columns. If there is no
        "rotation" column, a warning is given and a rotation of 0 is used. The "PA" column is
        not used, because it is the angle of the spacecraft (the V3 axis in tables from MAST),
        not of each detector.

        Parameters
        ----------
        table : pandas.core.frame.DataFrame
            The table with one row per detector per exposure.
        make_detector_footprint : bool, optional
            If True, a square detector footprint will be created based on the survey values for
            ccd_pixel_width, ccd_pixel_height, and pixel_scale. This cannot be used if a
            detector_footprint is also provided.
            Default: True
        **kwargs : dict
            Additional keyword arguments to pass to the RomanObsTable constructor.

        Returns
        -------
        obstable : RomanObsTable
            A RomanObsTable object containing the detector-level data.
        """
        if make_detector_footprint and kwargs.get("detector_footprint") is not None:
            raise ValueError("Cannot provide a detector footprint if make_detector_footprint is True.")

        # We need to use the radius of a single detector instead of the full field of view.
        if "radius" not in kwargs:
            kwargs["radius"] = _roman_detector_radius

        # Copy the table, because the constructor adds columns to its input.
        obstable = cls(table.copy(), **kwargs)

        # All detectors have the same size, so they share a single footprint.
        if make_detector_footprint:
            detect_fp = DetectorFootprint.from_pixel_rect(
                obstable.safe_get_survey_value("ccd_pixel_width"),
                obstable.safe_get_survey_value("ccd_pixel_height"),
                pixel_scale=obstable.safe_get_survey_value("pixel_scale"),
            )
            obstable.set_detector_footprint(detect_fp)

        if not obstable.uses_footprint():
            warnings.warn(
                "Not using a detector footprint for a detector-level table. This may lead to "
                "duplicate results for points near the edges of the detectors."
            )
        elif "rotation" not in obstable.columns:
            warnings.warn(
                "No 'rotation' column found in the detector-level table. Assuming a rotation of 0 "
                "degrees, so matches near the edges of the detectors will be approximate."
            )

        return obstable

    @staticmethod
    def query_mast_table(*, program_ids, start_date=None, end_date=None, query_limit=5000):
        """Query MAST for the metadata of one or more Roman WFI programs, with one row per detector
        per exposure. Use RomanObsTable.from_mast_table to turn the result into a RomanObsTable.

        Note
        ----
        Large queries are slow (about 3 minutes for 37,000 rows), so you may want to save the
        resulting table (e.g. with table.to_parquet) and reuse it. The results are not cached.

        Parameters
        ----------
        program_ids : int or list of int
            The Roman program ID, such as 1055, or a list of program IDs, such as [1055, 1084].
            With a list, the exposures of all the programs are included.
        start_date : str or datetime.date, optional
            The first date (UTC) of the exposures to include, as a "YYYY-MM-DD" string or
            a datetime.date. The whole day is included. If None, there is no lower limit.
        end_date : str or datetime.date, optional
            The last date (UTC) of the exposures to include, as a "YYYY-MM-DD" string or
            a datetime.date. The whole day is included. If None, there is no upper limit.
        query_limit : int, optional
            The maximum number of rows to request from MAST in one query.
            Default: 5000

        Returns
        -------
        metadata : pandas.core.frame.DataFrame
            The MAST metadata with one row per detector per exposure.
        """
        if isinstance(query_limit, bool) or not isinstance(query_limit, Integral) or query_limit <= 0:
            raise ValueError(f"query_limit must be a positive integer, got {query_limit!r}")

        program_ids = _parse_program_ids(program_ids)
        program = program_ids[0] if len(program_ids) == 1 else program_ids
        criteria = {"program": program, "dataset_category": "detector"}
        time_range = _mast_time_criterion(start_date, end_date)
        if time_range is not None:
            criteria["exposure_start_time"] = time_range

        # Only import astroquery's MAST module when it is needed.
        from astroquery.exceptions import MaxResultsWarning
        from astroquery.mast.missions import MastMissions

        missions = MastMissions(mission="roman_wfi")
        total = missions.query_criteria(count_only=True, **criteria)
        if total == 0:
            raise ValueError(f"MAST has no Roman WFI detector data for {criteria}")

        # MAST returns a limited number of rows per query, so we query repeatedly with an offset.
        results = []
        num_rows = 0
        while num_rows < total:
            with warnings.catch_warnings():
                # A full result is expected here. The total number of rows is checked below.
                warnings.simplefilter("ignore", MaxResultsWarning)
                result = missions.query_criteria(
                    select_cols=_MAST_COLUMNS,
                    sort_by="fileSetName",
                    limit=query_limit,
                    offset=num_rows,
                    **criteria,
                )
            if len(result) == 0:
                break
            results.append(result.to_pandas())
            num_rows += len(result)
            logger.info(f"Retrieved {num_rows} of {total} rows from MAST.")

        metadata = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=_MAST_COLUMNS)
        if len(metadata) != total or not metadata["fileSetName"].is_unique:
            raise RuntimeError(
                f"Expected {total} unique datasets from MAST, but got {len(metadata)} rows "
                f"with {metadata['fileSetName'].nunique()} unique names."
            )
        return metadata

    @classmethod
    def from_mast_table(cls, table, **kwargs):
        """Construct a detector-level RomanObsTable from MAST metadata, such as the table
        returned by RomanObsTable.query_mast_table.

        Only the imaging exposures are used. Each row's position is the center of the detector,
        its rotation is the position angle of the detector's y axis ("roll_ref" + "v3yangle"), and its time
        is the middle of the exposure (in MJD). Rows that only have a planned pointing are kept,
        but can be found with the "pointing" column.

        Parameters
        ----------
        table : pandas.core.frame.DataFrame
            The MAST metadata with one row per detector per exposure.
        **kwargs : dict
            Additional keyword arguments to pass to RomanObsTable.from_detector_table. By default,
            the column map uses the middle of the exposure ("mjd_mid") as the time.

        Returns
        -------
        obstable : RomanObsTable
            A RomanObsTable object with one row per detector per imaging exposure.
        """
        detector_table = _mast_to_detector_table(table)
        if kwargs.get("colmap") is None:
            kwargs["colmap"] = {**cls._default_colnames, "time": "mjd_mid"}
        return cls.from_detector_table(detector_table, **kwargs)

    @classmethod
    def from_mast_query(cls, *, program_ids, start_date=None, end_date=None, query_limit=5000, **kwargs):
        """Query MAST for one or more Roman WFI programs and construct a detector-level RomanObsTable.

        This is the same as calling RomanObsTable.query_mast_table and then
        RomanObsTable.from_mast_table. Since large queries are slow, you may want to call
        those separately and save the queried table.

        Parameters
        ----------
        program_ids : int or list of int
            The Roman program ID, such as 1055, or a list of program IDs, such as [1055, 1084].
            With a list, the exposures of all the programs are included.
        start_date : str or datetime.date, optional
            The first date (UTC) of the exposures to include, as a "YYYY-MM-DD" string or
            a datetime.date. The whole day is included. If None, there is no lower limit.
        end_date : str or datetime.date, optional
            The last date (UTC) of the exposures to include, as a "YYYY-MM-DD" string or
            a datetime.date. The whole day is included. If None, there is no upper limit.
        query_limit : int, optional
            The maximum number of rows to request from MAST in one query.
            Default: 5000
        **kwargs : dict
            Additional keyword arguments to pass to RomanObsTable.from_mast_table.

        Returns
        -------
        obstable : RomanObsTable
            A RomanObsTable object with one row per detector per imaging exposure.
        """
        metadata = cls.query_mast_table(
            program_ids=program_ids,
            start_date=start_date,
            end_date=end_date,
            query_limit=query_limit,
        )
        return cls.from_mast_table(metadata, **kwargs)

    def update_time(self):
        """
        Update the time column assignment.
        """
        self._assign_time()

    def infer_component_start_time(self, field_time_offset=None, after_component_delay_time=None):
        """
        Infer the start time of each survey commponent for Roman HLTDS.

        Parameters
        ----------
        field_time_offset: tuple or ndarray
            The time offset for the north and south field.
        after_component_delay_time: dict
            The delay time after each survey component.
        """

        if field_time_offset is None:
            field_time_offset = self.safe_get_survey_value("field_time_offset")
        if after_component_delay_time is None:
            after_component_delay_time = self.safe_get_survey_value("after_component_delay_time")

        ##separate north and south
        north_field = self._table.dec > 0
        south_field = self._table.dec < 0

        nepoch = {}
        survey_start_time = self.safe_get_survey_value("survey_start_time")
        cadence = self.safe_get_survey_value("cadence")
        component_start_time = {}
        for field_name, field, time_offset in zip(
            ["North", "South"], [north_field, south_field], field_time_offset, strict=True
        ):
            table = self._table.loc[field]
            nepoch[field_name] = {}
            for component in ["PC", "EC1", "CC", "EC2"]:
                nepoch[field_name][component] = len(
                    table.loc[component == table.SURVEY_COMPONENT].PASS.unique()
                )
            component_start_time[field_name] = {}
            t = survey_start_time + time_offset
            component_start_time[field_name]["PC"] = t
            t += nepoch[field_name]["PC"] * cadence["PC"] + after_component_delay_time["PC"]
            component_start_time[field_name]["EC1"] = t
            t += nepoch[field_name]["EC1"] * cadence["EC1"] + after_component_delay_time["EC1"]
            component_start_time[field_name]["CC"] = t
            t += nepoch[field_name]["CC"] * cadence["CC"] + after_component_delay_time["CC"]
            component_start_time[field_name]["EC2"] = t
        self.survey_values["component_start_time"] = component_start_time
        self.survey_values["after_component_delay_time"] = after_component_delay_time
        self.survey_values["field_time_offset"] = field_time_offset

    def _assign_time(self):
        self._table["time"] = 0.0

        north_field = self._table.dec > 0
        south_field = self._table.dec < 0

        component_start_time = self.safe_get_survey_value("component_start_time")
        cadence = self.safe_get_survey_value("cadence")

        for field_name, field in zip(["North", "South"], [north_field, south_field], strict=True):
            table = self._table.loc[field]
            for component in ["PC", "EC1", "CC", "EC2"]:
                for i, pass_number in enumerate(
                    np.sort(table.loc[component == table.SURVEY_COMPONENT].PASS.unique())
                ):
                    time = component_start_time[field_name][component] + cadence[component] * i
                    idx = pass_number == table.PASS
                    self._table.loc[field & idx, "time"] = time

    def _derive_noise_columns(self):
        """Derive the noise-related columns (zero point, PSF footprint, and background count rates)
        for each row from its filter, using the Roman characterization tables. Also assigns the
        HLTDS survey component of each row from its pass number (or "NA" if there is no PASS column).
        """
        if "filter" not in self._table.columns:
            raise KeyError("RomanObsTable requires a filter column to compute the noise values.")
        filters = self._table["filter"].to_numpy()

        # Look up the values for each filter. Spectroscopic rows are left at zero.
        lookups = {
            "zp_abmag": (self.zp_table, "element", "ABMag"),
            "N_Eff_Pix": (self.psf_table, "Filter", "N_Eff_Pix"),
            "zodi_countrate_min": (self.zodiacal_table, "filter", "rate"),
            "thermal_countrate": (self.thermal_table, "filter", "rate"),
        }
        values = {col: np.zeros(len(filters)) for col in lookups}
        for filt in np.unique(filters):
            if filt in ("PRISM", "GRISM"):
                continue
            mask = filters == filt
            for col, (char_table, filter_col, value_col) in lookups.items():
                match = char_table.loc[char_table[filter_col] == filt, value_col].to_numpy()
                if len(match) == 0:
                    raise ValueError(f"No Roman {value_col} value found for filter '{filt}'.")
                values[col][mask] = match[0]

        for col, col_values in values.items():
            self.add_column(col, col_values, overwrite=True)
        self.add_column("zp", mag2flux(values["zp_abmag"]), overwrite=True)

        ## We don't need to map exposure time since new APT files includes exposure time column.
        ## Keeping these for now for the record.
        # exptime = np.zeros(len(filters))
        # for mat_number in np.unique(self._table["MA_TABLE_NUMBER"]):
        #     exptime[self._table["MA_TABLE_NUMBER"] == mat_number] = self.ma_table.loc[
        #         self.ma_table["MATableNumber"] == mat_number, "Exptime"
        #     ].to_numpy()[0]
        # self.add_column("exptime", exptime, overwrite=True)

        # Map the pass number to the HLTDS survey component (with "CC" as the default).
        if "PASS" in self._table.columns and self.pass_map is not None:
            pass_numbers = self._table["PASS"].to_numpy()
            components = np.full(len(pass_numbers), "CC", dtype=object)
            for component, component_passes in self.pass_map.items():
                components[np.isin(pass_numbers, component_passes)] = component
        else:
            components = np.full(len(filters), "NA", dtype=object)
        self.add_column("SURVEY_COMPONENT", components, overwrite=True)

    @cite_function
    def readnoise_func(self, exptime):
        """
        Readout noise function for Roman.

        References
        ----------
        Eq. 9 of Rose et al 2025 - https://ui.adsabs.harvard.edu/abs/2025ApJ...988...65R/abstract

        Parameters
        ----------
        exptime: float or npt.ArrayLike
            Exposure time in seconds.

        Returns
        -------
        sigma_read: float or npt.ArrayLike
            Readout noise.
        """
        exptime = np.asarray(exptime)
        sigma_floor_sq = 25.0
        sigma_sq = 3072.0
        n = exptime / 3.04
        nfactor = (n - 1) / n / (n + 1)
        sigma_read = np.sqrt(sigma_floor_sq + sigma_sq * nfactor)

        return sigma_read

    @cite_function
    def calculate_skynoise(self, exptime, zodi_scale, zodi_countrate_min, thermal_countrate):
        """Calculate sky noise.

        References
        ----------
        Eq. 10 of Rose et al 2025 - https://ui.adsabs.harvard.edu/abs/2025ApJ...988...65R/abstract

        Parameters
        ----------
        exptime: float or npt.ArrayLike
            Exposure time.
        zodi_scale: float or npt.ArrayLike
            Zodiacal light scale. The zodiacal light amount is zodi_scale * zodi_countrate_min
        zodi_countrate_min: float or npt.ArrayLike
            Minimum zodiacal count rate (e-/s/pixel).
        thermal_countrate: float or npt.ArrayLike
            Thermal count rate (e-/s/pixel).

        Returns
        -------
        sky_variance: float or npt.ArrayLike
            Total sky variance (e-^2/pixel).
        """

        exptime = np.asarray(exptime)
        zodi_scale = np.asarray(zodi_scale)
        zodi_countrate_min = np.asarray(zodi_countrate_min)
        thermal_countrate = np.asarray(thermal_countrate)
        sky_variance = exptime * ((zodi_scale * zodi_countrate_min) + thermal_countrate)

        return sky_variance
