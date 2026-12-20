"""Constants from reading in BlackCAT source catalog."""

from importlib import resources
from pathlib import Path

from astropy.coordinates import SkyCoord
import astropy.units as u
from loguru import logger
import numpy as np
import polars as pl
from polars.exceptions import ComputeError, SchemaError


SOURCE_CATALOG_PATH = Path(
    resources.files("science_analysis.data").joinpath("bc_catalog.csv")
)
SOURCE_CATALOG = pl.read_csv(
    SOURCE_CATALOG_PATH,
    new_columns=["Catalog ID", "NAME", "RA", "DEC"],
    has_header=False,
    schema_overrides={"RA": pl.Float64, "DEC": pl.Float64},
)
SOURCE_NAMES = np.array(list(SOURCE_CATALOG["NAME"]))
SOURCE_RAS = np.array(list(SOURCE_CATALOG["RA"]))
SOURCE_DECS = np.array(list(SOURCE_CATALOG["DEC"]))
# Some sources have the same name, only returning one of them
_, UNIQUE_SOURCE_IDX = np.unique(SOURCE_NAMES, return_index=True)
SOURCE_NAMES = SOURCE_NAMES[UNIQUE_SOURCE_IDX]
SOURCE_RAS = SOURCE_RAS[UNIQUE_SOURCE_IDX]
SOURCE_DECS = SOURCE_DECS[UNIQUE_SOURCE_IDX]
SOURCE_COORDS = SkyCoord(
    ra=SOURCE_RAS * u.deg,
    dec=SOURCE_DECS * u.deg,
    frame="fk5",
    unit="deg",
)
SOURCE_CODING_SCHEMA = {
    "obsid": pl.String,
    "livetime": pl.Float64,
    "decimation0": pl.Float64,
    "decimation1": pl.Float64,
    "decimation2": pl.Float64,
    "decimation3": pl.Float64,
    **{key: pl.Float64 for key in SOURCE_NAMES},
}


def find_closest_source(
    peak_coord: SkyCoord,
) -> tuple[float, float, float, int, str]:
    seps_arcmin = peak_coord.separation(SOURCE_COORDS).arcminute
    closest_source_idx = np.argmin(seps_arcmin)

    closest_sep = seps_arcmin[closest_source_idx]
    closest_ra = SOURCE_RAS[closest_source_idx]
    closest_dec = SOURCE_DECS[closest_source_idx]
    closest_name = SOURCE_NAMES[closest_source_idx]

    return closest_sep, closest_ra, closest_dec, closest_source_idx, closest_name


def read_catalog_csv(
    coding_csv_path: Path = Path("/archive/science_operations/source_codings.csv"),
    verbose: bool = False,
) -> pl.DataFrame:
    """Load in data about source codings for previously calculated
    observations as a dataframe, or initialize a new blank dataframe if
    no existing file is found.

    Args:
        coding_csv_path: The path to the existing coding file.
        verbose: Whether to log details of dataframe retrieval.

    Returns:
        source_coding_df: Polars dataframe with observation ID,
            livetime, per-detector average decimation, and per-source
            coding columns.
    """
    if not coding_csv_path.exists():
        if verbose:
            logger.info(
                f"No file found at {coding_csv_path}. Initializing blank dataframe."
            )
        source_coding_df = pl.DataFrame(schema=SOURCE_CODING_SCHEMA)
        return source_coding_df

    try:
        source_coding_df = pl.read_csv(coding_csv_path, schema=SOURCE_CODING_SCHEMA)
        if verbose:
            logger.info(
                f"Loaded existing catalog source codings from {coding_csv_path}."
            )
    except ComputeError:
        if verbose:
            logger.critical(
                f"Found existing coding csv at {coding_csv_path} with "
                "matching column structure, but the values can't be cast to "
                "the correct types."
            )
        raise
    except SchemaError:
        if verbose:
            logger.critical(
                f"Found existing csv at {coding_csv_path}, but it lacks the "
                "correct column structure."
            )
        raise

    return source_coding_df
