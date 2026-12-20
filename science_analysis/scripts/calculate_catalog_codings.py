"""Calculate the coding for each BlackCAT catalog source within the
provided observations, as well as the observation livetime and average
decimations.
"""

import argparse
from os import PathLike
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from loguru import logger
import numpy as np
import polars as pl

from bc_caldb import CURRENT_CALDB_VER
from science_analysis import (
    BCImageAnalysis,
    extract_paths,
    read_catalog_csv,
    SOURCE_CODING_SCHEMA,
    SOURCE_COORDS,
    SOURCE_NAMES,
)


warnings.filterwarnings("ignore", category=FITSFixedWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def calculate_average_decimation(
    evt_path: Path,
    verbose: bool = False,
) -> tuple[float, float, float, float]:
    """Calculate the average decimation (correction factor for
    mask-weighted counts) for each detector in an eventlist. Eventlist
    requires BlackCAT-structured DECIMATIONS extensions.

    Args:
        evt_path: Path to the eventlist to analyze.
        verbose: Whether to log details of decimation averaging.

    Returns:
        decimations: Length-4 tuple containing the average decimations
            for each corresponding detector.
    """
    decimations = []
    for det_id in range(4):
        try:
            decimation_rec = fits.getdata(evt_path, ("DECIMATIONS", det_id))
        except (IndexError, KeyError):
            if verbose:
                logger.critical(
                    f"Eventlist at {evt_path} does not contain a DECIMATIONS "
                    f"extension for detector {det_id}."
                )
            raise

        if len(decimation_rec) == 0:
            if verbose:
                logger.info(
                    f"No decimations present for detector {det_id}. Assuming "
                    "data is not decimated."
                )
            decimations.append(1.0)
            continue

        if verbose:
            logger.info(
                f"Decimation levels found for detector {det_id}. Calculating "
                "average decimation."
            )

        start_times = decimation_rec["START"]
        stop_times = decimation_rec["STOP"]
        # Rescaled to uint64 to avoid overflow when using as power.
        levels = decimation_rec["LEVEL"].astype(np.uint64)

        scaled_duration = np.sum((stop_times - start_times) / np.power(2, levels))
        decimations.append((stop_times.max() - start_times.min()) / scaled_duration)

    return tuple(decimations)


def calculate_codings(
    observation_ids: list[str],
    image_analyzer: BCImageAnalysis,
    *,
    l1_path: PathLike | str = "/archive/science_operations/level1",
    coding_csv_path: PathLike | str = "/archive/science_operations/source_codings.csv",
    overwrite_existing: bool = False,
    verbose: bool = False,
) -> None:
    """
    Calculates the livetimes, per-detector average decimations, and
    focal plane array coding (in cm^2) of each BlackCAT catalog source
    within the provided observation's stable pointing.

    Args:
        observation_ids: IDs of the observations to process.
        image_analyzer: BlackCAT BCImageAnalysis object used for
            calculations.
        l1_path: Path to the base directory holding level1 fits files.
            Subdirectories must follow the BlackCAT HEASARC structure.
        coding_csv_path: Path to read the previously calculated codings
            from and write newly calculated codings to.
        overwrite_existing: Whether to overwrite preivously calculated
            codings or skip re-processing if the observation in question
            exists in the csv.
        verbose: Whether to log details of the calculation process.
    """
    if verbose:
        logger.info("Initializing dataframe from provided file.")
    source_coding_df = read_catalog_csv(Path(coding_csv_path), verbose=verbose)

    existing_obsids = [str(obs_id) for obs_id in source_coding_df["obsid"]]
    preliminary_wcs_hdu = fits.PrimaryHDU(
        np.zeros(image_analyzer.imager.image_minshape, dtype=np.uint8)
    )
    for obs_id in observation_ids:
        if verbose:
            logger.info(f"Processing observation {obs_id}.")

        if (obs_id in existing_obsids) and not overwrite_existing:
            if verbose:
                logger.info(
                    "Observation already exists and overwrite_existing is "
                    "false. Skipping re-processing."
                )
            continue

        # TODO: Add compensation for handling cleaned files
        evt_path, _, att_path, _ = extract_paths(Path(l1_path), obs_id, verbose=verbose)
        if evt_path is None:
            if verbose:
                logger.warning(
                    f"Skipping obseration {obs_id} since stable eventlist "
                    "does not exist."
                )
            continue

        evt, head = fits.getdata(evt_path, 1, header=True)

        if verbose:
            logger.info("Calculating observation livetime.")
        livetime = image_analyzer.live_time(evt)

        if verbose:
            logger.info("Calculating per-detector average decimations.")
        deci0, deci1, deci2, deci3 = calculate_average_decimation(evt_path)

        if verbose:
            logger.info("Calculating observation stable pointing direction.")
        att = fits.getdata(att_path, 1)
        att = att[(att["TIME"] >= head["TSTABLE"])]
        image_analyzer.set_ra_dec_roll(*np.median(att["POINTING"], axis=0))

        if verbose:
            logger.info("Calculating source positions in field of view.")
        source_codings = np.zeros(len(SOURCE_NAMES), dtype=np.float64)
        wcs_hdu = image_analyzer._add_wcs_keywords(preliminary_wcs_hdu)
        wcs = WCS(wcs_hdu.header)
        source_image_xs, source_image_ys = wcs.world_to_pixel(SOURCE_COORDS)
        source_image_xs = np.round(source_image_xs).astype(int)
        source_image_ys = np.round(source_image_ys).astype(int)
        in_fov_mask = (
            (source_image_xs >= 0)
            * (source_image_xs < image_analyzer.imager.image_minshape[1])
            * (source_image_ys >= 0)
            * (source_image_ys < image_analyzer.imager.image_minshape[0])
        )
        source_codings[in_fov_mask] = image_analyzer.imager.coding_map[
            source_image_ys[in_fov_mask], source_image_xs[in_fov_mask]
        ]

        if verbose:
            logger.info("Populating new row and updating dataframe.")
        new_row = pl.DataFrame(
            [obs_id, livetime, deci0, deci1, deci2, deci3, *source_codings],
            schema=SOURCE_CODING_SCHEMA,
            orient="row",
        )
        source_coding_df = source_coding_df.update(new_row, on="obsid", how="full")

    if verbose:
        logger.info(f"Saving dataframe to {coding_csv_path}.")
    source_coding_df = source_coding_df.sort("obsid")
    source_coding_df.write_csv(coding_csv_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="calculate_catalog_codings",
        description=(
            "Calculate the coding for each BlackCAT catalog source within "
            "the provided observations, as well as the observation livetime "
            "and average decimations."
        ),
    )
    parser.add_argument(
        "observation_ids",
        help="IDs of the observations to process.",
        type=str,
        nargs="+",
    )
    parser.add_argument(
        "--l1_path",
        help=(
            "Path to the base directory holding level1 fits files. "
            "Subdirectories must follow the BlackCAT HEASARC structure."
        ),
        type=str,
        default="/archive/science_operations/level1/",
    )
    parser.add_argument(
        "--coding_csv_path",
        help=(
            "Path to read the previously calculated codings from and write "
            "newly calculated codings to."
        ),
        type=str,
        default="/archive/science_operations/source_observations.csv",
    )
    parser.add_argument(
        "-f",
        "--overwrite_existing",
        help=(
            "Whether to overwrite preivously calculated codings or skip "
            "re-processing if the observation in question exists in the csv."
        ),
        action="store_true",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        help="Whether to log details of the calculation process.",
        action="store_true",
    )

    # TODO: Add image_analyzer to command line arguments
    image_analyzer = BCImageAnalysis(caldb_version=CURRENT_CALDB_VER)

    args = parser.parse_args()
    calculate_codings(
        args.observation_ids,
        image_analyzer,
        l1_path=args.l1_path,
        coding_csv_path=args.coding_csv_path,
        overwrite_existing=args.overwrite_existing,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
