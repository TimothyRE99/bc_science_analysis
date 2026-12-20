"""Parse the provided observation's housekeeping to read and process any
onboard trigger candidates.
"""

import argparse
from dataclasses import fields, replace
from os import PathLike
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from loguru import logger

from bc_caldb import CURRENT_CALDB_VER
from science_analysis import (
    BCImageAnalysis,
    extract_paths,
    find_closest_source,
    ImageTrigger,
    MISSION_OFFSET_SECONDS,
)


IMAGE_EXT = "BURST_RESPONSE_IMAGE_TLM"
IMAGE_PEAK_EXT = "BURST_RESPONSE_IMAGE_PEAK_TLM"
# TODO: Add handling for pointing_unavailable
INVALID_OUTCOMES = [
    "ERROR",
    "IMAGING_FAILED",
    "INVALID",
    "NO_PEAKS",
    "POINTING_UNAVAILABLE",
]


def extract_bitmask(bitmask: int) -> list[int]:
    """Turn a bitmask into a list of which bits are 1."""
    extracted = []
    bit = 0
    while bitmask > 0:
        if bitmask & 1:
            extracted.append(bit)
        bitmask >>= 1
        bit += 1
    return extracted


def image_loc_to_xy(
    image_loc_0: float,
    image_loc_1: float,
    image_analyzer: BCImageAnalysis,
) -> tuple[float, float]:
    """Returns the x and y sky pixel locations based on onboard
    image_loc_0/1 values.
    """
    pix_scale_x, pix_scale_y = image_analyzer.imager.sky_pixel_size_rad
    boresight_y, boresight_x = (image_analyzer.imager.image_minshape - 1) / 2
    x = image_loc_0 / pix_scale_x + boresight_x
    y = image_loc_1 / pix_scale_y + boresight_y
    return x, y


def find_space_candidates(
    obs_id: str,
    image_analyzer: BCImageAnalysis,
    *,
    l1_path: PathLike | str = "/archive/science_operations/level1",
    source_tolerance: float = 10.0,
    consideration_sigma: float = 5.0,
    candidate_sigma: float = 6.0,
    report_noise: bool = False,
    verbose: bool = False,
) -> list[ImageTrigger]:
    """Parse the provided observation's housekeeping to read and process
    any onboard trigger candidates.

    Args:
        obs_id: ID of the observations to process.
        image_analyzer: BlackCAT BCImageAnalysis object used for
            calculations of onboard image positions.
        l1_path: Path to the base directory holding level1 fits files.
            Subdirectories must follow the BlackCAT HEASARC structure."
        source_tolerance: How close (in arcminutes) a peak has to be to
            a catalog source to be considered positionally consistent.
        consideration_sigma: Minimum significance a peak must have over
            local background to be considered.
        candidate_sigma: Minimum significance a peak must have over
            local background to be deemed a proper candidate.
        report_noise: Include noise peaks in reported candidates.
        verbose: Whether to log details of the parsing process.

    Returns:
        image_triggers: List of ImageTrigger objects for each candidate
            and known source parsed.
    """
    if verbose:
        logger.info(f"Processing observation {obs_id}.")

    _, _, _, obs_path = extract_paths(Path(l1_path), obs_id, verbose=verbose)
    # TODO: Update paths to new standard (e.g. _hk.fits.gz)
    hk_path = obs_path / "auxil" / f"bl{obs_id}.hk.gz"
    if not hk_path.exists():
        if verbose:
            logger.warning(
                f"No housekeeping in obseration {obs_id} since {hk_path} does"
                " not exist. Returning empty list."
            )
        return []

    if verbose:
        logger.info("Retrieving image and image peak telmetries.")
    try:
        image_tlm = fits.getdata(hk_path, IMAGE_EXT)
        image_peak_tlm = fits.getdata(hk_path, IMAGE_PEAK_EXT)
    except (IndexError, KeyError):
        if verbose:
            logger.warning(
                f"Housekeeping in observation {obs_id} is lacking triggers. "
                "Returning empty list."
            )
        return []

    if verbose:
        logger.info("Parsing triggers.")
    image_triggers: list[ImageTrigger] = []
    for image in image_tlm:
        if image["OUTCOME"] in INVALID_OUTCOMES:
            continue

        image_id = image["IMAGE_ID"]
        if image["PHOTON_SELECTOR_START_TIME_BASE"] != "UTC_UNIX_EPOCH":
            if verbose:
                logger.warning(
                    "Not configured to handle non-UNIX epoch timebases. "
                    f"Skipping image {image_id}."
                )
            continue

        grade_mask = (int(image["PHOTON_SELECTOR_GRADES_HIGH"]) << 64) | int(
            image["PHOTON_SELECTOR_GRADES_LOW"]
        )
        start_ts_bc = (
            image["PHOTON_SELECTOR_START_TIME_SEC"]
            + 2e-5 * image["PHOTON_SELECTOR_START_TIME_SUBSEC"]
        ) - MISSION_OFFSET_SECONDS
        image_trigger = ImageTrigger(
            trigger_id=image["TRIGGER_ID"],
            ratchet=image["RATCHET_NUMBER"],
            significance=0.0,
            peak_sky_coords=(0.0, 0.0),
            peak_image_coords=(0.0, 0.0),
            detectors=[0, 1, 2, 3],
            grades=extract_bitmask(grade_mask),
            energy_range_kev=(
                image["PHOTON_SELECTOR_ELOW"] / 1_000,
                image["PHOTON_SELECTOR_EHIGH"] / 1_000,
            ),
            timestamp_range_s=(
                start_ts_bc,
                start_ts_bc + image["PHOTON_SELECTOR_DURATION"],
            ),
            ground_origin=False,
        )

        image_peaks = image_peak_tlm[image_peak_tlm["IMAGE_ID"] == image_id]
        for peak in image_peaks:
            peak_sigma = peak["STRENGTH"] / peak["LOCAL_SIGMA"]
            if peak_sigma < consideration_sigma:
                continue
            image_trigger.significance = peak_sigma

            peak_ra = peak["RA_DEC_0"]
            peak_dec = peak["RA_DEC_1"]
            image_trigger.peak_sky_coords = (peak_ra, peak_dec)
            image_trigger.peak_image_coords = image_loc_to_xy(
                peak["IMAGE_LOC_0"],
                peak["IMAGE_LOC_1"],
                image_analyzer,
            )

            peak_coord = SkyCoord(
                ra=peak_ra * u.degree, dec=peak_dec * u.degree, frame="fk5"
            )
            closest_sep, source_ra, source_dec, source_id, source_name = (
                find_closest_source(peak_coord)
            )
            if closest_sep <= source_tolerance:
                if verbose:
                    logger.info(
                        f"Found peak positionally consistent with {source_name}."
                    )
                image_trigger.source_id = source_id
                image_trigger.source_name = source_name
                image_trigger.source_coords = (source_ra, source_dec)
                image_trigger.peak_type = "interesting"
                image_triggers.append(replace(image_trigger))
            elif image_trigger.significance >= candidate_sigma:
                if verbose:
                    logger.info(
                        "Found peak with significance above "
                        f"{candidate_sigma}. Marking as candidate."
                    )
                image_trigger.peak_type = "candidate"
                image_triggers.append(replace(image_trigger))
            elif report_noise:
                if verbose:
                    logger.info(
                        f"Found noise peak at {image_trigger.significance} sigma."
                    )
                image_triggers.append(replace(image_trigger))

    return image_triggers


def main():
    parser = argparse.ArgumentParser(
        prog="space_trigger_candidates",
        description=(
            "Parse the provided observation's housekeeping to read and "
            "process any onboard trigger candidates."
        ),
    )
    parser.add_argument(
        "obs_id",
        help="ID of the observation to process.",
        type=str,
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
        "--source_tolerance",
        help=(
            "How close (in arcminutes) a peak has to be to a catalog source "
            "to be considered positionally consistent."
        ),
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--consideration_sigma",
        help=(
            "Minimum significance a peak must have over local background to "
            "be considered."
        ),
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--candidate_sigma",
        help=(
            "Minimum significance a peak must have over local background to "
            "be deemed a proper candidate."
        ),
        type=float,
        default=6.0,
    )
    parser.add_argument(
        "-n",
        "--report_noise",
        help="Include noise peaks in reported candidates.",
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

    image_triggers = find_space_candidates(
        args.obs_id,
        image_analyzer,
        l1_path=args.l1_path,
        source_tolerance=args.source_tolerance,
        consideration_sigma=args.consideration_sigma,
        candidate_sigma=args.candidate_sigma,
        report_noise=args.report_noise,
        verbose=args.verbose,
    )

    for image_trigger in image_triggers:
        if image_trigger.peak_type == "noise":
            continue

        for field in fields(image_trigger):
            print(f"{field.name}: {getattr(image_trigger, field.name)}")
        print()


if __name__ == "__main__":
    main()
