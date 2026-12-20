"""Scan through the provided observation and look for transient
candidate detections.
"""

import argparse
from dataclasses import fields, replace
from itertools import islice
from os import PathLike
from pathlib import Path
import warnings

from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from astropy.wcs import FITSFixedWarning
from loguru import logger
import numpy as np
import numpy.typing as npt

from bc_caldb import CURRENT_CALDB_VER
from science_analysis import (
    BCImageAnalysis,
    CRITERIA,
    extract_events,
    extract_paths,
    find_closest_source,
    find_nearest_pointing,
    ImageTrigger,
    RateTrigger,
    SERIES,
)


LC_BIN_SIZE_FRAMES = 38  # Roughly 0.25 seconds
TRIGGER_TIMER_SIZE_FRAMES = 15_231  # Roughly 100 seconds
TRIGGER_TIMER_SIZE_BINS = int(TRIGGER_TIMER_SIZE_FRAMES / LC_BIN_SIZE_FRAMES + 0.5)


warnings.filterwarnings("ignore", category=FITSFixedWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def construct_lightcurves(
    evt: fits.FITS_rec,
    decimation_weights: npt.NDArray[np.uint64],
) -> tuple[list[fits.FITS_rec], npt.NDArray[np.uint64], list[npt.NDArray[np.uint64]]]:
    """Construct lightcurves, bin edges, and sub-eventlists for each
    trigger series.

    Args:
        evt: Eventlist to use for lightcurve construction
        decimation_weights: Decimation level for corresponding event.

    Returns:
        series_lcs: List of lightcurves for corresponding series.
        lc_bine_framenum: Bin edges of the lightcurves in frame number.
        series_evts: List of sub-eventlists for corresponding series.
    """
    # Each lightcurve uses the same bin edges, so only build once
    series_lcs = []
    series_evts = []
    lc_bine_framenum = np.arange(
        evt["FRAMENUM"].min(),
        evt["FRAMENUM"].max() + LC_BIN_SIZE_FRAMES + 1,
        LC_BIN_SIZE_FRAMES,
        dtype=np.uint64,
    )
    for series in SERIES:
        series_mask = (
            np.isin(evt["DETID"], series.detectors)
            * np.isin(evt["GRADE"], series.grades)
            * (evt["ENERGY"] >= (series.elow_ev / 1_000))
            * (evt["ENERGY"] <= (series.ehigh_ev / 1_000))
        )
        series_evt = evt[series_mask]
        series_evts.append(series_evt)
        series_lc, _ = np.histogram(
            series_evt["FRAMENUM"],
            bins=lc_bine_framenum,
            weights=decimation_weights[series_mask],
        )
        series_lcs.append(series_lc.astype(np.uint64))

    return series_lcs, lc_bine_framenum, series_evts


def find_rate_triggers(
    series_lcs: list[npt.NDArray[np.uint64]],
    lc_bine_framenum: npt.NDArray[np.uint64],
    verbose: bool = False,
) -> list[list[RateTrigger]]:
    """Find each rate trigger in the provided lightcurves.

    Args:
        series_lcs: List of lightcurves for corresponding series.
        lc_bine_framenum: Bin edges of the lightcurves in frame number.
        verbose: Whether to log rate trigger detection.

    Return:
        rate_triggers: List of rate triggers and each ratchet within the
            triggers.
    """
    trigger_timer = 0
    criteria_current_bin_num = [0 for _ in CRITERIA]
    rate_triggers: list[list[RateTrigger]] = []
    for filled_last_bin, next_framenum0 in enumerate(islice(lc_bine_framenum, 1, None)):
        for criterion_idx, criterion in enumerate(CRITERIA):
            bg_first_bin = criteria_current_bin_num[criterion_idx]
            bg_nbins = criterion.bg_duration
            fg_nbins = criterion.fg_duration
            fg_last_bin = bg_first_bin + bg_nbins + criterion.bg_gap + fg_nbins - 1

            if fg_last_bin > filled_last_bin:
                # Don't have full LC range for this criterion yet.
                continue

            series_idx = criterion.series_idx
            criterion_lc = series_lcs[series_idx][bg_first_bin : fg_last_bin + 1]
            bg_lc = criterion_lc[:bg_nbins]
            fg_lc = criterion_lc[-fg_nbins:]

            fg_counts = np.sum(fg_lc)
            fg_expected = np.sum(bg_lc) * len(fg_lc) / len(bg_lc)
            fg_excess = fg_counts - fg_expected
            fg_sign = np.sign(fg_excess)
            score = fg_sign * fg_excess**2 / (fg_expected + criterion.min_var)

            if score >= criterion.thresh_score:
                trigger_str = (
                    f"Score {score} is greater than criterion score "
                    f"{criterion.thresh_score} "
                )
                if trigger_timer <= 0:
                    trigger_str += (
                        "and we are not currently in a rate trigger. "
                        "Appending new rate trigger."
                    )
                    rate_triggers.append(
                        [
                            RateTrigger(
                                series_idx,
                                next_framenum0 - fg_nbins * LC_BIN_SIZE_FRAMES,
                                next_framenum0 - 1,
                                score,
                            )
                        ]
                    )
                    trigger_timer = TRIGGER_TIMER_SIZE_BINS
                elif score > rate_triggers[-1][-1].score:
                    trigger_str += (
                        "and greater than previous score "
                        f"{rate_triggers[-1][-1].score} within the current "
                        "trigger. Ratcheting."
                    )
                    rate_triggers[-1].append(
                        RateTrigger(
                            series_idx,
                            next_framenum0 - fg_nbins * LC_BIN_SIZE_FRAMES,
                            next_framenum0 - 1,
                            score,
                        )
                    )
                else:
                    trigger_str += (
                        "but less than previous score "
                        f"{rate_triggers[-1][-1].score}. Not ratcheting."
                    )

                if verbose:
                    logger.info(trigger_str)

            criteria_current_bin_num[criterion_idx] += criterion.stride
        trigger_timer -= 1

    return rate_triggers


def find_image_triggers(
    rate_triggers: list[list[RateTrigger]],
    image_analyzer: BCImageAnalysis,
    series_evts: list[fits.FitsHDU],
    head: fits.Header,
    att: fits.FITS_rec,
    *,
    source_tolerance: float = 10.0,
    consideration_sigma: float = 5.0,
    candidate_sigma: float = 6.0,
    report_noise: bool = False,
    verbose: bool = False,
) -> list[ImageTrigger]:
    """Image each rate trigger ratchet and look for peaks to determine
    interesting known source behavior and candidate transients.

    Args:
        rate_triggers: List of rate triggers and each ratchet within the
            triggers.
        image_analyzer: BlackCAT BCImageAnalysis object used for
            calculations.
        series_evts: List of sub-eventlists for corresponding series.
        head: Eventlist header used as basis for imaging.
        att: BlackCAT-format attitude fits record.
        source_tolerance: How close (in arcminutes) a peak has to be to
            a catalog source to be considered positionally consistent.
        consideration_sigma: Minimum significance a peak must have over
            local background to be considered.
        candidate_sigma: Minimum significance a peak must have over
            local background to be deemed a proper candidate.
        report_noise: Include noise peaks in reported candidates.
        verbose: Whether to log details of the calculation process.

    Returns:
        image_triggers: List of image triggers found.
    """
    image_triggers: list[ImageTrigger] = []
    num_triggers = len(rate_triggers)
    for trigger_id, rate_trigger_list in enumerate(rate_triggers):
        if verbose:
            logger.info(f"Processing trigger {trigger_id + 1}/{num_triggers}.")
        num_ratchets = len(rate_trigger_list)
        for ratchet, rate_trigger in enumerate(rate_trigger_list):
            if verbose:
                logger.info(f"Processing trigger image {ratchet + 1}/{num_ratchets}.")

            trigger_series = SERIES[rate_trigger.series]
            series_evt = series_evts[rate_trigger.series]
            trigger_evt = series_evt[
                (series_evt["FRAMENUM"] >= rate_trigger.framenum0)
                * (series_evt["FRAMENUM"] <= rate_trigger.framenum1)
            ]

            trigger_start_ts = trigger_evt["TIME"].min()
            image_analyzer.set_ra_dec_roll(
                *find_nearest_pointing(att, trigger_start_ts)
            )

            trigger_image_hdu = image_analyzer.eventlist_to_image(
                counts=trigger_evt, header=head, add_wcs=True
            )
            peaks = image_analyzer.find_peaks(
                trigger_image_hdu.data,
                trigger_image_hdu.header,
                min_sigma=consideration_sigma,
            )

            for peak in peaks:
                peak_x, peak_y = peak["xy"]
                peak_ra, peak_dec = peak["radec"]

                # All trigger types share the same baseline structure.
                image_trigger = ImageTrigger(
                    trigger_id=trigger_id,
                    ratchet=ratchet,
                    significance=peak["local_sig"],
                    peak_sky_coords=(peak_ra, peak_dec),
                    peak_image_coords=(peak_x, peak_y),
                    detectors=trigger_series.detectors,
                    grades=trigger_series.grades,
                    energy_range_kev=(
                        trigger_series.elow_ev / 1_000,
                        trigger_series.ehigh_ev / 1_000,
                    ),
                    timestamp_range_s=(trigger_start_ts, trigger_evt["TIME"].max()),
                    ground_origin=True,
                )

                peak_coord = SkyCoord(
                    ra=peak_ra * u.degree,
                    dec=peak_dec * u.degree,
                    frame="fk5",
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


def find_ground_candidates(
    obs_id: str,
    image_analyzer: BCImageAnalysis,
    *,
    l1_path: PathLike | str = "/archive/science_operations/level1",
    source_tolerance: float = 10.0,
    consideration_sigma: float = 5.0,
    candidate_sigma: float = 6.0,
    include_slew: bool = True,
    report_noise: bool = False,
    verbose: bool = False,
) -> list[ImageTrigger]:
    """Scan through a given observation ID and find transient candidates
    using the trigger.py criteria and series.

    Args:
        obs_id: ID of the observations to process.
        image_analyzer: BlackCAT BCImageAnalysis object used for
            calculations.
        l1_path: Path to the base directory holding level1 fits files.
            Subdirectories must follow the BlackCAT HEASARC structure."
        source_tolerance: How close (in arcminutes) a peak has to be to
            a catalog source to be considered positionally consistent.
        consideration_sigma: Minimum significance a peak must have over
            local background to be considered.
        candidate_sigma: Minimum significance a peak must have over
            local background to be deemed a proper candidate.
        include_slew: Look for triggers within the slew portion of the
            observation as well.
        report_noise: Include noise peaks in reported candidates.
        verbose: Whether to log details of the calculation process.

    Returns:
        image_triggers: List of ImageTrigger objects for each candidate
            and known source found in processing.
    """
    if verbose:
        logger.info(f"Processing observation {obs_id}.")

    # TODO: Add compensation for handling cleaned files
    evt_path, slew_path, att_path, _ = extract_paths(
        Path(l1_path), obs_id, verbose=verbose
    )

    slew_path = slew_path if include_slew else None
    if (evt_path is None) and (slew_path is None):
        if verbose:
            logger.warning(
                f"Returning empty list for observation {obs_id} since no "
                f"events found with provided include_slew = {include_slew}."
            )
        return []

    evt, head, _, decimation_weights = extract_events(evt_path, slew_path, verbose)

    if verbose:
        logger.info("Building lightcurves for each series.")
    series_lcs, lc_bine_framenum, series_evts = construct_lightcurves(
        evt, decimation_weights
    )

    if verbose:
        logger.info("Finding rate triggers.")
    rate_triggers = find_rate_triggers(series_lcs, lc_bine_framenum, verbose)

    if verbose:
        num_ratchet = 0
        for rate_trigger in rate_triggers:
            num_ratchet += len(rate_trigger)
        logger.info(
            f"There are {len(rate_triggers)} rate triggers. These were "
            f"ratcheted {num_ratchet} times total, so {num_ratchet} images "
            "will be generated."
        )
        logger.info("Finding image triggers.")

    image_triggers = find_image_triggers(
        rate_triggers,
        image_analyzer,
        series_evts,
        head,
        fits.getdata(att_path, 1),
        source_tolerance=source_tolerance,
        consideration_sigma=consideration_sigma,
        candidate_sigma=candidate_sigma,
        report_noise=report_noise,
        verbose=verbose,
    )

    return image_triggers


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ground_trigger_candidates",
        description=(
            "Scan through the provided observation and look for transient "
            "candidate detections."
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
        "-x",
        "--exclude_slew",
        help="Look for triggers only in stable pointing.",
        action="store_false",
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

    image_triggers = find_ground_candidates(
        args.obs_id,
        image_analyzer,
        l1_path=args.l1_path,
        source_tolerance=args.source_tolerance,
        consideration_sigma=args.consideration_sigma,
        candidate_sigma=args.candidate_sigma,
        include_slew=args.exclude_slew,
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
