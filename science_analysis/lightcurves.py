"""Functions for generating lightcurves of sources or triggers."""

from datetime import datetime, timedelta, UTC
from pathlib import Path
from typing import Optional
import warnings

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
import astropy.units as u
from astropy.wcs import FITSFixedWarning, WCS
from loguru import logger
import numpy as np
import numpy.typing as npt
from polars.exceptions import ColumnNotFoundError

from . import __version__ as soft_ver
from .bc_image_analyzer import BCImageAnalysis
from .constants import HEASARC_DT_FORMAT, MISSION_OFFSET_SECONDS
from .helpers import extract_paths, extract_events
from .sources import read_catalog_csv, SOURCE_DECS, SOURCE_NAMES, SOURCE_RAS
from .trigger import find_nearest_pointing, ImageTrigger


OBSID_DT_FORMAT = "%Y%m%d%H%M"
TRIGID_DT_FORMAT = "%Y%m%d%H%M%S"


warnings.filterwarnings("ignore", category=FITSFixedWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def find_obs_id_from_dt(
    dt: datetime,
    *,
    l1_path: Path = Path("/archive/science_operations/level1"),
    verbose: bool = False,
) -> Optional[str]:
    """Calculate which observation, if any, contains the provided
    datetime and return its observation ID.

    Args:
        dt: Datetime to locate.
        l1_path: Path to the base directory holding level1 fits files.
            Subdirectories must follow the BlackCAT HEASARC structure.
        verbose: Whether to log failure-to-find reasons.

    Returns:
        obs_id: Observation ID of the observation containing the
            datetime, or None if none exists.
    """
    dt_obs_id = dt.strftime(OBSID_DT_FORMAT)

    try:
        obs_id = max(
            [
                obs_id_path.name
                for obs_id_path in l1_path.glob("*/*/*")
                if obs_id_path.name < dt_obs_id
            ]
        )
    except ValueError:
        if verbose:
            logger.warning(f"Requested datetime {dt} too early. No obs_id found.")
        return

    stab_path, slew_path, _, _ = extract_paths(l1_path, obs_id)

    if (stab_path is None) and (slew_path is None):
        if verbose:
            logger.warning(f"Requested observation {obs_id} has no events.")
        return None

    evt_path = stab_path if stab_path is not None else slew_path
    header = fits.getheader(evt_path)
    stop_dt = datetime.strptime(header["DATE-END"], HEASARC_DT_FORMAT).replace(
        tzinfo=UTC
    )

    if stop_dt < dt:
        if verbose:
            logger.warning(
                f"Requested datetime {dt} does not fall within an available "
                "observation."
            )
        obs_id = None

    return obs_id


def find_trigger_events(
    start_obs_id: Optional[str],
    stop_obs_id: Optional[str],
    *,
    l1_path: Path = Path("/archive/science_operations/level1"),
    verbose: bool = False,
) -> tuple[
    Optional[fits.FITS_rec],
    Optional[fits.Header],
    Optional[fits.FITS_rec],
    Optional[npt.NDArray[np.uint64]],
    Optional[fits.Header],
]:
    """Extract events, headers, attitudes, and decimation weights for
    up to two provided obseration IDs that contain the desired trigger.

    Args:
        start_obs_id: Observation ID of the obseration the trigger
            starts in.
        stop_obs_id: Observation ID of the observation the trigger
            ends in.
        l1_path: Path to the base directory holding level1 fits files.
            Subdirectories must follow the BlackCAT HEASARC structure.
        verbose: Whether to log if either of the observations aren't
            provided.

    Returns:
        evt: Events from the provided observations.
        evt_head: Combined header covering the provided observations.
        att: Attitudes from the provided obserations.
        decimation_weights: Decimation weight of each returned event.
        prim_head: Primary header of the stable events of the last
            included observation.
    """
    if verbose and (start_obs_id is None):
        logger.warning(
            "Start of trigger does not fall within an available observation."
        )

    if verbose and (stop_obs_id is None):
        logger.warning("End of trigger does not fall within an available observation.")

    stop_obs_id = None if stop_obs_id == start_obs_id else stop_obs_id

    evt_tables = []
    att_tables = []
    t_start, t_stop, t_elapse, ontime = (np.inf, 0, 0, 0)
    decimation_weights = np.zeros(0, dtype=np.uint64)
    for obs_id in [start_obs_id, stop_obs_id]:
        if obs_id is None:
            continue

        # TODO: Add compensation for handling cleaned files
        stab_path, slew_path, att_path, _ = extract_paths(
            l1_path, obs_id, verbose=verbose
        )
        evt, ehead, phead, decs = extract_events(stab_path, slew_path, verbose)
        if evt is None:
            continue

        evt_head = ehead
        prim_head = phead
        evt_tables.append(Table(evt))

        att = fits.getdata(att_path, 1)
        att_tables.append(Table(att))

        t_start = min(t_start, evt_head["TSTART"])
        t_stop = max(t_stop, evt_head["TSTOP"])
        t_elapse += evt_head["TELAPSE"]
        ontime += evt_head["ONTIME"]

        decimation_weights = np.concatenate((decimation_weights, decs))

    if len(evt_tables) == 0:
        return None, None, None, None, None

    evt_head["TSTART"] = t_start
    evt_head["TSTOP"] = t_stop
    evt_head["TELAPSE"] = t_elapse
    evt_head["ONTIME"] = ontime

    evt_hdu = fits.BinTableHDU(vstack(evt_tables), header=evt_head)
    evt = evt_hdu.data
    evt_head = evt_hdu.header

    att_hdu = fits.BinTableHDU(vstack(att_tables))
    att = att_hdu.data

    return evt, evt_head, att, decimation_weights, prim_head


def mask_events(
    evt: fits.FITS_rec,
    detectors: list[int],
    grades: list[int],
    energies: float,
) -> tuple[fits.FITS_rec, npt.NDArray[np.bool_]]:
    """Mask events by each non-time trigger criterion."""
    detector_mask = np.isin(evt["DETID"], detectors)
    grade_mask = np.isin(evt["GRADE"], grades)
    energy_mask = (evt["ENERGY"] >= energies[0]) * (evt["ENERGY"] <= energies[1])
    trigger_mask = detector_mask * grade_mask * energy_mask
    return evt[trigger_mask], trigger_mask


def build_aligned_bins(
    full_left: float,
    full_right: float,
    centered_left: float,
    centered_right: float,
) -> tuple[npt.NDArray[np.float64]]:
    """Build bin edges starting from a specified bin definition."""
    width = centered_right - centered_left
    n_left = int(np.floor((full_left - centered_left) / width))
    n_right = int(np.ceil((full_right - centered_left) / width))

    steps = np.arange(n_left, n_right + 1, dtype=np.float64)
    bine = (centered_left + steps * width).astype(np.float64)

    return bine


def calculate_lightcurves(
    *,
    evt: fits.FITS_rec,
    evt_head: fits.Header,
    decimation_weights: npt.NDArray[np.uint64],
    peak_xy: tuple[float, float],
    image_analyzer: BCImageAnalysis,
    bine: npt.NDArray[np.float64],
    detectors: list[int],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Calculate light curve in the direction of a specified image x, y
    pair over the provided events.

    Args:
        evt: Events to calculate the lightcurve on.
        evt_head: Header corresponding to the provided events.
        decimation_weights: Decimation weights for each event.
        peak_xy: Image direction to weight events in the direction of.
        image_analyzer: BlackCAT BCImageAnalysis object used for
            calculations.
        bine: Bin edges for each lightcurve bin.
        detectors: Detectors to include events from in the light curve.

    Returns:
        lc: Lightcurve in the specified direction. Counts / s / cm^2.
        lcu: Uncertainties for each lightcurve bin.
    """
    # Scaling first and final bin width to get prper livetime.
    binw_bine = bine.copy()
    binw_bine[0] = evt["TIME"].min()
    binw_bine[-1] = evt["TIME"].max() + evt_head["TIMEDEL"]
    binw = np.diff(binw_bine)

    q = np.zeros(len(bine) - 1, dtype=np.float64)
    r = np.zeros(len(bine) - 1, dtype=np.float64)
    for detid in detectors:
        det_mask = evt["DETID"] == detid
        det_evt = evt[det_mask]
        det_decimation_weights = decimation_weights[det_mask]

        if len(det_evt) == 0:
            continue

        scaled_total_hist, _ = np.histogram(
            det_evt["TIME"], bins=bine, weights=det_decimation_weights
        )

        mask_weights, flags = image_analyzer.weight_eventlist(
            counts=det_evt,
            header=evt_head,
            image_xy=peak_xy,
        )
        weights = mask_weights * det_decimation_weights
        scaled_peak_hist, _ = np.histogram(
            det_evt[flags == 0]["TIME"], bins=bine, weights=weights[flags == 0]
        )

        scaled_bg_hist = scaled_total_hist - scaled_peak_hist
        livetime_hist = binw * image_analyzer.LIVETIME_FRACTION
        det_area = (
            image_analyzer.goodpix_fraction[detid]
            * image_analyzer.imager.instrument.detector_area
        )
        scaled_bg_rate_hist = scaled_bg_hist / livetime_hist / det_area

        q += scaled_peak_hist / scaled_bg_rate_hist
        coding = image_analyzer.imager.coding_maps[detid][
            np.round(peak_xy[1]).astype(int),
            np.round(peak_xy[0]).astype(int),
        ]
        r += coding * livetime_hist / scaled_bg_rate_hist

    lc = (1 / image_analyzer.efficiency) * (q / r)
    lcu = (1 / image_analyzer.efficiency) * (1 / np.sqrt(r))

    return lc, lcu


def write_lightcurve(
    lc: npt.NDArray[np.float64],
    lcu: npt.NDArray[np.float64],
    bine: npt.NDArray[np.float64],
    source_ra: float,
    source_dec: float,
    elow_kev: float,
    ehigh_kev: float,
    evt_head: fits.Header,
    prim_head: fits.Header,
    *,
    trig_id: Optional[str] = None,
    trig_num: Optional[int] = None,
    trig_ts: Optional[float] = None,
    outfile: Optional[Path] = None,
    reprocessing: bool = False,
    verbose: bool = False,
) -> fits.HDUList:
    # TODO: Complete docstring.
    """Create a BlackCAT-formatted lightcurve HDUList.

    Args:
        event_file:
        time_bine:
        lc:
        lc_err:
        obj_ra:
        obj_dec:
        e_min:
        e_max:
        trig_id:
        trig_num:
        trig_ts:
        outfile:
        reprocessing:
        verbose:

    Returns:
        lightcurve_hdul:
    """
    creation_date = datetime.now(tz=UTC).strftime(HEASARC_DT_FORMAT)[:-3]
    creator = "BC_SCIENCE_ANALYSIS"

    if verbose:
        logger.info("Generating lightcurve primary header and HDU.")
    lc_prim_head = prim_head.copy()
    lc_prim_head["DATE"] = creation_date
    lc_prim_head["CREATOR"] = creator
    lc_prim_head["DATE-OBS"] = datetime.fromtimestamp(
        bine[0] + MISSION_OFFSET_SECONDS, tz=UTC
    ).strftime(HEASARC_DT_FORMAT)[:-3]
    lc_prim_head["DATE-END"] = datetime.fromtimestamp(
        bine[-1] + MISSION_OFFSET_SECONDS, tz=UTC
    ).strftime(HEASARC_DT_FORMAT)[:-3]
    lc_prim_hdu = fits.PrimaryHDU(header=lc_prim_head)

    if verbose:
        logger.info("Generating lightcurve extension header.")
    lc_head = evt_head.copy()
    lc_head.set("RA_OBJ", source_ra, "[deg] Object R.A.", after="OBS_MODE")
    lc_head.set("DEC_OBJ", source_dec, "[deg] Object Dec.", after="RA_OBJ")
    trig_dt = (
        datetime.fromtimestamp(trig_ts + MISSION_OFFSET_SECONDS, tz=UTC)
        if trig_ts is not None
        else "NAN"
    )
    trig_id = trig_dt.strftime(TRIGID_DT_FORMAT) if trig_ts is not None else "NAN"
    lc_head.set("TRIG_ID", trig_id, "Trigger ID", after="ONTIME")
    lc_head.set(
        "TRIGGER",
        trig_num if trig_num is not None else "NAN",
        "Trigger number",
        after="TRIG_ID",
    )
    lc_head.set(
        "TRIGTIME",
        trig_ts,
        "Seconds since 01 Jan 2025 00:00:00",
        after="TRIGGER",
    )
    trig_utc = (
        trig_dt.strftime(HEASARC_DT_FORMAT)[:-3] if trig_ts is not None else "NAN"
    )
    lc_head.set("TRIGUTC", trig_utc, "Datetime of er in UTC", after="TRIGTIME")
    lc_head.set("E_MIN", elow_kev, "Lower energy boundary", after="TRIGUTC")
    lc_head.set("E_MAX", ehigh_kev, "High energy boundary", after="E_MIN")
    lc_head.set("E_UNIT", "keV", "Unit for the energy", after="E_MAX")
    lc_head.set("HDUCLAS3", "RATE", "hduclas3", after="HDUCLAS2")

    lc_head["TIMEDEL"] = np.diff(bine).min()
    lc_head["TELAPSE"] = bine[-1] - bine[0]
    lc_head["ONTIME"] = bine[-1] - bine[0]
    lc_head["HDUCLAS1"] = "LIGHTCURVE"
    lc_head["HDUCLAS2"] = "NET"
    lc_head["CREATOR"] = creator
    lc_head["PROCVER"] = soft_ver + "." + lc_head["CALDBVER"]
    if reprocessing:
        lc_head["SEQPNUM"] = lc_head["SEQPNUM"] + 1
    lc_head["SOFTVER"] = (soft_ver, "Software version")
    lc_head["DATE"] = creation_date

    if verbose:
        logger.info("Generating lightcurve extension data, HDU, and full HDUList.")
    lc_data = fits.ColDefs(
        [
            fits.Column(name="TIME", format="1D", unit="s", array=bine[1:]),
            fits.Column(name="RATE", format="1E", unit="count /s /cm**2", array=lc),
            fits.Column(name="ERROR", format="1E", unit="count /s /cm**2", array=lcu),
        ]
    )
    lc_hdu = fits.BinTableHDU.from_columns(lc_data, name="LIGHTCURVE", header=lc_head)
    lc_hdu.header.comments["TTYPE1"] = "Time in sec since 01 Jan 2025 00:00:00"
    lc_hdu.header.comments["TTYPE2"] = "Background subtracted rate"
    lc_hdu.header.comments["TTYPE3"] = "Background subtracted rate error"
    hdul_lc = fits.HDUList([lc_prim_hdu, lc_hdu])

    if outfile is not None:
        if verbose:
            logger.info(f"Saving HDUList to {outfile}")
        hdul_lc.writeto(outfile, overwrite=True, checksum=True)

    return hdul_lc


def trigger_lightcurve(
    trigger: ImageTrigger,
    image_analyzer: BCImageAnalysis,
    *,
    l1_path: Path = Path("/archive/science_operations/level1"),
    fixed_bin_width: float = 10.0,
    verbose: bool = False,
) -> tuple[Optional[fits.HDUList], Optional[fits.HDUList]]:
    """Generate lightcurves in the direction of the source provided by a
    ground or space BlackCAT image trigger.

    Generates a lightcurve on both trigger-specified bin widths and a
    user-provided bin width.

    Args:
        trigger: Image trigger to generate the light curve based on.
        image_analzyer: BlackCAT BCImageAnalysis object used for
            calculations.
        l1_path: Path to the base directory holding level1 fits files.
            Subdirectories must follow the BlackCAT HEASARC structure.
        fixed_bin_width: Bin width (in seconds) to generate the
            user-defined bin width lightcurve on.
        verbose: Whether to log progress and warning messages.

    Returns:
        trigger_hdul: Fits HDUList representing a lightcurve
            file for the lightcurve calculated on the
            trigger-defined bin widths.
        fixed_hdul: Fits HDUList representing a lightcurve
            file for the lightcurve calculated on the
            user-defined bin widths.
    """
    if verbose:
        logger.info("Determining observation that contains the trigger.")
    start_ts, stop_ts = trigger.timestamp_range_s
    start_obs_id = find_obs_id_from_dt(
        datetime.fromtimestamp(start_ts + MISSION_OFFSET_SECONDS, tz=UTC),
        l1_path=l1_path,
        verbose=verbose,
    )
    stop_obs_id = find_obs_id_from_dt(
        datetime.fromtimestamp(stop_ts + MISSION_OFFSET_SECONDS, tz=UTC),
        l1_path=l1_path,
        verbose=verbose,
    )

    if verbose:
        logger.info("Extracting trigger events.")
    evt, evt_head, att, decimation_weights, prim_head = find_trigger_events(
        start_obs_id,
        stop_obs_id,
        l1_path=l1_path,
        verbose=verbose,
    )
    if evt is None:
        return None, None

    if verbose:
        logger.info("Applying correct pointing to image analyzer.")
    trigger_ts0, trigger_ts1 = trigger.timestamp_range_s
    image_analyzer.set_ra_dec_roll(*find_nearest_pointing(att, trigger_ts0))

    if verbose:
        logger.info("Masking events to match trigger criterion.")
    trigger_evt, trigger_mask = mask_events(
        evt,
        trigger.detectors,
        trigger.grades,
        trigger.energy_range_kev,
    )
    trigger_decimation_weights = decimation_weights[trigger_mask]

    peak_x, peak_y = trigger.peak_image_coords
    if not trigger.ground_origin:
        if verbose:
            logger.info(
                "Fitting onboard reported peak position with reimaging of "
                "events on-ground."
            )
        image_hdu = image_analyzer.eventlist_to_image(
            counts=trigger_evt,
            header=evt_head,
            add_wcs=True,
        )
        peak_x, peak_y = image_analyzer.fit_gaussian_peak(
            np.round(peak_x).astype(int),
            np.round(peak_y).astype(int),
            image_hdu.data[np.round(peak_y).astype(int), np.round(peak_x).astype(int)],
            image_hdu.data,
        )

        wcs = WCS(image_hdu.header)
        peak_ra, peak_dec = wcs.all_pix2world(peak_x, peak_y, 0, ra_dec_order=True)
        trigger.peak_sky_coords = (float(peak_ra), float(peak_dec))

    if (
        peak_x < 0
        or peak_x >= image_analyzer.imager.image_minshape[1]
        or peak_y < 0
        or peak_y >= image_analyzer.imager.image_minshape[0]
    ):
        if verbose:
            logger.warning(f"Re-fit peak at {peak_x:.3f}, {peak_y:.3f} is outside FoV.")
        return None, None

    if verbose:
        logger.info("Building bins for trigger and static widths.")
    trigger_evt_ts0 = trigger_evt["TIME"].min()
    trigger_evt_ts1 = trigger_evt["TIME"].max()
    trigger_bine = build_aligned_bins(
        trigger_evt_ts0,
        trigger_evt_ts1,
        trigger_ts0,
        trigger_ts1,
    )
    fixed_bine = build_aligned_bins(
        trigger_evt_ts0,
        trigger_evt_ts1,
        trigger_ts0 - fixed_bin_width / 2,
        trigger_ts1 + fixed_bin_width / 2,
    )

    if verbose:
        logger.info("Calculating lightcurves for trigger and static widths.")
    trigger_lc, trigger_lcu = calculate_lightcurves(
        evt=trigger_evt,
        evt_head=evt_head,
        decimation_weights=trigger_decimation_weights,
        peak_xy=(peak_x, peak_y),
        image_analyzer=image_analyzer,
        bine=trigger_bine,
        detectors=trigger.detectors,
    )
    fixed_lc, fixed_lcu = calculate_lightcurves(
        evt=trigger_evt,
        evt_head=evt_head,
        decimation_weights=trigger_decimation_weights,
        peak_xy=(peak_x, peak_y),
        image_analyzer=image_analyzer,
        bine=fixed_bine,
        detectors=trigger.detectors,
    )

    trigger_hdul = write_lightcurve(
        trigger_lc,
        trigger_lcu,
        trigger_bine,
        *trigger.peak_sky_coords,
        *trigger.energy_range_kev,
        evt_head,
        prim_head,
        trig_num=trigger.trigger_id,
        trig_ts=trigger_ts0,
        verbose=verbose,
    )
    fixed_hdul = write_lightcurve(
        fixed_lc,
        fixed_lcu,
        fixed_bine,
        *trigger.peak_sky_coords,
        *trigger.energy_range_kev,
        evt_head,
        prim_head,
        trig_num=trigger.trigger_id,
        trig_ts=trigger_ts0,
        verbose=verbose,
    )

    return trigger_hdul, fixed_hdul


def daily_lightcurve(
    source_name: str,
    start_dt: datetime,
    stop_dt: datetime,  # Exclusive
    image_analyzer: BCImageAnalysis,
    *,
    l1_path: Path = Path("/archive/science_operations/level1"),
    coding_csv_path: Path = Path("/archive/science_operations/source_codings.csv"),
    decimated: bool = False,
    verbose: bool = False,
) -> tuple[Optional[fits.HDUList], npt.NDArray[np.uint16]]:
    # TODO: Complete docstring
    """DOCSTRING"""
    if stop_dt.date() <= start_dt.date():
        if verbose:
            logger.warning(
                f"Stop datetime ({stop_dt}) must be at least 1 day after "
                f"start datetime {start_dt}."
            )
        return None, None

    # Defaulting to midnight
    start_dt = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    stop_dt = stop_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    if verbose:
        logger.info(f"Reading in source catalog from {coding_csv_path}.")
    coding_df = read_catalog_csv(coding_csv_path, verbose)

    if len(coding_df) == 0:
        if verbose:
            logger.warning(
                f"Source coding csv at {coding_csv_path} has no observations."
            )
        return None, None

    if verbose:
        logger.info(f"Determining observations in which {source_name} has coding.")
    try:
        codings = np.array(coding_df[source_name])
    except ColumnNotFoundError:
        if verbose:
            logger.warning(
                f"Provided source {source_name} is not in the BlackCAT catalog."
            )
        return None, None
    mask = codings > 0

    if not decimated:
        if verbose:
            logger.info("Excluding decimated observations.")
        decis0 = np.array(coding_df["decimation0"])
        decis1 = np.array(coding_df["decimation1"])
        decis2 = np.array(coding_df["decimation2"])
        decis3 = np.array(coding_df["decimation3"])
        mask = mask * (
            (decis0 == 1.0) * (decis1 == 1.0) * (decis2 == 1.0) * (decis3 == 1.0)
        )

    if verbose:
        logger.info("Excluding observations outside of date range.")
    obs_ids = np.array(coding_df["obsid"], dtype=str)
    start_obs_id = start_dt.strftime(OBSID_DT_FORMAT)
    stop_obs_id = stop_dt.strftime(OBSID_DT_FORMAT)
    mask = mask * (obs_ids >= start_obs_id) * (obs_ids < stop_obs_id)

    if np.sum(mask) == 0:
        if verbose:
            logger.warning("No coded, undecimated observations within the date range.")
        return None, None

    source_idx = np.where(SOURCE_NAMES == source_name)[0][0]
    source_ra = SOURCE_RAS[source_idx]
    source_dec = SOURCE_DECS[source_idx]
    if verbose:
        logger.info(
            f"Retrieved ra, dec = {source_ra:.3f}, {source_dec:.3f} for {source_name}."
        )

    days = []
    qs = []
    rs = []
    observation_count = []
    previous_day = None
    min_energy = np.inf
    max_energy = 0
    obs_ids = obs_ids[mask]
    for obs_id in obs_ids:
        if verbose:
            logger.info(
                f"Calculating q and r for {source_name} in observation {obs_id}."
            )
        stab_head, slew_path, att_path, _ = extract_paths(
            l1_path, obs_id, verbose=verbose
        )

        if verbose:
            logger.info("Reading in event and attitude data and headers.")
        evt, evt_head, prim_head, decimation_weights = extract_events(
            stab_head, slew_path, verbose
        )

        if evt["GRADE"].max() == 0:
            if verbose:
                logger.warning(
                    f"Observation {obs_id} in the SAA exclusion zone and has "
                    "reduced grade and energy coverage. Skipping."
                )
            continue

        att = fits.getdata(att_path, 1)
        att = att[att["TIME"] >= evt_head["TSTABLE"]]
        image_analyzer.set_ra_dec_roll(*np.mean(att["POINTING"], axis=0))

        if verbose:
            logger.info("Shifting peak to best fit location.")
        image_hdu = image_analyzer.eventlist_to_image(
            counts=evt, header=evt_head, add_wcs=True
        )
        wcs = WCS(image_hdu.header)
        source_x, source_y = wcs.world_to_pixel(
            SkyCoord(ra=source_ra * u.degree, dec=source_dec * u.degree, frame="fk5")
        )
        # Want to account for observation instability.
        source_x, source_y = image_analyzer.fit_gaussian_peak(
            np.round(source_x).astype(int),
            np.round(source_y).astype(int),
            image_hdu.data[
                np.round(source_y).astype(int),
                np.round(source_x).astype(int),
            ],
            image_hdu.data,
        )
        coding_x = np.round(source_x).astype(int)
        coding_y = np.round(source_y).astype(int)

        if (
            coding_x < 0
            or coding_x >= image_analyzer.imager.image_minshape[1]
            or coding_y < 0
            or coding_y >= image_analyzer.imager.image_minshape[0]
        ):
            if verbose:
                logger.warning(
                    f"Re-fit peak at {coding_x:.3f}, {coding_y:.3f} is "
                    f"outside FoV. Skipping observation {obs_id}."
                )
            continue

        if verbose:
            logger.info("Calculating q and r values.")
        obs_q = 0
        obs_r = 0
        for detid in range(4):
            det_mask = evt["DETID"] == detid
            det_evt = evt[det_mask]
            det_deci_weights = decimation_weights[det_mask]
            if len(det_evt) == 0:
                if verbose:
                    logger.warning(f"Detector {detid} has no events. Skipping.")
                continue

            mask_weights, flags = image_analyzer.weight_eventlist(
                counts=det_evt, header=evt_head, image_xy=(source_x, source_y)
            )
            weights = mask_weights * det_deci_weights
            scaled_total_counts = np.sum(det_deci_weights)
            scaled_source_counts = np.sum(weights[flags == 0])
            scaled_bg_counts = scaled_total_counts - scaled_source_counts
            livetime = image_analyzer.live_time(det_evt)
            det_area = (
                image_analyzer.goodpix_fraction[detid]
                * image_analyzer.imager.instrument.detector_area
            )
            scaled_bg_rate = scaled_bg_counts / livetime / det_area

            obs_q += scaled_source_counts / scaled_bg_rate
            coding = image_analyzer.imager.coding_maps[detid][coding_y, coding_x]
            obs_r += coding * livetime / scaled_bg_rate

        if verbose:
            logger.info("Determining if a new day has come.")
        day = datetime.strptime(obs_id, OBSID_DT_FORMAT).replace(tzinfo=UTC).date()
        if day != previous_day:
            days.append(day)
            qs.append(obs_q)
            rs.append(obs_r)
            observation_count.append(1)
            previous_day = day
        else:
            qs[-1] += obs_q
            rs[-1] += obs_r
            observation_count[-1] += 1

        min_energy = min(min_energy, evt["ENERGY"].min())
        max_energy = max(max_energy, evt["ENERGY"].max())

    if len(days) == 0:
        if verbose:
            logger.info("All coded observations skipped.")
        return None, None

    if verbose:
        logger.info(f"Calculating bin edges.")
    bine = []
    while start_dt <= stop_dt:
        bine.append(start_dt.timestamp() - MISSION_OFFSET_SECONDS)
        start_dt += timedelta(days=1)
    bine = np.array(bine, dtype=np.float64)

    if verbose:
        logger.info(f"Calculating daily fluxes.")
    lc = np.zeros(len(bine) - 1, dtype=np.float64)
    lcu = np.zeros(len(bine) - 1, dtype=np.float64)
    obs_count_arr = np.zeros(len(bine) - 1, dtype=np.uint16)
    for day, q, r, obs_count in zip(days, qs, rs, observation_count):
        day_ts = (
            datetime.combine(day, datetime.min.time(), tzinfo=UTC).timestamp()
            - MISSION_OFFSET_SECONDS
        )
        lc_idx = np.where(day_ts >= bine)[0][-1]
        lc[lc_idx] = (1 / image_analyzer.efficiency) * (q / r)
        lcu[lc_idx] = (1 / image_analyzer.efficiency) * (1 / np.sqrt(r))
        obs_count_arr[lc_idx] = obs_count

    lc_hdul = write_lightcurve(
        lc,
        lcu,
        bine,
        source_ra,
        source_dec,
        min_energy,
        max_energy,
        evt_head,
        prim_head,
        verbose=verbose,
    )

    return lc_hdul, obs_count_arr
