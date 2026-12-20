"""Functions used by multiple files in bc_science_analysis."""

from datetime import datetime, UTC
from os import PathLike
from pathlib import Path
from typing import Optional

from astropy.io import fits
from astropy.table import Table, vstack
from loguru import logger
import numpy as np
import numpy.typing as npt


def calculate_decimations(
    stab_path: Optional[Path], slew_path: Optional[Path]
) -> tuple[
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.float64]],
    list[npt.NDArray[np.uint64]],
]:
    """Calculate the decimation start times, stop times, and levels for
    each event, by-detector.

    Args:
        evt_path: Path to the stable eventlist.
        slew_path: Path to the slew eventlist, if desired.

    Returns:
        dec_starts: Start times for each decimation level. Inclusive.
            Seconds since BlackCAT mission epoch.
        dec_stops: Stop times for each decimation level. Exclusive.
            Seconds since BlackCAT mission epoch.
        dec_levels: Decimation level for the corresponding time windows.
    """
    dec_starts = []
    dec_stops = []
    dec_levels = []
    for detid in range(4):
        det_start_times = np.array([], dtype=np.float64)
        det_stop_times = np.array([], dtype=np.float64)
        det_levels = np.array([], dtype=np.uint8)

        if slew_path is not None:
            decimations = fits.getdata(slew_path, ("DECIMATIONS", detid))
            det_start_times = np.concatenate((det_start_times, decimations["START"]))
            det_stop_times = np.concatenate((det_stop_times, decimations["STOP"]))
            det_levels = np.concatenate((det_levels, decimations["LEVEL"]))

        if stab_path is not None:
            decimations = fits.getdata(stab_path, ("DECIMATIONS", detid))
            start_times = decimations["START"]
            stop_times = decimations["STOP"]
            levels = decimations["LEVEL"]

            # If first decimation in stable matches with last decimation
            # in slew, then just combine the two.
            start_idx = 0
            if len(det_levels) and len(levels) and (det_levels[-1] == levels[0]):
                start_idx = 1
                det_stop_times[-1] = stop_times[0]

            det_start_times = np.concatenate((det_start_times, start_times[start_idx:]))
            det_stop_times = np.concatenate((det_stop_times, stop_times[start_idx:]))
            det_levels = np.concatenate((det_levels, levels[start_idx:]))

        dec_starts.append(det_start_times)
        dec_stops.append(det_stop_times)
        dec_levels.append(det_levels.astype(np.uint64))

    return dec_starts, dec_stops, dec_levels


def extract_events(
    stab_evt_path: Optional[Path] = None,
    slew_evt_path: Optional[Path] = None,
    verbose: bool = False,
) -> tuple[
    Optional[fits.FITS_rec],
    Optional[fits.Header],
    Optional[fits.Header],
    Optional[npt.NDArray[np.uint64]],
]:
    """Extract the events from the provided eventlist, and optionally
    from the corresponding slew eventlist as well. Then calculates the
    weight for each event necessary to compensate for decimation in
    e.g. lightcurves.

    Args:
        stab_evt_path: Path to the stable eventlist in question (if present).
        slew_evt_path: Path to the stable eventlist in question (if present).
        verbose: Whether to log the non-existence of slew.

    Returns:
        combined_events: The combined eventlist fits record.
        combined_header: The combined eventlist header.
        decimation_weights: The amount the corresponding event
            in the eventlist needs to be weighted to compensate for
            decimation.
    """
    if (stab_evt_path is None) and (slew_evt_path) is None:
        return None, None, None, None

    evt_tables = []
    evt_heads = []
    prim_heads = []

    if slew_evt_path is not None:
        slew_evt, slew_head = fits.getdata(slew_evt_path, 1, header=True)
        slew_prim = fits.getheader(slew_evt_path, 0)
        evt_tables.append(Table(slew_evt))
        evt_heads.append(slew_head)
        prim_heads.append(slew_prim)

    if stab_evt_path is not None:
        stab_evt, stab_head = fits.getdata(stab_evt_path, 1, header=True)
        stab_prim = fits.getheader(stab_evt_path, 0)
        evt_tables.append(Table(stab_evt))
        evt_heads.append(stab_head)
        prim_heads.append(stab_prim)

    num_evtlists = len(evt_tables)
    evt_table = evt_tables[0] if num_evtlists == 1 else vstack(evt_tables)
    evt_head = evt_heads[0].copy()
    evt_head["OBS_MODE"] = "TOTAL"
    evt_head["TSTOP"] = evt_heads[-1]["TSTOP"]
    evt_head["TELAPSE"] = (evt_heads[0]["TELAPSE"] + evt_heads[-1]["TELAPSE"]) * (
        num_evtlists / 2
    )
    evt_head["ONTIME"] = (evt_heads[0]["ONTIME"] + evt_heads[-1]["ONTIME"]) * (
        num_evtlists / 2
    )

    evt_hdu = fits.BinTableHDU(evt_table, header=evt_head)
    combined_evt = evt_hdu.data
    combined_head = evt_hdu.header
    combined_prim = prim_heads[0].copy()

    if verbose:
        logger.info("Calculating decimations.")
    t0_lists, t1_lists, level_lists = calculate_decimations(
        stab_evt_path, slew_evt_path
    )

    if verbose:
        logger.info("Building decimation weights.")
    decimation_weights = np.ones(len(combined_evt), dtype=np.uint64)
    for detid, (det_t0s, det_t1s, det_levels) in enumerate(
        zip(t0_lists, t1_lists, level_lists)
    ):
        det_mask = combined_evt["DETID"] == detid
        for t0, t1, level in zip(det_t0s, det_t1s, det_levels):
            # Using <= t1 to handle the final decimation range.
            # Normally, t1 is exclusive, but inclusive in final range.
            # >= t0 will replace the mis-calculated level from previous.
            time_mask = (combined_evt["TIME"] >= t0) * (combined_evt["TIME"] <= t1)
            decimation_weights[det_mask * time_mask] = 2**level

    return combined_evt, combined_head, combined_prim, decimation_weights


def extract_paths(
    l1_dir: PathLike | str,
    obsid: str,
    cleaned: bool = False,
    verbose: bool = False,
) -> tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    """Extract paths to the stable eventlist, attitude file, and
    base observation directory. Expects BlackCAT HEASARC-conforming
    directory structure below l1_dir.

    Arguments:
        l1_dir: Path to the base directory holding level1 fits files.
        obsid: Observation id to retrieve the paths for.
        cleaned: Whether to try to grab cleaned eventlists.
        verbose: Whether to log the non-existence of files.

    Returns:
        events_path: Path to the stable eventlist file.
        attitude_path: Path to the attitude file.
        obsid_path: Path to the observation id directory.
    """
    yyyy = obsid[:4]
    mo = obsid[4:6]
    dd = obsid[6:8]

    # TODO: Update paths to new standard using e.g. _att.fits.gz
    obsid_path = Path(l1_dir) / f"{yyyy}_{mo}" / f"{yyyy}{mo}{dd}" / obsid
    if not obsid_path.exists() and verbose:
        logger.warning(
            f"Observation ID {obsid} does not exist within the current level1"
            " directory. Returned obsid path does not exist"
        )
        obsid_path = None

    attitude_path = obsid_path / "auxil" / f"bl{obsid}.att.gz"
    if not attitude_path.exists() and verbose:
        logger.warning(
            f"No attitude file for observation ID {obsid}. Returned attitude "
            "file path does not exist."
        )
        attitude_path = None

    cleaned_suffix = "cl" if cleaned else "uf"
    stab_path = obsid_path / "event" / f"bl{obsid}phpo_{cleaned_suffix}.evt.gz"
    if not stab_path.exists():
        stab_path = obsid_path / "event" / f"bl{obsid}pfpo_{cleaned_suffix}.evt.gz"
    if not stab_path.exists():
        if verbose:
            logger.warning(
                f"No photon or photonfat eventlists for observation ID {obsid} "
                f"with cleaned = {cleaned}. Returned eventlist path does not "
                "exist."
            )
        stab_path = None

    slew_path = obsid_path / "event" / f"bl{obsid}phsl_{cleaned_suffix}.evt.gz"
    if not slew_path.exists():
        slew_path = obsid_path / "event" / f"bl{obsid}pfsl_{cleaned_suffix}.evt.gz"
    if not slew_path.exists():
        if verbose:
            logger.warning(
                f"No photon or photonfat eventlists for observation ID {obsid} "
                f"with cleaned = {cleaned}. Returned eventlist path does not "
                "exist."
            )
        slew_path = None

    return stab_path, slew_path, attitude_path, obsid_path
