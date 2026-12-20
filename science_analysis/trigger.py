"""Data structures used for calculating and holding trigger data."""

from dataclasses import dataclass
from typing import Optional

from astropy.io import fits
import numpy as np


@dataclass(slots=True)
class Criterion:
    series_idx: int
    fg_duration: int
    bg_duration: int
    bg_gap: int
    stride: int
    min_var: int
    thresh_score: int


@dataclass(slots=True)
class ImageTrigger:
    trigger_id: int
    ratchet: int
    significance: float
    peak_sky_coords: tuple[float, float]
    peak_image_coords: tuple[float, float]
    detectors: list[int]
    grades: list[int]
    energy_range_kev: tuple[float, float]
    timestamp_range_s: tuple[float, float]
    source_id: Optional[int] = None
    source_name: Optional[str] = None
    source_coords: Optional[tuple[float, float]] = None
    peak_type: str = "noise"
    ground_origin: bool = False


@dataclass(slots=True)
class RateTrigger:
    series: int
    framenum0: int
    framenum1: int
    score: float


@dataclass(slots=True)
class Series:
    image_full: bool
    detectors: list[int]
    grades: list[int]
    elow_ev: int
    ehigh_ev: int

CRITERIA = (
    Criterion(series_idx=0, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=0, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=0, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=0, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=0, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=0, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=0, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=0, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=2, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=2, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=2, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=2, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=2, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=2, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=2, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=3, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=3, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=3, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=3, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=3, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=3, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=3, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=4, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=4, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=4, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=4, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=4, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=4, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=4, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=5, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=5, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=5, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=5, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=5, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=5, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=5, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),          
    Criterion(series_idx=6, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=6, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=6, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=6, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=6, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=6, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=6, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=7, fg_duration=1,    bg_duration=32,  bg_gap=4,  stride=1,   min_var=10, thresh_score=400),
    Criterion(series_idx=7, fg_duration=2,    bg_duration=32,  bg_gap=8,  stride=1,   min_var=10, thresh_score=225),
    Criterion(series_idx=7, fg_duration=4,    bg_duration=8,   bg_gap=16, stride=2,   min_var=10, thresh_score=100),
    Criterion(series_idx=7, fg_duration=8,    bg_duration=32,  bg_gap=16, stride=4,   min_var=10, thresh_score=81),
    Criterion(series_idx=7, fg_duration=16,   bg_duration=64,  bg_gap=32, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=7, fg_duration=32,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
    Criterion(series_idx=7, fg_duration=64,   bg_duration=128, bg_gap=64, stride=8,   min_var=10, thresh_score=100),
)
SERIES = (
    Series(False, list(range(4)), [0],             500,   1_000),    # 0
    Series(False, list(range(4)), list(range(13)), 500,   1_000),    # 1
    Series(False, list(range(4)), list(range(13)), 1_000, 2_000),    # 2
    Series(True,  list(range(4)), list(range(13)), 1_000, 5_000),    # 3
    Series(False, list(range(4)), list(range(13)), 2_000, 5_000),    # 4
    Series(False, list(range(4)), list(range(13)), 2_000, 10_000),   # 5
    Series(True,  list(range(4)), list(range(13)), 2_000, 25_000),   # 6
    Series(False, list(range(4)), list(range(13)), 5_000, 25_000),   # 7
)


def find_nearest_pointing(
    att: fits.FITS_rec,
    timestamp: float,
) -> tuple[float, float, float]:
    """Find the RA, DEC, and Roll nearest to a given timestamp within an
    attitude record.

    Args:
        att: BlackCAT-format attitude fits record.
        timestamp: Timestamp you want to find the nearest attitude to.
            Seconds since BlackCAT mission epoch.

    Returns:
        ra: Boresight FK5 right ascension of nearest reported attitude.
            Degrees.
        dec: Boresight FK5 declination of nearest reported attitude.
            Degrees.
        roll: Boresight roll of nearest reported attitude. Degrees.
    """
    nearest_idx = np.argmin(np.abs(att["TIME"] - timestamp))
    ra, dec, roll = att["POINTING"][nearest_idx]
    return ra, dec, roll
