"""All necessary state and methods for analysis using the BlackCAT
instrument.
"""

from functools import cached_property
from os import PathLike
from typing import Any, Optional, overload

import numpy as np
import numpy.typing as npt

from bc_caldb import CodedMask, Teldef


class BCInstrument:
    """Object holding the state and methods for analyzing data from
    the BlackCAT instrument.
    """

    @overload
    def __init__(self, caldb_version: str, use_subpixel: bool = False): ...
    @overload
    def __init__(
        self,
        coded_mask_file: PathLike | str,
        teldef_file: PathLike | str,
        use_subpixel: bool = False,
    ): ...
    def __init__(
        self,
        caldb_version: Optional[str] = None,
        coded_mask_file: Optional[PathLike | str] = None,
        teldef_file: Optional[PathLike | str] = None,
        use_subpixel: bool = False,
    ):
        """BlackCAT instrument state and methods for analysis.

        Arguments:
            - caldb_version: (Optional) BlackCAT CalDB version string.
            Mutually exclusive with coded_mask_file and teldef_file.
            - coded_mask_file: (Optional) Path to BlackCAT Aperture
            CalDB file. Mutually exclusive with caldb_version.
            - teldef_file: (Optional) Path to BlackCAT Teldef CalDB
            file. Mutually exclusive with caldb_version.
            - use_subpixel: Whether or not to use subpixels for scaling
            and conversions.
        """
        if (caldb_version is None) == (coded_mask_file is None):
            raise TypeError(
                "You must specify exactly one of caldb version or coded mask caldb file."
            )

        if (caldb_version is None) == (teldef_file is None):
            raise TypeError(
                "You must specify exactly one of caldb version or teldef caldb file."
            )

        if caldb_version is None:
            self._coded_mask = CodedMask.from_caldb_file(coded_mask_file)
            self._teldef = Teldef.from_caldb_file(teldef_file)
        else:
            self._coded_mask = CodedMask.from_caldb_version(caldb_version)
            self._teldef = Teldef.from_caldb_version(caldb_version)

        self._use_subpixel = use_subpixel

    @property
    def frame_pattern(self) -> npt.NDArray[np.bool_]:
        """Pattern showing where the extra support structures are for
        the mask. Important to track since the mask's 50% open ratio
        only holds outside the frame.
        """
        return self._coded_mask.frame_pattern

    @property
    def mask_pattern(self) -> npt.NDArray[np.bool_]:
        """Coded aperture mask pattern."""
        return self._coded_mask.mask_pattern

    @property
    def teldef(self) -> Teldef:
        """BlackCAT Teldef CalDB object in use by current instance of
        BCInstrument.
        """
        return self._teldef

    @cached_property
    def detector_area(self) -> float:
        """Total area in cm^2 of all pixels on a single detector."""
        detector_area = (
            (self.teldef.raw_xscl * self.teldef.raw_xsiz)
            * (self.teldef.raw_yscl * self.teldef.raw_ysiz)
            * 10_000
        )
        return detector_area

    @cached_property
    def detector_boxes(self) -> npt.NDArray[np.float64]:
        """[[detx_min, dety_min], [detx_max, dety_max]] bounding boxes
        for each of the four detectors.
        """
        detcorners_rawxs = np.array([0, 0, 1649, 1649], dtype=np.float64)
        detcorners_rawys = np.array([0, 1649, 0, 1649], dtype=np.float64)
        detector_boxes = []
        for det_id in self._teldef.det_ids:
            detcorners_detids = np.full(
                detcorners_rawxs.shape, det_id, dtype=np.float64
            )
            detxs, detys = self._teldef.rawxy_to_detxy(
                detcorners_rawxs, detcorners_rawys, detcorners_detids
            )
            detector_boxes.append(
                np.array(
                    [
                        [
                            np.min(detxs) - 0.5 * self._teldef.raw_xscl,
                            np.min(detys) - 0.5 * self._teldef.raw_yscl,
                        ],
                        [
                            np.max(detxs) + 0.5 * self._teldef.raw_xscl,
                            np.max(detys) + 0.5 * self._teldef.raw_xscl,
                        ],
                    ],
                    dtype=np.float64,
                )
            )

        return np.array(detector_boxes, dtype=np.float64)

    @cached_property
    def fpa_area(self) -> float:
        """Total area in cm^2 of all pixels across the focal plane."""
        num_dets = len(self.teldef.det_ids)
        return num_dets * self.detector_area

    @cached_property
    def fpa_envelope(self) -> npt.NDArray[np.float64]:
        """[[detx_min, dety_min], [detx_max, dety_max]] bounding box
        for full focal plane array. Balanced such that optical axis is
        at the center of the drawn rectangle.

        (e.g. detx_min = -detx_max, dety_min = -dety_max).
        """
        extreme_x = np.max(
            (
                np.abs(self._teldef.detx_min),
                np.abs(self._teldef.detx_max),
            )
        )
        extreme_y = np.max(
            (
                np.abs(self._teldef.dety_min),
                np.abs(self._teldef.dety_max),
            )
        )
        fpa_envelope = np.array(
            [
                [-extreme_x, -extreme_y],
                [extreme_x, extreme_y],
            ],
            dtype=np.float64,
        )

        return fpa_envelope

    @cached_property
    def fpa_pixel_counts(self) -> npt.NDArray[np.uint16]:
        """Nearest integer number of focal plane [sub]pixels along the
        DETX and DETY axes, when accounting for the gaps.
        """
        detx_length, dety_length = np.diff(self.fpa_envelope, axis=0)[0]

        # Round up to make sure we catch all potential hit pixels
        fpa_pixel_counts = np.ceil(
            np.array(
                [detx_length / self.detx_pix_size, dety_length / self.dety_pix_size]
            )
        ).astype(np.uint16)

        return fpa_pixel_counts

    @cached_property
    def fpa_pix_size_array(self) -> npt.NDArray[np.float64]:
        """Focal plane array [sub]pixel sizes along the DETX and DETY
        axes.
        """
        return np.array([self.detx_pix_size, self.dety_pix_size], dtype=np.float64)

    @cached_property
    def mask_cell_count(self) -> npt.NDArray[np.uint32]:
        """Nearest number of mask cells along the DETX and DETY axes,
        when accounting for the support structures.
        """
        return np.array(self._coded_mask.mask_pattern.shape[::-1], dtype=np.uint32)

    @cached_property
    def mask_cell_size_array(self) -> npt.NDArray[np.float64]:
        """Mask cell sizes along the DETX and DETY axes."""
        return np.array([self._coded_mask.cdelt1, self._coded_mask.cdelt2], np.float64)

    @cached_property
    def mask_envelope(self) -> npt.NDArray[np.float64]:
        """[[detx_min, dety_min], [detx_max, dety_max]] bounding box
        for the mask.
        """
        mask_mins_arr = np.array(
            [self._coded_mask.crval1, self._coded_mask.crval2], dtype=np.float64
        )
        mask_maxs_arr = mask_mins_arr + self.mask_cell_size_array * self.mask_cell_count
        return np.array([mask_mins_arr, mask_maxs_arr], dtype=np.float64)

    @cached_property
    def mask_openness(self) -> float:
        mask_pattern = self.mask_pattern
        mask_open_cell_fraction = np.sum(mask_pattern) / np.prod(mask_pattern.shape)

        mask_caldb = self._coded_mask
        mask_cell_area = mask_caldb.cdelt1 * mask_caldb.cdelt2
        mask_cell_open_area = mask_caldb.maskcelx * mask_caldb.maskcely
        mask_cell_openness = mask_cell_open_area / mask_cell_area

        return mask_open_cell_fraction * mask_cell_openness

    @cached_property
    def dety_pix_size(self) -> float:
        """Focal plane array [sub]pixel size along the DETY axis."""
        return (
            self._teldef.raw_yscl if self._use_subpixel else self._teldef.raw_yscl * 3
        )

    @cached_property
    def detx_pix_size(self) -> float:
        """Focal plane array [sub]pixel size along the DETX axis."""
        return (
            self._teldef.raw_xscl if self._use_subpixel else self._teldef.raw_xscl * 3
        )

    def detxy_to_cellxy(
        self,
        detxs: npt.NDArray[np.floating[Any]],
        detys: npt.NDArray[np.floating[Any]],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Convert from (DETX, DETY) to (CELLX, CELLY).

        CELLX and CELLY count how many mask cells you are along the
        respective axes from the lower left corner of the mask.

        Arguments:
            - detxs: Numpy array of DETX values.
            - detys: Numpy array of DETY values.
        """
        detx_low, dety_low = self.mask_envelope[0]
        cellxs = ((detxs - detx_low) * (1 / self.mask_cell_size_array[0])).astype(
            np.float64
        )
        cellys = ((detys - dety_low) * (1 / self.mask_cell_size_array[1])).astype(
            np.float64
        )
        return cellxs, cellys

    def detxy_to_pixxy(
        self,
        detxs: npt.NDArray[np.floating[Any]],
        detys: npt.NDArray[np.floating[Any]],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Convert from (DETX, DETY) to (PIXX, PIXY).

        PIXX and PIXY count how many [sub]pixels you are along the
        respective axes from the center of the lower-left FPA envelope
        [sub]pixel. Centered on the [sub]pixels.

        Arguments:
            - detxs: Numpy array of DETX values.
            - detys: Numpy array of DETY values.
        """
        detx_low, dety_low = self.fpa_envelope[0]
        pixxs = ((detxs - detx_low) * (1 / self.detx_pix_size)).astype(np.float64)
        pixys = ((detys - dety_low) * (1 / self.dety_pix_size)).astype(np.float64)
        return pixxs, pixys

    def pixxy_to_detxy(
        self,
        pixxs: npt.NDArray[np.floating[Any]],
        pixys: npt.NDArray[np.floating[Any]],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Convert from (PIXX, PIXY) to (DETX, DETY).

        Arguments:
            - pixxs: Numpy array of how many [sub]pixels you are along
            the x axis from the center of the lower-left FPA [sub]pixel.
            - pixys: Numpy array of how many [sub]pixels you are along
            the y axis from the center of the lower-left FPA [sub]pixel.
        """
        detx_low, dety_low = self.fpa_envelope[0]
        detxs = pixxs * self.detx_pix_size + detx_low
        detys = pixys * self.dety_pix_size + dety_low
        return detxs, detys
