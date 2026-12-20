"""Module for running image-related analysis of BlackCAT eventlists."""

from collections.abc import Collection, Iterable
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import Any, Optional, overload
import warnings

from astropy.io import fits
from astropy.modeling import models, fitting
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs import FITSFixedWarning, WCS
from loguru import logger
import numpy as np
import numpy.typing as npt
from photutils.detection import find_peaks
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.ndimage import uniform_filter

# TODO: Implement Badpix reader
from bc_caldb import Badpix
from .bc_imager import BCImager


class BCImageAnalysis:
    IMPEAK_DTYPE = np.dtype(
        [
            ("xy", (float, 2)),
            ("coding_xy", (int, 2)),
            ("radec", (float, 2)),  # Degrees, FK5
            ("counts", float),
            ("local_rms", float),
            ("global_rms", float),
            ("local_sig", float),
            ("global_sig", float),
        ]
    )
    # TODO: Include this in CalDB somehow?
    LIVETIME_FRACTION = 1 - 3680 / 328270

    @overload
    def __init__(
        self,
        *,
        caldb_version: str,
        ra_dec_roll_inst: Optional[Collection[float]] = None,
        use_subpixel: bool = False,
        resolution: int = 1,
        balance_per_det: bool | npt.NDArray[np.floating[Any] | np.integer[Any]] = True,
        hide_frame: bool = True,
        overwrite: bool = False,
    ): ...
    @overload
    def __init__(
        self,
        *,
        badpix_file: PathLike | str,
        coded_mask_file: PathLike | str,
        teldef_file: PathLike | str,
        ra_dec_roll_inst: Optional[Collection[float]] = None,
        use_subpixel: bool = False,
        resolution: int = 1,
        balance_per_det: bool | npt.NDArray[np.floating[Any] | np.integer[Any]] = True,
        hide_frame: bool = True,
        overwrite: bool = False,
    ): ...
    def __init__(
        self,
        *,
        caldb_version: Optional[str] = None,
        badpix_file: Optional[PathLike | str] = None,
        coded_mask_file: Optional[PathLike | str] = None,
        teldef_file: Optional[PathLike | str] = None,
        ra_dec_roll_inst: Optional[Collection[float]] = None,
        use_subpixel: bool = False,
        resolution: int = 1,
        balance_per_det: bool | npt.NDArray[np.floating[Any] | np.integer[Any]] = True,
        hide_frame: bool = True,
        overwrite: bool = False,
    ):
        """Class for image-related analysis of BlackCAT eventlists.

        Args:
            caldb_version: (Optional) BlackCAT CalDB version string.
                Mutually exclusive with coded_mask_file and teldef_file.
            coded_mask_file: (Optional) Path to BlackCAT Aperture CalDB
                file. Mutually exclusive with caldb_version.
            teldef_file: (Optional) Path to BlackCAT Teldef CalDB file.
                Mutually exclusive with caldb_version.
            ra_dec_roll_inst: (Optional) Initial ra, dec, and roll for
                eventlist pointing. Defaults to [0, 0, 0] if not
                provided.
            use_subpixel: Whether or not to use subpixels for imaging.
                Very memory heavy.
            resolution: Imaging resolution (detector [sub]pixel size
                projected by focal length). 1=Finest (detector
                [sub]pixel size). 8 or 24 = Coarsest (mask cell size. 8
                if not use_subpixel, 24 if use_subpixel.)
            balance_per_det: Whether to balance each of the four
                detector DPHs individually. Uses provided array of
            bounding boxes, or generates based on CalDB if 'True'.
            hide_frame: Sets the support structure opacity to 50% to
                compensate for edge shadow pattern.
            overwrite: Any files generated will overwrite existing files
                with shared names, instead of raising an exception.
        """
        if ra_dec_roll_inst is None:
            ra_dec_roll_inst = [0, 0, 0]
        if len(ra_dec_roll_inst) != 3:
            raise RuntimeError(
                "ra_dec_roll_inst must have length 3 if provided. Provided "
                f"length is {len(ra_dec_roll_inst)}."
            )
        self._ra_dec_roll = list(ra_dec_roll_inst)

        self._imager = BCImager(
            caldb_version=caldb_version,
            coded_mask_file=coded_mask_file,
            teldef_file=teldef_file,
            use_subpixel=use_subpixel,
            resolution=resolution,
            balance_per_det=balance_per_det,
            hide_frame=hide_frame,
        )

        self._overwrite = overwrite

        if (caldb_version is None) == (badpix_file is None):
            raise TypeError(
                "You must specify exactly one of caldb version or badpix caldb file."
            )

        if caldb_version is None:
            self._badpix = Badpix.from_caldb_file(badpix_file)
        else:
            self._badpix = Badpix.from_caldb_version(caldb_version)

    @cached_property
    def badpix_fraction(self) -> tuple[float, float, float, float]:
        return (
            np.sum(self._badpix.badpix_0) / np.prod(self._badpix.badpix_0.shape),
            np.sum(self._badpix.badpix_1) / np.prod(self._badpix.badpix_1.shape),
            np.sum(self._badpix.badpix_2) / np.prod(self._badpix.badpix_2.shape),
            np.sum(self._badpix.badpix_3) / np.prod(self._badpix.badpix_3.shape),
        )

    @cached_property
    def efficiency(self) -> float:
        return self.imager.instrument.mask_openness * np.mean(self.goodpix_fraction)

    @cached_property
    def goodpix_fraction(self) -> tuple[float, float, float, float]:
        return (
            1 - self.badpix_fraction[0],
            1 - self.badpix_fraction[1],
            1 - self.badpix_fraction[2],
            1 - self.badpix_fraction[3],
        )

    @property
    def imager(self) -> BCImager:
        """Imager object in use by current instance of
        BCImageAnalysis.
        """
        return self._imager

    @property
    def overwrite(self) -> bool:
        """Whether current instance of BCImageAnalysis will overwrite
        files.
        """
        return self._overwrite

    @property
    def ra_dec_roll(self) -> list[float]:
        """Current RA, DEC, and roll for eventlist pointing."""
        return self._ra_dec_roll

    @overload
    def eventlist_to_image(
        self,
        *,
        counts: npt.NDArray[np.void],
        header: Optional[fits.Header] = None,
        add_wcs: bool = False,
        outfile: Optional[PathLike | str] = None,
    ) -> fits.PrimaryHDU: ...
    @overload
    def eventlist_to_image(
        self,
        *,
        fitsdata: fits.BinTableHDU | PathLike | str,
        add_wcs: bool = False,
        outfile: Optional[PathLike | str] = None,
    ) -> fits.PrimaryHDU: ...
    def eventlist_to_image(
        self,
        *,
        counts: Optional[npt.NDArray[np.void]] = None,
        header: Optional[fits.Header] = None,
        fitsdata: Optional[fits.BinTableHDU | PathLike | str] = None,
        add_wcs: bool = False,
        outfile: Optional[PathLike | str] = None,
    ) -> fits.PrimaryHDU:
        """Create a sky image from provided event data. Event
        positions should be provided in DET coordinates.

        Returns a FITs HDU. Writes that HDU to a fits file if a path
        is provided.

        Args:
            counts: (Optional) Structured array containing data for each
                event. Mututally exclusive with fitsdata.
            header: (Optional) FITs header for the events provided by
                counts. Unused if fitsdata provided.
            fitsdata: (Optional) FITs BinTableHDU or path to a fits file
                containing a BinTableHDU of events. Mutually exclusive
                with counts.
            add_wcs: Whether to use current RA, DEC, and roll to add WCS
                keywords to the image header.
            outfile: (Optional) Path to write the generate image to.

        Returns:
            image_hdu: Generated image header and data.
        """
        counts, header = self._counts_header_from_args(
            counts=counts, header=header, fitsdata=fitsdata
        )

        image_hdu = fits.PrimaryHDU(self.imager.image_counts(counts), header=header)
        image_hdu.header["BUNIT"] = ("COUNTS", "Unit of original pixel value")

        if add_wcs:
            image_hdu = self._add_wcs_keywords(image_hdu)

        if outfile is not None:
            image_hdu.writeto(outfile, overwrite=self.overwrite, checksum=True)

        return image_hdu

    @overload
    def eventlist_to_flux_components(
        self,
        *,
        counts: npt.NDArray[np.void],
        header: Optional[fits.Header] = None,
        add_wcs: bool = False,
        min_sigma: float = 6.0,
        neighborhood_psf: int = 40,
        skip_peakless: bool = True,
        outfile: Optional[PathLike | str] = None,
    ) -> tuple[
        fits.PrimaryHDU,
        Optional[fits.PrimaryHDU],
        Optional[fits.PrimaryHDU],
        npt.NDArray[np.void],
    ]: ...
    @overload
    def eventlist_to_flux_components(
        self,
        *,
        fitsdata: fits.BinTableHDU | PathLike | str,
        add_wcs: bool = False,
        min_sigma: float = 6.0,
        neighborhood_psf: int = 40,
        skip_peakless: bool = True,
        outfile: Optional[PathLike | str] = None,
    ) -> tuple[
        fits.PrimaryHDU,
        Optional[fits.PrimaryHDU],
        Optional[fits.PrimaryHDU],
        npt.NDArray[np.void],
    ]: ...
    def eventlist_to_flux_components(
        self,
        *,
        counts: Optional[npt.NDArray[np.void]] = None,
        header: Optional[fits.Header] = None,
        fitsdata: Optional[fits.BinTableHDU | PathLike | str] = None,
        add_wcs: bool = False,
        min_sigma: float = 6.0,
        neighborhood_psf: int = 40,
        skip_peakless: bool = True,
        outfile: Optional[PathLike | str] = None,
    ) -> tuple[
        fits.PrimaryHDU,
        Optional[fits.PrimaryHDU],
        Optional[fits.PrimaryHDU],
        npt.NDArray[np.void],
    ]:
        """Create a sky image, find peaks, and build flux construction
        components from event data. Event positions should be provided
        in DET coordinates.

        Returns a FITs HDU, two numpy arrays, and a peaks object.
        Writes the HDU to a fits file if a path is provided.

        Args:
            counts: (Optional) Structured array containing data for each
                event. Mututally exclusive with fitsdata.
            header: (Optional) FITs header for the events provided by
                counts. Unused if fitsdata provided.
            fitsdata: (Optional) FITs BinTableHDU or path to a fits file
                containing a BinTableHDU of events. Mutually exclusive
                with counts.
            add_wcs: Whether to use current RA, DEC, and roll to add WCS
                keywords to the image header.
            min_sigma: The minimum multiplier of the local RMS necessary
                to be identified as a peak.
            neighborhood_psf: Sidelength of neighborhood in mask cells
            skip_peakless: Skip calculation of flux components if no
                peaks are present
            outfile: (Optional) Path to write the generate image to.

        Returns:
            image_hdu: Generated image header and data.
            q_i_hdu: Generated image q_i header and data. Image divided
                by estimated background count rate. Used for making flux
                maps.
            r_i_hdu: Generated image r_i header and data. Image coding
                exposure multiplied by live time and divided by
                estimated background count rate. Used for making flux
                maps.
            peaks: Array of peaks found within the image. Contain xy,
                radec, counts, local and global RMS, and local and
                global significance for each peak.
        """
        counts, header = self._counts_header_from_args(
            counts=counts, header=header, fitsdata=fitsdata
        )

        image_hdu = self.eventlist_to_image(
            counts=counts,
            header=header,
            add_wcs=add_wcs,
            outfile=outfile,
        )
        peaks = self.find_peaks(
            image_hdu.data,
            image_hdu.header,
            min_sigma=min_sigma,
            neighborhood_psf=neighborhood_psf,
        )
        if skip_peakless and len(peaks) == 0:
            return image_hdu, None, None, peaks

        q_i = np.zeros(image_hdu.shape, dtype=np.float64)
        r_i = np.zeros(image_hdu.shape, dtype=np.float64)
        for det_id in self.imager.instrument.teldef.det_ids:
            det_counts = counts[counts["DETID"] == det_id]
            if len(det_counts) == 0:
                continue
            det_image = self.eventlist_to_image(counts=det_counts, header=header).data

            peak_counts = 0
            for peak in peaks:
                peak_x, peak_y = peak["coding_xy"]
                peak_counts += det_image[peak_y, peak_x]

            background_counts = len(det_counts) - peak_counts
            det_live_time = self.live_time(det_counts)
            b_i = (
                background_counts
                / (self.imager.instrument.detector_area * self.goodpix_fraction[det_id])
                / det_live_time
            )

            q_i += det_image / b_i
            r_i += self.imager.exposed_area_maps[det_id] * det_live_time / b_i

        q_i_hdu = fits.PrimaryHDU(q_i, header=image_hdu.header)
        r_i_hdu = fits.PrimaryHDU(r_i, header=image_hdu.header)

        return image_hdu, q_i_hdu, r_i_hdu, peaks

    def find_peaks(
        self,
        image: npt.NDArray[np.floating[Any] | np.integer[Any]],
        header: Optional[fits.Header] = None,
        min_sigma: float = 6.0,
        neighborhood_psf: int = 40,
        # TODO: Add in arguments for gaussian fitting.
        peak_stack_tolerance: float = 8.0,
        min_count: float = 1.0,
    ) -> npt.NDArray[np.void]:
        """Identify peaks within the image with a significance of
        min_sigma times the local RMS or higher.

        Returns peak location (both in image coordinates and RA/DEC if
        able), peak value in counts, local and global RMS, and local
        and global significance.

        Args:
            image: BlackCAT sky image array.
            header: Image header to grab WCS keywords from if provided.
            min_sigma: The minimum multiplier of the local RMS necessary
                to be identified as a peak.
            neighborhood_psf: Sidelength of neighborhood in mask cells

        Returns:
            peaks: Array of peaks found within the image. Contain xy,
                radec, counts, local and global RMS, and local and
                global significance for each peak.
        """

        local_rms = self.local_rms(image, neighborhood_psf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoDetectionsWarning)
            peaks = find_peaks(image / local_rms, threshold=min_sigma)

        if peaks is None or len(peaks) == 0:
            return np.zeros(shape=0, dtype=self.IMPEAK_DTYPE)

        # Avoid micro-scale noise being detected as a peak
        base_locations = np.round(
            np.array([peaks["x_peak"], peaks["y_peak"]]).T
        ).astype(int)
        count_mask = image[base_locations[:, 1], base_locations[:, 0]] >= min_count
        peaks = peaks[count_mask]
        if len(peaks) == 0:
            return np.zeros(shape=0, dtype=self.IMPEAK_DTYPE)

        # Fit to get a good float read on the positioning.
        float_locations = np.array(
            [
                self.fit_gaussian_peak(x, y, image[y, x], image)
                for (x, y) in zip(peaks["x_peak"], peaks["y_peak"])
            ],
            dtype=np.float64,
        )
        locations = np.round(float_locations).astype(int)

        # If peak gets shifted out of FoV, drop it.
        in_fov_mask = (
            (locations[:, 0] >= 0)
            * (locations[:, 0] < self.imager.image_minshape[1])
            * (locations[:, 1] >= 0)
            * (locations[:, 1] < self.imager.image_minshape[0])
        )
        if np.sum(in_fov_mask) == 0:
            return np.zeros(shape=0, dtype=self.IMPEAK_DTYPE)
        float_locations = float_locations[in_fov_mask]
        locations = locations[in_fov_mask]

        npeaks = len(locations)
        result = np.zeros(shape=npeaks, dtype=self.IMPEAK_DTYPE)

        result["xy"] = float_locations
        result["coding_xy"] = locations

        result["radec"] = np.full(locations.shape, np.nan)
        with warnings.catch_warnings():
            if header is not None:
                warnings.simplefilter("ignore", FITSFixedWarning)
                wcs = WCS(header)
                if wcs.has_celestial:
                    result["radec"] = wcs.all_pix2world(locations, 0, ra_dec_order=True)
                else:
                    warnings.warn(
                        "A header was provided, but no WCS was found. Can't "
                        "convert peak locations to RA and DEC.",
                        RuntimeWarning,
                    )

        result["counts"] = image[locations[:, 1], locations[:, 0]]
        result["local_rms"] = local_rms[locations[:, 1], locations[:, 0]]
        result["global_rms"] = image.std()
        result["local_sig"] = result["counts"] / result["local_rms"]
        result["global_sig"] = result["counts"] / result["global_rms"]

        result = result[np.argsort(result["local_sig"])[::-1]]

        # Want to avoid repeats, keeping the highest significance peak
        xs = result["xy"][:, 0]
        ys = result["xy"][:, 1]
        pairwise_distances = np.sqrt(
            np.power(xs[:, None] - xs[None, :], 2)
            + np.power(ys[:, None] - ys[None, :], 2)
        )
        earlier_close = np.tril(pairwise_distances < peak_stack_tolerance, k=-1)
        result = result[~np.any(earlier_close, axis=1)]

        return result

    def local_rms(
        self,
        image: npt.NDArray[np.floating[Any] | np.integer[Any]],
        neighborhood_psf: int = 40,
    ) -> npt.NDArray[np.floating[Any] | np.integer[Any]]:
        """Get the RMS in the vicinity of each point in the image.

        Specifically, in a neighborhood that is a square with each side
        length being equal to neighborhood_psf mask cell sizes.

        Args:
            image: BlackCAT sky image array.
            neighborhood_psf: Sidelength of neighborhood in mask cells

        Returns:
            local_rms: Returns map of the RMS of all pixels within the
                neighborhood box of each image pixel.
        """
        neighborhood_psf = (
            2 * (neighborhood_psf / (2 * self.imager.resolution_maskpix)).astype(int)
            + 1
        )

        # Local variance (mean square) may be slightly negative due to precision.
        local_ms = uniform_filter(image**2, size=neighborhood_psf, mode="constant")
        return np.sqrt(np.clip(local_ms, np.finfo(float).eps, None))

    @overload
    def set_ra_dec_roll(self, ra: Collection[float]) -> None: ...
    @overload
    def set_ra_dec_roll(self, ra: float, dec: float, roll: float) -> None: ...
    def set_ra_dec_roll(
        self,
        ra: float | Collection[float],
        dec: Optional[float] = None,
        roll: Optional[float] = None,
    ) -> None:
        """Change the RA, DEC, and roll for eventlist pointing."""
        if dec is None and roll is None:
            if len(ra) == 3:
                ra, dec, roll = ra
            else:
                raise RuntimeError(
                    "RA, DEC, and roll must be specified as a triple or as 3 args."
                )

        self._ra_dec_roll = [ra, dec, roll]

    @overload
    def weight_eventlist(
        self,
        *,
        counts: npt.NDArray[np.void],
        header: Optional[fits.Header] = None,
        image_xy: tuple[int, int],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]: ...
    @overload
    def weight_eventlist(
        self,
        *,
        fitsdata: fits.BinTableHDU | PathLike | str,
        image_xy: tuple[int, int],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]: ...
    def weight_eventlist(
        self,
        *,
        counts: Optional[npt.NDArray[np.void]] = None,
        header: Optional[fits.Header] = None,
        fitsdata: Optional[fits.BinTableHDU | PathLike | str] = None,
        image_xy: tuple[float, float],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
        """Weights event data based on the provided source image
        coordinates.

        Args:
            image_xy: Image coordinates to weight events in the
                direction of.
            counts: (Optional) Structured array containing data for each
                event. Mututally exclusive with fitsdata.
            header: (Optional) FITs header for the events provided by
                counts. Unused if fitsdata provided.
            fitsdata: (Optional) FITs BinTableHDU or path to a fits file
                containing a BinTableHDU of events. Mutually exclusive
                with counts.

        Returns:
            weights_array: Array containing event weights. 1 for open
                cell, -1 for closed cell or ribs or uncoded.
            flags_array: Array containing flags for exact mask location
                quality of raytraced event. 0 is a cell (open or
                closed), 1 is uncoded, 2 is the ribs.
        """
        counts, header = self._counts_header_from_args(counts, header, fitsdata)

        image_xy = np.array(image_xy, dtype=np.float64)
        # TODO: Make the below comment based on CalDB?
        # Order of subtraction based on the layout of axes relative to
        # each other.
        sky_offsets_pix = (
            image_xy - (self.imager.image_minshape[::-1] - 1) / 2
        ) * np.array([1, -1], dtype=np.int8)
        mask_offsets_m = (
            sky_offsets_pix
            * self.imager.sky_pixel_size_rad
            * self.imager.instrument.teldef.focallen
        )

        # (0, 0) is lower left corner of the mask in (DETX, DETY)
        # coordinate system.
        event_cellxs, event_cellys = self.imager.instrument.detxy_to_cellxy(
            counts["DETX"] + mask_offsets_m[0], counts["DETY"] + mask_offsets_m[1]
        )

        # TODO: Improve this to not just be -1 or +1
        # Mask cells span [#.0, #.0+1.0), so taking floor gives the index
        event_cell_idc_x = np.floor(event_cellxs).astype(np.intp)
        event_cell_idc_y = np.floor(event_cellys).astype(np.intp)

        weights_array = np.zeros(len(counts), dtype=np.float64)
        flags_array = np.zeros(len(counts), dtype=np.uint8)

        # Events outside the coded region for this particular source
        # need to be masked w/ unique flag.
        coded_mask = (
            (0 <= event_cell_idc_x)
            * (0 <= event_cell_idc_y)
            * (self.imager.instrument.mask_cell_count[0] > event_cell_idc_x)
            * (self.imager.instrument.mask_cell_count[1] > event_cell_idc_y)
        )
        weights_array[np.logical_not(coded_mask)] = -1
        flags_array[np.logical_not(coded_mask)] = 1

        # Open == 1; Closed == -1
        mask_pattern = self.imager.instrument.mask_pattern * 2 - 1
        # Ribs == 2; Cells == 0
        frame_pattern = self.imager.instrument.frame_pattern * 2

        weights_array[coded_mask] = mask_pattern[
            event_cell_idc_y[coded_mask],
            event_cell_idc_x[coded_mask],
        ]
        flags_array[coded_mask] = frame_pattern[
            event_cell_idc_y[coded_mask],
            event_cell_idc_x[coded_mask],
        ]

        return weights_array, flags_array

    def _add_wcs_keywords(self, hdu: fits.PrimaryHDU) -> fits.PrimaryHDU:
        # TODO: Update once we've got SAT coordinates defined in caldb
        # Calculates and adds WCS keywords to the provided HDU

        # WCS keywords refer to the center of the pixel, but 1-idx origin
        # So for a 1x1 image, the center of the (only) pixel is (1., 1.)
        pixd1 = (hdu.data.shape[1] + 1) / 2.0
        pixd2 = (hdu.data.shape[0] + 1) / 2.0

        pixra, pixdec, pixroll = self.ra_dec_roll

        hdu.header["RA_PNT"] = (pixra, "RA of instrument pointing.")
        hdu.header["DEC_PNT"] = (pixdec, "Declination of instrument pointing.")
        hdu.header["PA_PN"] = (pixroll, "Instrument roll, + is CCW as seen from above")

        hdu.header["RADESYS"] = ("FK5", "Equatorial coordinate system")
        hdu.header["EQUINOX"] = (2000, "[yr] Equinox of equatorial coordinates")
        hdu.header["CTYPE1"] = ("RA---TAN", "Pixel coordinate system")
        hdu.header["CTYPE2"] = ("DEC--TAN", "Pixel coordinate system")
        hdu.header["CUNIT1"] = ("deg", "Units used in both CRVAl1 and CDi_j")
        hdu.header["CUNIT2"] = ("deg", "Units used in both CRVAl2 and CDi_j")

        hdu.header["CRPIX1"] = (pixd1, "Reference pixel on the horizonal axis")
        hdu.header["CRPIX2"] = (pixd2, "Reference pixel on the vertical axis")

        hdu.header["CRVAL1"] = (pixra, "WCS RA value at the reference pixel")
        hdu.header["CRVAL2"] = (pixdec, "WCS DEC value at the reference pixel")

        hdu.header["ROWORDER"] = (
            "BOTTOM-UP",
            "(0,0) is lower left; SouthEast if roll=0",
        )

        # crota_radians = self.imager.instrument.teldef.rollsign * np.radians(pixroll)
        crota_radians = -1 * np.radians(pixroll)
        cos_r = np.cos(crota_radians)
        sin_r = np.sin(crota_radians)

        # Base scales (un-rolled: +X -> -RA, +Y -> +DEC)
        cdelt1 = -self.imager.sky_pixel_size_deg[0]
        cdelt2 = self.imager.sky_pixel_size_deg[1]

        cd1_1 = cdelt1 * cos_r
        cd1_2 = -cdelt2 * sin_r
        cd2_1 = cdelt1 * sin_r
        cd2_2 = cdelt2 * cos_r

        hdu.header["CD1_1"] = (cd1_1, "Scaling and rotation matrix element 1, 1")
        hdu.header["CD1_2"] = (cd1_2, "Scaling and rotation matrix element 1, 2")
        hdu.header["CD2_1"] = (cd2_1, "Scaling and rotation matrix element 2, 1")
        hdu.header["CD2_2"] = (cd2_2, "Scaling and rotation matrix element 2, 2")

        return hdu

    @classmethod
    def live_time(cls, counts: npt.NDArray[np.void]) -> float:
        """Calculate live time from contiguous (no BTI) events."""
        try:
            live_time = cls.LIVETIME_FRACTION * (
                np.max(counts["TIME"]) - np.min(counts["TIME"])
            )
        except ValueError:
            live_time = 0.0
        return live_time

    @overload
    @staticmethod
    def _counts_header_from_args(
        counts: npt.NDArray[np.void],
        header: Optional[fits.Header] = None,
        fitsdata: None = None,
    ) -> tuple[npt.NDArray[np.void], fits.Header]: ...
    @overload
    @staticmethod
    def _counts_header_from_args(
        fitsdata: fits.BinTableHDU | PathLike | str,
        counts: None = None,
        header: None = None,
    ) -> tuple[npt.NDArray[np.void], fits.Header]: ...
    @staticmethod
    def _counts_header_from_args(
        counts: Optional[npt.NDArray[np.void]] = None,
        header: Optional[fits.Header] = None,
        fitsdata: Optional[fits.BinTableHDU | PathLike | str] = None,
    ) -> tuple[npt.NDArray[np.void], fits.Header]:
        # Reads the typical arguments for provided eventlists and
        # returns the counts and header.
        if (counts is not None) == (fitsdata is not None):
            raise TypeError(
                "You must specify exactly one of a counts array or FITS data."
            )

        if counts is not None:
            if header is None:
                header = fits.Header()
        else:
            try:
                counts = fitsdata.data
                header = fitsdata.header
            except AttributeError:
                counts, header = fits.getdata(Path(fitsdata), 1, header=True)

        return counts, header

    @staticmethod
    def fit_gaussian_peak(
        x_guess: int,
        y_guess: int,
        z_guess: float,
        image: npt.NDArray[np.float64],
        window_radius: int = 8,
        sigma_x_guess: float = 8.0,
        sigma_y_guess: float = 8.0,
    ) -> tuple[float, float]:
        """Fit a peak in an image with a Gaussian and return the fit
        coordinates.
        """
        # Need to pad if we go negative or too high
        left = x_guess - window_radius
        right = x_guess + window_radius + 1
        bot = y_guess - window_radius
        top = y_guess + window_radius + 1
        max_y, max_x = image.shape

        if (left < 0) or (right > max_x) or (bot < 0) or (top > max_y):
            valid_left = max(0, left)
            valid_right = min(max_x, right)
            valid_bot = max(0, bot)
            valid_top = min(max_y, top)
            sliced = image[valid_bot:valid_top, valid_left:valid_right]

            pad_left = max(0, -left)
            pad_right = max(0, right - max_x)
            pad_bot = max(0, -bot)
            pad_top = max(0, top - max_y)
            z = np.pad(
                sliced,
                ((pad_bot, pad_top), (pad_left, pad_right)),
                mode="constant",
                constant_values=0,
            )
        else:
            z = image[
                y_guess - window_radius : y_guess + window_radius + 1,
                x_guess - window_radius : x_guess + window_radius + 1,
            ]

        y, x = np.indices(z.shape)

        z_guess = 0 if z_guess < 0 else z_guess
        gaussian_guess = models.Gaussian2D(
            z_guess,
            window_radius,
            window_radius,
            sigma_x_guess,
            sigma_y_guess,
            bounds={
                "amplitude": (0, None),
            },
        )
        fitter = fitting.TRFLSQFitter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyUserWarning)
            fitted_model = fitter(gaussian_guess, x, y, z, maxiter=25_000)

        if fitter.fit_info["status"] not in [1, 2, 3, 4]:
            logger.warning("Fit failed to converge. Returning initial guesses.")
            return x_guess, y_guess

        return (
            fitted_model.x_mean.value - window_radius + x_guess,
            fitted_model.y_mean.value - window_radius + y_guess,
        )
