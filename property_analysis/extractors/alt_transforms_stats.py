"""Category 15: Alternative transforms (property_list.md section 15).

Computes seven named transforms of ``ctx.frame.gray`` and summarizes each
one's coefficients with the shared ``stats_utils`` primitives. Three of the
seven -- Fourier-Mellin, Radon, Log-Polar -- have real, exact, well-defined
implementations built from ``numpy.fft``/``cv2``/``skimage.transform`` and
are computed faithfully. The other four -- Steerable Pyramid, Contourlet,
Shearlet, Curvelet -- are multiresolution/multiorientation transforms whose
canonical implementations (Simoncelli & Freeman's steerable pyramid code,
ContourletSY, pyshearlab, CurveLab) are MATLAB-only, proprietary, or simply
unmaintained/unpackaged for Python, and this environment has no internet
access to fetch or build any of them. Rather than silently skip these four
or fake exact fidelity, each is replaced with a well-known, honestly-labeled
approximation built only from primitives actually available here
(``cv2``, ``numpy``, ``skimage``):

* ``steerable_pyramid`` -- a 3-level Gaussian pyramid (``cv2.pyrDown``) with
  a 4-orientation Gabor filter bank applied at every level. This captures
  the same *idea* a steerable pyramid targets (jointly scale- and
  orientation-localized responses) without the actual steerable basis
  functions (which require solving for filters that are exact rotations of
  one another in the frequency domain -- not available in any installed
  library here).
* ``contourlet`` -- a 3-level Laplacian (Burt-Adelson) pyramid, standing in
  for the real transform's Laplacian-pyramid stage, with the same
  4-orientation Gabor bank standing in for its directional filter bank
  (DFB) stage. The real DFB uses fan/quincunx filters with perfect
  reconstruction, which no available library implements; a Gabor bank gives
  a comparable orientation-selective decomposition without that guarantee.
* ``shearlet`` -- a small bank of anisotropically sheared
  first-derivative-of-Gaussian kernels (2 scales x 5 shear factors, sheared
  via ``cv2.warpAffine``), standing in for the affine shear group that
  generates a true shearlet system. This reproduces the qualitative
  scale/shear localization shearlets provide, not the exact parabolic
  scaling + shearing + translation construction.
* ``curvelet`` -- the FFT magnitude spectrum tiled into 3 radial (scale)
  bands x 8 angular (orientation) wedges, with summed energy per cell. This
  "polar frequency tiling" is the actual conceptual core of curvelets
  (scale- and orientation-localized frequency content) without the curved,
  parabolically-scaled curvelet basis functions themselves.

Every approximation is documented at its implementation function below as
well. All seven results are coefficient-statistics summaries only
(``stats_utils.basic_stats`` for the three exact transforms,
``stats_utils.reduce_stats`` over a small set of per-(scale, orientation)
scalars for the four approximated ones) -- none of this module attempts
signal reconstruction or claims to preserve invertibility.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.transform import radon

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

_LOG_POLAR_SIZE: Tuple[int, int] = (128, 128)
_RADON_ANGLES: np.ndarray = np.linspace(0.0, 180.0, 18, endpoint=False)

_ORIENTED_ORIENTATIONS = 4
_ORIENTED_KSIZE = 9
_ORIENTED_SIGMA = 2.0
_ORIENTED_LAMBDA = 6.0

_STEERABLE_LEVELS = 3
_CONTOURLET_LEVELS = 3

_SHEARLET_SHEARS: Tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
_SHEARLET_SCALE_FACTORS: Tuple[float, ...] = (1.0, 2.0)
_SHEARLET_BASE_KSIZE = 9
_SHEARLET_BASE_SIGMA = 1.5

_CURVELET_SCALES = 3
_CURVELET_ANGLES = 8


@register_extractor
class AlternativeTransformsExtractor(FeatureExtractor):
    category = "alternative_transforms"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        return {
            "fourier_mellin": _fourier_mellin_stats(gray),
            "radon": _radon_stats(gray),
            "log_polar": _log_polar_stats(gray),
            "steerable_pyramid": _steerable_pyramid_stats(gray),
            "contourlet": _contourlet_stats(gray),
            "shearlet": _shearlet_stats(gray),
            "curvelet": _curvelet_stats(gray),
        }


def _safe_value_range(values: np.ndarray) -> Tuple[float, float]:
    """``basic_stats``/``np.histogram`` need ``max > min``; guard the
    degenerate (constant-valued, e.g. a blank test frame) case instead of
    letting ``np.histogram`` raise.
    """
    vmin, vmax = float(values.min()), float(values.max())
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return 0.0, 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def _oriented_kernel_bank(
    orientations: int = _ORIENTED_ORIENTATIONS,
    ksize: int = _ORIENTED_KSIZE,
    sigma: float = _ORIENTED_SIGMA,
    lambd: float = _ORIENTED_LAMBDA,
) -> List[np.ndarray]:
    """A small bank of Gabor kernels evenly spaced over orientation, shared
    by ``steerable_pyramid`` and ``contourlet`` as their "oriented filter
    bank" / "directional filter bank" stand-in (see module docstring).
    """
    return [
        cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, 0.5, 0, ktype=cv2.CV_64F)
        for theta in np.linspace(0.0, np.pi, orientations, endpoint=False)
    ]


def _gaussian_derivative_kernel(ksize: int, sigma: float) -> np.ndarray:
    """First-derivative-of-Gaussian kernel (x-direction), the base oriented
    edge detector that ``shearlet`` shears into an anisotropic bank.
    """
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    gaussian = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = -xx / (sigma ** 2) * gaussian
    norm = np.abs(kernel).sum()
    return kernel / norm if norm > 0 else kernel


def _shear_kernel(kernel: np.ndarray, shear: float) -> np.ndarray:
    """Apply an affine shear to ``kernel`` via ``cv2.warpAffine``, standing
    in for the shear component of the affine group that generates a true
    shearlet system.
    """
    h, w = kernel.shape
    shear_matrix = np.array([[1.0, shear, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    sheared = cv2.warpAffine(kernel.astype(np.float32), shear_matrix, (w, h), flags=cv2.INTER_LINEAR)
    return sheared.astype(np.float64)


def _radius_angle_grids(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pixel distance from center and orientation angle in ``[0, pi)``
    (angles are folded mod pi since the FFT magnitude of a real image is
    point-symmetric, so `theta` and `theta + pi` carry identical energy).
    Used by ``curvelet`` to bin the FFT magnitude spectrum into
    scale x orientation cells.
    """
    h, w = shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = yy - cy, xx - cx
    radius = np.sqrt(dx ** 2 + dy ** 2)
    angle = np.mod(np.arctan2(dy, dx), np.pi)
    return radius, angle


def _fourier_mellin_stats(gray: np.ndarray) -> Dict[str, object]:
    """Log-polar resample of the FFT magnitude spectrum: the standard,
    exact Fourier-Mellin representation used in rotation/scale-invariant
    registration. No approximation here.
    """
    h, w = gray.shape
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    max_radius = max(min(h, w) / 2.0, 1.0)
    polar = cv2.warpPolar(
        magnitude.astype(np.float32),
        dsize=_LOG_POLAR_SIZE,
        center=(w / 2.0, h / 2.0),
        maxRadius=max_radius,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
    )
    values = polar.ravel().astype(np.float64)
    return stats_utils.basic_stats(values, value_range=_safe_value_range(values))


def _radon_stats(gray: np.ndarray) -> Dict[str, object]:
    """Exact Radon transform (sinogram) over 18 evenly spaced projection
    angles -- plenty of angular resolution for a coefficient-statistics
    summary, though far fewer than a reconstruction-quality sinogram would
    use. ``circle=True`` per spec; the corresponding "image must be zero
    outside the reconstruction circle" warning is expected (frame corners
    fall outside the inscribed circle) and is suppressed here since it
    reflects an intentional, harmless approximation rather than a bug.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sinogram = radon(gray, theta=_RADON_ANGLES, circle=True, preserve_range=True)
    values = sinogram.ravel().astype(np.float64)
    return stats_utils.basic_stats(values, value_range=_safe_value_range(values))


def _log_polar_stats(gray: np.ndarray) -> Dict[str, object]:
    """Exact log-polar resample of the spatial image itself (distinct from
    ``_fourier_mellin_stats``, which resamples the *spectrum*).
    """
    h, w = gray.shape
    max_radius = max(min(h, w) / 2.0, 1.0)
    polar = cv2.warpPolar(
        gray.astype(np.float32),
        dsize=_LOG_POLAR_SIZE,
        center=(w / 2.0, h / 2.0),
        maxRadius=max_radius,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
    )
    values = polar.ravel().astype(np.float64)
    return stats_utils.basic_stats(values, value_range=_safe_value_range(values))


def _steerable_pyramid_stats(gray: np.ndarray) -> Dict[str, object]:
    """Approximation (see module docstring): a 3-level Gaussian pyramid
    crossed with a 4-orientation Gabor bank. For each (level, orientation)
    combination this computes both the mean and the variance of the
    filter's response magnitude (per spec); all ``levels x orientations x
    {mean, variance}`` scalars are pooled into one list and reduced with
    ``stats_utils.reduce_stats``, since the category's output contract is a
    single reduce_stats-shaped dict per transform.
    """
    kernels = _oriented_kernel_bank()
    level = gray.astype(np.float32)
    combo_values: List[float] = []
    for _ in range(_STEERABLE_LEVELS):
        if min(level.shape) < 2:
            break
        for kernel in kernels:
            response = cv2.filter2D(level, cv2.CV_64F, kernel)
            magnitude = np.abs(response)
            combo_values.append(float(magnitude.mean()))
            combo_values.append(float(magnitude.var()))
        level = cv2.pyrDown(level)
    if not combo_values:
        combo_values = [0.0]
    return stats_utils.reduce_stats(np.asarray(combo_values, dtype=np.float64))


def _laplacian_pyramid_bands(gray: np.ndarray, levels: int) -> List[np.ndarray]:
    """Standard Burt-Adelson Laplacian pyramid via successive
    ``pyrDown``/``pyrUp`` differencing.
    """
    current = gray.astype(np.float32)
    bands: List[np.ndarray] = []
    for _ in range(levels):
        h, w = current.shape
        if h < 2 or w < 2:
            break
        down = cv2.pyrDown(current)
        up = cv2.pyrUp(down, dstsize=(w, h))
        bands.append(current - up)
        current = down
    return bands


def _contourlet_stats(gray: np.ndarray) -> Dict[str, object]:
    """Approximation (see module docstring): Laplacian pyramid bands, each
    passed through the same 4-orientation Gabor bank used by
    ``steerable_pyramid`` as a directional-filter-bank stand-in. Response
    energy (``stats_utils.energy``, mean squared value) per (level,
    orientation) combination is pooled and reduced.
    """
    kernels = _oriented_kernel_bank()
    energies: List[float] = []
    for band in _laplacian_pyramid_bands(gray, _CONTOURLET_LEVELS):
        for kernel in kernels:
            response = cv2.filter2D(band, cv2.CV_64F, kernel)
            energies.append(stats_utils.energy(response))
    if not energies:
        energies = [0.0]
    return stats_utils.reduce_stats(np.asarray(energies, dtype=np.float64))


def _shearlet_stats(gray: np.ndarray) -> Dict[str, object]:
    """Approximation (see module docstring): a bank of sheared
    first-derivative-of-Gaussian kernels over 2 scales x 5 shear factors.
    Response energy per (scale, shear) combination is pooled and reduced.
    """
    frame = gray.astype(np.float32)
    energies: List[float] = []
    for scale in _SHEARLET_SCALE_FACTORS:
        base = _gaussian_derivative_kernel(_SHEARLET_BASE_KSIZE, _SHEARLET_BASE_SIGMA * scale)
        for shear in _SHEARLET_SHEARS:
            kernel = _shear_kernel(base, shear)
            response = cv2.filter2D(frame, cv2.CV_64F, kernel)
            energies.append(stats_utils.energy(response))
    return stats_utils.reduce_stats(np.asarray(energies, dtype=np.float64))


def _curvelet_stats(gray: np.ndarray) -> Dict[str, object]:
    """Approximation (see module docstring): the FFT magnitude spectrum
    partitioned into ``_CURVELET_SCALES`` radial bands x ``_CURVELET_ANGLES``
    angular wedges; summed squared-magnitude ("energy") per cell is reduced.
    """
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    radius, angle = _radius_angle_grids(magnitude.shape)
    max_radius = float(radius.max())
    if max_radius <= 0:
        max_radius = 1.0
    scale_idx = np.clip((radius / max_radius * _CURVELET_SCALES).astype(np.int64), 0, _CURVELET_SCALES - 1)
    angle_idx = np.clip((angle / np.pi * _CURVELET_ANGLES).astype(np.int64), 0, _CURVELET_ANGLES - 1)
    cell_idx = (scale_idx * _CURVELET_ANGLES + angle_idx).ravel()
    energies = np.zeros(_CURVELET_SCALES * _CURVELET_ANGLES, dtype=np.float64)
    np.add.at(energies, cell_idx, np.square(magnitude).ravel())
    return stats_utils.reduce_stats(energies)
