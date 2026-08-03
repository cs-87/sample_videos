"""Category 10: Texture (property_list.md section 10).

Operates on ``ctx.frame.gray``, cast locally to ``uint8`` wherever a library
call requires an 8-bit image (LBP, GLCM, Canny); the source array is never
mutated. Seven sub-techniques, each reported under its own key:

LBP (Local Binary Pattern) -- ``skimage.feature.local_binary_pattern`` with
P=8, R=1. ``method="default"`` gives the standard (non rotation-invariant)
8-bit code, histogrammed via ``stats_utils.histogram``/``histogram_entropy``.
``method="uniform"`` collapses to P+2=10 codes, histogrammed as a plain
normalized ``np.bincount``. ``method="ror"`` is the rotation-invariant
variant; its codes still range over 0-255, so it reuses the same 32-bin
``stats_utils.histogram`` treatment as the default code.

GLCM (Gray-Level Co-occurrence Matrix) -- ``skimage.feature.graycomatrix``
at distance 1 and four angles (0, pi/4, pi/2, 3pi/4), symmetric and
normalized. Reporting a GLCM property without picking one arbitrary angle
means averaging over angle, which is the standard way to get a single
rotation-agnostic scalar per property; that average is taken both for the
six ``graycoprops`` properties (contrast, dissimilarity, homogeneity,
energy, correlation, ASM) and -- one level down, on the co-occurrence
matrix itself rather than on 13 separately-averaged scalars -- for Haralick.

Haralick -- all 13 classic features (Haralick, Shanmugam & Dinstein, 1973).
Four of them (contrast, correlation, energy, homogeneity) are the same
quantities ``graycoprops`` already computed above and are copied over
rather than rederived. The remaining nine are computed directly from the
single angle-averaged 256x256 GLCM ``P`` (renormalized to sum to 1):
entropy and the marginal entropies reuse ``stats_utils.histogram_entropy``
(it is just Shannon entropy of a nonnegative array that sums to 1, which
``P``, its row/column marginals ``px``/``py``, and the sum/difference
distributions ``p_{x+y}``/``p_{x-y}`` all are); sum_average/sum_variance/
sum_entropy come from ``p_{x+y}`` and difference_variance/difference_entropy
from ``p_{x-y}``, both built with one vectorized ``np.bincount`` over the
(i+j) and |i-j| indices of the 256x256 grid rather than a Python loop.
IMC1/IMC2 follow the standard information-measures-of-correlation formulas:
``HXY1 = -sum(P * log2(px_i * py_j))``, ``HXY2 = -sum(px_i*py_j *
log2(px_i*py_j))``, ``IMC1 = (HXY - HXY1) / max(HX, HY)``, ``IMC2 =
sqrt(max(1 - exp(-2*(HXY2 - HXY)), 0))``; both are guarded against a
degenerate (near-constant) frame where ``HX``/``HY`` are ~0 or the
exponential overflows.

Gabor -- a bank of 4 orientations (0, pi/4, pi/2, 3pi/4) x 2 frequencies
(0.1, 0.25 cycles/pixel) = 8 filters via ``cv2.getGaborKernel`` +
``cv2.filter2D`` (equivalent in spirit to ``skimage.filters.gabor``, but
roughly an order of magnitude faster on a 1080p frame since OpenCV's
``filter2D`` beats ``scipy.ndimage``'s spatial convolution at these kernel
sizes -- this runs once per frame, per video side, so that matters). Each
filter's response magnitude (``hypot(real, imag)``) contributes one mean and
one variance; the 8 means and 8 variances are each collapsed with
``stats_utils.reduce_stats``.

Laws texture energy -- the 5 standard 1D Laws kernels (L5/E5/S5/W5/R5)
combined pairwise via outer product into the 25 classic 5x5 kernels,
convolved with the frame (``cv2.filter2D``); each kernel's mean absolute
response is one "texture energy" value, and the 25 values are collapsed
with ``stats_utils.reduce_stats``.

Fractal dimension -- ``stats_utils.fractal_dimension_box_counting`` on a
Canny edge map (thresholds 50/150), reused as-is rather than reimplemented.

LPQ (Local Phase Quantization, Ojansivu & Heikkilae) -- a windowed (M=5)
short-term Fourier transform evaluated at the 4 frequency points
``(a,0), (0,a), (a,a), (a,-a)`` with ``a = 1/M``, implemented as two
sequential separable 1D correlations (``scipy.ndimage.correlate1d``, one
along each axis) with real/imaginary basis vectors ``cos``/``sin`` of
length M, rather than a 2D FFT, since only 4 fixed frequency points are
needed. Correlation (not convolution) is used because STFT is defined as a
local window correlated against a modulating basis; since ``cos`` is even
this only differs from a convolution-based implementation by the sign of
the ``sin`` terms, which does not change which pixels are self-consistently
quantized. Each of the 4 complex responses contributes 2 bits (sign of the
real and imaginary parts), packed into an 8-bit (0-255) code per pixel and
histogrammed the same way as the LBP codes.

Every leaf value is passed through a final recursive sanitize pass that
replaces any non-finite float with 0.0, since texture math on a
near-constant frame (degenerate GLCM marginals, LPQ phase undefined when
there is no local structure) is exactly where NaN/Inf tends to appear.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .. import stats_utils
from ..core import FrameContext, FeatureExtractor, register_extractor

_LBP_P = 8
_LBP_R = 1
_LBP_UNIFORM_BINS = _LBP_P + 2

_N_LEVELS = 256
_GLCM_ANGLES: Tuple[float, ...] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
_GLCM_PROP_NAMES: Tuple[str, ...] = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")

_LEVEL_IDX = np.arange(_N_LEVELS, dtype=np.float64)
_II, _JJ = np.indices((_N_LEVELS, _N_LEVELS))
_SUM_IDX = (_II + _JJ).ravel()
_DIFF_IDX = np.abs(_II - _JJ).ravel()
_SUM_LEVELS = np.arange(2 * _N_LEVELS - 1, dtype=np.float64)
_DIFF_LEVELS = np.arange(_N_LEVELS, dtype=np.float64)

_GABOR_ORIENTATIONS: Tuple[float, ...] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
_GABOR_FREQUENCIES: Tuple[float, ...] = (0.1, 0.25)

_LAWS_L5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
_LAWS_E5 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0])
_LAWS_S5 = np.array([-1.0, 0.0, 2.0, 0.0, -1.0])
_LAWS_W5 = np.array([-1.0, 2.0, 0.0, -2.0, 1.0])
_LAWS_R5 = np.array([1.0, -4.0, 6.0, -4.0, 1.0])
_LAWS_KERNELS_1D: Tuple[np.ndarray, ...] = (_LAWS_L5, _LAWS_E5, _LAWS_S5, _LAWS_W5, _LAWS_R5)

_LPQ_WINDOW_SIZE = 5
_LPQ_ALPHA = 1.0 / _LPQ_WINDOW_SIZE
_LPQ_OFFSETS = np.arange(-(_LPQ_WINDOW_SIZE // 2), _LPQ_WINDOW_SIZE // 2 + 1, dtype=np.float64)
_LPQ_FREQ_POINTS: Tuple[Tuple[float, float], ...] = (
    (_LPQ_ALPHA, 0.0),
    (0.0, _LPQ_ALPHA),
    (_LPQ_ALPHA, _LPQ_ALPHA),
    (_LPQ_ALPHA, -_LPQ_ALPHA),
)


@register_extractor
class TextureStatisticsExtractor(FeatureExtractor):
    category = "texture"

    def process_frame(self, ctx: FrameContext) -> Dict[str, object]:
        gray = ctx.frame.gray
        gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)

        glcm = graycomatrix(
            gray_u8, distances=[1], angles=list(_GLCM_ANGLES),
            levels=_N_LEVELS, symmetric=True, normed=True,
        )
        glcm_props = _glcm_props_averaged(glcm)
        averaged_matrix = _averaged_glcm_matrix(glcm)

        result = {
            "lbp": {
                "histogram": _lbp_histogram_default(gray_u8),
                "uniform": _lbp_uniform(gray_u8),
                "rotation_invariant": _lbp_rotation_invariant(gray_u8),
            },
            "glcm": glcm_props,
            "haralick": _haralick_features(averaged_matrix, glcm_props),
            "gabor": _gabor_bank_stats(gray_u8.astype(np.float64)),
            "laws_texture": _laws_texture_energy(gray),
            "fractal_dimension": _fractal_dimension(gray_u8),
            "lpq": _lpq_histogram(gray),
        }
        return _sanitize(result)


def _lbp_histogram_default(gray_u8: np.ndarray) -> Dict[str, object]:
    codes = local_binary_pattern(gray_u8, P=_LBP_P, R=_LBP_R, method="default")
    hist = stats_utils.histogram(codes, bins=32, value_range=(0.0, 255.0))
    return {"histogram": hist.tolist(), "entropy": stats_utils.histogram_entropy(hist)}


def _lbp_uniform(gray_u8: np.ndarray) -> Dict[str, object]:
    codes = local_binary_pattern(gray_u8, P=_LBP_P, R=_LBP_R, method="uniform")
    clipped = np.clip(codes.astype(np.int64), 0, _LBP_UNIFORM_BINS - 1).ravel()
    counts = np.bincount(clipped, minlength=_LBP_UNIFORM_BINS)[:_LBP_UNIFORM_BINS].astype(np.float64)
    total = counts.sum()
    hist = counts / total if total > 0 else counts
    return {"histogram": hist.tolist()}


def _lbp_rotation_invariant(gray_u8: np.ndarray) -> Dict[str, object]:
    codes = local_binary_pattern(gray_u8, P=_LBP_P, R=_LBP_R, method="ror")
    hist = stats_utils.histogram(codes, bins=32, value_range=(0.0, 255.0))
    return {"histogram": hist.tolist()}


def _glcm_props_averaged(glcm: np.ndarray) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for name in _GLCM_PROP_NAMES:
        key = "asm" if name == "ASM" else name
        value = float(np.mean(graycoprops(glcm, name)))
        result[key] = value if np.isfinite(value) else 0.0
    return result


def _averaged_glcm_matrix(glcm: np.ndarray) -> np.ndarray:
    matrix = glcm[:, :, 0, :].mean(axis=2).astype(np.float64)
    total = matrix.sum()
    if total > 0:
        matrix = matrix / total
    return matrix


def _haralick_features(matrix: np.ndarray, glcm_props: Dict[str, float]) -> Dict[str, float]:
    px = matrix.sum(axis=1)
    py = matrix.sum(axis=0)

    mu_i = float(np.sum(_LEVEL_IDX * px))
    variance = float(np.sum(((_LEVEL_IDX - mu_i) ** 2)[:, np.newaxis] * matrix))

    hxy = stats_utils.histogram_entropy(matrix)
    hx = stats_utils.histogram_entropy(px)
    hy = stats_utils.histogram_entropy(py)

    weights = matrix.ravel()
    p_sum = np.bincount(_SUM_IDX, weights=weights, minlength=2 * _N_LEVELS - 1)
    p_diff = np.bincount(_DIFF_IDX, weights=weights, minlength=_N_LEVELS)

    sum_average = float(np.sum(_SUM_LEVELS * p_sum))
    sum_variance = float(np.sum(((_SUM_LEVELS - sum_average) ** 2) * p_sum))
    sum_entropy = stats_utils.histogram_entropy(p_sum)

    diff_mean = float(np.sum(_DIFF_LEVELS * p_diff))
    difference_variance = float(np.sum(((_DIFF_LEVELS - diff_mean) ** 2) * p_diff))
    difference_entropy = stats_utils.histogram_entropy(p_diff)

    pxpy = np.outer(px, py)
    valid = pxpy > 0
    log_pxpy = np.zeros_like(pxpy)
    log_pxpy[valid] = np.log2(pxpy[valid])
    hxy1 = -float(np.sum(matrix[valid] * log_pxpy[valid]))
    hxy2 = -float(np.sum(pxpy[valid] * log_pxpy[valid]))

    denom_imc1 = max(hx, hy)
    imc1 = (hxy - hxy1) / denom_imc1 if denom_imc1 > 0 else 0.0

    with np.errstate(over="ignore", invalid="ignore"):
        imc2_inner = 1.0 - np.exp(-2.0 * (hxy2 - hxy))
    imc2_inner = float(imc2_inner) if np.isfinite(imc2_inner) else 0.0
    imc2 = float(np.sqrt(max(imc2_inner, 0.0)))

    return {
        "contrast": glcm_props["contrast"],
        "correlation": glcm_props["correlation"],
        "energy": glcm_props["energy"],
        "homogeneity": glcm_props["homogeneity"],
        "entropy": hxy,
        "variance": variance,
        "sum_average": sum_average,
        "sum_variance": sum_variance,
        "sum_entropy": sum_entropy,
        "difference_variance": difference_variance,
        "difference_entropy": difference_entropy,
        "imc1": imc1,
        "imc2": imc2,
    }


def _gabor_kernel_pair(frequency: float, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Real/imaginary Gabor kernels via ``cv2.getGaborKernel``.

    Equivalent in spirit to ``skimage.filters.gabor``, but convolved with
    ``cv2.filter2D`` instead of ``scipy.ndimage``'s spatial-domain
    convolution: for the kernel sizes this bank needs (~15-35px), that is
    roughly an order of magnitude faster on a 1080p frame, which matters
    since this runs once per frame, per video side.
    """
    wavelength = 1.0 / frequency
    sigma = 0.56 * wavelength
    ksize = int(2 * round(3 * sigma) + 1)
    real = cv2.getGaborKernel((ksize, ksize), sigma, theta, wavelength, 0.5, 0.0, ktype=cv2.CV_64F)
    imag = cv2.getGaborKernel((ksize, ksize), sigma, theta, wavelength, 0.5, np.pi / 2, ktype=cv2.CV_64F)
    return real, imag


def _gabor_bank_stats(gray_f64: np.ndarray) -> Dict[str, object]:
    means: List[float] = []
    variances: List[float] = []
    for frequency in _GABOR_FREQUENCIES:
        for theta in _GABOR_ORIENTATIONS:
            kernel_real, kernel_imag = _gabor_kernel_pair(frequency, theta)
            real = cv2.filter2D(gray_f64, cv2.CV_64F, kernel_real)
            imag = cv2.filter2D(gray_f64, cv2.CV_64F, kernel_imag)
            magnitude = np.hypot(real, imag)
            means.append(float(magnitude.mean()))
            variances.append(float(magnitude.var()))
    return {
        "mean": stats_utils.reduce_stats(np.array(means)),
        "variance": stats_utils.reduce_stats(np.array(variances)),
    }


def _laws_texture_energy(gray: np.ndarray) -> Dict[str, object]:
    energies: List[float] = []
    for row_kernel in _LAWS_KERNELS_1D:
        for col_kernel in _LAWS_KERNELS_1D:
            kernel = np.outer(row_kernel, col_kernel)
            response = cv2.filter2D(gray, cv2.CV_64F, kernel)
            energies.append(float(np.mean(np.abs(response))))
    return stats_utils.reduce_stats(np.array(energies))


def _fractal_dimension(gray_u8: np.ndarray) -> float:
    edges = cv2.Canny(gray_u8, 50, 150) > 0
    return stats_utils.fractal_dimension_box_counting(edges)


def _lpq_basis(frequency: float) -> Tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * np.pi * frequency * _LPQ_OFFSETS
    return np.cos(angle), np.sin(angle)


def _lpq_stft_point(gray: np.ndarray, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
    cos_u, sin_u = _lpq_basis(u)
    cos_v, sin_v = _lpq_basis(v)

    z1_real = ndimage.correlate1d(gray, cos_u, axis=1, mode="reflect")
    z1_imag = -ndimage.correlate1d(gray, sin_u, axis=1, mode="reflect")

    z2_real = ndimage.correlate1d(z1_real, cos_v, axis=0, mode="reflect") + \
        ndimage.correlate1d(z1_imag, sin_v, axis=0, mode="reflect")
    z2_imag = ndimage.correlate1d(z1_imag, cos_v, axis=0, mode="reflect") - \
        ndimage.correlate1d(z1_real, sin_v, axis=0, mode="reflect")
    return z2_real, z2_imag


def _lpq_histogram(gray: np.ndarray) -> Dict[str, object]:
    code = np.zeros(gray.shape, dtype=np.uint8)
    for bit_index, (u, v) in enumerate(_LPQ_FREQ_POINTS):
        real, imag = _lpq_stft_point(gray, u, v)
        code |= (real >= 0).astype(np.uint8) << (2 * bit_index)
        code |= (imag >= 0).astype(np.uint8) << (2 * bit_index + 1)
    hist = stats_utils.histogram(code, bins=32, value_range=(0.0, 255.0))
    return {"histogram": hist.tolist(), "entropy": stats_utils.histogram_entropy(hist)}


def _sanitize(value):
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if np.isfinite(v) else 0.0
    return value
