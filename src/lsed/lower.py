"""Lower confidence bound on predicted suitability, for the P term.

A Python mirror of ``fn_lower.R``: :func:`suitability_lower` builds a one-sided
lower bound on a suitability surface, cell by cell, from the prediction and its
standard error (SE), and :func:`lower_term` summarises it into one value per
unit for :func:`lsed.rank.rank_calculate` (``lower=``). Ranking on the bound
rather than the prediction penalises uncertainty: of two cells with the same
predicted suitability, the one the model is less sure of scores lower.

Rasters are NumPy arrays on one grid (or paths, read with
:func:`lsed.raster.read_grid`), as elsewhere in this package. R's ``terra``
metadata tag ``lsed_level`` is carried here as :attr:`SuitabilityLower.level`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import stats
from scipy.special import expit

__all__ = ["SuitabilityLower", "LowerTerm", "suitability_lower", "lower_term"]


@dataclass
class SuitabilityLower:
    """Output of :func:`suitability_lower` (R: the two-layer ``SpatRaster``).

    Attributes
    ----------
    estimate : numpy.ndarray
        The transformed prediction.
    lower : numpy.ndarray
        The transformed bound. A missing SE gives a missing bound; an SE of 0
        gives the prediction.
    level : float
        One-sided confidence of the bound.
    transform : affine.Affine or None
        Georeferencing, when the inputs were read from paths (else ``None``).
    crs : object or None
        CRS, when the inputs were read from paths (else ``None``).
    """

    estimate: np.ndarray
    lower: np.ndarray
    level: float
    transform: Any = None
    crs: Any = None


@dataclass
class LowerTerm:
    """Per-unit P from :func:`lower_term`: the unit-mean bound and its level."""

    p: np.ndarray
    level: float


def _as_grid(x):
    """Array (or path) -> (float array, transform or None, crs or None)."""
    if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__"):
        from .raster import read_grid

        return read_grid(x)
    a = np.asarray(x, dtype=float)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError("`suitability` and `se` must each be a single layer")
    return a, None, None


def _regular_sample(arrays, n):
    """Flattened values of each array on a regular sample of about ``n`` cells
    (all cells when the grid has at most ``n``), as R's
    ``spatSample(method = "regular")``."""
    nr, nc = arrays[0].shape
    if nr * nc <= n:
        return [a.ravel() for a in arrays]
    step = max(1, int(np.ceil(np.sqrt(nr * nc / n))))
    r0, c0 = step // 2, step // 2
    return [a[r0::step, c0::step].ravel() for a in arrays]


def _beta_lower(mu, sd, p):
    """One-sided lower quantile ``p`` of a Beta with mean ``mu`` and SD ``sd``
    (method of moments). SD 0 gives ``mu``; where no Beta fits
    (``sd**2 >= mu (1 - mu)``) the limiting Bernoulli(mu) quantile is used:
    0 if ``p < 1 - mu``, else 1. A NaN SD leaves ``mu`` (the caller sets NaN).
    """
    mu = np.asarray(mu, dtype=float)
    sd = np.asarray(sd, dtype=float)
    out = mu.copy()
    pos = ~np.isnan(mu) & ~np.isnan(sd) & (sd > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = mu * (1 - mu) / sd**2 - 1
    fit = pos & (nu > 0)
    bern = pos & ~fit
    out[bern] = (p >= 1 - mu[bern]).astype(float)
    out[fit] = stats.beta.ppf(p, mu[fit] * nu[fit], (1 - mu[fit]) * nu[fit])
    return out


def _se_guard(m, s, level, scale, transform, n=100_000):
    """Sanity checks on the inputs to :func:`suitability_lower`, on a regular
    sample of up to ``n`` cells. Raises on impossible inputs, warns on an SE
    that looks to be on another scale or a positive SE where the prediction
    is 0."""
    m, s = _regular_sample([m, s], n)
    ok = ~np.isnan(m) & ~np.isnan(s)
    m, s = m[ok], s[ok]
    if m.size == 0:
        raise ValueError("`suitability` and `se` share no non-missing cells")
    if np.any(s < 0):
        raise ValueError("`se` has negative values")
    if scale == "response":
        if np.any((m < 0) | (m > 1)):
            raise ValueError(
                "`suitability` has values outside [0, 1]. Is it a probability? "
                'For a linear predictor use scale="link".'
            )
        if np.any(s > 0.5):
            raise ValueError(
                "`se` exceeds 0.5, the largest SD a [0, 1] variable can have. "
                'Is it on the link scale (use scale="link") or a variance?'
            )
        grid = np.concatenate([[0.0], np.unique(m), [1.0]])
    else:
        grid = np.unique(np.concatenate([m, m - stats.norm.ppf(level) * s]))

    # transform: finite, inside [0, 1], non-decreasing over the inputs it gets
    tg = np.asarray(transform(grid), dtype=float)
    if tg.shape != grid.shape or not np.all(np.isfinite(tg)):
        raise ValueError("`transform` must return one finite value per input")
    if np.any((tg < 0) | (tg > 1)):
        raise ValueError("`transform` must map into [0, 1]")
    if np.any(np.diff(tg) < 0):
        raise ValueError(
            "`transform` must be non-decreasing, or quantiles do not carry "
            "through it"
        )

    if scale == "response":
        mid = (m >= 0.05) & (m <= 0.95)
        bad = np.mean(s[mid] ** 2 >= m[mid] * (1 - m[mid])) if mid.any() else 0.0
        if bad > 0.01:
            warnings.warn(
                f"{100 * bad:.1f}% of cells with suitability in [0.05, 0.95] "
                "have an SE no distribution on [0, 1] can have; is `se` on "
                "another scale?",
                stacklevel=3,
            )
        # 1e-5, not 1e-6: a clamped floor read back from float32 sits just
        # above 1e-6
        floor0 = (m <= 1e-5) & (s > 0)
        if floor0.any():
            warnings.warn(
                f"{100 * floor0.mean():.1f}% of cells have suitability of about "
                "0 (at most 1e-5) but a positive SE; the SE may come from a "
                "different model than the prediction. Their bound is about 0.",
                stacklevel=3,
            )


def suitability_lower(
    suitability,
    se,
    level: float = 0.8,
    scale: str = "response",
    transform: Callable | None = None,
) -> SuitabilityLower:
    """Lower confidence bound on predicted suitability from its standard error.

    The bound is computed per cell, before cells are summarised into units.
    Errors in neighbouring cells are strongly correlated, so the mean of the
    cell bounds is the conservative summary of a unit (see :func:`lower_term`).

    **Response scale** (``scale="response"``): ``suitability`` is a probability
    in ``[0, 1]`` and ``se`` its SE on that scale (e.g. a forest's SE, or the SD
    of bootstrap/ensemble predictions). Each cell gets a Beta with the
    prediction as mean and the SE as SD (method of moments), and the bound is
    its ``1 - level`` quantile. Where the SE is too large for any Beta with
    that mean (``SE**2 >= mu (1 - mu)``) the limiting Bernoulli is used: the
    bound is 0 if ``mu < level``, else 1.

    **Link scale** (``scale="link"``): ``suitability`` is a linear predictor
    and ``se`` its SE on that scale (e.g. a GLM/GAM). The bound is
    ``eta - z_level * SE``.

    **Calibrated surfaces.** A calibration changes the scale of the prediction
    but not of its SE. Give the *uncalibrated* prediction and SE here and the
    calibration as ``transform``: the bound is taken on the SE's scale and then
    mapped through ``transform``. As ``transform`` must be non-decreasing,
    quantiles carry through it and ``level`` keeps its meaning. On the link
    scale ``transform`` is the inverse link (default logistic).

    **Checks** (on up to 1e5 regularly sampled cells). Errors: grids that
    differ; a ``transform`` that is not non-decreasing, not finite, or leaves
    ``[0, 1]``; on the response scale, values outside ``[0, 1]`` or an SE above
    0.5. Warnings: more than 1% of cells with ``0.05 <= mu <= 0.95`` have an SE
    no Beta can hold (usually an SE on another scale); cells with a prediction
    of about 0 but a positive SE (SE and prediction from different models).
    (R gives the latter as a ``message``.) These catch gross mismatches only.

    ``level`` is nominal: an SE usually reflects only part of the uncertainty.
    Compare levels within one surface, not across models.

    Parameters
    ----------
    suitability : array_like or path
        The prediction, on the scale ``se`` belongs to.
    se : array_like or path
        Its SE, on the same grid.
    level : float, optional
        One-sided confidence in ``[0.5, 1)``. The bound is the ``1 - level``
        quantile: 0.8 gives the 20th percentile. Higher is more cautious.
    scale : {"response", "link"}, optional
    transform : callable, optional
        Non-decreasing function applied to the prediction and the bound (e.g. a
        calibration). Default: identity on the response scale, logistic on the
        link scale.

    Returns
    -------
    SuitabilityLower
        ``estimate`` and ``lower`` arrays, and ``level``.
    """
    if scale not in ("response", "link"):
        raise ValueError('`scale` must be "response" or "link"')
    mu, tr_mu, crs_mu = _as_grid(suitability)
    s, tr_se, _ = _as_grid(se)
    if mu.shape != s.shape or (
        tr_mu is not None and tr_se is not None and tr_mu != tr_se
    ):
        raise ValueError("`suitability` and `se` must be on the same grid")
    if (
        isinstance(level, bool)
        or not isinstance(level, (int, float, np.integer, np.floating))
        or not np.isfinite(level)
        or level < 0.5
        or level >= 1
    ):
        raise ValueError("`level` must be a single number in [0.5, 1)")
    if transform is None:
        transform = expit if scale == "link" else (lambda p: p)
    if not callable(transform):
        raise TypeError("`transform` must be a function")

    _se_guard(mu, s, level, scale, transform)

    if scale == "response":
        lo = _beta_lower(mu, s, 1 - level)
    else:
        lo = mu - stats.norm.ppf(level) * s
    lo = np.where(np.isnan(s), np.nan, lo)

    def _apply(a):
        out = np.full(a.shape, np.nan)
        ok = ~np.isnan(a)
        out[ok] = np.asarray(transform(a[ok]), dtype=float)
        return out

    return SuitabilityLower(
        estimate=_apply(mu),
        lower=_apply(lo),
        level=float(level),
        transform=tr_mu,
        crs=crs_mu,
    )


def lower_term(lower, suitability, transform, patches, tol=1e-4, n=10_000):
    """Per-unit P from a :func:`suitability_lower` result.

    First checks that ``lower.estimate`` reproduces ``suitability`` (same
    grid; within ``tol`` in at least 99% of up to ``n`` regularly sampled
    cells). A mismatch usually means a calibrated surface was paired with an
    uncalibrated SE, or the two came from different models. Then takes the
    mean of the ``lower`` cells over each unit (cells whose centre falls in
    it, R's ``terra::extract(fun = mean)``), or the cell value for point
    units.

    Parameters
    ----------
    lower : SuitabilityLower
    suitability : array_like
        The surface the ranking uses (the template for Dg/Dr).
    transform : affine.Affine
        Georeferencing of ``suitability`` (and ``lower``).
    patches : geopandas.GeoDataFrame
        Units, in the CRS of the grid.
    tol, n : optional
        Agreement tolerance and sample size.

    Returns
    -------
    LowerTerm
        ``p`` (one value per unit, NaN where a unit covers no cell centre) and
        ``level``. Pass it to :func:`lsed.rank.rank_calculate` as ``lower=``.
    """
    from .raster import sample, zonal_mean

    if not isinstance(lower, SuitabilityLower):
        raise TypeError("`lower` must be the result of suitability_lower()")
    suit = np.asarray(suitability, dtype=float)
    if lower.estimate.shape != suit.shape or (
        lower.transform is not None and lower.transform != transform
    ):
        raise ValueError("`lower` and `suitability` must be on the same grid")
    a, b = _regular_sample([suit, lower.estimate], n)
    ok = ~np.isnan(a) & ~np.isnan(b)
    if not ok.any():
        raise ValueError("`lower` and `suitability` share no non-missing cells")
    d = np.abs(a[ok] - b[ok])
    if np.mean(d > tol) > 0.01:
        raise ValueError(
            "the 'estimate' layer of `lower` does not reproduce `suitability` "
            f"(median |difference| {np.median(d):.3g}; "
            f"{100 * np.mean(d > tol):.1f}% of sampled cells differ by more "
            f"than {tol:g}). Was suitability_lower() given a calibrated surface "
            "without its `transform`, or a surface from a different model?"
        )
    geom = patches.geometry
    if (geom.geom_type == "Point").all():
        p = sample(lower.lower, transform, np.column_stack([geom.x, geom.y]))
    else:
        p = zonal_mean(lower.lower, transform, geom)
    return LowerTerm(p=p, level=lower.level)
