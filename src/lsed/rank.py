"""Combine the RankIndex terms into a patch priority score.

A Python mirror of ``fn_rank.R`` (:func:`rank_index`) and the orchestration
half of ``fn_calculate.R`` (:func:`rank_calculate`).

:func:`rank_index` is the pure combiner. :func:`rank_calculate` assembles the
operational terms end-to-end: it computes accessibility (A) and complementarity
(C) from a road/trail network (via :mod:`lsed.network`), reads the patch
suitability term (P) from a column or a lower confidence bound
(:mod:`lsed.lower`), and accepts the raster-derived terms (Dg, Dr, S) as
precomputed per-patch vectors (:func:`lsed.raster.raster_terms`,
:func:`lsed.survey.survey_term`). Already-surveyed units can be taken out of
the ranking (:func:`survey_status`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .network import accessibility, build_network, complementarity, osm_speeds
from .patches import cluster_patches

__all__ = ["rank_index", "rank_calculate", "survey_status", "survey_presences"]


def _surveyed_flag(surveyed, occ_col, crs=None):
    """Drop NA flags, coerce the flag to bool, and move to ``crs``.

    Returns ``(points, flag)``.
    """
    if occ_col not in surveyed:
        raise ValueError(f"`surveyed` needs a presence flag column named '{occ_col}'")
    raw = pd.Series(surveyed[occ_col]).reset_index(drop=True)
    keep = ~raw.isna().to_numpy()
    pts = surveyed.iloc[np.where(keep)[0]]
    flag = raw[keep].astype(bool).to_numpy()
    if crs is not None and pts.crs is not None and pts.crs != crs:
        pts = pts.to_crs(crs)
    return pts, flag


def survey_presences(surveyed, occ_col="occ", crs=None):
    """The presence points of ``surveyed`` (the Dg/Dr sources), in ``crs``."""
    pts, flag = _surveyed_flag(surveyed, occ_col, crs)
    return pts.iloc[np.where(flag)[0]]


def survey_status(patches, surveyed, occ_col="occ"):
    """Mark units as ``"present"``, ``"absent"`` or ``"candidate"``.

    A unit any surveyed presence intersects is ``"present"``; else one any
    confirmed absence intersects is ``"absent"``; else ``"candidate"``. Points
    with a missing flag are ignored, and ``surveyed`` is moved to the CRS of
    ``patches``.

    Parameters
    ----------
    patches : geopandas.GeoDataFrame
        Units (polygons or points).
    surveyed : geopandas.GeoDataFrame
        Ground-truthed points with a logical (or 0/1) flag column ``occ_col``
        (True = presence, False = confirmed absence).
    occ_col : str, optional
        Name of the flag column (default ``"occ"``).

    Returns
    -------
    numpy.ndarray of str
        One status per unit, in ``patches`` order.
    """
    pts, flag = _surveyed_flag(surveyed, occ_col, patches.crs)

    def hit(sub):
        out = np.zeros(len(patches), dtype=bool)
        if len(sub):
            idx, _ = sub.sindex.query(patches.geometry, predicate="intersects")
            out[np.unique(idx)] = True
        return out

    is_pres = hit(pts.iloc[np.where(flag)[0]])
    is_abs = hit(pts.iloc[np.where(~flag)[0]])
    return np.where(is_pres, "present", np.where(is_abs, "absent", "candidate"))


def _rescale_to(x, ref):
    """Min-max rescale ``x`` against the range of ``ref``, clamped to [0, 1]
    (a constant or all-NaN reference -> 0, as in :func:`_rescale01`)."""
    x = np.asarray(x, dtype=float)
    ref = np.asarray(ref, dtype=float)
    fin = ref[np.isfinite(ref)]
    if fin.size == 0 or fin.max() <= fin.min():
        return x * 0.0
    lo, hi = fin.min(), fin.max()
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _ac_block(net_lines, patches_sub, origin_xy, areas_sub, speeds,
              offtrail_speed, offtrail_penalty, target_area, cap_q, invert):
    """Accessibility + complementarity for one patch subset on one sub-network."""
    net = build_network(net_lines, speeds=speeds)
    ab = accessibility(
        net, patches_sub, origins_xy=origin_xy,
        offtrail_speed=offtrail_speed, offtrail_penalty=offtrail_penalty, invert=invert,
    )
    comp = complementarity(
        ab["net"], areas=areas_sub, target_area=target_area, cap_q=cap_q, invert=invert
    )
    return ab["access_hr"], comp["assemble_hr"]


def _rescale01(x):
    """Min-max to [0, 1] over finite values; constant -> 0, all-NaN -> NaN."""
    x = np.asarray(x, dtype=float)
    fin = x[np.isfinite(x)]
    if fin.size == 0:
        return x * 0.0  # all-NaN stays NaN
    lo, hi = fin.min(), fin.max()
    return (x - lo) / (hi - lo) if hi > lo else x * 0.0


def rank_index(terms, weights=None, rescale=True):
    """Combine named per-patch term vectors into a priority index and rank.

    Assembles ``Rank(x) = sum_k w_k T_k(x) / sum_k w_k`` from whichever terms are
    given. The terms ``T_k`` can be ``P``, ``Dg``, ``Dr``, ``S``, ``A`` and ``C``,
    and the weights ``w_k`` default to 1. Each term is min-max rescaled to
    ``[0, 1]`` (unless ``rescale=False``), then combined as a per-patch weighted
    mean over the terms present. The index therefore stays in ``[0, 1]`` however
    many terms are supplied. A patch missing a term is scored on its remaining
    terms, and a patch missing every term is NaN.

    Parameters
    ----------
    terms : dict of str -> array_like
        Named per-patch term vectors (e.g. ``{"Dg": ..., "A": ...}``), all equal
        length, patches in the same order.
    weights : dict of str -> float, optional
        Per-term multipliers. Names must be among ``terms`` (unlisted terms get
        1). All equal by default.
    rescale : bool, optional
        Min-max each term first (default True).

    Returns
    -------
    pandas.DataFrame
        One column per (rescaled) term, an ``index`` column (the weighted-mean
        priority on ``[0, 1]``) and an integer ``rank`` (1 = highest). Ties take
        the min rank, and a NaN index keeps a NaN rank. ``df.attrs["weights"]`` holds
        the weights used.
    """
    terms = dict(terms)
    if not terms:
        raise ValueError("supply at least one named term vector (e.g. Dg=..., A=...)")
    lengths = {len(np.asarray(v)) for v in terms.values()}
    if len(lengths) != 1:
        raise ValueError("all terms must have the same length (one value per patch)")

    nm = list(terms)
    M = np.column_stack([np.asarray(terms[k], dtype=float) for k in nm])
    if rescale:
        M = np.column_stack([_rescale01(M[:, c]) for c in range(M.shape[1])])

    w = np.ones(len(nm))
    if weights is not None:
        bad = set(weights) - set(nm)
        if bad:
            raise ValueError(f"weights for terms not supplied: {', '.join(sorted(bad))}")
        for i, k in enumerate(nm):
            if k in weights:
                w[i] = float(weights[k])

    # weighted mean over the terms present per patch (renormalise where NaN)
    W = np.broadcast_to(w, M.shape).copy()
    W[np.isnan(M)] = np.nan
    den = np.nansum(W, axis=1)
    with np.errstate(invalid="ignore"):
        index = np.nansum(W * M, axis=1) / den
    index[den == 0] = np.nan

    out = pd.DataFrame(M, columns=nm)
    out["index"] = index
    # rank(-index, ties="min", na_last="keep"): 1 = highest index
    out["rank"] = pd.Series(-index).rank(method="min").astype("Int64")
    out.attrs["weights"] = dict(zip(nm, w))
    return out


def rank_calculate(
    patches,
    network=None,
    origin_xy=None,
    *,
    extra_terms=None,
    areas=None,
    area_col="acres",
    prob_col="prob_mean",
    weights=None,
    target_area=50.0,
    cap_q=0.95,
    speeds=None,
    offtrail_speed=5.0,
    offtrail_penalty=0.5,
    invert=True,
    cluster_eps_km=None,
    cluster_buffer_m=1500.0,
    surveyed=None,
    occ_col="occ",
    lower=None,
):
    """Score patches from the operational terms, mirroring R's ``rank_calculate``.

    Terms are included only when their inputs are present, so the ranking
    degrades gracefully. Accessibility (A) and complementarity (C) are computed
    from ``network`` + ``origin_xy``. The patch suitability term (P) is read from
    ``prob_col``. The raster-derived terms (Dg, Dr, S) are taken from
    ``extra_terms``. Compute them with :func:`lsed.raster.raster_terms` and
    :func:`lsed.survey.survey_term`.

    **Surveyed units.** Give ``surveyed``, ground-truthed points with a
    logical flag column ``occ_col`` (True = presence, False = confirmed
    absence), to take already-visited units out of the competition. Each unit
    is marked by :func:`survey_status`. Surveyed units then contribute no area
    to C (they stay in the routing graph) and are left out of
    :func:`rank_index`, so rescaling and ranking are over the remaining
    candidates and ``rank`` runs 1..N without gaps. Their ``index`` and
    ``rank`` are missing, and their term columns are rescaled against the
    candidates' range (clamped to [0, 1]). If every unit is surveyed, a warning
    is given and every term, ``index`` and ``rank`` is missing. The presences
    are also the Dg/Dr sources: pass the same ``surveyed`` to
    :func:`lsed.raster.raster_terms`.

    **Uncertainty in P.** Give ``lower``, the :class:`lsed.lower.LowerTerm`
    from :func:`lsed.lower.lower_term`, to enter P as the unit-mean lower
    confidence bound on suitability. It replaces ``prob_col`` and keeps P's
    weight. Dg and Dr still use the suitability itself.

    Parameters
    ----------
    patches : geopandas.GeoDataFrame
        Units to score (points or polygons), CRS in metres.
    network : geopandas.GeoDataFrame, optional
        Road/trail lines for A/C (see :func:`lsed.network.build_network`).
    origin_xy : array_like, optional
        Trip origin(s) ``(x, y)`` for A. Passed through to accessibility.
    extra_terms : dict of str -> array_like, optional
        Precomputed per-patch terms (e.g. ``{"Dg": ..., "Dr": ..., "S": ...}``),
        one value per patch in ``patches`` order.
    areas : array_like, optional
        Patch areas (acres) for C. Defaults to ``patches[area_col]``.
    area_col, prob_col : str, optional
        Column names for the area (C) and suitability (P) terms.
    weights : dict, optional
        Per-term multipliers for :func:`rank_index`.
    target_area, cap_q : float, optional
        Complementarity parameters.
    speeds : dict, optional
        Per-``highway`` speed lookup (default :data:`lsed.network.osm_speeds`).
    offtrail_speed, offtrail_penalty : float, optional
        Accessibility off-trail hop parameters.
    invert : bool, optional
        Passed to the A/C term functions.
    surveyed : geopandas.GeoDataFrame, optional
        Ground-truthed points (see above). ``None`` (default) ranks every unit
        and adds no ``status`` column.
    occ_col : str, optional
        Name of the logical (or 0/1) presence flag in ``surveyed`` (default
        ``"occ"``). Points with a missing flag are ignored.
    lower : lsed.lower.LowerTerm, optional
        Per-unit lower bound for P (see above). ``None`` (default) uses
        ``prob_col``.

    Returns
    -------
    geopandas.GeoDataFrame
        ``patches`` with the rescaled term columns, ``index`` and ``rank``
        appended. ``attrs["weights"]`` holds the term weights used. With
        ``lower``, a ``prob_lower`` column (the unit-mean bound, before
        rescaling) follows the original columns and ``attrs["P_level"]`` holds
        the bound's level. With ``surveyed``, a ``status`` column
        (``"present"``, ``"absent"``, ``"candidate"``) comes next, and surveyed
        units have a missing ``index`` and ``rank``.
    """
    speeds = osm_speeds if speeds is None else speeds
    terms: dict[str, np.ndarray] = {}
    n = len(patches)

    status = None
    if surveyed is not None:
        status = survey_status(patches, surveyed, occ_col)
    cand = np.ones(n, dtype=bool) if status is None else status == "candidate"
    if not cand.any():
        warnings.warn("every unit is surveyed: nothing left to rank", stacklevel=2)

    if lower is not None:
        p_lower = np.asarray(lower.p, dtype=float)
        if len(p_lower) != n:
            raise ValueError("`lower` must have one value per patch")

    if extra_terms:
        for key, vec in extra_terms.items():
            vec = np.asarray(vec, dtype=float)
            if len(vec) != len(patches):
                raise ValueError(f"extra_terms['{key}'] must have one value per patch")
            terms[key] = vec

    # A, C over the network.
    if network is not None and origin_xy is not None:
        if areas is None:
            if area_col not in patches:
                raise ValueError(f"areas needed for C: pass areas= or a '{area_col}' column")
            areas = patches[area_col].to_numpy()
        # a surveyed unit is no new survey area to assemble a day around
        areas = np.where(cand, np.asarray(areas, dtype=float), 0.0)
        block_kw = dict(
            speeds=speeds, offtrail_speed=offtrail_speed,
            offtrail_penalty=offtrail_penalty, target_area=target_area,
            cap_q=cap_q, invert=invert,
        )
        acc_hr = np.full(n, np.nan)
        asm_hr = np.full(n, np.nan)
        if cluster_eps_km is None:
            acc_hr, asm_hr = _ac_block(network, patches, origin_xy, areas, **block_kw)
        else:
            # per-cluster: each cluster routes on all roads (the drive-in) plus
            # only the trails near its own bbox, so work scales with cluster size.
            from shapely.geometry import box as _box

            cl = cluster_patches(patches, eps_km=cluster_eps_km)
            roads = network[network["class"] == "road"]
            trails = network[network["class"] == "trail"]
            for gid in np.unique(cl):
                idx = np.where(cl == gid)[0]
                sub = patches.iloc[idx]
                bb = _box(*sub.total_bounds).buffer(cluster_buffer_m)
                local = trails[trails.intersects(bb)]
                net_lines = pd.concat([roads, local])
                a, c = _ac_block(
                    net_lines, sub, origin_xy, areas[idx], **block_kw
                )
                acc_hr[idx] = a
                asm_hr[idx] = c
        # Raw negative hours. rank_index rescales so low hours -> high priority.
        terms["A"] = -acc_hr
        terms["C"] = -asm_hr

    # P: model suitability of the patch itself, or its lower bound.
    if lower is not None:
        terms["P"] = p_lower
    elif prob_col is not None and prob_col in patches:
        terms["P"] = patches[prob_col].to_numpy(dtype=float)

    if not terms:
        raise ValueError("no terms available: supply a network+origin, extra_terms, or a prob_col")

    out = patches.copy()
    if lower is not None:
        out["prob_lower"] = p_lower
    if status is None:
        scored = rank_index(terms, weights=weights)
        full = scored
    else:
        out["status"] = status
        # Rank the candidates only, so the rescaling and the ranks are over
        # the real pool; surveyed units keep rescaled terms (against the
        # candidates' range) but have no index or rank.
        if cand.any():
            scored = rank_index(
                {k: v[cand] for k, v in terms.items()}, weights=weights
            )
        else:
            scored = rank_index(terms, weights=weights)  # for the columns/weights
        full = pd.DataFrame(
            {k: np.full(n, np.nan) for k in terms}
            | {"index": np.full(n, np.nan)}
        )
        full["rank"] = pd.array([pd.NA] * n, dtype="Int64")
        if cand.any():
            for col in scored.columns:
                full.loc[cand, col] = scored[col].array
            for k, v in terms.items():
                full.loc[~cand, k] = _rescale_to(v[~cand], v[cand])
    for col in full.columns:
        out[col] = full[col].array  # .array keeps the nullable Int64 rank
    out.attrs["weights"] = scored.attrs["weights"]
    if lower is not None:
        out.attrs["P_level"] = lower.level
    return out
