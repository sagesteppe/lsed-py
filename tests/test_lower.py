import warnings

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from scipy import stats
from scipy.special import expit, logit
from shapely.geometry import Point, box

from lsed import (
    LowerTerm,
    clamp,
    lower_term,
    rank_calculate,
    suitability_lower,
    write_grid,
    zonal_mean,
)
from lsed.lower import _beta_lower

CRS = "EPSG:32613"
TRANSFORM = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)  # 10 x 10 unit cells
MU = np.linspace(0.02, 0.9, 100).reshape(10, 10)
SE = np.full((10, 10), 0.05)


def platt(p):
    return expit(-0.05 + 0.69 * logit(clamp(p)))


def test_beta_lower_matches_ppf_and_handles_edges():
    mu = np.array([0.2, 0.5, 0.3, 0.3, 0.001, 0.95, np.nan])
    sd = np.array([0.05, 0.1, 0, np.nan, 0.05, 0.5, 0.1])
    lo = _beta_lower(mu, sd, 0.2)
    nu = mu[:2] * (1 - mu[:2]) / sd[:2] ** 2 - 1
    assert np.allclose(lo[:2], stats.beta.ppf(0.2, mu[:2] * nu, (1 - mu[:2]) * nu))
    assert lo[2] == 0.3  # SE 0 -> mean
    assert lo[3] == 0.3  # NaN SE left as mean here (caller sets NaN)
    assert lo[4] == 0 and lo[5] == 1  # Bernoulli limit
    assert np.isnan(lo[6])


def test_response_bound_is_beta_quantile_and_falls_with_level():
    lo8 = suitability_lower(MU, SE, level=0.8)
    assert np.allclose(lo8.estimate, MU)
    assert lo8.level == 0.8
    nu = MU * (1 - MU) / 0.05**2 - 1
    ref = stats.beta.ppf(0.2, MU * nu, (1 - MU) * nu)
    assert np.allclose(lo8.lower, ref)
    lo95 = suitability_lower(MU, SE, level=0.95)
    assert np.all(lo95.lower <= lo8.lower) and np.all(lo8.lower <= MU)


def test_se_zero_gives_prediction_and_nan_se_gives_nan():
    se = SE.copy()
    se[0, 0] = 0
    se[0, 1] = np.nan
    lo = suitability_lower(MU, se)
    assert lo.lower[0, 0] == MU[0, 0]
    assert np.isnan(lo.lower[0, 1])


def test_transform_applied_to_both_layers_after_bound():
    raw = suitability_lower(MU, SE, level=0.8)
    cal = suitability_lower(MU, SE, level=0.8, transform=platt)
    assert np.allclose(cal.estimate, platt(raw.estimate))
    assert np.allclose(cal.lower, platt(raw.lower))


def test_link_scale_is_normal_bound_through_inverse_link():
    eta = logit(MU)
    se = np.full_like(eta, 0.4)
    lo = suitability_lower(eta, se, level=0.9, scale="link")
    assert np.allclose(lo.estimate, MU)
    assert np.allclose(lo.lower, expit(eta - stats.norm.ppf(0.9) * se))


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(suitability=MU * 100), r"outside \[0, 1\]"),
        (dict(se=SE * 20), "exceeds 0.5"),
        (dict(se=-SE), "negative"),
        (dict(transform=lambda p: 1 - p), "non-decreasing"),
        (dict(transform=lambda p: p * 2), "map into"),
        (dict(transform=lambda p: p[:1]), "one finite value per input"),
        (dict(level=0.3), "level"),
        (dict(level=1), "level"),
        (dict(level="0.8"), "level"),
        (dict(se=np.full((5, 5), 0.05)), "same grid"),
        (dict(suitability=np.full((10, 10), np.nan)), "share no non-missing"),
        (dict(suitability=np.stack([MU, MU])), "single layer"),
    ],
)
def test_impossible_inputs_are_errors(kw, match):
    args = dict(suitability=MU, se=SE) | kw
    with pytest.raises(ValueError, match=match):
        suitability_lower(**args)


def test_non_function_transform_is_error():
    with pytest.raises(TypeError, match="a function"):
        suitability_lower(MU, SE, transform="platt")


def test_large_se_warns_and_zero_prediction_warns():
    with pytest.warns(UserWarning, match="another scale"):
        suitability_lower(MU, np.full_like(MU, 0.3))
    mu0 = MU.copy()
    mu0.flat[:5] = 0
    with pytest.warns(UserWarning, match="different model"):
        suitability_lower(mu0, SE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        suitability_lower(MU, SE)  # well-behaved inputs are silent


def test_paths_are_read(tmp_path):
    f_mu, f_se = tmp_path / "mu.tif", tmp_path / "se.tif"
    write_grid(f_mu, MU, TRANSFORM, CRS)
    write_grid(f_se, SE, TRANSFORM, CRS)
    lo = suitability_lower(f_mu, f_se)
    assert lo.transform == TRANSFORM
    assert np.allclose(lo.lower, suitability_lower(MU, SE).lower, atol=1e-6)


def test_checks_sample_large_grids_and_still_catch_bad_se():
    mu = np.tile(np.linspace(0.1, 0.9, 300), (400, 1))
    assert mu.size > 1e5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo = suitability_lower(mu, np.full_like(mu, 0.05))
    assert lo.lower.shape == mu.shape
    with pytest.warns(UserWarning, match="another scale"):
        suitability_lower(mu, np.full_like(mu, 0.45))


# --- zonal_mean / lower_term -------------------------------------------------


def test_zonal_mean_uses_cell_centres():
    grid = np.arange(100, dtype=float).reshape(10, 10)
    # box over cols 0-1, rows 0-1 (y 8..10): cells 0, 1, 10, 11
    a = box(0, 8, 2, 10)
    # tiny box covering no cell centre
    b = box(0.1, 9.6, 0.2, 9.7)
    # overlapping box covering cells 1, 11
    c = box(1, 8, 2, 10)
    out = zonal_mean(grid, TRANSFORM, [a, b, c])
    assert out[0] == pytest.approx(np.mean([0, 1, 10, 11]))
    assert np.isnan(out[1])
    assert out[2] == pytest.approx(6.0)


def test_lower_term_means_polygons_and_samples_points():
    lo = suitability_lower(MU, SE, level=0.8)
    polys = gpd.GeoDataFrame(geometry=[box(0, 8, 2, 10), box(5, 0, 10, 5)], crs=CRS)
    lt = lower_term(lo, MU, TRANSFORM, polys)
    assert isinstance(lt, LowerTerm) and lt.level == 0.8
    assert lt.p[0] == pytest.approx(lo.lower[:2, :2].mean())
    assert lt.p[1] == pytest.approx(lo.lower[5:, 5:].mean())
    pts = gpd.GeoDataFrame(geometry=[Point(0.5, 9.5), Point(9.5, 0.5)], crs=CRS)
    lp = lower_term(lo, MU, TRANSFORM, pts)
    assert np.allclose(lp.p, [lo.lower[0, 0], lo.lower[9, 9]])


def test_lower_term_rejects_mismatched_estimate():
    lo = suitability_lower(MU, SE, transform=platt)
    polys = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs=CRS)
    with pytest.raises(ValueError, match="does not reproduce"):
        lower_term(lo, MU, TRANSFORM, polys)  # calibrated vs raw surface
    with pytest.raises(ValueError, match="same grid"):
        lower_term(suitability_lower(MU, SE), MU[:5, :5], TRANSFORM, polys)
    with pytest.raises(TypeError):
        lower_term(lo.lower, MU, TRANSFORM, polys)


def test_lower_term_check_samples_large_grids():
    mu = np.tile(np.linspace(0.1, 0.9, 300), (400, 1))
    lo = suitability_lower(mu, np.full_like(mu, 0.05))
    tr = Affine(1.0, 0, 0, 0, -1.0, 400.0)
    polys = gpd.GeoDataFrame(geometry=[box(0, 0, 50, 50)], crs=CRS)
    assert np.isfinite(lower_term(lo, mu, tr, polys).p[0])
    with pytest.raises(ValueError, match="does not reproduce"):
        lower_term(lo, mu * 0.9, tr, polys)


def test_rank_calculate_uses_lower_for_p():
    lo = suitability_lower(MU, SE, level=0.8)
    polys = gpd.GeoDataFrame(
        {"prob_mean": [0.9, 0.1], "geometry": [box(0, 8, 2, 10), box(5, 0, 10, 5)]},
        crs=CRS,
    )
    lt = lower_term(lo, MU, TRANSFORM, polys)
    out = rank_calculate(polys, lower=lt, extra_terms={"Dg": [1.0, 0.0]})
    assert np.allclose(out["prob_lower"], lt.p)
    assert out.attrs["P_level"] == 0.8
    # P from the bound, not prob_mean: unit 1 has the higher bound
    assert out.loc[1, "P"] == 1.0 and out.loc[0, "P"] == 0.0
    assert list(out.columns[:3]) == ["prob_mean", "geometry", "prob_lower"]
    plain = rank_calculate(polys)
    assert "prob_lower" not in plain and "P_level" not in plain.attrs
