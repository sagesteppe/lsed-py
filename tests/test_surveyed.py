import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from affine import Affine
from shapely.geometry import LineString, Point, box

from lsed import rank_calculate, raster_terms, survey_status
from lsed.rank import _rescale_to

CRS = "EPSG:32613"


def _units():
    # four 10 x 10 squares in a row
    return gpd.GeoDataFrame(
        {
            "acres": [10.0, 20.0, 30.0, 40.0],
            "prob_mean": [0.1, 0.4, 0.7, 0.9],
            "geometry": [box(10 * i, 0, 10 * i + 10, 10) for i in range(4)],
        },
        crs=CRS,
    )


def _surveyed(flags=(True, False), xs=(5, 15), col="occ"):
    return gpd.GeoDataFrame(
        {col: list(flags), "geometry": [Point(x, 5) for x in xs]}, crs=CRS
    )


def test_status_flags_units():
    st = survey_status(_units(), _surveyed())
    assert list(st) == ["present", "absent", "candidate", "candidate"]
    # a presence beats an absence in the same unit
    both = _surveyed(flags=(True, False), xs=(5, 6))
    assert survey_status(_units(), both)[0] == "present"


def test_surveyed_units_are_excluded_from_ranking():
    u = _units()
    dg = [4.0, 3.0, 2.0, 1.0]
    out = rank_calculate(u, extra_terms={"Dg": dg}, prob_col=None, surveyed=_surveyed())
    assert out["rank"].dtype == "Int64"
    assert list(out["status"]) == ["present", "absent", "candidate", "candidate"]
    assert out["index"].iloc[:2].isna().all()
    assert out["rank"].iloc[:2].isna().all()
    assert list(out["rank"].iloc[2:]) == [1, 2]  # 1..N without gaps
    # status sits after the original columns, before the terms
    assert list(out.columns[:4]) == ["acres", "prob_mean", "geometry", "status"]
    assert out.attrs["weights"] == {"Dg": 1.0}


def test_no_surveyed_leaves_output_unchanged():
    u = _units()
    out = rank_calculate(u, extra_terms={"Dg": [1.0, 2.0, 3.0, 4.0]})
    assert "status" not in out


def test_candidates_rank_as_if_surveyed_were_absent():
    u = _units()
    dg = np.array([4.0, 3.0, 2.0, 1.0, 5.0, 0.5])
    u6 = pd.concat(
        [u, u.iloc[:2].assign(geometry=[box(50, 0, 60, 10), box(60, 0, 70, 10)])],
        ignore_index=True,
    )
    u6 = gpd.GeoDataFrame(u6, crs=CRS)
    out = rank_calculate(u6, extra_terms={"Dg": dg}, surveyed=_surveyed())
    cand = (out["status"] == "candidate").to_numpy()
    ref = rank_calculate(
        gpd.GeoDataFrame(u6[cand].reset_index(drop=True), crs=CRS),
        extra_terms={"Dg": dg[cand]},
    )
    assert np.allclose(out.loc[cand, "index"], ref["index"])
    assert list(out.loc[cand, "rank"]) == list(ref["rank"])


def test_surveyed_terms_rescaled_against_candidates():
    out = rank_calculate(
        _units(), extra_terms={"Dg": [10.0, -5.0, 1.0, 3.0]}, prob_col=None,
        surveyed=_surveyed(),
    )
    # candidates range 1..3: 10 clamps to 1, -5 clamps to 0
    assert list(out["Dg"]) == [1.0, 0.0, 0.0, 1.0]


def test_rescale_to_clamps_and_constant_ref_is_zero():
    assert list(_rescale_to([0, 5, 15], [0, 10])) == [0.0, 0.5, 1.0]
    assert list(_rescale_to([1, 2], [3, 3])) == [0.0, 0.0]
    assert np.isnan(_rescale_to([np.nan], [0, 1])[0])


def test_occ_col_01_flags_and_na_ignored():
    s = gpd.GeoDataFrame(
        {"seen": [1, 0, None], "geometry": [Point(5, 5), Point(15, 5), Point(25, 5)]},
        crs=CRS,
    )
    st = survey_status(_units(), s, occ_col="seen")
    assert list(st) == ["present", "absent", "candidate", "candidate"]
    with pytest.raises(ValueError, match="flag column named 'occ'"):
        survey_status(_units(), s)


def test_surveyed_in_another_crs_is_transformed():
    s = _surveyed().to_crs("EPSG:4326")
    assert list(survey_status(_units(), s)) == [
        "present", "absent", "candidate", "candidate",
    ]


def test_every_unit_surveyed_warns_and_all_na():
    s = _surveyed(flags=(True, False, False, True), xs=(5, 15, 25, 35))
    with pytest.warns(UserWarning, match="every unit is surveyed"):
        out = rank_calculate(_units(), extra_terms={"Dg": [1.0, 2, 3, 4]}, surveyed=s)
    assert out[["Dg", "P", "index"]].isna().all().all()
    assert out["rank"].isna().all()
    assert out.attrs["weights"] == {"Dg": 1.0, "P": 1.0}


def _network():
    return gpd.GeoDataFrame(
        {
            "class": ["road", "trail"],
            "highway": ["residential", "path"],
            "geometry": [LineString([(0, -5), (40, -5)]), LineString([(40, -5), (40, 20)])],
        },
        crs=CRS,
    )


def test_a_and_c_score_with_surveyed_and_surveyed_add_no_area(monkeypatch):
    import lsed.rank as rk

    seen = {}
    real = rk.complementarity

    def spy(net, areas=None, **kw):
        seen["areas"] = np.asarray(areas)
        return real(net, areas=areas, **kw)

    monkeypatch.setattr(rk, "complementarity", spy)
    out = rank_calculate(
        _units(), network=_network(), origin_xy=[(0, -5)], surveyed=_surveyed()
    )
    assert list(seen["areas"]) == [0.0, 0.0, 30.0, 40.0]
    assert out.loc[2:, ["A", "C"]].notna().all().all()
    assert out.loc[:1, "index"].isna().all()


def test_raster_terms_take_sources_from_surveyed():
    tr = Affine(1.0, 0, 0, 0, -1.0, 10.0)
    suit = np.full((10, 40), 0.5)
    u = _units()
    via_surveyed = raster_terms(u, suit, tr, surveyed=_surveyed(), agg=1)
    via_occ = raster_terms(u, suit, tr, occ=[Point(5, 5)], agg=1)
    assert np.allclose(via_surveyed["Dg"], via_occ["Dg"])
    # occ wins when both are given
    both = raster_terms(u, suit, tr, occ=[Point(35, 5)], surveyed=_surveyed(), agg=1)
    assert both["Dg"][3] > both["Dg"][0]
    with pytest.raises(ValueError, match="known populations"):
        raster_terms(u, suit, tr, surveyed=_surveyed(flags=(False, False)), agg=1)
