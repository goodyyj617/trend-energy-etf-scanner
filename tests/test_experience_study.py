import numpy as np
import pandas as pd
import pytest

from lab import experience_study as ex
from lab import opportunity_study as op


@pytest.fixture(scope="module")
def world():
    m = op.dry_market(names=40, sessions=900)
    x, _, _ = op.every_day(m, lambda _: None)
    book = pd.concat([op.all_rises(m, k).assign(drop=k) for k in (.2, .1, .3)], ignore_index=True)
    return m, ex.rows(m, lambda _: None), x, book


def test_a_close_exactly_on_a_level_counts_on_the_same_day_as_in_c16():
    r, T = np.random.default_rng(3), 400
    for k in (.1 - 1e-6, .3 - 1e-6, -.1 + 1e-6):                                  # the first close is on the line, to the last digit
        o = r.uniform(5, 90, T).astype("float32")
        c = (o.astype(float) * (1 + k)).astype("float32")
        base = np.arange(70, T - 2)
        a, b = ex.follow(o, c, np.ones(T), np.full(T, .02), base), op.scan(o, c, c, c, base)
        assert all((a[x] == b[y]).all() for x, y in (("up0.1", "close_up0.1"), ("up0.3", "close_up0.3"), ("dn0.1", "close_dn0.1"), ("visits", "visits0.1")))


def path(*steps):
    """Buying days of one made-up name: the entry is 100 at the open of session 1, then the closes given, the last one repeated."""
    c = np.r_[np.full(80, 100.0), steps, np.full(260, steps[-1])]
    d = ex.follow(np.full(len(c), 100.0), c, np.full(len(c), 1e6), np.full(len(c), .02), np.array([79]))
    d = pd.DataFrame(d).assign(room=250, t=79, col=0, fifth=1, year=2000)
    return d, {k for k, v in ex.kinds(d).items() if v.iloc[0]}


def test_the_rows_agree_with_the_stored_ones_of_c16(world):
    _, d, x, _ = world
    assert not any(ex.compare(d, x).values())
    x = dict(x) | {"close_max60": x["close_max60"] + .01}
    assert ex.compare(d, x)["max60"] == len(d)


def test_what_happened_gets_the_right_name():
    assert path(95, 90, 70)[1] == {"지속 하락", "급락 뒤 미회복"}
    assert path(105, 112, 95, 84)[1] == {"거짓 상승"}
    assert path(103, 96, 104)[1] == {"장기 정체"}
    assert path(90, 78, 85, 101)[1] == {"급락 뒤 회복"}
    assert path(110, 125, 110, 99)[1] == {"상승 뒤 반납"}
    assert path(111, 105, 112, 104, 111, 102)[1] == {"장기 정체", "반복 헛신호"}
    assert path(110, 125, 140)[1] == {"크게 오르고 유지"}


def test_the_parts_of_a_path():
    d = path(98, 104, 101, 121, 90, 95)[0].iloc[0]
    assert d["max20_day"] == 4 and d["up0.2"] == 4 and d["dn0.1"] == 5
    assert d["max20"] == pytest.approx(.21) and d["first_low20"] == pytest.approx(-.02) and d["dip20"] == pytest.approx(101 / 104 - 1)
    assert d["big20"] == pytest.approx(np.log(121 / 101) / np.log(1.21))
    assert d["low_after_up0.1"] == pytest.approx(-.10) and d["back20"] == pytest.approx(95 / 90 - 1)


def test_bands_hold_every_day_once(world):
    _, d, _, _ = world
    assert list(ex.band(np.array([-.2, 0, .01, .05, .0999, .1, .3, .5, 3]))) == [0, 0, 1, 2, 2, 3, 5, 6, 6]
    t = ex.table_bands(d).query("look == '전체'")
    assert all(g["share"].sum() == pytest.approx(1) and g["n"].sum() == (d["room"] >= m).sum() for m, g in t.groupby("window"))


def test_days_of_one_name_are_counted_apart():
    d = pd.DataFrame({"col": [0, 0, 0, 0, 1], "t": [1, 5, 11, 12, 3]})
    assert ex.spaced(d, np.ones(5, bool), 10) == 3


def test_twins_share_the_day_the_volatility_and_the_start(world):
    _, d, _, _ = world
    _, good, bad = ex.early(d)["처음에 밀림"]
    p = ex.twins(d, good.to_numpy(), bad.to_numpy())
    a, b = d.iloc[p["i"]].reset_index(drop=True), d.iloc[p["j"]].reset_index(drop=True)
    assert len(p) and (a["t"] == b["t"]).all() and (a["fifth"] == b["fifth"]).all() and (a["col"] != b["col"]).all()
    assert (a["end20"] - b["end20"]).abs().max() <= .03 + 1e-6 and (a["late_max"] >= .2 - 1e-5).all() and (b["late_max"] < 0).all()


def test_nothing_before_a_day_looks_ahead(world):
    m, _, _, _ = world
    c, v = m.close[:, 1], m.volume[:, 1]
    a, b = ex.before(c, v), ex.before(c[:600], v[:600])
    assert all(np.allclose(a[k][:600], b[k], equal_nan=True) for k in a)


def test_a_gain_outside_the_list_of_rises_is_seen(world):
    _, d, _, book = world
    t = ex.table_ledger(d, book)
    r = book[(book["drop"] == .2)]
    x = t[(t["window"] == 20) & (t["band"] == "50% 이상")].iloc[0]
    at = d[(d["room"] >= 20) & (d["max20"] >= .5)]
    inside = [((r["col"] == q.col) & (r["low"] <= q.t) & (q.t < r["top"])).any() for q in at.itertuples()]
    assert x["outside_0.2"] == pytest.approx(1 - np.mean(inside))


def test_no_case_is_drawn_twice(world):
    _, d, _, _ = world
    s = ex.cases(d, {0, 1}, per=1, pairs=4)
    names = [int(d["col"].iloc[i]) for _, x in s for i in x]
    assert len(names) == len(set(names)) and not {0, 1} & set(names)


def test_the_figures_come_from_the_tables_only(world, tmp_path):
    pytest.importorskip("matplotlib")
    from lab import experience_figures as ef
    m, d, _, book = world
    op.save(tmp_path, ex.tables(m, d, book, lambda _: None))
    op.save(tmp_path, {"kinds": ex.table_kinds(d)[0]}, "ref2_")
    if len(pd.read_csv(tmp_path / "filter_rises.csv")) == 3:
        ef.write_figures(tmp_path, tmp_path / "f", "가상 가격")
        assert sorted(p.stem for p in (tmp_path / "f").glob("*.png")) == ["1_kept", "2_meaning", "3_missed", "4_kinds", "5_early"]
