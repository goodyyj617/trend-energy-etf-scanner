"""lab/edge_study.py: the clock, the fills and the direct comparison, on prices whose answer is known."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm
from lab import edge_study as es


def walk(n=250, sessions=2200, seed=3, steps=150, night=0.25):
    """Driftless prices with a fine intraday path: high and low belong to the same path as open and close, and a level is
    passed in small steps (with coarse steps the fill at the level is too good, as it is in a fast market)."""
    rng = np.random.default_rng(seed)
    vol = rng.uniform(0.01, 0.04, n).astype("float32")
    o, h, l, c = (np.empty((sessions, n), "float32") for _ in range(4))
    last = np.full(n, 20.0)
    for t in range(sessions):
        gap = np.exp(rng.standard_normal(n) * vol * np.sqrt(night) - vol ** 2 * night / 2)
        s = vol * np.sqrt((1 - night) / steps)
        path = last * gap * np.exp(np.cumsum(rng.standard_normal((steps, n)) * s - s ** 2 / 2, axis=0))
        o[t], c[t] = last * gap, path[-1]
        h[t], l[t] = np.maximum(path.max(axis=0), o[t]), np.minimum(path.min(axis=0), o[t])
        last = path[-1]
    dates = pd.bdate_range("1993-06-01", periods=sessions)
    el = np.arange(sessions)[:, None] > 130
    el = np.broadcast_to(el, c.shape).copy()
    p = bm.Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), o, c, rng.lognormal(12, 0.4, c.shape).astype("float32"), el,
                  bm.top_lines(lambda a, b: c[:, a:b], el, n), 100 * np.exp(np.cumsum(rng.normal(0, 0.01, sessions))))
    return p, h, l


@pytest.fixture(scope="module")
def board():
    p, h, l = walk()
    return es.Board(p, h, l, *bm.volatility(p))


def test_clock_matches_a_direct_reading(board):
    b, p = board, board.p
    rng = np.random.default_rng(0)
    t, col = np.nonzero(b.live)
    for i in rng.integers(0, len(t), 50):
        a, j = t[i], col[i]
        for h in es.H:
            path = p.close[a + 1:a + 1 + h, j] / p.open[a + 1, j] - 1
            assert b.fwd[h][a, j] == pytest.approx(path[-1], abs=1e-5)
            assert b.up[h][a, j] == pytest.approx(path.max(), abs=1e-5)
            assert b.dn[h][a, j] == pytest.approx(path.min(), abs=1e-5)


def test_relative_return_is_zero_on_average(board):
    t, col = np.nonzero(board.live)
    for h in es.H:
        assert abs(np.nanmean(board.rel(h, t, col))) < 1e-6


def test_buying_a_touch_earns_nothing_without_drift(board):
    touch, _, room = es.table_touch(board, es.before(board))
    for _, r in touch[touch["n"] >= 500].iterrows():
        assert r["day_low"] - 0.0015 < 0 < r["day_high"] + 0.0015, r["level"]
    assert (room["share_touch"] > room["share_next"]).all()     # the next open always leaves less of a rise that is known to have happened


def test_what_was_visible_uses_no_later_price(board):
    p = board.p
    cut = 1500
    other = bm.Prices(p.dates, p.symbols, p.open.copy(), p.close.copy(), p.volume.copy(), p.eligible, p.line, p.spy)
    for m in (other.open, other.close, other.volume):
        m[cut + 1:] *= 3
    high, low = board.high.copy(), board.low.copy()
    high[cut + 1:] *= 3
    low[cut + 1:] *= 3
    b2 = es.Board(other, high, low, *bm.volatility(other))
    x, y = es.before(board), es.before(b2)
    for k in x:
        np.testing.assert_allclose(x[k][:cut + 1], y[k][:cut + 1], rtol=1e-4, err_msg=k)
    L, M = es.levels(board), es.levels(b2)
    for k in L:
        np.testing.assert_allclose(L[k][:cut + 2], M[k][:cut + 2], rtol=1e-4, err_msg=k)
    a, c = es.pullbacks(board), es.pullbacks(b2)
    early = lambda e: e[e["t"] <= cut - 61].reset_index(drop=True)
    assert len(early(a)) and early(a)[["state", "col", "t", "top"]].equals(early(c)[["state", "col", "t", "top"]])


def test_direct_comparison_finds_a_planted_difference_and_ignores_the_mix():
    rng = np.random.default_rng(5)
    n = 20_000
    cell = rng.integers(0, 10, n)
    one = rng.random(n) < 0.05 + 0.08 * cell                      # one-day rises are commoner in high cells
    y = 0.01 * cell - 0.02 * one + rng.normal(0, 0.1, n)          # and high cells do better: the raw difference is misleading
    block = rng.integers(0, 80, n)
    r = es.direct(y, one, cell, block)
    assert y[one].mean() - y[~one].mean() > 0
    assert r["difference"] == pytest.approx(-0.02, abs=0.006)
    assert r["low"] < -0.02 < r["high"] and r["high"] < 0


def test_share_of_the_largest_day(board):
    d = es.rises(board)
    c = board.c
    for name, n in (("5일", 5), ("60일", 60)):
        e = d[d["event"] == name].head(30)
        for r in e.itertuples():
            g = np.diff(np.log(c[r.t - n:r.t + 1, r.col].astype("float64")))
            assert r.share == pytest.approx(g.max() / g.sum(), rel=1e-3)
            assert r.rise >= es.BASE[name] - 1e-6
            assert g[len(g) - 1 - int(r.since)] == pytest.approx(g.max(), abs=1e-6)
    ex = es.table_exclusion(d)
    assert ((ex["removed"] >= 0) & (ex["removed"] <= 1)).all()


def test_pullback_events_are_what_they_say(board):
    e = es.pullbacks(board)
    c = board.c.astype("float64")
    assert {"조정", "돌아섬"} <= set(e["state"])
    for r in e.head(200).itertuples():
        assert c[r.low:r.top + 1, r.col].min() == pytest.approx(r.base) and r.high / r.base >= 1.3 - 1e-6
        assert c[r.seen, r.col] <= 0.9 * r.high * (1 + 1e-6)
        if r.state == "돌아섬":
            assert r.t > r.seen and c[r.t, r.col] > board.high[r.t - 5:r.t, r.col].max()


def test_the_stricter_baseline_is_the_mean_of_the_same_position(board):
    x = es.before(board)["high"]
    t, col = np.nonzero(board.live)
    pick = np.random.default_rng(2).integers(0, len(t), 5)
    got = es.beside(board, x, t[pick], col[pick])
    for i, k in enumerate(pick):
        day = np.flatnonzero(board.live[t[k]] & (board.fifth[t[k]] == board.fifth[t[k], col[k]]))
        part = es.thirds_in(x[t[k], day], np.zeros(len(day)))
        same = day[part == part[day == col[k]][0]]
        assert got[20][i] == pytest.approx(board.fwd[20][t[k], col[k]] - board.fwd[20][t[k], same].mean(dtype="float64"), abs=1e-6)


def test_pullback_share_is_the_largest_day_of_the_rise(board):
    d = es.pullback_events(board)
    for r in d.head(50).itertuples():
        g = np.diff(np.log(board.c[r.low:r.top + 1, r.col].astype("float64")))
        assert r.share == pytest.approx(g.max() / g.sum(), rel=1e-3) and r.length == len(g)
    kinds, direct = es.table_pullback_share(d)
    assert kinds["share"].sum() <= 1 + 1e-9 and len(direct)


def test_run_writes_only_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(es, "find_spec", lambda name: None)     # CI has no matplotlib; the tables must not need it
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    es.main(["--dry", "--out", str(tmp_path)])
    names = {f.name for f in (tmp_path / "public").glob("*.csv")}
    assert {"before.csv", "touch.csv", "trend.csv", "direct.csv", "exclusion.csv", "pullback.csv"} <= names
    assert not (tmp_path / "private").exists()
    for f in (tmp_path / "public").glob("*.csv"):
        assert "S00" not in f.read_text(encoding="utf-8")
    assert json.loads((tmp_path / "public" / "meta.json").read_text(encoding="utf-8"))["symbols"] == 160


def test_the_confirmation_reads_only_the_groups_it_is_given(board, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(es, "load_group", lambda panel, eligible, k: asked.append(k) or board.p)
    monkeypatch.setattr(es, "find_spec", lambda name: None)
    es.main(["--rehearse", "--panel", "x", "--eligible", "y", "--out", str(tmp_path)])
    assert asked == [0]
    q = pd.read_csv(tmp_path / "public" / "questions.csv")
    assert len(q) == 3 and (q["low"] < q["difference"]).all() and (q["difference"] < q["high"]).all()
    monkeypatch.setattr(es, "confirm", lambda p, e, o, groups: asked.append(list(groups)))
    es.main(["--confirm", "--panel", "x", "--eligible", "y", "--out", str(tmp_path)])
    assert asked[-1] == list(range(1, 10))
