"""lab/asym_study.py against a slow, separate reading of the same prices."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import asym_study as a
from lab import bigmove_study as bm
from lab import edge_study as es
from tests.test_edge_confirm import jumpy


def board(p):
    none = np.full(p.close.shape, np.nan, "float32")
    return es.Board(p, none, none, *bm.volatility(p))


@pytest.fixture(scope="module")
def made():
    p = jumpy(n=120, sessions=1200)
    b = board(p)
    r, mv = a.Rows(b), a.moves(b)
    return p, b, r, mv, *a.events(b, r, mv)


def closes(p, j):
    return pd.Series(p.close[:, j].astype(float)).ffill().to_numpy()


def test_rows_match_a_slow_reading(made):
    p, b, r, mv, ev, _ = made
    rng = np.random.default_rng(2)
    for i in np.r_[rng.integers(0, len(r.t), 25), np.flatnonzero(r.left < 60)[:5]]:
        t, j = int(r.t[i]), int(r.col[i])
        c, e = closes(p, j), float(p.open[t + 1, j])
        path = c[t + 1:t + 61] / e - 1
        for h in a.RET:
            assert r.x[f"ret{h}"][i] == pytest.approx(path[h - 1], abs=1e-5)
        for name, hits in (("u0.1", path >= 0.10), ("d0.15", path <= -0.15), ("u1σ20", np.log1p(path) >= b.vol[t, j] * np.sqrt(20)), ("d2σ60", np.log1p(path) <= -2 * b.vol[t, j] * np.sqrt(60))):
            assert r.x[name][i] == (np.flatnonzero(hits)[0] + 1 if hits.any() else 61), name
        for h, k in a.STAGES:
            now, top, low = path[k - 1], max(path[:k].max(), 0), path[:k].min()
            unit = b.vol[t, j] * np.sqrt(k)
            assert r.x[f"cum_pct{h}_{k}"][i] == pytest.approx(now, abs=1e-5)
            assert r.x[f"mae{h}_{k}"][i] == pytest.approx(np.log1p(low) / unit, abs=1e-3)
            assert r.x[f"dd{h}_{k}"][i] == pytest.approx(np.log((1 + now) / (1 + top)) / unit, abs=1e-3)
            o, v = p.open[t + k + 1, j], p.volume[t + k + 1, j]
            if np.isfinite(o) and v > 0:                              # what is left starts at the next open and ends on the original day
                assert r.x[f"new{h}_{k}"][i] == pytest.approx(c[t + h] / o - 1, abs=1e-5)
                assert r.x[f"upafter{h}_{k}"][i] == pytest.approx(c[t + k + 1:t + h + 1].max() / o - 1, abs=1e-5)
            else:
                assert np.isnan(r.x[f"new{h}_{k}"][i])
            assert r.x[f"hold{h}_{k}"][i] == pytest.approx(c[t + h] / c[t + k] - 1, abs=1e-5)


def test_low_before_the_big_rise(made):
    p, b, r, *_ = made
    n = 0
    for i in np.flatnonzero(np.isfinite(r.x["before60"]))[::400]:
        t, j = int(r.t[i]), int(r.col[i])
        path = closes(p, j)[t + 1:t + 61] / float(p.open[t + 1, j]) - 1
        f = np.flatnonzero(path >= 0.30)[0]
        assert r.x["before60"][i] == pytest.approx(min(path[:f].min() if f else 0, 0), abs=1e-5)
        n += 1
    assert n > 5


def test_moves_use_the_volatility_from_before_the_move(made):
    p, b, _, mv, *_ = made
    t, j = 700, 5
    c = closes(p, j)
    g = np.diff(np.log(c))                                            # g[i] = return of session i + 1
    for n in (1, 5, 20, 60):
        s = np.std(g[t - n - 60:t - n], ddof=1)
        assert mv[f"z{n}"][t, j] == pytest.approx(np.log(c[t] / c[t - n]) / (s * np.sqrt(n)), rel=1e-3)


def test_rise_before_the_high_is_not_the_return_of_sixty_days(made):
    p, b, *_ = made
    s = a.slump(b)
    for t, j in ((500, 3), (800, 40), (1000, 77)):
        c = closes(p, j)
        w = c[t - 59:t + 1]
        top = t - 59 + int(np.flatnonzero(np.isclose(w, w.max(), rtol=1e-7))[-1])
        assert s["days"][t, j] == t - top
        assert s["depth"][t, j] == pytest.approx(c[t] / c[top] - 1, abs=1e-5)
        assert s["prior"][t, j] == pytest.approx(c[top] / c[top - 59:top + 1].min() - 1, abs=1e-4)


def test_events_and_states_do_not_see_later_prices(made):
    """Prices after a day are replaced: the events up to it and the state at each decision stay the same."""
    p, b, r, _, ev, _ = made
    cut = 900
    q = jumpy(n=120, sessions=1200)
    q.close[cut + 1:] *= np.exp(np.random.default_rng(5).normal(0, 0.05, q.close[cut + 1:].shape)).cumprod(axis=0).astype("float32")
    q.open[cut + 2:] = q.close[cut + 1:-1]
    b2 = board(q)
    r2, mv2 = a.Rows(b2), a.moves(b2)
    ev2, _ = a.events(b2, r2, mv2)
    keep = lambda d: set(map(tuple, d.loc[d["t"] <= cut - 25, ["event", "t", "col"]].to_numpy()))
    assert keep(ev) == keep(ev2) and len(keep(ev)) > 300
    i = ev.loc[ev["t"] <= cut - 25, "i"].to_numpy()
    j = r2.find(r.t[i], r.col[i])
    for h, k in a.STAGES:
        for f in ("cum", "mae", "dd", "rs", "er"):
            np.testing.assert_allclose(r.x[f"{f}{h}_{k}"][i], r2.x[f"{f}{h}_{k}"][j], rtol=1e-4, atol=1e-4)


def test_first_touch_classes_add_up(made):
    _, _, r, _, ev, _ = made
    i = ev["i"].to_numpy()
    for h, pairs in a.PAIRS.items():
        for pair in pairs:
            d = a.first_touch(r, i, pair, h)
            assert d["up_first"] + d["down_first"] + d["neither"] + d["ended"] == pytest.approx(1)
            assert d["both"] == pytest.approx(d["up_then_down"] + d["down_then_up"])


def test_peers_share_day_and_fifth_and_alike_names_are_close(made):
    p, b, r, mv, ev, _ = made
    e = ev[ev["event"] == "저점 대비 첫 +20%"].head(200)
    i = e["i"].to_numpy()
    q = r.peers(i)
    assert (r.t[q] == r.t[i][:, None]).all() and (r.fifth[q] == r.fifth[i][:, None]).all()
    left, gap = a.alike(r, e, 60, 5, mv)
    m = int(np.flatnonzero(np.isfinite(left[:, 0]))[0])               # one event by hand
    t, j = int(e["t"].iloc[m]), int(e["col"].iloc[m])
    s, k = t + 5, 5
    f = lambda c, x: np.log(closes(p, x)[s] / closes(p, x)[s - c]) / np.sqrt(c)
    had = {int(c) for u, c in zip(e["t"], e["col"]) if u <= s <= u + 60}
    c = [x for x in np.flatnonzero(b.signal[s] & (b.fifth[s] == b.fifth[s, j]) & np.isfinite(b.entry[s])) if x not in had]
    near = sorted(c, key=lambda x: abs(f(k, x) - f(k, j)) + abs(f(20, x) - f(20, j)))[:5]
    want = sorted(closes(p, x)[t + 60] / p.open[s + 1, x] - 1 for x in near)
    np.testing.assert_allclose(np.sort(left[m]), want, atol=1e-4)


def test_exchange_counts_what_leaves():
    state, left = np.arange(100.0), np.r_[np.full(5, -0.5), np.full(90, 0.01), np.full(5, 0.6)]
    d, s = a.exchange(state, left, 0.2, left, left, (0.3, 0.2))
    assert d["removed"] == 0.2 and d["falls_removed"] == 1 and d["rises_removed"] == 0 and d["balance"] == 1
    assert a.balance(s.sum(axis=0))[0] == pytest.approx(1) and a.balance(s.sum(axis=0))[1] == pytest.approx(d["balance_sum"])
    tied = np.r_[np.arange(50.0), np.full(50, 99.0)]
    assert a.lowest(tied, 0.9).mean() == 0.5                          # equal values stay together


def test_payoff_numbers_and_their_comparison():
    x = np.array([0.2, 0.1, -0.1, 0.0])
    mean, win, pay, factor = a.ratios(a.parts(x).sum(axis=0))
    assert (mean, win) == pytest.approx((0.05, 0.5)) and pay == pytest.approx(0.15 / 0.05) and factor == pytest.approx(3)
    rng = np.random.default_rng(0)
    y, block = rng.normal(0, 0.1, 4000), np.repeat(np.arange(40), 100)
    d = a.against(y, block, y, block)
    assert d["diff_mean"] == 0 and d["diff_payoff_low"] == 0 and d["mean_low"] < y.mean() < d["mean_high"]


def test_run_writes_tables_without_symbols(tmp_path):
    a.run(jumpy(n=90, sessions=700), tmp_path, {"source": "synthetic"}, log=lambda *_: None)
    meta = json.loads((tmp_path / "public" / "meta.json").read_text(encoding="utf-8"))
    assert meta["holdout_2024_used"] is False and meta["rows"] > 0
    for f in (tmp_path / "public").glob("*.csv"):
        d = pd.read_csv(f)
        assert not {"symbol", "col", "t", "i", "date"} & set(d.columns), f.name
        assert not d.astype(str).apply(lambda c: c.str.fullmatch(r"S\d{3}")).to_numpy().any(), f.name
