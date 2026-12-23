"""lab/trend_study.py against a slow, separate reading of the same prices, and against the C-08 code it repeats."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import asym_study as a8
from lab import trend_study as ts
from tests.test_edge_confirm import jumpy


@pytest.fixture(scope="module")
def made():
    p = jumpy(n=120, sessions=1200)
    b, r, mv = ts.rows_of(p)
    return p, b, r, mv, ts.Look(r, mv)


def closes(p, j):
    return pd.Series(p.close[:, j].astype(float)).ffill().to_numpy()


def test_strong_rows_and_their_peers_by_hand(made):
    p, b, r, mv, _ = made
    d, funnel, note = ts.collect(b, r, mv, 3)
    s = d[d["strong"]]
    assert ((s["t"] - b.start) % 5 == 0).all() and (s["r60"] >= .5).all() and len(s) > 50
    assert funnel.set_index("what")["n"]["평가 가능"] == len(s) and sum(note["per_day"]) == funnel["n"].sum()
    vol = lambda j, t: np.std(np.diff(np.log(closes(p, j)[t - 60:t + 1])), ddof=1)
    for e in s.sample(12, random_state=1).to_dict("records"):
        t, j = int(e["t"]), int(e["col"])
        assert e["r60"] == pytest.approx(closes(p, j)[t] / closes(p, j)[t - 60] - 1, abs=1e-5)
        names = [k for k in np.flatnonzero(p.eligible[t])]
        rank = sorted(names, key=lambda k: vol(k, t))
        fifth = {k: 1 + 5 * i // len(rank) for i, k in enumerate(rank)}
        peers = [k for k in names if fifth[k] == fifth[j] and np.isfinite(p.open[t + 1, k]) and p.volume[t + 1, k] > 0]      # the row itself stays in
        x = np.array([closes(p, k)[t + 60] / p.open[t + 1, k] - 1 for k in peers])
        assert e["cell_n"] == len(peers) and j in peers
        assert e["gain60"] - e["loss60"] == pytest.approx(x.mean(), abs=1e-5) and e["win60"] == pytest.approx((x > 0).mean())


def test_same_numbers_as_the_curves_of_c08(made):
    _, b, r, mv, _ = made
    old, _, _ = a8.table_curves(a8.Rows(b), mv)
    d, _, _ = ts.collect(b, r, mv, 0)
    s = ts.same_as_c08(d, old)
    assert len(s) >= 100 and s["same"].all()


def test_answer_reads_only_the_lower_end():
    assert ts.judge_a({"diff_mean_low": 0.001}).startswith("가설 지지")
    assert ts.judge_a({"diff_mean_low": -0.001}) == ts.judge_a({"diff_mean_low": np.nan}) == "근거 부족"


def test_first_crossings_and_rows_apart(made):
    p, b, r, mv, _ = made
    _, _, note = ts.collect(b, r, mv, 0)
    n = 0
    for j in range(b.c.shape[1]):
        c, last = closes(p, j), -99
        x = np.r_[np.full(60, np.nan), c[60:] / c[:-60] - 1].astype("float32")
        for t in range(b.start, b.T):
            if b.signal[t, j] and x[t] >= .5 and x[t - 1] < .5 and all(np.isfinite(mv[k][t, j]) for k in ("z20", "z60")) and t - last > 20:
                n, last = n + 1, t
    assert note["cross"] == n == sum(note["cross_years"])
    d = pd.DataFrame({"name": [1, 1, 1, 1, 2], "t": [0, 55, 60, 119, 5]})
    assert ts.apart(d).tolist() == [True, False, True, False, True]


def test_shape_by_hand(made):
    p, b, _, _, o = made
    for t, j in ((500, 3), (800, 40), (1000, 77)):
        c = closes(p, j)
        g = np.diff(np.log(c))                                        # g[i] = return of session i + 1
        s = {k: float(v[t, j]) for k, v in o.s.items()}
        assert s["L40"] + s["L20"] == pytest.approx(s["L60"], abs=1e-5) and s["L55"] + s["L5"] == pytest.approx(s["L60"], abs=1e-5)
        assert s["S20"] == pytest.approx(np.log(c[t] / c[t - 20]) / np.std(g[t - 120:t - 60], ddof=1) / np.sqrt(20), rel=1e-3)
        assert s["accel"] == pytest.approx((np.log(c[t] / c[t - 5]) / 5 - np.log(c[t - 5] / c[t - 60]) / 55) * np.sqrt(5) / np.std(g[t - 65:t - 5], ddof=1), rel=1e-2, abs=1e-3)
        w = [c[u] / c[u - 59:u + 1].max() - 1 for u in range(t - 19, t + 1)]
        assert s["depth"] == pytest.approx(w[-1], abs=1e-5) and s["worst"] == pytest.approx(min(w), abs=1e-5)
        if min(w) <= -.10:
            assert s["recover"] == pytest.approx(1 - w[-1] / min(w), abs=1e-3)
        else:
            assert np.isnan(s["recover"])
        assert s["shrink"] == pytest.approx(np.std(g[t - 10:t], ddof=1) / np.std(g[t - 60:t], ddof=1), rel=1e-3)
        assert s["er60"] == pytest.approx((c[t] - c[t - 60]) / np.abs(np.diff(c[t - 60:t + 1])).sum(), rel=1e-3, abs=1e-4)
        assert s["hold"] == pytest.approx((c[t] - c[t - 19:t + 1].min()) / np.ptp(c[t - 19:t + 1]), abs=1e-3)


def test_shape_and_pairs_do_not_see_later_prices(made):
    p, b, r, mv, o = made
    cut = 900
    q = jumpy(n=120, sessions=1200)
    q.close[cut + 1:] *= np.exp(np.random.default_rng(5).normal(0, .05, q.close[cut + 1:].shape)).cumprod(axis=0).astype("float32")
    q.open[cut + 2:] = q.close[cut + 1:-1]
    _, r2, mv2 = ts.rows_of(q)
    o2 = ts.Look(r2, mv2)
    for k in o.s:
        np.testing.assert_allclose(o.s[k][:cut + 1], o2.s[k][:cut + 1], rtol=1e-5, atol=1e-6, err_msg=k)
    early = lambda x, rr: {tuple(v) for v in np.column_stack([rr.t[x[0]], rr.col[x[0]], rr.col[x[1]]]) if v[0] < cut}
    assert early(ts.matched(o, o.grid, "L60", "L20"), r) == early(ts.matched(o2, o2.grid, "L60", "L20"), r2)


def test_pairs_are_neighbours_used_once(made):
    _, _, r, _, o = made
    a, z = ts.matched(o, o.grid, "L60", "L20")
    assert len(a) > 2000 and (r.cell[a] == r.cell[z]).all() and len(np.unique(np.r_[a, z])) == 2 * len(a)
    assert (o.v("L20", a) > o.v("L20", z)).all() and (np.abs(o.v("L60", a) - o.v("L60", z)) <= ts.CALIPER + 1e-6).all()
    assert abs(np.mean(o.v("L60", a) - o.v("L60", z))) < .003          # the match leaves no difference in r60
    v = ts.pair_line(o, a, z, 20)
    assert v["mean"] == pytest.approx(np.mean(r.x["ret20"][a] - r.x["ret20"][z]), abs=1e-6) and v["mean_low"] < v["mean"] < v["mean_high"]


def test_slopes_find_what_was_put_in(made):
    _, _, r, _, o = made
    keep = r.x["ret20"].copy()
    try:
        r.x["ret20"] = (.02 * r.vol * 0 + .03 * o.v("L20", np.arange(len(r.t))) / (r.vol * np.sqrt(60)) + .01 * o.v("L40", np.arange(len(r.t))) / (r.vol * np.sqrt(60)))
        r.x["ret20"][~np.isfinite(r.x["ret20"])] = 0
        d = ts.table_slopes(o)
    finally:
        r.x["ret20"] = keep
    d = d[(d["kind"] == "40일 + 20일") & (d["h"] == 20) & (d["look"] == "전체")].iloc[0]
    assert d["recent"] == pytest.approx(.03, abs=.003) and d["early"] == pytest.approx(.01, abs=.003)


def test_gap_is_the_difference_of_the_two_means(made):
    _, _, r, _, o = made
    i, j = o.grid[::2], o.grid[1::2]
    g = ts.gap(o, i, j, 20)
    assert g["diff"] == pytest.approx(o.line(i, 20)["diff_mean"] - o.line(j, 20)["diff_mean"], abs=1e-6)


def pairs_table(mean=.01, low=.002, high=.02, late=1.0):
    rows = []
    for look, f in zip(ts.LOOKS_B[:3], (1, late, 1)):
        for h in ts.HB:
            rows.append({"pair": "x", "who": "y", "size": "모든 쌍", "look": look, "h": h, "mean": f * mean if h >= 20 else 0, "mean_low": low if h >= 20 else -1, "mean_high": high, "dn5": 0, "dn5_low": -1, "dn5_high": 1, "dn20": 0, "dn20_low": -1, "dn20_high": 1})
    return pd.DataFrame(rows)


def test_roles_need_the_same_sign_in_every_period():
    assert ts.judge_b(pairs_table())["role"][0] == "종목 선별"
    assert ts.judge_b(pairs_table(late=-1))["role"][0] == "근거 부족"
    assert ts.judge_b(pairs_table(low=-.001))["role"][0] == "근거 부족"


def test_runs_write_tables_without_symbols_and_only_once(tmp_path):
    load = lambda k: (jumpy(n=90, sessions=900, seed=k), None)
    quiet = lambda *_: None
    ts.confirm(load, (1, 2), tmp_path / "A", {"source": "synthetic"}, log=quiet)
    ts.observe(load, tmp_path / "B", {"source": "synthetic"}, log=quiet)
    with pytest.raises(SystemExit):
        ts.confirm(load, (1, 2), tmp_path / "A", {"source": "synthetic"}, log=quiet)
    a = pd.read_csv(tmp_path / "A" / "public" / "main.csv").iloc[0]
    parts = pd.read_csv(tmp_path / "A" / "public" / "groups.csv")
    assert a["n"] == parts["n"].sum() and a["diff_mean"] == pytest.approx((parts["diff_mean"] * parts["n"]).sum() / parts["n"].sum(), abs=1e-6)
    room = pd.read_csv(tmp_path / "A" / "public" / "room.csv")
    assert (room["dn60_mean"] <= room["dn20_mean"]).all() and (room["dn20_mean"] <= 0).all()          # lowest closes, not frequencies
    share = room[["fell20", "peer_fell20", "fell30", "peer_fell30"]].to_numpy()
    assert ((share >= 0) & (share <= 1)).all() and (room["fell30"] <= room["fell20"]).all()
    for f in tmp_path.glob("*/public/*.csv"):
        d = pd.read_csv(f)
        assert not {"symbol", "col", "t", "i", "date", "name"} & set(d.columns), f.name
        assert not d.astype(str).apply(lambda c: c.str.fullmatch(r"S\d{3}")).to_numpy().any(), f.name
    for s in ("A", "B"):
        assert json.loads((tmp_path / s / "public" / "meta.json").read_text(encoding="utf-8"))["holdout_2024_used"] is False
