"""lab/exit_study.py against a slow walk through the same prices, trade by trade."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm
from lab import exit_study as ex
from lab import trend_study as ts
from lab.edge_study import Board
from tests.test_edge_confirm import jumpy


def market(n=120, sessions=1500, seed=5):
    """jumpy() with several delistings, one series that just stops, and a halt that never ends."""
    p = jumpy(n, sessions, seed)
    c, o, v = p.close, p.open, p.volume
    for j, end in ((1, 700), (2, 760), (3, 820), (4, 900), (5, 980)):
        c[end:, j] = o[end:, j] = np.nan
        v[end:, j] = np.nan
        if j < 5:                                   # delisting bar: no volume, price holds the delisting return
            c[end, j] = o[end, j] = c[end - 1, j] * .6
            v[end, j] = 0
    v[1000:, 6], o[1000:, 6] = 0, np.nan            # quoted, never traded again
    v[600:640, 7], o[600:640, 7] = 0, np.nan        # a long halt
    p.eligible &= np.isfinite(c)
    p.merged = {"S000": 500, "S001": 500, "S002": 233, "S003": 580, "S004": 500}
    return p


@pytest.fixture(scope="module")
def made():
    p = market()
    book, funnel = ex.prepare(p)
    return p, book, funnel


def walk(p, t, j, sigma, cost, H, rule):
    """(net, held, kind of end, planned day) of one trade, session by session."""
    T, entry = len(p.dates), float(p.open[t + 1, j])
    normal = lambda s: np.isfinite(p.open[s, j]) and p.open[s, j] > 0 and p.volume[s, j] > 0
    kind, k = rule
    plan, high, looked = H, 1.0, False
    for d in range(1, H):
        s = t + d
        if not (np.isfinite(p.close[s, j]) and p.volume[s, j] > 0):
            continue
        x = float(p.close[s, j]) / entry
        high = max(high, x)
        hit = False
        if kind == "F":
            hit = False
        elif kind == "S":
            hit = d >= k and not looked and x <= 1
            looked |= d >= k
        else:
            a, b = (k, k) if kind != "LT" else k
            hit = (kind in ("L", "LT") and x <= np.exp(-a * sigma)) or (kind in ("T", "LT") and x <= high * np.exp(-b * sigma))
        if hit:
            plan = d
            break
    if kind == "F":
        plan = k
    for s in range(t + plan + 1, T):
        if normal(s):
            return p.open[s, j] / entry - 1 - cost, s - t - 1, ex.FILLED if s == t + plan + 1 else ex.WAITED, plan
    last = int(np.flatnonzero(np.isfinite(p.close[:, j]))[-1])
    known = last < T - 1 and str(p.symbols[j]) in p.merged
    return p.close[last, j] / entry - 1 - cost, max(last - t - 1, 1), ex.DELISTED if known else ex.UNFILLED, plan


def test_every_method_by_hand(made):
    p, book, _ = made
    none = np.full(p.close.shape, np.nan, "float32")
    b = Board(p, none, none, *bm.volatility(p))
    forced = [(t, j) for j, end in ((1, 700), (2, 760), (3, 820), (4, 900), (5, 980), (6, 1000), (7, 600)) for t in range(end - 160, end - 2, 13) if b.normal[t + 1, j]]
    d = book.tr.d.sample(60, random_state=0)
    d = pd.concat([d, pd.DataFrame({"t": [t for t, _ in forced], "col": [j for _, j in forced], "sigma": [float(b.vol[t, j]) for t, j in forced], "cost": .004})], ignore_index=True)
    tr = ex.Trades(b, d, p.merged)
    ends = set()
    for k in ex.RULES:
        day, line = ex.trigger(tr, *ex.RULES[k])
        assert (np.isfinite(line) == ((day < 999) & (ex.RULES[k][0] != "S"))).all()
    for H in ex.HS:
        for name in [f"F {h}일" for h in ex.FIXED if h <= H] + list(ex.RULES):
            rule = ex.RULES.get(name) or ("F", int(name[2:-1]))
            plan = ex.plan_of(ex.trigger(tr, *rule)[0], H) if name in ex.RULES else np.full(len(d), rule[1])
            net, held, end = tr.pick(tr.net, plan), tr.pick(tr.held, plan), tr.pick(tr.end, plan)
            for i, e in enumerate(d.itertuples()):
                assert (net[i], held[i], end[i], plan[i]) == pytest.approx(walk(p, e.t, e.col, e.sigma, e.cost, H, rule), abs=1e-5), (name, H, i)
                ends.add(int(end[i]))
    assert ends == {ex.FILLED, ex.WAITED, ex.DELISTED, ex.UNFILLED}


def test_entries(made):
    p, book, funnel = made
    d = book.tr.d
    strong, plain = d[d["group"] == "강세"], d[d["group"] == "일반"]
    f = funnel.set_index(["group", "what"])["n"]
    assert f["강세", "진입"] == len(strong) > 100 and f["일반", "진입"] == len(plain)
    assert f["강세", "첫 돌파 신호"] == f["강세", "진입 뒤 270거래일이 2023년 안에 없음"] + f["강세", "다음 거래일에 거래 또는 시가 없음"] + len(strong)
    c = pd.DataFrame(p.close).ffill().to_numpy(float)
    r60 = lambda t, j: c[t, j] / c[t - 60, j] - 1
    for e in strong.sample(30, random_state=1).itertuples():
        assert r60(e.t, e.col) >= .5 > r60(e.t - 1, e.col) and e.t + ex.NEED < len(p.dates)
        mine = plain[plain["root"] == e.root]
        assert (mine["t"] == e.t).all() and (mine["fifth"] == e.fifth).all() and mine["col"].is_unique and e.col not in set(mine["col"])
        assert all(r60(e.t, j) < .5 and p.eligible[e.t, j] for j in mine["col"]) and mine["w"].sum() == pytest.approx(1)
        assert e.sigma == pytest.approx(np.std(np.diff(np.log(c[e.t - 60:e.t + 1, e.col])), ddof=1), rel=1e-4)
    # one list for all methods and both horizons
    assert all(len(x) == len(d) for x in book.plan.values())


def test_first_crossings_are_those_of_study_a():
    p = jumpy(120, 1200)
    b, r, mv = ts.rows_of(p)
    _, _, note = ts.collect(b, r, mv, 0)
    mine = ex.crossings(b, ex.moves(b))
    assert mine.sum() == note["cross"] > 50 and all(np.array_equal(v, mv[k], equal_nan=True) for k, v in ex.moves(b).items())


def test_decisions_do_not_read_later_prices(made):
    p, book, _ = made
    cut = 1100
    q = bm.Prices(p.dates, p.symbols, *(x.copy() for x in (p.open, p.close, p.volume, p.eligible)), {}, p.spy, p.cap_rank, merged=p.merged)
    rng = np.random.default_rng(1)
    jump = np.exp(rng.normal(0, .1, q.close[cut + 1:].shape)).astype("float32")
    q.close[cut + 1:] *= jump
    q.open[cut + 1:] *= jump
    other, _ = ex.prepare(q)
    a, b = book.tr.d, other.tr.d
    a, b = a[a["t"] < cut - 1], b[b["t"] < cut - 1]
    pd.testing.assert_frame_equal(a[a["group"] == "강세"].reset_index(drop=True), b[b["group"] == "강세"].reset_index(drop=True))
    key = ["group", "root", "t", "col"]
    assert a[key].reset_index(drop=True).equals(b[key].reset_index(drop=True))
    i, j = a.index.to_numpy(), b.index.to_numpy()
    for k in ex.RULES:
        x, y = book.when[k][0][i], other.when[k][0][j]
        known = np.minimum(x, y) + book.tr.d["t"].to_numpy()[i] <= cut
        assert known.sum() > 50 and (x[known] == y[known]).all()


def test_shuffle_keeps_the_planned_days_of_each_cell(made):
    _, book, _ = made
    d = book.tr.d
    size = np.bincount(book.cell)
    wide = book.level == 2
    assert (size[book.cell[~wide]] >= ex.SMALL).all()
    keys = pd.DataFrame({"cell": book.cell, "group": d["group"], "y": d["y"], "q": d["q"], "fifth": d["fifth"], "level": book.level})
    assert (keys.groupby("cell")[["group", "y", "level"]].nunique() == 1).all().all()
    assert (keys[keys["level"] == 0].groupby("cell")[["q", "fifth"]].nunique() == 1).all().all()
    plan = book.plan[250, "L 5σ"]
    for who in book.near[:20]:
        assert np.array_equal(np.sort(who), np.arange(len(d))) and (book.cell[who] == book.cell).all()
        for c in range(0, len(size), 7):
            assert sorted(plan[who][book.cell == c]) == sorted(plan[book.cell == c])
    assert (book.near[0] != np.arange(len(d))).mean() > .5
    # planned days ignore delistings: a trade that ended before its rule fired carries H
    gone = book.tr.pick(book.tr.end, plan) == ex.DELISTED
    assert gone.any() and (plan[gone & (book.when["L 5σ"][0] == 999)] == 250).all()


def test_far_shuffle_gives_days_from_windows_that_never_overlap(made):
    _, book, _ = made
    d = book.tr.d
    t, g = d["t"].to_numpy(), d["group"].to_numpy()
    for who in book.far[::20]:
        assert np.array_equal(np.sort(who), np.arange(len(d))) and (g[who] == g).all()
    close = np.mean([(np.abs(t[who] - t) <= 250).mean() for who in book.far])
    assert close == pytest.approx(book.close) and close < .02
    assert (np.abs(t[book.near[0]] - t) <= 250).mean() > .8


def test_statistics_by_hand(made):
    _, book, _ = made
    tr, side = book.tr, book.side["일반"]
    m = ex.table_methods(book).set_index(["group", "look", "H", "method"])
    v = m.loc[("일반", "전체", 60, "T 8σ")]
    plan = book.plan[60, "T 8σ"]
    x, held, w, hold = tr.pick(tr.net, plan)[side], tr.pick(tr.held, plan)[side], book.w[side], tr.net[side, 60]
    avg = lambda a, k=slice(None): np.average(a[k], weights=w[k])
    assert v["mean"] == pytest.approx(avg(x)) and v["win"] == pytest.approx(avg(x > 0)) and v["held"] == pytest.approx(avg(held))
    assert v["payoff"] == pytest.approx(avg(x, x > 0) / -avg(x, x <= 0)) and v["big_loss"] == pytest.approx(avg(x <= -.2))
    assert v["per_day"] == pytest.approx((w * x).sum() / (w * held).sum())
    top = book.f[60, "top"][side]
    assert w[top].sum() / w.sum() == pytest.approx(.05, abs=.002) and hold[top].min() >= hold[~top].max()
    assert v["winners"] == pytest.approx((w * x)[top].sum() / (w * hold)[top].sum())
    assert v["vs_hold_mean"] == pytest.approx(avg(x) - avg(hold)) and v["vs_hold_mean_low"] < v["vs_hold_mean"] < v["vs_hold_mean_high"]
    fake = [avg(tr.pick(tr.net, plan[who])[side]) for who in book.far]
    assert v["placebo_mean"] == pytest.approx(np.mean(fake)) and v["vs_placebo_mean"] == pytest.approx(avg(x) - np.mean(fake))
    f = m.loc[("일반", "전체", 60, "F 60일")]
    assert f["winners"] == f["losers"] == pytest.approx(1) and f["vs_hold_mean_low"] == f["vs_hold_mean_high"] == 0
    b = ex.table_between(book).set_index(["look", "H", "method"]).loc[("전체", 60, "T 8σ")]
    assert b["vs_placebo"] == pytest.approx(m.loc[("강세", "전체", 60, "T 8σ"), "vs_placebo_mean"] - v["vs_placebo_mean"])
    h = ex.table_hist(book)
    assert h.groupby(["group", "H", "method"])["share"].sum().to_numpy() == pytest.approx(1)


def test_run_writes_no_symbols_and_runs_once(made, tmp_path):
    p, _, _ = made
    public = ex.run(p, tmp_path, {"source": "test"}, log=lambda *_: None)
    meta = json.loads((public / "meta.json").read_text(encoding="utf-8"))
    assert meta["holdout_2024_used"] is False and meta["entries"]["강세"] > 100
    for f in public.glob("*.csv"):
        t = pd.read_csv(f)
        assert not {"symbol", "col", "date"} & set(t.columns) and len(t) < 1500
        assert not t.astype(str).apply(lambda c: c.str.fullmatch(r"S\d{3}")).any().any()
    with pytest.raises(SystemExit):
        ex.run(p, tmp_path, {"source": "test"}, log=lambda *_: None)
