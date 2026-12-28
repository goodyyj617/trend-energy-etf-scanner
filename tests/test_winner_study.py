"""큰 승자 · 실패 선별 (C-13): 거래 결과, 특징, 순위, 두 모집단의 구분, 표시 규칙, 미래 정보를 가상 자료로 점검한다."""
import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm
from lab import capital_study as cs
from lab import winner_study as ws
from scripts.winner_null import world
from tests import test_capital_study as c12


@pytest.fixture(scope="module")
def w():
    return world(3, n=90, first="2016-06-01")


@pytest.fixture(scope="module")
def d(w):
    w.s0 = int(np.searchsorted(w.p.dates, pd.Timestamp("2018-01-01")))
    return ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w))))


def test_a_trade_pays_what_the_account_study_pays(monkeypatch):
    """Halts, delistings at -100%, silence: the same net return as cs.Exits and cs.trade_net for 60 and 250 sessions."""
    m = c12.market(1)
    sig = c12.signals(1)
    p = bm.Prices(m.dates, np.arange(m.close.shape[1]).astype(str), m.open, np.where(m.has, m.close, np.nan).astype("float32"), m.volume, m.has.copy(), {}, np.ones(len(m.dates)))
    monkeypatch.setattr(ws, "LAST_SIGNAL", str(m.dates[c12.S1].date()))
    x = ws.World(p, m.event)
    x.b.c = m.close
    monkeypatch.setattr(x, "cost", lambda t, col: m.cost[t, col].astype(float))
    e = cs.Exits(m, sig)
    kinds = set()
    for h in (60, 250):
        net, how = ws.paid(x, sig["t"].to_numpy(), sig["col"].to_numpy(), h)
        plan = np.full(len(sig), h)
        want, at = cs.trade_net(m, sig, e, plan), e.at[:, h]
        open_end = at >= cs.NEVER
        np.testing.assert_allclose(net[~open_end], want[~open_end], rtol=1e-12)
        assert np.isnan(net[open_end]).all() and ((how == ws.UNFILLED) == ~e.filled).all()
        ok = e.filled & ~open_end
        assert (how[ok] == e.kind[ok, h]).all()
        kinds |= set(how)
    assert {cs.SALE, cs.EVENT, cs.SILENT, ws.UNFILLED} <= kinds


def test_the_last_signal_can_still_be_sold(w):
    p = w.p
    k = int(np.searchsorted(p.dates, pd.Timestamp("2022-12-31"))) + 250           # as many sessions of 2023 as the exchange had
    q = bm.Prices(p.dates[:k], p.symbols, p.open[:k], p.close[:k], p.volume[:k], p.eligible[:k], {}, p.spy[:k], cap_rank=p.cap_rank[:k])
    x = ws.World(q, np.where(w.event < k, w.event, cs.NEVER))
    assert x.last + 251 == k - 1 and p.dates[x.last] < pd.Timestamp("2022-12-30") and w.p.dates[w.last] == pd.Timestamp("2022-12-30")
    net, how = ws.paid(x, np.full(5, x.last), np.arange(5), 250)
    assert len(net) == 5 and set(how) <= {cs.SALE, cs.EVENT, cs.SILENT, ws.UNFILLED, ws.UNFINISHED}


def test_features_by_hand(w):
    b, t, j = w.b, 700, 1
    x = ws.features(w, np.array([t]), np.array([j])).iloc[0]
    c = pd.DataFrame(w.p.close).ffill().to_numpy(float)[:, j]
    r = np.diff(np.log(c))                                                 # r[i] = return of day i + 1
    assert x["high"] == pytest.approx(c[t] / c[t - 251:t + 1].max() - 1) and x["low"] == pytest.approx(c[t] / c[t - 251:t + 1].min() - 1)
    assert x["before"] == pytest.approx(c[t - 60] / c[t - 250] - 1)
    assert x["calm"] == pytest.approx(r[t - 250:t - 60].std(ddof=1) / r[t - 60:t].std(ddof=1), rel=1e-4)
    assert x["market"] == pytest.approx(np.corrcoef(np.expm1(r[t - 60:t]), w.market[t - 59:t + 1])[0, 1])
    up = c[t] - c[t - 63]
    assert x["r63"] == pytest.approx(c[t] / c[t - 63] - 1) and x["er63"] == pytest.approx(max(up, 0) / np.abs(np.diff(c[t - 63:t + 1])).sum()) and x["te63"] == pytest.approx(x["r63"] * x["er63"])
    g = np.maximum(r[t - 63:t], 0)
    assert x["jump"] == pytest.approx(g.max() / g.sum())
    s = 650
    names = np.flatnonzero(w.p.eligible[s - 1] & np.isfinite(w.p.close[s]) & np.isfinite(w.p.close[s - 1]))
    assert w.market[s] == pytest.approx((w.p.close[s, names].astype(float) / w.p.close[s - 1, names] - 1).mean())


def test_nothing_known_later_is_read(w, d):
    """Cut every price after day t: list of names, signals, features, ranks and the state of the market stay the same."""
    t = int(d.loc[d["signal"], "t"].iloc[len(d[d["signal"]]) // 2])
    k = t + 1
    p = w.p
    q = bm.Prices(p.dates[:k], p.symbols, p.open[:k], p.close[:k], p.volume[:k], p.eligible[:k], {}, p.spy[:k], cap_rank=p.cap_rank[:k])
    cut = ws.World.__new__(ws.World)
    cut.p, cut.b, cut.T, cut.has = q, ws.cc.Board(q), k, np.isfinite(q.close)
    cut.market, cut.s0, cut.last = ws.market_return(q, cut.has, cut.b.c), w.s0, k - 1
    now = ws.place(ws.rows_of(cut, ws.signals(cut)))
    cols = ["t", "col", "fifth", "sigma", "signal", "grid", *ws.FEATURES, *(f"p_{f}" for f in ws.FEATURES)]
    a, b = d.loc[d["t"] <= t, cols].reset_index(drop=True), now[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ws.states(cut), ws.states(w).iloc[:k])


def test_the_pool_and_the_two_samples(w, d):
    sig = d[d["signal"]]
    assert set(d.loc[d["grid"], "t"]) == set(range(w.s0, w.last + 1, ws.STEP)) and not d.duplicated(["t", "col"]).any()
    assert all((d.loc[d["cell"] == c, "col"].tolist() == np.flatnonzero(w.b.signal[c // 10] & (w.b.fifth[c // 10] == c % 10)).tolist()) for c in sig["cell"].head(5))
    c = sig.loc[sig["win250"].notna(), "cell"].iloc[0]
    pool = d[(d["cell"] == c) & d["win250"].notna()]
    one = pool[pool["signal"]].iloc[0]
    assert one["e_net250"] == pytest.approx(pool.loc[pool["col"] != one["col"], "net250"].mean()) and one["g_net250"] == pytest.approx(pool["net250"].mean())
    n = pool["high"].notna().sum()
    assert one["p_high"] == pytest.approx(((pool["high"] < one["high"]).sum() + .5 * (pool["high"] == one["high"]).sum()) / n)
    x = d[d["grid"] & d["valid"]]
    sizes = x.groupby(["cell", "g_high"]).size().unstack()
    assert ((sizes[-1.0] - sizes[1.0]).abs() <= 1).all()                     # inside every cell as many high as low
    flat = d[d["valid"] & (d["r63"] <= 0)]
    assert flat[["p_er63", "p_te63"]].isna().all().all() and flat["p_r63"].notna().any()        # not rising = a group of its own, never a low third
    assert (d.loc[d["how250"] == ws.UNFILLED, "net250"].isna()).all() and d.loc[d["how250"] == ws.UNFILLED, "p_high"].notna().any()     # ranked all the same


def test_ties_small_cells_and_thirds():
    x = pd.DataFrame({"v": [1, 1, 2, 3, 5, 5.], "k": 1})
    yes = pd.Series(True, x.index)
    np.testing.assert_allclose(ws.rank_in(x, "v", "k", yes, 3), (np.array([1.5, 1.5, 3, 4, 5.5, 5.5]) - .5) / 6)
    assert ws.rank_in(x, "v", "k", yes, 7).isna().all()
    assert ws.thirds(pd.Series([.1, 1 / 3, .5, .7, np.nan])).tolist()[:4] == [-1, -1, 0, 1]
    m = ws.draws(29 * 12, 24)
    assert (m.sum(axis=1) == 348).all() and m.shape == (ws.BOOT, 348) and abs(m.mean() - 1) < 1e-12


def made(rng, effect, n=24000):
    """Rows with a feature in thirds and outcomes drawn directly."""
    third = rng.integers(-1, 2, n)
    month = rng.integers(0, 348, n)
    net = effect(third, rng)
    x = pd.DataFrame({"month": month, "year": 1994 + month // 12, "g_high": third.astype(float), "net250": net})
    x["win250"], x["fail250"], x["deep250"] = (net >= 1).astype(float), (net <= -.3).astype(float), (net <= -.5).astype(float)
    for k in ws.OUT:
        x[f"g_{k}250"] = x[f"{k}250"].mean()
    return x


def mark(x):
    boot = ws.Boot()
    t = pd.DataFrame([{"sample": "s", "how": "h", "horizon": 250, "feature": "high", "label": "", "look": k, **ws.contrast(ws.look(x, k), "g_high", 250, boot, "g_")} for k in ws.LOOKS])
    return t.set_index("look").loc["전체"], ws.judge(t).iloc[0]


def test_marks_name_the_right_kind_of_effect():
    draw = lambda s: (lambda third, rng: np.expm1(rng.normal(0, 1, len(third)) * s(third) - s(third) ** 2 / 2))
    nothing = [mark(made(np.random.default_rng(100 + i), draw(lambda k: np.full(len(k), .5)), 6000)) for i in range(20)]
    assert sum(r["win_lo"] > 0 or r["win_hi"] < 0 for r, _ in nothing) <= 5 and sum(m["avoid"] != "" for _, m in nothing) <= 5 and sum(m["capture"] != "" for _, m in nothing) <= 3
    def fewer(third, rng):                                                   # a third of the losers of the high third come back to 0
        y = draw(lambda k: np.full(len(k), .5))(third, rng)
        return np.where((third == 1) & (y < -.3) & (rng.random(len(y)) < .33), 0, y)
    r, m = mark(made(np.random.default_rng(1), fewer))
    assert m["avoid"] == "상위 1/3" and m["capture"] == "" and r["fail_hi"] < 0
    def more(third, rng):
        y = draw(lambda k: np.full(len(k), .5))(third, rng)
        return np.where((third == -1) & (rng.random(len(y)) < .05), 1.5, y)
    r, m = mark(made(np.random.default_rng(2), more))
    assert m["capture"] == "하위 1/3" and r["win_hi"] < 0
    r, m = mark(made(np.random.default_rng(3), draw(lambda k: .5 + .08 * k)))                     # only wider: more of both, and no mark for picking winners
    assert r["win_lo"] > 0 and r["fail_lo"] > 0 and r["balance"] > 0 > r["tilt"] and m["avoid"] == m["capture"] == "" and m["unsure"] == "상위 1/3"


def test_pairs_have_the_same_return_and_volatility():
    rng = np.random.default_rng(2)
    r, s, v = rng.normal(.2, .2, 200), rng.normal(-3.5, .2, 200), rng.random(200)
    out = ws.pair_up(r, s, v)
    a, b = np.array(out).T
    assert len(out) > 30 and len(set(a) | set(b)) == 2 * len(out) and (v[a] > v[b]).all()
    assert (np.abs(r[a] - r[b]) <= ws.CALIPER["r63"]).all() and (np.abs(s[a] - s[b]) <= ws.CALIPER["sigma"]).all()


def test_the_whole_study_and_its_tables(w, d):
    tables, rows = ws.study(w)
    assert len(rows) == len(d) and set(tables) == {"sample", "features", "labels", "thirds", "hist", "versus", "years", "direct", "overlap", "pairs", "states"}
    f = tables["features"]
    assert len(f) == 3 * 2 * len(ws.FEATURES) * len(ws.LOOKS) and len(tables["labels"]) == 3 * 2 * len(ws.FEATURES)
    x = rows[rows["grid"] & rows["valid"] & rows["net60"].notna() & rows["g_net60"].notna()]
    hi, lo = x[x["g_calm"] == 1], x[x["g_calm"] == -1]
    want = (hi["win60"] - hi["g_win60"]).mean() - (lo["win60"] - lo["g_win60"]).mean()
    got = f[(f["sample"] == "전체 적격") & (f["horizon"] == 60) & (f["feature"] == "calm") & (f["look"] == "전체")].iloc[0]
    assert got["win"] == pytest.approx(want) and got["win_lo"] <= got["win"] <= got["win_hi"]
    h = tables["hist"].groupby(["sample", "horizon", "feature", "third"])["share"].sum()
    assert np.allclose(h[h > 0], 1)
    s = tables["states"]
    assert (s.groupby(["sample", "horizon", "state"])["share_of_rows"].sum() <= 1 + 1e-9).all() and s["n"].sum() > 0
    y = tables["years"]
    assert y.loc[y["horizon"] == 250, "n"].sum() == tables["versus"].set_index(["horizon", "look"]).loc[(250, "전체"), "n"]


def test_figures_from_the_tables_alone(w, tmp_path):
    pytest.importorskip("matplotlib")
    from lab import winner_figures
    tables, _ = ws.study(w)
    for k, x in tables.items():
        x.to_csv(tmp_path / f"{k}.csv", index=False)
    winner_figures.write_figures(tmp_path, tmp_path / "f")
    assert len(list((tmp_path / "f").glob("*.png"))) >= 11
