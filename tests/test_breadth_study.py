"""강세 종목이 드문 시장 (C-14): 하루 한 줄의 시장 상태와 저장된 거래표의 집계를 가상 가격으로 점검한다. 비교값은 모두 따로 계산한다."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import breadth_study as bs
from lab import winner_study as ws
from scripts.winner_null import world

KEPT = ["t", "col", "fifth", "cell", "year", "month", "signal", "grid", "valid", "market", *(f"{p}{k}{h}" for h in (60, 250) for p in ("", "e_", "g_") for k in ws.OUT), "how60", "how250"]


@pytest.fixture(scope="module")
def w():
    x = world(4, n=120, first="2012-06-01")
    x.s0 = int(np.searchsorted(x.p.dates, pd.Timestamp("2014-06-02")))
    return x


@pytest.fixture(scope="module")
def raw(w):
    d = ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w))))
    return d[KEPT].assign(date=w.p.dates[d["t"]])


@pytest.fixture(scope="module")
def days(w):
    return bs.daily(w.p, w.b)


@pytest.fixture(scope="module")
def d(raw, days):
    return bs.join(raw, days)


@pytest.fixture(scope="module")
def out(d, days):
    return bs.analyse(d, days)


def test_the_line_of_a_day_by_hand(w, days):
    c = pd.DataFrame(w.p.close).ffill().to_numpy(float)
    r = np.log(w.p.close.astype(float))
    for t in (400, 1100, 2000, 2700):
        names = [j for j in range(c.shape[1]) if w.p.eligible[t, j] and np.isfinite(r[t - 60:t + 1, j]).sum() > 0 and np.isfinite(np.diff(r[t - 60:t + 1, j])).sum() >= 40]
        up = [j for j in names if c[t, j] / c[t - 60, j] - 1 >= .5]
        assert (days["names"][t], days["strong"][t]) == (len(names), len(up))
    b = days["share"].to_numpy()
    for t in (900, 2000, 2700):
        past = b[max(0, t - 1259):t + 1]
        past = past[np.isfinite(past)]
        rank = ((past < b[t]).sum() + ((past == b[t]).sum() + 1) / 2) / len(past)
        assert days["rank"][t] == pytest.approx(rank) and days["looked_back"][t] == len(past)
        assert days["state"][t] == (bs.RARE if rank <= 1 / 3 else bs.MIDDLE if rank <= 2 / 3 else bs.COMMON)
    spy = w.p.spy
    t = 1500
    assert (days[bs.SPY200][t] == "위") == (spy[t] > spy[t - 199:t + 1].mean())
    down = spy[t] / spy[t - 251:t + 1].max() - 1
    assert days[bs.SPYHIGH][t] == ("−15% 아래" if down <= -.15 else "−15 – −5%" if down <= -.05 else "−5% 안")
    assert days["state"][:250].isna().all() and set(days["state"][600:]) == {bs.RARE, bs.MIDDLE, bs.COMMON}


def test_the_state_of_a_day_does_not_know_the_future(w, days):
    from lab import bigmove_study as bm
    k, p = 1800, w.p
    q = bm.Prices(p.dates[:k], p.symbols, p.open[:k], p.close[:k], p.volume[:k], p.eligible[:k], {}, p.spy[:k], cap_rank=p.cap_rank[:k])
    pd.testing.assert_frame_equal(bs.daily(q, ws.cc.Board(q)), days.iloc[:k])


def test_c13_comes_out_again_and_a_changed_value_is_noticed(w, raw, d):
    stored = ws.table_states(w, ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w)))), ws.Boot())
    check = bs.reproduce(d, stored)
    assert len(check) == 2 * 2 * 8 * 14 and check["ok"].sum() >= .95 * len(check) and check.loc[~check["ok"], "stored"].isna().all()     # not ok: a state that never occurred
    i = stored.index[(stored["state"] == bs.BREADTH) & (stored["horizon"] == 250) & (stored["sample"] == "강세 신호")][0]
    changed = stored.copy()
    changed.loc[i, "net"] += 1e-4
    assert (~bs.reproduce(d, changed)["ok"]).sum() == (~check["ok"]).sum() + 1


def test_a_wrong_day_is_refused(raw, days):
    with pytest.raises(SystemExit):
        bs.join(raw.assign(date=raw["date"] + pd.Timedelta(days=1)), days)


def test_parts_add_up_to_the_mean(d, out):
    public, private = out
    for h in bs.HORIZONS:
        x = d[d["signal"] & d["valid"] & d[f"net{h}"].notna() & d[f"e_net{h}"].notna()]
        for k, inside in bs.GROUPS.items():
            g = x[x["state"].isin(inside)]
            net, rel = g[f"net{h}"].mean(), (g[f"net{h}"] - g[f"e_net{h}"]).mean()
            row = public["summary"].query("horizon == @h and look == '전체' and state == @k").iloc[0]
            assert row["n"] == len(g) and row["net"] == pytest.approx(net) and row["rel"] == pytest.approx(rel) and row["n_win"] == (g[f"net{h}"] >= ws.WIN[h]).sum()
            for t in (private["years"], private["months"], public["years"], public["months"]):
                z = t[(t["horizon"] == h) & (t["state"] == k)]
                full = "only_counted" not in z or not z.loc[z.iloc[:, 0] == bs.FEW, "only_counted"].any()
                if full:
                    assert z["part_net"].sum() == pytest.approx(net) and z["part_rel"].sum() == pytest.approx(rel)
            z = public["bins"].query("horizon == @h and state == @k and who == '강세 신호'")
            assert z["n"].sum() == len(g) and z["share"].sum() == pytest.approx(1)
            if (z["n"] >= bs.SMALL).all():
                assert z["part_net"].sum() == pytest.approx(net)
        c = public["contrast"].query("horizon == @h and look == '전체'").iloc[0]
        assert c["net"] - c["e_net"] == pytest.approx(c["rel"])
        z = public["spy"].query("horizon == @h and state == '모두'")
        assert (z.groupby("spy_state")["n"].sum() == len(x)).all()


def test_single_names_of_the_pool_weigh_as_the_stored_mean(d, out):
    h = 250
    g = bs.sample(d, h)
    m = bs.pairs(d, g, h)
    assert np.average(m["net"], weights=m["w"]) == pytest.approx(g["e_net"].mean())
    twice = g["cell"].duplicated(keep=False)
    i = int(np.flatnonzero(twice)[0])                                             # two signals of one cell stand in each other's pool
    row = g.iloc[i]
    pool = d[(d["cell"] == row["cell"]) & d["valid"] & d["net250"].notna() & (d["col"] != row["col"])]
    assert sorted(m.loc[m["i"] == i, "net"]) == sorted(pool["net250"]) and pool["signal"].any()
    q = out[0]["quantiles"].query("horizon == 250 and state == '모두'").set_index("who")
    assert q.loc["비교 종목 하나하나", "mean"] == pytest.approx(g["e_net"].mean()) and q.loc["강세 신호", "q50"] == pytest.approx(g["net"].median())


def test_bins_put_winners_and_failures_in_whole_bins():
    v = np.array([-.5, -.4999, -.3, -.2999, 0, 1e-9, .5, .9999, 1, 2, 5])
    assert bs.bin_of(v, 250).tolist() == [0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 6] and len(bs.bin_names(250)) == 7
    assert bs.bin_of(np.array([-1 / 3, -.2, .5, 1]), 60).tolist() == [0, 1, 5, 6]


def test_top_trades_and_weighted_quantiles():
    v = np.arange(421.0)
    assert [bs.best(v, None, s).sum() for s in bs.TOPS] == [4, 21, 42] and bs.best(v, None, .01)[-4:].all()
    u, w = np.array([3.0, 1, 2]), np.array([.5, .25, .25])
    assert bs.quantile(u, w, [.25, .26, .5, .51]).tolist() == [1, 2, 2, 3]
    assert bs.best(u, w, .5).tolist() == [True, False, False]


def test_the_same_top_trades_leave_both_returns(d, out):
    h, g = 250, bs.sample(d, 250)
    gone = pd.concat([z.nlargest(int(np.floor(len(z) * .01 + .5)), "net") for _, z in g.groupby("state")]).index
    left = g.drop(gone)
    r = out[0]["reference"].query("horizon == 250").set_index("value")
    rare = left["state"] == bs.RARE
    assert r.loc["상대수익", "without_top_1pct"] == pytest.approx(left.loc[rare, "rel"].mean() - left.loc[~rare, "rel"].mean())
    assert r.loc["절대수익", "without_top_1pct"] == pytest.approx(left.loc[rare, "net"].mean() - left.loc[~rare, "net"].mean()) and r["removed"].iloc[0] == len(gone)


def test_episodes_and_leaving_one_out(d, out, days):
    g = pd.DataFrame({"t": [10, 12, 72, 133, 134, 400], "state": [bs.RARE] * 6})
    assert bs.episodes(g).to_numpy().tolist() == [[10, 72], [133, 134], [400, 400]]             # 60 apart stays, 61 apart starts a new one
    e, x = out[1]["episodes"].query("horizon == 250"), bs.sample(d, 250)
    r = e.iloc[len(e) // 2]
    t = days["date"].iloc[x["t"]].to_numpy()
    left = x[~((t >= r["from"]) & (t <= r["to"]))]
    assert len(left) == len(x) - r["n"] - r["n_other_states"]
    assert r["without_rel"] == pytest.approx(left.loc[left["state"] == bs.RARE, "rel"].mean() - left.loc[left["state"] != bs.RARE, "rel"].mean())
    assert e["n"].sum() == (x["state"] == bs.RARE).sum() and e["part_net"].sum() == pytest.approx(x.loc[x["state"] == bs.RARE, "net"].mean())


def test_small_cells_are_only_counted():
    t = pd.DataFrame({"horizon": 250, "state": bs.RARE, "year": [1, 2, 3, 4], "n": [10, 3, 4, 7], "days": 1, "net": [.1, .5, -.2, .3], "n_win": [1, 1, 0, 2], "part_net": [.01, .02, .03, .04], "median_net": .1})
    p = bs.hide(t, ["horizon", "state"], "year")
    assert p["only_counted"].tolist() == [False, True, True, False, False] and p.loc[1:2, ["net", "n_win", "part_net", "median_net"]].isna().all().all() and p["n"].tolist() == [10, 3, 4, 7, 7]
    s = p.iloc[-1]
    assert s["year"] == bs.FEW and s["net"] == pytest.approx((.5 * 3 - .2 * 4) / 7) and s["part_net"] == pytest.approx(.05) and s["n_win"] == 1
    one = bs.hide(t.iloc[:2], ["horizon", "state"], "year")
    assert one["only_counted"].tolist() == [False, True, True] and one.loc[1:, "net"].isna().all() and one["n"].tolist() == [10, 3, 3]


def test_public_tables_hold_no_small_cell_and_no_names(out):
    for name, t in out[0].items():
        assert not {"col", "symbol", "cell_id"} & set(t.columns), name
    for name in ("years", "months", "episodes", "kinds"):
        t = out[0][name]
        low = t[t["n"] < bs.SMALL]
        assert low["only_counted"].all() and low[["net", "rel", "part_net", "part_rel", "n_win"]].isna().all().all(), name
    t = out[0]["spy"]
    assert t.loc[t["n"] < bs.SMALL, ["net", "rel", "spy", "win"]].isna().all().all()


def test_spy_over_the_same_days_and_the_gaps(w, d, out):
    x, h = bs.sample(d, 60), 60
    a = x[x["state"] == bs.RARE]
    s = w.p.spy
    want = np.mean([s[t + 61] / s[t + 1] - 1 for t in a["t"]])
    assert out[0]["summary"].query("horizon == @h and look == '전체' and state == @bs.RARE")["spy"].iloc[0] == pytest.approx(want)
    o = out[0]["often"].set_index("state").loc[bs.RARE]
    t = np.sort(a["t"].unique())
    i = np.diff(t).argmax()
    assert o["longest_gap_sessions"] == np.diff(t).max() and (pd.Timestamp(o["gap_from"]), pd.Timestamp(o["gap_to"])) == (w.p.dates[t[i]], w.p.dates[t[i + 1]])
    m = out[0]["missed"].query("sample == '강세 신호' and horizon == 60 and state == @bs.RARE").iloc[0]
    assert m["missed_when_only_these_days"] == pytest.approx(1 - (a["net"] >= .5).sum() / (x["net"] >= .5).sum())


def test_a_shifted_calendar(d, days, out):
    g, window = bs.sample(d, 250), bs.signal_days(days)
    r = out[0]["shifts"].query("horizon == 250").iloc[17]
    s = window["state"].to_numpy()
    moved = pd.Series(np.roll(s, -int(r["shift"])), index=window["t"])
    now = g["t"].map(moved)
    assert r["rel"] == pytest.approx(g.loc[now == bs.RARE, "rel"].mean() - g.loc[now.isin([bs.MIDDLE, bs.COMMON]), "rel"].mean())
    z = out[0]["shifts"].query("horizon == 250")["shift"]
    assert z.min() >= bs.APART and len(window) - z.max() >= bs.APART and z.is_unique and len(z) == bs.SHIFTS


def test_a_second_calculation_of_the_states_is_refused(tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "days.parquet").write_bytes(b"")
    with pytest.raises(SystemExit, match="이미 계산"):
        bs.run(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, "")


def test_the_whole_run_from_a_folder_of_prices(tmp_path, monkeypatch):
    """A made-up panel with names of other groups, rows of 2024 and delistings: the C-13 table comes out again and the files are written."""
    from lab import bigmove_study as bm
    from lab import clean_calendar as cc
    from lab import capital_study as cs
    small = world(4, n=120, first="2012-06-01")
    every = pd.bdate_range("2000-01-03", "2024-02-29")
    every = every[cc.sessions_of(every)]
    late = int((every > "2023-12-31").sum())
    T, dates = len(small.p.dates), every[-late - len(small.p.dates):]
    mine = [s for s in map(str, range(10001, 13000)) if bm.group_of(s) == 0][:120]
    other = [s for s in map(str, range(10001, 13000)) if bm.group_of(s) == 1][:3]
    p = bm.Prices(dates[:T], np.array(mine), small.p.open, small.p.close, small.p.volume, small.p.eligible, {}, small.p.spy, cap_rank=small.p.cap_rank)
    w = ws.World(p, small.event)
    panel = tmp_path / "panel"
    panel.mkdir()
    grow = lambda x: np.vstack([x, np.repeat(x[-1:], late, axis=0)])
    for f, x in {"open": p.open, "close": p.close, "volume": p.volume, "extra_cap_rank": p.cap_rank}.items():
        t = pd.DataFrame(grow(x), dates, mine).assign(**{s: np.float32(7) for s in other})
        (t.assign(**{bm.BENCHMARK: np.r_[p.spy, np.full(late, p.spy[-1])]}) if f == "close" else t).to_parquet(panel / f"{f}.parquet")
    pd.DataFrame({"symbol": mine, "delist_code": np.nan, "name": ""}).to_csv(panel / "info.csv", index=False)
    gone = [j for j, e in enumerate(small.event) if e < cs.NEVER]
    fix = pd.DataFrame({"symbol": [mine[j] for j in gone], "how": "normal", "at": [small.event[j] - 1 for j in gone], "code": 200, "bad": False, "assumed": False, "main": np.nan, "low": np.nan, "standard": np.nan})
    d = ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w))))
    files = {k: tmp_path / f"{k}.parquet" for k in ("trades", "eligible", "fix")}
    d[KEPT].assign(date=dates[d["t"]]).to_parquet(files["trades"]), pd.DataFrame(p.eligible, dates[:T], mine).to_parquet(files["eligible"]), fix.to_parquet(files["fix"])
    ws.table_states(w, d, ws.Boot()).to_csv(tmp_path / "states.csv", index=False, float_format="%.6g")
    both = d["signal"] & d["valid"] & d["net250"].notna() & d["e_net250"].notna()
    monkeypatch.setattr(bs, "EXPECTED", {"rows": len(d), "sessions": T, "signals": int(both.sum()), "eligible_cells_1994_on": int(p.eligible.sum())})
    asked, real = [], bm.read_wide
    monkeypatch.setattr(bm, "read_wide", lambda path, symbols: asked.append(set(symbols)) or real(path, symbols))
    out = tmp_path / "out"
    go = lambda: bs.run(panel, files["eligible"], files["eligible"], files["fix"], files["trades"], tmp_path, out, "abc", lambda *_: None)
    go()
    assert (out / "public" / "DONE").exists() and pd.read_csv(out / "public" / "check.csv")["ok"].all()
    assert json.loads((out / "public" / "meta.json").read_text(encoding="utf-8"))["trades_calculated"] is False
    with pytest.raises(SystemExit, match="이미 계산"):
        go()
    days = pd.read_parquet(out / "private" / "days.parquet")
    pd.testing.assert_frame_equal(days, bs.daily(p, w.b))
    assert days["date"].iloc[-1] <= pd.Timestamp("2023-12-31") and not set(other) & set().union(*asked)


def test_nothing_is_made_when_c13_does_not_come_out(tmp_path, raw, days, w):
    trades = tmp_path / "trades.parquet"
    raw.to_parquet(trades)
    out = tmp_path / "out"
    (out / "private").mkdir(parents=True), (out / "public").mkdir()
    days.to_parquet(out / "private" / "days.parquet")
    (out / "private" / "meta_states.json").write_text(json.dumps({"counts": {}, "inputs": {"trades.parquet": bs.sha(trades)}}), encoding="utf-8")
    ws.table_states(w, raw.assign(**{f: 0.0 for f in ws.FEATURES}), ws.Boot()).to_csv(tmp_path / "states.csv", index=False)
    with pytest.raises(SystemExit, match="재현되지 않음"):
        bs.tables(trades, tmp_path, out, lambda *_: None)
    assert {f.name for f in (out / "public").iterdir()} == {"check.csv"}
