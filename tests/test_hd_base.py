"""Control-account table (lab/hd_base.py, design docs/research/lab/2026-12-21_hd_base_design.md): hand checks of the
slot assignment and the ordered verdict, the per-account slicing against the follow-up's plan, and a dry run."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lab import hd_base as Bm
from lab import hd_follow as F


def test_slots_follow_one_priority_order():
    """The design's hand check: priority A → B → C, two slots. X = {A}: d holds A · B, d′ holds B · C.
    Next quarter X = {B}: d is unchanged, d′ sells B and takes A."""
    A_, B_, C_ = 0, 1, 2
    order = np.array([A_, B_, C_, 3])
    elig = np.array([[1, 1, 1, 0], [1, 1, 1, 0]], bool)
    x = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], bool)
    d, left_d = Bm.assign_slots(elig, order, 2)
    dx, left_x = Bm.assign_slots(elig & ~x, order, 2)
    assert [h.tolist() for h in d] == [[A_, B_], [A_, B_]] and left_d.tolist() == [0, 0]
    assert [h.tolist() for h in dx] == [[B_, C_], [A_, C_]] and left_x.tolist() == [0, 1]


def test_slots_keep_holdings_and_leave_cash_when_short():
    order = np.array([3, 2, 1, 0])
    cand = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]], bool)
    hold, left = Bm.assign_slots(cand, order, 2)
    # a better-priority candidate (3, 2) does not push out a held name; a name that leaves the list frees its slot
    assert [h.tolist() for h in hold] == [[0, 1], [0, 1], [2, 3], [3]] and left.tolist() == [0, 0, 2, 1]


def _x(**kw):
    base = {"repro_ok": True, "n_paths": 1000, "u1_d": 0.01, "u1_x": 0.01, "v": 1.0, "m": 0.0, "delta": 0.0, "wins": 500, "h1": 0.001, "h2": 0.001}
    return {**base, **kw}


def test_verdict_follows_the_table_order():
    cat = lambda **kw: Bm.verdict(_x(**kw))[0]  # noqa: E731
    assert cat(repro_ok=False, delta=0.03, wins=1000) == "판정 불가"
    assert cat(u1_x=0.051, delta=0.03, wins=1000) == "판정 불가"
    assert cat(delta=0.03, wins=1000, v=1.16) == "위험 부담 증가(판정 보류)"  # risk first, even with the return threshold met
    assert cat(delta=0.03, wins=1000, m=-0.051) == "위험 부담 증가(판정 보류)"
    assert cat(delta=0.01, wins=950) == "수익 개선"  # the boundary itself
    assert cat(delta=0.012, wins=949) == "구분 안 됨"  # … only because the risk condition of category 3 is not met either
    assert "승리 수 미달" in Bm.verdict(_x(delta=0.012, wins=949))[1]
    assert cat(delta=0.012, wins=949, v=0.84) == "위험만 낮춤"
    assert cat(delta=0.012, wins=949, m=0.05) == "위험만 낮춤"
    assert cat(delta=-0.0099, wins=100, v=0.85) == "위험만 낮춤"
    assert cat(delta=-0.01, wins=50, h1=-0.01, h2=-0.01, v=0.80) == "수익 악화"  # Δ ≤ −1.0 is outside category 3
    assert cat(delta=-0.02, wins=51, h1=-0.01, h2=-0.01) == "구분 안 됨"
    assert cat(delta=0.02, wins=1000, h2=-0.001) == "구분 안 됨"
    assert cat(delta=0.004, wins=700) == "구분 안 됨"


def test_risk_match_uses_only_the_past():
    rng = np.random.default_rng(0)
    n = 21 * 30
    month_end = np.arange(20, n, 21)
    own, other = 1 + rng.normal(0, 0.02, n), 1 + rng.normal(0, 0.01, n)
    cash = np.full(n, 0.0001)
    g, w = Bm.risk_match(own, other, cash, month_end, 0.0033)
    k0 = int(np.flatnonzero(month_end >= 251)[0])
    assert (w[:k0] == 1.0).all() and (g[:month_end[k0] + 1] == own[:month_end[k0] + 1]).all()
    i = int(month_end[k0])
    sd = lambda x: x[i - 251:i + 1].std(ddof=1)  # noqa: E731
    assert w[k0] == pytest.approx(sd(other - 1) / sd(own - 1))
    j = i + 1  # first trading day of the next month: old weight (1) on the return, the fee of the change
    assert g[j] == pytest.approx(own[j] - (1 - w[k0]) * 0.0033)
    assert g[j + 1] == pytest.approx(1 + w[k0] * (own[j + 1] - 1) + (1 - w[k0]) * 0.0001)
    own2 = own.copy()
    own2[i + 30:] = 1.5  # the future does not change what was decided
    g2, w2 = Bm.risk_match(own2, other, cash, month_end, 0.0033)
    assert w2[k0] == w[k0] and (g2[:i + 30] == g[:i + 30]).all()
    assert (Bm.risk_match(other, own, cash, month_end, 0.0005)[1] == 1.0).all()  # the calmer side is left alone


def test_ivol_window_equals_the_registered_screen():
    from lab import screens
    from lab.data import BENCHMARK
    X = F.dry_inputs()
    cols = np.flatnonzero(X["elig"][900])
    df = pd.DataFrame(X["close"].astype(float), columns=[int(c) for c in range(X["close"].shape[1])])
    df[BENCHMARK] = X["spy"]
    full = screens._ivol(SimpleNamespace(close=df)).iloc[900].to_numpy()[cols]
    iv = Bm.ivol_at(X, 900, cols)
    np.testing.assert_allclose(iv, full, rtol=1e-9, equal_nan=True)
    ex = Bm.excluded(iv)
    assert 0.29 < ex.mean() < 0.31 and np.nanmin(iv[ex]) > np.nanmax(iv[~ex & np.isfinite(iv)])


def test_universe_line_by_hand():
    """Two stocks, equal weight, 1% cost: the first restore pays 1% of the traded value, a name without an open is
    left alone, an ended series becomes cash."""
    T = 8
    ffc = np.array([[10, 20], [11, 20], [11, 22], [12.1, 22], [12.1, np.nan], [12.1, np.nan], [12.1, np.nan], [12.1, np.nan]], np.float32)
    ffc[4:, 1] = 22
    opn = np.array([[np.nan] * 2, [10, 20], [11, 20], [11, 22], [12.1, np.nan], [12.1, np.nan], [12.1, np.nan], [12.1, np.nan]], np.float32)
    B = {"open": opn, "ffc": ffc, "traded": np.ones((T, 2), bool), "cash": np.zeros(T), "last": np.array([T - 1, 3]), "code": None, "off": 0, "end": T}
    cand = np.ones((2, 2), bool)
    g, turn = Bm.universe_line(B, np.array([1, 5]), T, cand, None, 5.0)  # 5 × 0.002 = 1%
    V = np.cumprod(g)
    # day 1: budget 1, fee 1% of what is bought: targets 0.99 × (1 − 0.01 × …) → invested x with x + 0.01x = 1 (to first order)
    assert V[0] == pytest.approx((1 - 0.01) * (0.5 * 1.1 + 0.5 * 1.0), rel=2e-4)
    # stock 1 ends on row 3 at 22: its value is cash on row 5, and the whole account goes to stock 0 for a 1% fee on that part
    v4 = V[3]
    assert V[4] == pytest.approx(v4 - 0.01 * (v4 * (20 * 22 / 20) / (10 * 12.1 / 10 + 20 * 22 / 20)), rel=2e-3)
    g0, _ = Bm.universe_line(B, np.array([1, 5]), T, cand, None, 0.0)
    assert np.cumprod(g0)[-1] == pytest.approx(0.5 * 1.21 + 0.5 * 1.1)


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    root = tmp_path_factory.mktemp("hd_base")
    r1, fo, out = str(root / "r1"), str(root / "follow"), str(root / "out")
    F.main(["--round1", r1, "--out", fo, "--dry", "--paths", "2", "--chunk", "2", "--workers", "1", "--only", "F0"])
    return r1, fo, out


def test_per_account_slicing_reproduces_the_follow_up(dry):
    """A7 on the synthetic panel: the follow-up's own plan (all signal stocks cut at once) and this runner's
    per-account columns give the same account, number for number."""
    r1, fo, out = dry
    a = SimpleNamespace(round1=r1, follow=fo, out=out, dry=True, panel=None)
    X = Bm.inputs(a)
    adv, _, _ = F.adv21(X["close"], X["dv"])
    v, keep = Bm.repro_value(a, X, adv)
    P, AL = F.plan_for(SimpleNamespace(out=fo, dry=True), X, "F0", Bm.follow_lists(a), adv)
    ref = F.account_row(P, AL, [np.sort(q["picks"]) for q in P["months"]], {"L": "L1", "p": 0.01, "whole": True})
    assert v == ref["cagr"][1]
    used = P["used"]
    mine = Bm.slice_al(keep["B"], used)
    for k in ("open", "ffc", "traded", "f", "adv", "cost", "cost_lag", "last"):
        np.testing.assert_array_equal(np.asarray(mine[k]), np.asarray(AL[k]), err_msg=k)


def test_dry_run(dry):
    r1, fo, out = dry
    args = ["--round1", r1, "--follow", fo, "--out", out, "--dry", "--paths", "6", "--chunk", "2", "--workers", "1"]
    Bm.main(args + ["--stage", "repro,slots,lines"])
    st = json.loads(open(f"{out}/status.json", encoding="utf-8").read())
    assert st["repro"]["ok"] and abs(st["repro"]["diff"]) <= 1e-9
    sl = Bm.load_slots(SimpleNamespace(out=out))
    assert (sl["x"] & ~sl["elig"]).sum() == 0 and 0.25 < sl["x"].sum() / sl["elig"].sum() < 0.31
    # a run that is cut off continues from its chunks and gives the same table
    Bm._G.clear()
    Bm.main(args + ["--stage", "accounts,report"])
    tab = pd.read_csv(f"{out}/publish/table.csv")
    s = json.loads(open(f"{out}/publish/summary.json", encoding="utf-8").read())
    assert s["verdict"] in Bm.CATEGORIES and s["stats"]["N30·L1"]["n_paths"] == 6 and s["stopped"] is None
    assert {"a SPY 보유", "b 시총가중", "c′ 동일비중 (제외)", "d 실행 계좌 N30·L1", "d′ (제외) 실행 계좌 N100·L1"} <= set(tab["line"])
    assert tab["cagr"].notna().all() and (tab["mdd"] <= 0).all()
    paths = pd.read_csv(f"{out}/publish/paths.csv")
    assert len(paths) == 6 and s["stats"]["N30·L1"]["delta"] == pytest.approx(float(np.median(paths["cagr_dx"] - paths["cagr_d"])))
    row = tab[tab["line"] == "d 실행 계좌 N30·L1"].iloc[0]
    assert 0 < row["slots_filled"] <= 1 and row["cagr_x0"] >= row["cagr"] >= row["cagr_x2"]


def test_accounts_resume_from_chunks(dry, tmp_path):
    r1, fo, out = dry
    o2 = str(tmp_path / "o2")
    args = ["--round1", r1, "--follow", fo, "--out", o2, "--dry", "--chunk", "2", "--workers", "1"]
    Bm.main(args + ["--paths", "6", "--stage", "repro,slots"])
    a = SimpleNamespace(round1=r1, follow=fo, out=o2, dry=True, panel=None, paths=6, chunk=2, workers=1)
    X = Bm.inputs(a)
    adv, _, _ = F.adv21(X["close"], X["dv"])
    sl = Bm.load_slots(a)
    off, end = int(sl["t"][0]), int(sl["end"])
    Bq, fr = Bm.base_arrays(X, adv, off, end), Bm.frame(X, off, end)
    import pathlib
    pdir = pathlib.Path(o2) / f"_parts_v{Bm.VERSION}"
    pdir.mkdir()
    Bm._G.update(B=Bq, fr=fr, slots=sl, spy_g=Bm.spy_growth(X, off, end), parts=str(pdir))
    Bm._chunk((2, 4))  # as if an earlier run had been cut off after this chunk
    Bm._G.clear()
    Bm.stage_accounts(a, X, Bq, fr)
    Bm.main(args + ["--paths", "6", "--stage", "report"])
    t1, t2 = pd.read_csv(f"{out}/publish/paths.csv"), pd.read_csv(f"{o2}/publish/paths.csv")
    pd.testing.assert_frame_equal(t1, t2)


def test_spy_line_carries_missing_closes():
    spy = np.array([100.0, 101.0, np.nan, 103.0, 104.0])
    X = {"spy": spy, "spy_open": np.array([np.nan, 100.5, np.nan, 102.0, 103.0])}
    g = Bm.spy_growth(X, 0, 5)
    assert np.isfinite(g).all() and g[1] == 1.0 and np.prod(g) == pytest.approx(104.0 / 100.5 * (1 - Bm.SPY_BP))
    X["spy_open"][1] = np.nan  # no open on the first trade day: the close before it
    assert np.prod(Bm.spy_growth(X, 0, 5)) == pytest.approx(104.0 / 100.0 * (1 - Bm.SPY_BP))
    assert Bm.spy_missing(X, 0, 5) == {"close": 1, "first_open": True}
