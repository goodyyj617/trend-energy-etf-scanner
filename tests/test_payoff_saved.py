"""lab/payoff_saved.py: the payoff numbers against direct sums, and one run on synthetic event rows."""
import numpy as np
import pandas as pd

from lab import bigmove_study as bm
from lab import edge_confirm as ec
from lab import path_study as ps
from lab import payoff_saved as pf
from tests.test_edge_confirm import board, jumpy


def test_payoff_identities():
    x = np.array([-0.2, -0.1, 0.0, 0.05, 0.1, 0.9] * 20)
    r = pf.payoff(x)
    assert np.isclose(r["win"], 0.5) and np.isclose(r["gain"], 0.35) and np.isclose(r["loss"], -0.1) and np.isclose(r["payoff"], 3.5)
    assert np.isclose(r["mean"], r["win"] * r["gain"] + (1 - r["win"]) * r["loss"])
    assert np.isclose(r["top5_net"], 6 * 0.9 / x.sum()) and np.isclose(r["without5"], np.sort(x)[:-6].mean())
    assert (r["payoff"] > r["even"]) == (r["mean"] > 0)


def test_no_edge_matches_a_simulation():
    s = np.array([0.012, 0.043] * 10)
    z = np.random.default_rng(1).normal(size=(200_000, len(s))) * s * np.sqrt(60) - s**2 * 30
    r, n = pf.payoff((np.expm1(z)).ravel()), pf.no_edge(s, 60)
    assert abs(r["win"] - n["noedge_win"]) < 0.002 and abs(r["payoff"] - n["noedge_payoff"]) < 0.02
    assert n["noedge_payoff"] > 1.1                                   # no edge at all, and still above one


def test_run_on_synthetic_rows(tmp_path):
    p = jumpy(n=260)
    d, every, _ = ec.collect(board(p), 0)
    (tmp_path / "e").mkdir(), (tmp_path / "p").mkdir()
    d.to_parquet(tmp_path / "e/events_0.parquet"), every.to_parquet(tmp_path / "e/rises_0.parquet")
    ps.run(bm.dry_prices(), tmp_path / "path", {"source": "synthetic"}, log=lambda *_: None, cases=0)
    pf.run(tmp_path / "e", tmp_path / "path/private", tmp_path / "o")
    out = tmp_path / "o/public"
    t = pd.read_csv(out / "payoff.csv")
    assert (t["n"] >= pf.LEAST).all() and not {"symbol", "date", "col"} & set(t.columns)
    a = t[(t["event"] == "초기") & (t["split"] == "전체") & (t["h"] == 60)].iloc[0]
    q = d[d["question"] == "Q1"]
    q = q[np.isfinite(q["rel60"])]
    assert a["n"] == len(q) and np.isclose(a["mean"], q["ret60"].mean(), atol=1e-6) and a["payoff_low"] <= a["payoff"] <= a["payoff_high"]
    assert np.isclose(pd.read_csv(out / "mix.csv").groupby("event")["share"].sum(), 1).all()
    assert len(pd.read_csv(out / "strength.csv")) and len(pd.read_csv(out / "adverse.csv")) and len(pd.read_csv(out / "units.csv"))
