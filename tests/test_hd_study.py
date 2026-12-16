"""H-D runner (lab/hd_study.py) on its synthetic panel: the pipeline runs end to end, does not depend on how the paths
are split into chunks, refuses a second main run, and its factor tables agree with brute-force values."""
import json

import numpy as np
import pandas as pd

from lab import hd_core as H
from lab import hd_study as S


def _run(tmp, *extra):
    S.main(["--dry", "--out", str(tmp), "--paths", "6", "--workers", "1", *extra])
    return json.loads((tmp / "publish" / "summary.json").read_text(encoding="utf-8"))


def test_dry_pipeline_and_chunks(tmp_path):
    a = _run(tmp_path / "a", "--chunk", "6")
    b = _run(tmp_path / "b", "--chunk", "2")
    assert a["grade"] in {"판정 불가", "위험 부담 증가(판정 보류)", "통과 아님", "통과", "약한 증거"}
    assert a["inputs"]["n_paths"] == 6 and a["period"][0] == "1994-01"
    assert a["overlap"]["passed"] and len(a["overlap"]["features"]) == 6
    pa, pb = (pd.read_csv(t / "publish" / "paths.csv") for t in (tmp_path / "a", tmp_path / "b"))
    assert np.allclose(pa.to_numpy(), pb.to_numpy(), rtol=0, atol=1e-12)
    assert (pa["match"] <= 1).all() and (pa["match"] > 0).all()
    assert np.allclose(pa[["level0", "level1", "level2"]].sum(axis=1), pa["match"], atol=0.2)  # both are shares of the planned slots
    acc = pd.read_csv(tmp_path / "a" / "publish" / "accounts.csv")
    full = acc[acc["account"] == "H-D 전체 계좌"].set_index("cost_mult")["cagr"]
    assert full[0.0] > full[1.0] > full[1.5] > full[2.0]  # more cost, less return
    # a second call never recomputes the main run
    before = (tmp_path / "a" / "publish" / "summary.json").read_bytes()
    _run(tmp_path / "a", "--chunk", "3")
    assert (tmp_path / "a" / "publish" / "summary.json").read_bytes() == before


def test_factors_against_brute_force():
    X = S.dry_inputs(n=110, years=2, endings=False)
    ret, mkt, peer = S.daily_factors(X)
    d, i = 300, 17
    r = X["close"][d].astype(float) / X["close"][d - 1].astype(float) - 1.0
    assert np.allclose(ret[d], r, atol=1e-6)
    el = X["elig"][d]
    assert np.isclose(mkt[d], r[el].mean(), atol=1e-6)
    same = el & (X["sic2"][d] == X["sic2"][d, i])
    same[i] = False
    assert same.sum() == 9 and np.isnan(peer[d, i])  # 10 per industry: nine others are not enough
    X = S.dry_inputs(n=330, years=2, endings=False)
    ret, mkt, peer = S.daily_factors(X)
    r = X["close"][d].astype(float) / X["close"][d - 1].astype(float) - 1.0
    same = X["elig"][d] & (X["sic2"][d] == X["sic2"][d, i])
    same[i] = False
    assert np.isclose(peer[d, i], r[same].mean(), atol=1e-6)
    mid, last, labels = S.month_table(X["dates"])
    assert labels[0] == "1991-01" and last[0] == np.flatnonzero(X["dates"].month == 1)[np.flatnonzero(X["dates"].year[X["dates"].month == 1] == 1991)[-1]]
    mret, mmkt, mpeer = S.monthly_factors(X, mid, last)
    m = 14
    want = X["close"][last[m]].astype(float) / X["close"][last[m - 1]].astype(float) - 1.0
    assert np.allclose(mret[m], want, atol=1e-6)
    el = X["elig"][last[m - 1]]
    assert np.isclose(mmkt[m], want[el].mean(), atol=1e-6)
    same = el & (X["sic2"][last[m - 1]] == X["sic2"][last[m - 1], i])
    same[i] = False
    assert np.isclose(mpeer[m, i], want[same].mean(), atol=1e-6)
    assert H.WINDOW - H.SKIP == 231 and len(range(1000 - 251, 1000 - 20)) == 231
