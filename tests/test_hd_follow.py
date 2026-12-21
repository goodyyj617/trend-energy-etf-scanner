"""H-D follow-up runner (lab/hd_follow.py): the repaired list, the signal sets, the wording rules and a dry run."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lab import hd_follow as F
from lab import hd_study as S


def test_repaired_dollar_volume_rule():
    """A date without any price no longer switches the filter off, and fewer than 15 priced days fail."""
    T = 80
    close = np.full((T, 3), 10.0)
    close[30] = np.nan  # no price at all on this date
    close[40:50, 2] = np.nan  # the third stock has a gap of its own
    dv = np.zeros((T, 3))
    dv[:, 0], dv[:, 1], dv[:, 2] = 2e6, 5e5, 2e6
    adv, cnt, valid = F.adv21(close, dv)
    ok = F.passes(adv, cnt, valid, 1e6)
    assert not valid[30] and valid.sum() == T - 1
    assert adv[35, 0] == pytest.approx(2e6) and cnt[35, 0] == 21  # the window skips the empty date
    assert ok[35, 0] and not ok[35, 1] and not ok[30].any()
    old = pd.DataFrame(np.where(np.isfinite(close), dv, np.nan)).rolling(21, min_periods=21).mean() < 1e6
    assert not old.iloc[35, 1]  # the stored rule let the thin stock through after the empty date
    assert cnt[49, 2] == 11 and not ok[49, 2] and cnt[65, 2] == 16 and ok[65, 2]  # 11 priced days fail, 16 pass
    assert adv[30, 0] == adv[29, 0]  # carried over the empty date (the fill cap of the next day reads it)


def test_lists_use_the_registered_screens():
    from lab import basis_study
    X = F.dry_inputs()
    stocks = [str(p) for p in X["permno"]]
    with np.errstate(all="ignore"):
        rawv = np.where(X["rawc"] > 0, X["dv"] / X["rawc"], 0.0)
    panel = F.light_panel(X["dates"], stocks, X["close"], X["member"], X["rawc"], rawv)
    ok, _ = basis_study.eligible_parts(panel)
    assert (ok[stocks].to_numpy() == F.old_list(X["parts"])).all()
    assert X["elig"].sum() > 0 and (X["parts"]["lt5"] & X["member"]).sum() > 0


def test_same_list_gives_the_registered_signals(tmp_path):
    X = S.dry_inputs()
    S.stage_signals(SimpleNamespace(out=str(tmp_path), dry=True), X)
    F.make_signals(SimpleNamespace(dry=True), X, X["elig"], F.factors(X, X["elig"]), tmp_path / "again")
    pd.testing.assert_frame_equal(S._read(tmp_path / "signals.parquet"), S._read(tmp_path / "again" / "signals.parquet"))


def test_configs_and_sets():
    c = F.configs()
    assert len(c) == 31 and len({x["id"] for x in c}) == 31
    assert sum(x["row"] == "F1" for x in c) == 16 and sum(x["row"] == "F2" for x in c) == 8
    assert len(F.set_names()) == 13 and {x["set"] for x in c} == set(F.set_names())
    assert F.cells()["V138k"] == (5.0, pytest.approx(690000 / 5, rel=1e-3))
    assert all(x["base"] in {y["id"] for y in c if y["row"] == "F0-4"} for x in c if "base" in x)


def test_axis_wording():
    """검산 10 and the 개정 3 examples."""
    assert F.axis_wording(["커짐", "커짐", "구분 안 됨"]) == "일부 칸만 커짐, 축 결론 아님"
    assert F.axis_wording(["커짐", "짝짓기에 따라 다름", "보류"]) == "한 칸만(근거 아님)"
    assert F.axis_wording(["보류", "보류", "커짐", "커짐"]) == "커짐(절반 보류)"
    assert F.axis_wording(["커짐", "커짐", "보류(기준 보류)", "보류"]) == "커짐(절반 보류)"
    assert F.axis_wording(["커짐", "보류", "보류(기준 보류)", "보류"]) == "판정 보류"
    assert F.axis_wording(["커짐", "줄어듦", "구분 안 됨"]) == "엇갈림"
    assert F.axis_wording(["구분 안 됨", "짝짓기에 따라 다름"]) == "구분 안 됨"


def test_filter_effect_needs_both_sides_and_both_halves():
    ok = {"state": "통과", "d1": 0.05, "h1": 0.05, "h2": 0.05}
    base = {"state": "통과", "d1": 0.035, "h1": 0.03, "h2": 0.04}
    assert F.effect_state(ok, base)[0] == "커짐"
    assert F.effect_state({**ok, "h2": 0.03}, base)[0] == "구분 안 됨"  # the second half moves the other way
    assert F.effect_state({**ok, "d1": 0.04}, base)[0] == "구분 안 됨"  # 0.5 %p
    assert F.effect_state(ok, {**base, "state": "체결 제약으로 판정 보류"})[0] == "보류(기준 보류)"
    assert F.effect_state({**ok, "state": "판정 불가"}, base)[0] == "보류"
    assert F.pair_state("커짐", "구분 안 됨") == "짝짓기에 따라 다름" and F.pair_state("커짐", "보류(기준 보류)") == "보류"


def test_dry_run(tmp_path):
    out = tmp_path / "out"
    args = ["--dry", "--round1", str(tmp_path / "r1"), "--out", str(out), "--paths", "2", "--chunk", "2", "--workers", "1", "--only", "F0,P3@1,P3@2"]
    F.main(args)
    st = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert st["f00"]["ok"] and st["f01"]["ok"] and st["recompute_ok"] and st["p2_ok"]
    rows = pd.read_csv(out / "publish" / "rows.csv")
    rk = rows[rows["matching"].isin(["R", "K"])]
    assert len(rk) == 30 and rk["id"].nunique() == 15  # F0-2 … F0-4 (7) and the $3 floor (8), both matchings
    f02 = rk[rk["row"] == "F0-2"]
    assert (f02["whole_loss_h"] == 0).all() and (f02["u1_h"] < 0.05).all()  # fractional shares, no cap: only a missing open is left
    assert (rk["u1_h"].between(0, 1) & rk["u1_c"].between(0, 1)).all()
    assert (rk[rk["row"] == "F0-3"]["whole_loss_h"] > 0).all()
    for f in ("universe.json", "sets.csv", "costs.csv", "matching.csv", "effects.csv", "axes.csv", "summary.json"):
        assert (out / "publish" / f).exists(), f
    # a second call changes nothing (every stage keeps what it has)
    before = (out / "publish" / "rows.csv").read_bytes()
    F.main(args)
    assert (out / "publish" / "rows.csv").read_bytes() == before


def test_list_check_is_redone_when_the_old_file_has_no_range(tmp_path):
    """2026-12-18: the first run compared 2024 too. A result without `check_range` is checked again and keeps what it found."""
    out = tmp_path / "out"
    args = ["--dry", "--round1", str(tmp_path / "r1"), "--out", str(out), "--stage", "universe"]
    F.main(args)
    f = out / "publish" / "universe.json"
    u = json.loads(f.read_text(encoding="utf-8"))
    assert u["recompute_ok"] and u["recomputed_differs"] == 0 and u["recomputed_missing_dates"] == 0 and u["differs_after_check_range"] == 0
    assert "first_check" not in u
    old = {k: v for k, v in u.items() if k != "check_range"}
    old.update(recompute_ok=False, recomputed_differs=7)
    f.write_text(json.dumps(old), encoding="utf-8")
    F.main(args)
    u2 = json.loads(f.read_text(encoding="utf-8"))
    assert u2["recompute_ok"] and u2["first_check"]["recomputed_differs"] == 7 and u2["first_check"]["recompute_ok"] is False
    before = f.read_bytes()
    F.main(args)
    assert f.read_bytes() == before


def test_ledger_continues_from_saved_chunks(tmp_path, monkeypatch):
    """A run cut off in the middle of a set gives the same table as one that was not."""
    base = ["--dry", "--paths", "4", "--chunk", "2", "--workers", "1", "--only", "F0"]
    a1 = base + ["--round1", str(tmp_path / "r1"), "--out", str(tmp_path / "one")]
    a2 = base + ["--round1", str(tmp_path / "r2"), "--out", str(tmp_path / "two")]
    F.main(a1)
    real, calls = F._chunk_l, []

    def cut(job):
        if calls:
            raise KeyboardInterrupt
        calls.append(job)
        return real(job)

    monkeypatch.setattr(F, "_chunk_l", cut)
    with pytest.raises(KeyboardInterrupt):
        F.main(a2)
    parts = tmp_path / "two" / "ledger" / "_parts" / "F0"
    assert len(list(parts.glob("*.pkl"))) == 1 and not (tmp_path / "two" / "ledger" / "F0.pkl").exists()
    monkeypatch.setattr(F, "_chunk_l", real)
    F.main(a2)
    assert not parts.exists()
    one, two = (pd.read_csv(tmp_path / d / "publish" / "rows.csv") for d in ("one", "two"))
    pd.testing.assert_frame_equal(one, two)
