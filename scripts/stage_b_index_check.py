"""Index-approximation check of Stage B (DECISIONS 80): how much of the passing results is SPY?

    python scripts/stage_b_index_check.py --drive "H:\\내 드라이브\\CRSP"

Reads only the saved equity curves of lab_crsp/combos_top3000 (no CRSP prices) and SPY + cash from
the lab's price cache. For the both-sample passing (combination, point) pairs and every point of
the top-5 combinations, per sample: beta, daily and monthly correlation, tracking error,
information ratio, CAPM alpha (annualised, over cash), monthly up/down capture, and for the long
sample the share of the excess return earned from 2017-08 on. Writes the aggregated table to
docs/research/lab/2026-10-26_index_check/ and figures to docs/research/lab/figures/index_check/.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab import figures  # noqa: E402
from lab.combo_study import COMBOS, combo_id, combo_label  # noqa: E402
from lab.crsp_study import SAMPLES  # noqa: E402
from lab.data import BENCHMARK, download_panel  # noqa: E402
from lab.metrics import _month_end_values  # noqa: E402

OUT = ROOT / "docs" / "research" / "lab" / "2026-10-26_index_check"
FIG = ROOT / "docs" / "research" / "lab" / "figures" / "index_check"
RECENT_START = SAMPLES["recent"][0]
NAMES = {k: SAMPLES[k][2] for k in SAMPLES}
LABELS = {combo_id(c): combo_label(c) for c in COMBOS}


def stats(eq: pd.Series, spy: pd.Series, cash: pd.Series, long_sample: bool) -> dict:
    eq = eq.dropna().astype(float)
    s = spy.reindex(eq.index).ffill()
    r, m = eq.pct_change(fill_method=None).iloc[1:], s.pct_change(fill_method=None).iloc[1:]
    c = cash.reindex(r.index).fillna(0.0)
    ok = r.notna() & m.notna()
    r, m, c = r[ok], m[ok], c[ok]
    beta = float(np.cov(r, m)[0, 1] / np.var(m, ddof=1))
    alpha = float(((r - c) - beta * (m - c)).mean() * 252)
    diff = r - m
    te = float(diff.std() * np.sqrt(252))
    rm = _month_end_values(eq).pct_change(fill_method=None).dropna()
    mm = _month_end_values(s).pct_change(fill_method=None).reindex(rm.index)
    up, dn = mm > 0, mm < 0
    out = {"beta": beta, "corr_daily": float(r.corr(m)), "corr_monthly": float(rm.corr(mm)), "tracking_error": te,
           "info_ratio": float(diff.mean() * 252 / te) if te > 0 else np.nan, "alpha": alpha,
           "up_capture": float(rm[up].mean() / mm[up].mean()), "down_capture": float(rm[dn].mean() / mm[dn].mean())}
    if long_sample:  # share of the cumulative log excess earned from the start of the recent sample on
        lx = np.log1p(r) - np.log1p(m)
        total = lx.sum()
        out["excess_share_recent"] = float(lx[lx.index >= RECENT_START].sum() / total) if abs(total) > 1e-9 else np.nan
        out["log_excess_total"] = float(total)
        out["log_excess_recent"] = float(lx[lx.index >= RECENT_START].sum())
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drive", required=True)
    a = ap.parse_args(argv)
    d = Path(a.drive) / "lab_crsp" / "combos_top3000"
    ref, _ = download_panel([BENCHMARK], "2024-01-31")
    spy, cash = ref.close[BENCHMARK], ref.cash
    rk = pd.read_csv(d / "ranks.csv")
    top5 = list(rk["combo"].head(5))
    both = pd.read_csv(d / "both_pass_points.csv")
    both_keys = set(zip(both["combo"], both["i"]))
    rows, curves = [], {}
    for smp in SAMPLES:
        cells = {Path(f).stem: pd.read_csv(f).set_index("i") for f in glob.glob(str(d / "combos" / smp / "*.csv"))}
        for f in glob.glob(str(d / "combos" / smp / "*_equity.parquet")):
            cid = Path(f).stem.removesuffix("_equity")
            if cid not in top5 and not any(k[0] == cid for k in both_keys):
                continue
            eqs = pd.read_parquet(f)
            for col in eqs:
                i = int(col)
                if cid not in top5 and (cid, i) not in both_keys:
                    continue
                eq = eqs[col].dropna().astype(float)
                row = {"sample": smp, "combo": cid, "i": i, "both_pass": (cid, i) in both_keys, "top5": cid in top5,
                       "goal_excess": float(cells[cid].loc[i, "goal_excess"]), "cagr": float(cells[cid].loc[i, "cagr"]),
                       "mdd": float(cells[cid].loc[i, "mdd"]), "layer": cells[cid].loc[i, "layer"],
                       **stats(eq, spy, cash, smp == "full")}
                rows.append(row)
                curves[(smp, cid, i)] = eq
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "points.csv", index=False)
    keys = ["beta", "corr_daily", "corr_monthly", "tracking_error", "info_ratio", "alpha", "up_capture", "down_capture"]
    bp = t[t["both_pass"]].groupby("sample")[keys + ["excess_share_recent"]].median()
    bp.to_csv(OUT / "both_pass_medians.csv")
    tc = t[t["top5"]].groupby(["combo", "sample"])[keys + ["goal_excess"]].median()
    tc.to_csv(OUT / "top5_medians.csv")
    print("both-pass medians\n", bp.round(3).to_string())
    print("top5 combo medians\n", tc.round(3).to_string())
    full_bp = t[(t["both_pass"]) & (t["sample"] == "full")]
    print("excess share from 2017-08 (both-pass, full sample):", full_bp["excess_share_recent"].describe().round(3).to_dict())
    print("both-pass full: points with negative log excess before 2017-08:",
          int(((full_bp["log_excess_total"] - full_bp["log_excess_recent"]) < 0).sum()), "of", len(full_bp))

    # where the long-sample excess came from: log excess per era, both-sample passing points
    eras = [("1993-02", "1998-12"), ("1999-01", "2003-12"), ("2004-01", "2016-12"), ("2017-01", "2023-12")]
    er = []
    for (smp, cid, i), eq in curves.items():
        if smp != "full" or (cid, i) not in both_keys:
            continue
        s = spy.reindex(eq.index).ffill()
        lx = np.log(eq).diff() - np.log(s).diff()
        er.append({f"{a}–{b}": float(lx.loc[a:b].sum()) for a, b in eras})
    era = pd.DataFrame(er)
    era.describe().to_csv(OUT / "era_log_excess.csv")
    print("log excess by era (both-pass, 1993-2023), median:", era.median().round(3).to_dict(),
          "share positive:", (era > 0).mean().round(2).to_dict())

    if not figures.available():
        return
    plt = figures._plt()
    # 1. beta vs excess
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, smp in zip(axes, SAMPLES):
        g = t[t["sample"] == smp]
        for lab_, sub, col in (("두 표본 통과 점", g[g["both_pass"]], figures.COLORS[1]),
                               ("상위 5개 조합의 나머지 점", g[~g["both_pass"]], figures.COLORS[0])):
            ax.scatter(sub["beta"], sub["goal_excess"] * 100, s=14, alpha=0.7, color=col, label=lab_)
        ax.axhline(0, color="#444", lw=0.7)
        ax.axvline(1, color="#d69e2e", lw=0.8, ls="--")
        ax.set_xlabel("SPY 대비 베타")
        ax.set_ylabel("SPY 대비 초과 CAGR (%p)")
        ax.set_title(NAMES[smp])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("베타와 초과 수익 (점선 = 베타 1)")
    figures._save(fig, FIG / "beta_vs_excess.png")
    # representative points: best worst-sample excess among both-pass points of the top 3 combinations
    piv = t[t["both_pass"]].pivot_table(index=["combo", "i"], columns="sample", values="goal_excess")
    piv["worst"] = piv.min(axis=1)
    reps = []
    for cid in top5[:3]:
        sub = piv.loc[cid] if cid in piv.index.get_level_values(0) else None
        if sub is not None and len(sub):
            reps.append((cid, int(sub["worst"].idxmax())))
    # 2. rolling 1y beta / correlation (long sample)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for j, (cid, i) in enumerate(reps):
        eq = curves[("full", cid, i)]
        r = eq.pct_change(fill_method=None)
        m = spy.reindex(eq.index).ffill().pct_change(fill_method=None)
        beta = r.rolling(252).cov(m) / m.rolling(252).var()
        corr = r.rolling(252).corr(m)
        name = f"{LABELS[cid]} (점 {i})"
        axes[0].plot(beta.index, beta, lw=1, color=figures.COLORS[j], label=name)
        axes[1].plot(corr.index, corr, lw=1, color=figures.COLORS[j], label=name)
    axes[0].axhline(1, color="#888", lw=0.7, ls="--")
    axes[0].set_ylabel("1년 롤링 베타")
    axes[1].set_ylabel("1년 롤링 상관")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.axvline(pd.Timestamp(RECENT_START), color="#d69e2e", lw=0.8, ls=":")
    axes[0].legend(fontsize=8)
    fig.suptitle("대표 점의 SPY 대비 1년 롤링 베타·상관 (1993–2023, 점선 = 2017-08)")
    figures._save(fig, FIG / "rolling_beta_corr.png")
    # 3. cumulative excess vs SPY (log), long sample
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for j, (cid, i) in enumerate(reps):
        eq = curves[("full", cid, i)]
        s = spy.reindex(eq.index).ffill()
        lx = np.log(eq / eq.iloc[0]) - np.log(s / s.iloc[0])
        ax.plot(lx.index, lx * 100, lw=1.1, color=figures.COLORS[j], label=f"{LABELS[cid]} (점 {i})")
    ax.axhline(0, color="#444", lw=0.7)
    ax.axvline(pd.Timestamp(RECENT_START), color="#d69e2e", lw=0.8, ls=":")
    ax.set_ylabel("SPY 대비 누적 초과 (로그, %)")
    ax.set_title("대표 점의 SPY 대비 누적 초과 수익 (1993–2023, 점선 = 2017-08)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    figures._save(fig, FIG / "cumulative_excess.png")
    print("representative points:", reps)


if __name__ == "__main__":
    main(sys.argv[1:])
