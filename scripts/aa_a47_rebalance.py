"""A47: the user's portfolio, opening balance 5,000만 원, no deposits (redesign round 1; design: Drive
'Claude 설계안 R6' B, approved 2026-12-16).

    python scripts/aa_a47_rebalance.py --quick --out /tmp/a47_quick
    python scripts/aa_a47_rebalance.py --out docs/research/allocation/2026-12-16_a47_rebalance

A47-1: real Korean prices vs the proxy model, per product (own listing to the data end) and for the portfolio in the
window where all six are real. A47-2: quarterly full rebalancing vs the 5 %p band vs none, 16 start dates, hybrid
prices (real after listing, proxy before). Needs the real price files (python -m lab.aa_real fetch) and Yahoo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab import aa_a47 as A  # noqa: E402
from lab import aa_pricesets as PS  # noqa: E402

REP = PS.PriceSet("real", 60.0, "cd91")
CODES = list(A.WEIGHTS)
W = np.array([A.WEIGHTS[c] for c in CODES])


def arrays(p, start: str):
    close = p.close[CODES].ffill()
    first = close.apply(lambda s: s.first_valid_index()).max()
    idx = close.index
    dates = idx[idx >= max(pd.Timestamp(start), first)]
    rets = close.pct_change(fill_method=None).loc[dates].to_numpy()
    cash = p.cash.reindex(idx).fillna(0.0).loc[dates].to_numpy()
    return dates, rets, cash


def a47_1(real, model, info) -> tuple[pd.DataFrame, dict]:
    rows, own = [], {}
    for c in CODES:
        chain = info[c]["chain"]
        t0 = next((d for rc, d in chain if rc == info[c]["real"]), None)
        own[c] = t0
        row = {"코드": c, "상품": A.NAMES[c], "실제 가격 상품": info[c]["real"], "이어 붙인 상품": ";".join(rc for rc, _ in chain[:-1])}
        if t0 is not None:
            row.update(A.gap_stats(real.close[c].loc[t0:], model.close[c].loc[t0:]))
        rows.append(row)
    common = max(d for d in own.values() if d is not None) if all(d is not None for d in own.values()) else None
    port = {"common_start": None}
    if common is not None:
        out = {}
        for lab, p in (("실제", real), ("대용", model)):
            dates, rets, cash = arrays(p, str(common.date()))
            s = A.simulate(rets, dates, CODES, W, "full")
            out[lab] = {**A.five_metrics(s["value"], dates, cash), "최종": s["final"], "일수": len(dates)}
        port = {"common_start": str(common.date()), "end": str(real.close.index[-1].date()), **out}
    return pd.DataFrame(rows), port


def a47_2(p, starts: list[str]) -> tuple[pd.DataFrame, dict]:
    rows, curves = [], {}
    for s0 in starts:
        dates, rets, cash = arrays(p, s0)
        for mode in A.MODES:
            s = A.simulate(rets, dates, CODES, W, mode)
            m = A.five_metrics(s["value"], dates, cash)
            pre = A.simulate(rets, dates, CODES, W, mode, costs=np.zeros(len(CODES)))
            rows.append({"시작": str(dates[0].date()), "끝": str(dates[-1].date()), "방식": mode, **m,
                         "세전 최종": s["final"], "세후 최종": s["final_after_tax"], "세금": s["tax"], "비용": s["cost"],
                         "비용 없는 CAGR": A.five_metrics(pre["value"], dates, cash)["CAGR"],
                         "복원 횟수": s["events"], "연 회전율": s["turnover"], "5%p 이탈 기간": s["off_share"],
                         "금 계좌 현금(끝)": s["gold_cash_end"],
                         **{f"끝 비중 {A.NAMES[c]}": float(x) for c, x in zip(CODES, s["shares_end"])}})
            if s0 == starts[0]:
                curves[mode] = pd.Series(s["value"], index=dates)
    return pd.DataFrame(rows), curves


def verdict(t: pd.DataFrame) -> dict:
    g = {m: t[t["방식"] == m].reset_index(drop=True) for m in A.MODES}
    out = {}
    for a, b in (("full", "none"), ("full", "band"), ("band", "none")):
        wins, read = A.reading(g[a], g[b])
        d = g[a][["CAGR", "MDD", "Sharpe", "Sortino", "변동성"]] - g[b][["CAGR", "MDD", "Sharpe", "Sortino", "변동성"]]
        out[f"{a} vs {b}"] = {"wins": wins, "of": len(g[a]), "reading": read,
                              "median_diff": {k: float(v) for k, v in d.median().items()},
                              "sharpe_wins": int((d["Sharpe"] > 0).sum()), "mdd_wins": int((d["MDD"] > 0).sum()),
                              "cagr_wins": int((d["CAGR"] > 0).sum())}
    return out


def figures(out: Path, t: pd.DataFrame, curves: dict, gaps: pd.DataFrame) -> None:
    from lab import figures as F
    if not F.available():
        return
    plt = F._plt()
    fig_dir = ROOT / "docs" / "research" / "allocation" / "figures" / "a47_rebalance"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m, s in curves.items():
        ax.plot(s.index, s / 1e6, label=A.MODES[m], lw=1.2)
    ax.set_title("A47-2: 5,000만 원, 추가 적립 없음 (2000-09 시작, 상장 후 실제 · 상장 전 대용 가격)")
    ax.set_ylabel("합산 평가액 (백만 원, 세전)")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    F._save(fig, fig_dir / "equity.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    g = {m: t[t["방식"] == m].reset_index(drop=True) for m in A.MODES}
    x = np.arange(len(g["full"]))
    for a, (col, sc, lab) in zip(axes, (("CAGR", 100, "CAGR (%)"), ("MDD", 100, "MDD (%)"), ("Sharpe", 1, "Sharpe"))):
        for k, m in enumerate(A.MODES):
            a.bar(x + (k - 1) * 0.27, g[m][col] * sc, 0.27, label=A.MODES[m])
        a.set_xticks(x, [s[:4] for s in g["full"]["시작"]], rotation=60, fontsize=7)
        a.set_title(lab, fontsize=10)
    axes[0].legend(fontsize=7)
    fig.suptitle("A47-2: 시작일 16개별 세 방식 비교", fontsize=11)
    F._save(fig, fig_dir / "by_start.png")
    ok = gaps.dropna(subset=["실제 CAGR"]) if "실제 CAGR" in gaps else gaps.iloc[:0]
    if len(ok):
        fig, ax = plt.subplots(figsize=(8, 4))
        xx = np.arange(len(ok))
        ax.bar(xx - 0.2, ok["실제 CAGR"] * 100, 0.4, label="실제 가격")
        ax.bar(xx + 0.2, ok["대용 CAGR"] * 100, 0.4, label="대용 가격")
        ax.set_xticks(xx, [f"{n}\n{y}년" for n, y in zip(ok["상품"], ok["년"])], fontsize=8)
        ax.set_ylabel("겹치는 구간 CAGR (%)")
        ax.set_title("A47-1: 상품별 실제 가격 대 대용 가격 (상장일 이후)")
        ax.legend(fontsize=9)
        F._save(fig, fig_dir / "real_vs_proxy.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=1)  # accepted for the workflow's convention; not used
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real, info = PS.build(REP.prices, REP.hedge_bp, REP.cash, quirks=True)
    model, _ = PS.build("model", REP.hedge_bp, REP.cash)
    gaps, port = a47_1(real, model, info)
    gaps.to_csv(out / "a47_1_products.csv", index=False)
    starts = A.STARTS[:3] if a.quick else A.STARTS
    t, curves = a47_2(real, starts)
    t.to_csv(out / "a47_2_runs.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "a47_2_equity_first_start.csv", index_label="date")
    tm, _ = a47_2(model, starts[:1])
    tm.to_csv(out / "a47_2_model_first_start.csv", index=False)
    summary = {"price_set": REP.label, "weights": A.WEIGHTS, "start_krw": A.START_KRW, "data_end": str(real.close.index[-1].date()),
               "quick": bool(a.quick), "a47_1_portfolio": port, "a47_2": verdict(t),
               "own_real_start": {c: (str(d.date()) if d is not None else None)
                                  for c, d in ((c, next((dd for rc, dd in info[c]["chain"] if rc == info[c]["real"]), None)) for c in CODES)}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if not a.quick:
        figures(out, t, curves, gaps)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
