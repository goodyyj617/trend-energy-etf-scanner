"""52주 고가 실행안의 그림 두 장. 커밋된 C-13 집계표만 읽는다. 새 가격 계산 없음.

    python scripts/high52_plan_figures.py [FOLDER]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab import bigmove_study as bm  # noqa: E402
from lab.capital_figures import Page  # noqa: E402

LAB = ROOT / "docs" / "research" / "lab"
C13 = LAB / "2026-12-28_select_01"
GREY = "#8a8984"


def ledger(t: pd.DataFrame, h: pd.DataFrame, horizon: int, sample: str = "강세 신호") -> dict:
    """What leaves with the third of the signals farthest from the 52-week high. Money sums come from the 10-point bins of `hist`
    (middle of each bin), so they are approximate; counts and means are exact."""
    x = t[(t["sample"] == sample) & (t["horizon"] == horizon)]
    a = x[x["feature"].isna()].iloc[0]
    x = x[x["feature"] == "high"].set_index("third")
    far, rest = x.loc["하위 1/3"], x.loc[["가운데 1/3", "상위 1/3"]]
    b = h[(h["sample"] == sample) & (h["horizon"] == horizon) & (h["feature"] == "high") & (h["third"] == "하위 1/3")]
    mid = np.where(np.isinf(b["from"]), b["to"] - .05, (b["from"] + b["to"]) / 2)
    loss = float((b["n"] * np.where(mid < 0, mid, 0)).sum())
    return {"n": int(a["n"]), "out": int(far["n"]),
            "fail": round(a["fail"] * a["n"]), "fail_out": round(far["fail"] * far["n"]), "win": round(a["win"] * a["n"]), "win_out": round(far["win"] * far["n"]),
            "mean": a["mean"], "mean_out": far["mean"], "mean_rest": float((rest["mean"] * rest["n"]).sum() / rest["n"].sum()),
            "loss_out": loss, "gain_out": far["mean"] * far["n"] - loss}


def leaves(o: Page) -> None:
    t, h = o.read("thirds"), o.read("hist")
    fig, axes = o.plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, k in zip(axes, (60, 250)):
        r = ledger(t, h, k)
        rows = [("실패", r["fail_out"], r["fail"], GREY), ("큰 승자", r["win_out"], r["win"], bm.ORANGE)]
        for i, (name, out, every, color) in enumerate(rows):
            ax.barh(-i, 100 * out / every, .5, color=color)
            ax.annotate(f"{100 * out / every:.0f}%  ({every:,}건 중 {out:,}건)", (100 * out / every, -i), (6, 0), textcoords="offset points", va="center", fontsize=9, color=bm.INK)
        ax.axvline(100 / 3, color=bm.INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate("아무렇게나 1/3을 뺄 때 33%", (100 / 3, .62), (4, 0), textcoords="offset points", fontsize=8.5, color=bm.INK, va="center")
        ax.set_yticks([0, -1], [name for name, *_ in rows])
        ax.set_ylim(-1.5, .85)
        ax.set_xlim(0, 68)
        ax.set_xlabel("빠지는 비율 (%)", fontsize=9)
        ax.set_title(f"{k}거래일 보유 · 거래 평균 {100 * r['mean']:+.1f}% → {100 * r['mean_rest']:+.1f}%", loc="left", fontsize=10.5)
        ax.grid(axis="y", visible=False)
    o.save(fig, "1_leaves", "52주 고가에서 먼 1/3을 빼면 실패가 더 많이 빠지지만, 큰 승자도 1/3 넘게 함께 빠진다", "강세 신호 4,182건. 실패 = 60일 −20% / 250일 −30% 이하, 큰 승자 = 60일 +50% / 250일 +100% 이상")


def years(o: Page) -> None:
    y = o.read("years")
    y = y[y["horizon"] == 60]
    fig, ax = o.plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(len(y))
    ax.bar(x - .2, 100 * y["signal_net"], .38, color=bm.ORANGE, label="60일 +50% 강세 신호")
    ax.bar(x + .2, 100 * y["pool_net"], .38, color=GREY, label="같은 날 · 같은 변동성의 다른 종목")
    ax.axhline(0, color=bm.INK, linewidth=.8)
    ax.set_xticks(x, [f"{v % 100:02d}" for v in y["year"]])
    ax.set_xlabel("신호가 나온 해 (1994–2022)", fontsize=9)
    ax.set_ylabel("60거래일 평균 순수익 (%)", fontsize=9)
    ax.set_ylim(top=31)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    o.save(fig, "2_years", "강세 종목이었는지보다 언제 샀는지가 수익을 훨씬 크게 갈랐다", f"해마다의 평균. 강세 신호와 다른 종목은 거의 함께 오르내렸다 (상관 {np.corrcoef(y['signal_net'], y['pool_net'])[0, 1]:.2f})")


def main(folder: Path = LAB / "figures" / "high52_plan") -> None:
    o = Page(C13, folder, "C-13 저장된 집계표. 1/10 표본, 1994–2022년 신호, 비용 뒤 순수익")
    leaves(o)
    years(o)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:2]))
