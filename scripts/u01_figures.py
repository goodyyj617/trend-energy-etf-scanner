"""U-01 메모의 그림 세 장. 커밋된 집계표(C-06, C-13)와 이항분포만 쓴다. 새 가격 계산 없음.

    python scripts/u01_figures.py [FOLDER]
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lab import bigmove_study as bm  # noqa: E402
from lab.capital_figures import Page  # noqa: E402

LAB = ROOT / "docs" / "research" / "lab"
STATE = "+50% 이상 오른 종목의 비율"
ORDER = {"지난 5년의 하위 1/3": "드문 날", "가운데 1/3": "가운데", "지난 5년의 상위 1/3": "흔한 날"}
GREY = "#8a8984"


def tail(least: int, n: int, p: float) -> float:
    """Chance of `least` or more right answers out of n when each is right with probability p."""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(least, n + 1))


def scarce(o: Page) -> None:
    t = o.read("states")
    t = t[(t["sample"] == "강세 신호") & (t["state"] == STATE)].set_index(["horizon", "value"])
    fig, axes = o.plt.subplots(1, 2, figsize=(11.5, 4.9))
    for ax, h in zip(axes, (250, 60)):
        top = 0
        for i, (value, name) in enumerate(ORDER.items()):
            r = t.loc[(h, value)]
            a, b = 100 * r["net"], 100 * r["pool_net"]
            ax.bar(i - .19, a, .36, color=bm.ORANGE, label="강세 신호" if i == 0 else None)
            ax.bar(i + .19, b, .36, color=GREY, label="같은 날 · 같은 변동성의 다른 종목" if i == 0 else None)
            for x, y in ((i - .19, a), (i + .19, b)):
                ax.annotate(f"{y:.1f}", (x, y), (0, 3 if y >= 0 else -11), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
            top = max(top, a, b)
        ax.set_xticks(range(3), [f"{name}\n{int(t.loc[(h, v), 'n']):,}건\n차이 {100 * (t.loc[(h, v), 'net'] - t.loc[(h, v), 'pool_net']):+.1f}%p" for v, name in ORDER.items()])
        ax.axhline(0, color=bm.INK, linewidth=.8)
        ax.set_ylim(min(0, ax.get_ylim()[0]) - .02 * top, 1.18 * top)
        ax.set_ylabel("거래 한 건의 평균 순수익 (%)", fontsize=9)
        ax.set_title(f"{h}거래일 보유", loc="left")
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right")
    o.save(fig, "1_scarce", "강세 종목이 드문 날에 산 강세 신호가 그날의 다른 종목보다 더 많이 벌었다", "드문 날 = 60거래일에 +50% 이상 오른 종목의 비율이 지난 5년의 하위 1/3. 여러 시장 상태를 본 뒤 눈에 띈 단서이고 확인되지 않음")


def position(o: Page) -> None:
    t = o.read("sides")
    t = t[t["look"] == "전체"]
    near = t[(t["question"] == "Q3") & t["side"].str.contains("2% 안")]
    rows = [("신고가 또는 2% 안", near.iloc[0])] + [(name, t[t["side"].str.contains(key)].iloc[0]) for name, key in (("2–10% 아래", "2–10%"), ("10–30% 아래", "10–30%"), ("30% 넘게 아래", "30% 넘게"))]
    fig, ax = o.plt.subplots(figsize=(10.5, 4.2))
    for i, (name, r) in enumerate(rows):
        lo, hi, x = 100 * r["rel20_low"], 100 * r["rel20_high"], 100 * r["rel20"]
        ax.plot([lo, hi], [-i, -i], color=bm.BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(x, -i, "o", color=bm.BLUE, markeredgecolor="white", markersize=9)
        ax.annotate(f"{x:+.2f}%p", (hi, -i), (8, 0), textcoords="offset points", va="center", fontsize=9, color=bm.INK)
    ax.axvline(0, color=bm.INK, linewidth=.8)
    ax.set_yticks([-i for i in range(4)], [f"{name}  ({int(r['n']):,}건)" for name, r in rows])
    ax.set_ylim(-3.6, .6)
    ax.set_xlabel("+10% 오른 날 다음 시가에 사서 20거래일, 같은 날 · 같은 변동성 종목과의 차이 (%p)", fontsize=9)
    ax.grid(axis="y", visible=False)
    o.save(fig, "2_position", "하루 +10% 오른 종목의 그 뒤: 가르는 선은 신고가 돌파가 아니라 고가에서 10%쯤 아래에 있었다")


def blind(o: Page) -> None:
    p = np.linspace(.5, .8, 121)
    fig, ax = o.plt.subplots(figsize=(10.5, 4.4))
    ax.plot(100 * p, [100 * tail(20, 30, x) for x in p], color=bm.BLUE, linewidth=2)
    for x in (.52, .6, .7):
        y = 100 * tail(20, 30, x)
        ax.plot(100 * x, y, "o", color=bm.BLUE, markeredgecolor="white", markersize=9)
        ax.annotate(f"진짜 정답률 {x:.0%}: {y:.0f}%", (100 * x, y), (10, -12), textcoords="offset points", fontsize=9, color=bm.INK)
    ax.set_xlim(50, 80)
    ax.set_ylim(0, 100)
    ax.set_xlabel("한 문항을 맞힐 진짜 확률 (%)", fontsize=9)
    ax.set_ylabel("30문항에서 20개 이상 맞힐 확률 (%)", fontsize=9)
    o.save(fig, "3_blind", "30문항으로는 작은 판단력을 알아볼 수 없다")


def main(folder: Path = LAB / "figures" / "blind_u01") -> None:
    scarce(Page(LAB / "2026-12-28_select_01", folder, "C-13 저장된 집계표. 1/10 표본, 1994–2022년 신호, 비용 뒤 순수익"))
    position(Page(LAB / "2026-12-22_edge_02", folder, "C-06 저장된 집계표. 나머지 9/10 표본, 1994–2023년, 비용 전. 가로줄 = 95% 구간 (기간 묶음 재표집)"))
    blind(Page(folder, folder, "이항분포 계산. 사전 기준은 20개 이상"))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:2]))
