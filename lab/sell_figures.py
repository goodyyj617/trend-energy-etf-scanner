"""Charts of lab/sell_study.py (C-10), drawn from its public tables only (no price panel, no symbols)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from .trend_figures import Page

RULES = ["L 3σ", "L 5σ", "L 8σ", "T 5σ", "T 8σ", "T 12σ", "S 20일", "S 40일", "L 5σ + T 8σ"]
FIRST = ["L 5σ", "T 8σ", "S 20일"]
NAMES = {"L": "L 손실 제한 (진입가 기준)", "T": "T 고점 추적", "S": "S 정체 청산", "+": "L 5σ + T 8σ"}
GREY = "#8a8984"


def kind(name: str) -> str:
    return "+" if "+" in name else name[0]


COLORS = {"L": bm.BLUE, "T": bm.ORANGE, "S": "#1baf7a", "+": "#4a3aa7"}


def rows(m: pd.DataFrame, group: str, H: int, look: str = "전체") -> pd.DataFrame:
    return m[(m["group"] == group) & (m["H"] == H) & (m["look"] == look)].set_index("method")


def holding(o: Page, m: pd.DataFrame) -> None:
    """Net mean against sessions held: fixed holding as a line, the rules as points."""
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, g in zip(axes, ("강세", "일반")):
        d = rows(m, g, 250)
        f = d[d.index.str.startswith("F")]
        ax.fill_between(f["held"], 100 * f["mean_low"], 100 * f["mean_high"], color=GREY, alpha=.15, linewidth=0)
        ax.plot(f["held"], 100 * f["mean"], "-o", color=GREY, linewidth=2, markersize=5, label="F 고정 보유 (5–250일)")
        for k, c in COLORS.items():
            r = d.loc[[x for x in RULES if kind(x) == k]]
            ax.plot(r["held"], 100 * r["mean"], "o", color=c, markersize=9, markeredgecolor="white", label=NAMES[k])
            for n, x in r.iterrows():                          # losses and trails above the points, the others below
                up = kind(n) == "L" or n in ("T 5σ", "T 8σ")
                ax.annotate(n.replace(" ", ""), (x["held"], 100 * x["mean"]), xytext=(-5, 8) if up else (6, -13), textcoords="offset points", fontsize=7.5, color=bm.INK, ha="right" if up else "left")
        ax.axhline(0, color=bm.INK, linewidth=.8)
        ax.set_title(f"{g} 진입", fontsize=10, loc="left")
        ax.set_xlabel("평균 보유일 (거래일)", fontsize=9)
    axes[0].set_ylabel("거래당 비용 후 평균 (%)", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    o.save(fig, "1_holding", "오래 들고 있을수록 평균이 컸는가, 매도 방법은 그 선에서 벗어났는가 (최대 250일)")


def effects(o: Page, m: pd.DataFrame) -> None:
    """Difference of the net mean to holding to H and to the placebo, 강세 entries."""
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    y = np.arange(len(RULES))[::-1]
    for ax, H in zip(axes, (60, 250)):
        d = rows(m, "강세", H).loc[RULES]
        for k, dy, c, label in (("hold", .24, GREY, f"고정 {H}일 보유 대비"), ("placebo", 0, bm.BLUE, "주 대조군 대비 (다른 시기의 보유 기간)"), ("near", -.24, bm.ORANGE, "보조 대조군 대비 (같은 분기, 정보가 없어도 음수로 치우침)")):
            ax.hlines(y + dy, 100 * d[f"vs_{k}_mean_low"], 100 * d[f"vs_{k}_mean_high"], color=c, linewidth=2)
            ax.plot(100 * d[f"vs_{k}_mean"], y + dy, "o", color=c, markersize=7, markeredgecolor="white", label=label)
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_yticks(y, RULES)
        ax.set_title(f"강세 진입, 최대 {H}거래일", fontsize=10, loc="left")
        ax.set_xlabel("거래당 비용 후 평균의 차이 (%p)", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13))
    o.save(fig, "2_effects", "매도 방법이 평균 손익을 얼마나 바꾸었는가")


def tails(o: Page, m: pd.DataFrame, null: pd.DataFrame | None) -> None:
    """What is kept of the winners against what is left of the losers: method, placebo, and the method on prices without memory."""
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 5.4), sharex=True, sharey=True)
    for ax, g in zip(axes, ("강세", "일반")):
        d = rows(m, g, 250).loc[RULES]
        for n, r in d.iterrows():
            c = COLORS[kind(n)]
            ax.plot([100 * r["placebo_losers"], 100 * r["losers"]], [100 * r["placebo_winners"], 100 * r["winners"]], "-", color=c, linewidth=1, alpha=.5)
            ax.plot(100 * r["placebo_losers"], 100 * r["placebo_winners"], "o", color="white", markeredgecolor=c, markersize=7)
            ax.plot(100 * r["losers"], 100 * r["winners"], "o", color=c, markersize=9, markeredgecolor="white")
            ax.annotate(n.replace(" ", ""), (100 * r["losers"], 100 * r["winners"]), xytext=(-6, 7), textcoords="offset points", fontsize=7.5, color=bm.INK, ha="right")
            if null is not None:
                z = null[(null["group"] == g) & (null["H"] == 250) & (null["method"] == n)].iloc[0]
                ax.plot(100 * z["losers_avg"], 100 * z["winners_avg"], "x", color=c, markersize=7, markeredgewidth=1.8)
        ax.set_title(f"{g} 진입, 최대 250일", fontsize=10, loc="left")
        ax.plot([], [], "o", color=GREY, markersize=9, label="매도 방법 (실제 가격)")
        ax.plot([], [], "o", color="white", markeredgecolor=GREY, markersize=7, label="주 대조군")
        if null is not None:
            ax.plot([], [], "x", color=GREY, markersize=7, markeredgewidth=1.8, label="같은 매도 방법, 정보가 없는 가상 가격")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax.set_xlabel("하위 5% 거래의 손실 가운데 남은 몫 (%), 왼쪽일수록 손실을 많이 줄임", fontsize=9)
    axes[0].set_ylabel("상위 5% 거래의 수익 가운데 남긴 몫 (%)", fontsize=9)
    o.save(fig, "3_tails", "큰 손실을 줄이면서 큰 승자를 얼마나 남겼는가")


def shapes(o: Page, h: pd.DataFrame) -> None:
    """Distribution of the net return: the three rules read first, beside holding and placebo."""
    fig, axes = o.plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    d = h[(h["group"] == "강세") & (h["H"] == 250)]
    hold = d[d["method"] == "F 250일"]["share"].to_numpy()
    for ax, n in zip(axes, FIRST):
        g = d[d["method"] == n]
        x = 100 * g["from"].to_numpy() + 5
        x[0] = -95
        ax.bar(x, 100 * g["share"], width=9, color=COLORS[kind(n)], label=n)
        ax.step(np.r_[x - 5, x[-1] + 5], 100 * np.r_[hold, hold[-1]], where="post", color=bm.INK, linewidth=1.3, label="고정 250일")
        ax.step(np.r_[x - 5, x[-1] + 5], 100 * np.r_[g["placebo"], g["placebo"].iloc[-1]], where="post", color=GREY, linewidth=1.3, linestyle="--", label="주 대조군")
        ax.axvline(0, color=bm.INK, linewidth=.6)
        ax.set_xticks([-100, -50, 0, 50, 100, 150, 205], ["-100", "-50", "0", "50", "100", "150", "200+"])
        ax.set_xlabel("거래당 비용 후 수익률 (%)", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("거래 비율 (%)", fontsize=9)
    o.save(fig, "4_histogram", "손익 분포의 모양 (강세 진입, 최대 250일, 10%p 간격)")


def years(o: Page, d: pd.DataFrame) -> None:
    """Rule minus placebo by entry year."""
    d = d[d["group"] == "강세"]
    fig, axes = o.plt.subplots(3, 1, figsize=(12, 7), sharex=True, sharey=True)
    for ax, n in zip(axes, FIRST):
        v = 100 * (d[n] - d[f"{n} 대조군"])
        ax.bar(d["year"], v, width=.75, color=COLORS[kind(n)])
        ax.axhline(0, color=bm.INK, linewidth=.8)
        ax.set_title(n, fontsize=9.5, loc="left")
        ax.set_ylabel("%p", fontsize=9)
    axes[-1].set_xticks(d["year"], [f"{y % 100:02d}\n({n})" for y, n in zip(d["year"], d["n"])], fontsize=7.5)
    axes[-1].set_xlabel("진입 연도 (괄호: 거래 수)", fontsize=9)
    o.save(fig, "5_years", "주 대조군 대비 차이는 어느 해에서 왔는가 (강세 진입, 최대 250일)")


def write_figures(public: Path, folder: Path, null: Path | None = None) -> list[str]:
    o = Page(public, folder, "group 0 (전체 종목의 1/10)")
    if json.loads((Path(public) / "meta.json").read_text(encoding="utf-8"))["source"] != "synthetic":
        o.note = "CRSP 실제 가격, group 0 (전체 종목의 1/10), 진입 1994–2022, 다음 거래일 시가 매매, 추정 비용 후. 선 · 띠 = 연도를 다시 뽑은 95% 구간"
    m = o.read("methods")
    holding(o, m)
    effects(o, m)
    tails(o, m, pd.read_csv(null) if null else None)
    shapes(o, o.read("hist"))
    years(o, o.read("years"))
    return o.made
