"""Charts of lab/sell_fix_study.py (C-11): before and after the corrected delisting bars, from its public tables only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from .sell_figures import RULES
from .trend_figures import Page

GREY, BLUE, ORANGE = "#8a8984", bm.BLUE, bm.ORANGE
ORDER = ["F 250일", *RULES]
STATES = (("main", BLUE, "o", "보정 (원본 수익률)"), ("low", ORANGE, "D", "불리한 가정 (퇴출 0% → −30%)"))


def change(o: Page, x: pd.DataFrame) -> None:
    fig, axes = o.plt.subplots(2, 3, figsize=(13, 9), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (k, label) in zip(axes.flat, (("mean", "평균 (%p)"), ("le_20", "−20% 이하 비율 (%p)"), ("le_50", "−50% 이하 비율 (%p)"), ("winners_kept", "승자 보존율 (%p)"), ("loss_cut", "손실 감소율 (%p)"), ("payoff", "손익비 (배)"))):
        d = x[(x["group"] == "강세") & (x["H"] == 250)].pivot(index="method", columns="state", values=k).loc[ORDER]
        for (s, c, m, name), dy in zip(STATES, (.15, -.15)):
            v = (d[s] - d["before"]) * (1 if k == "payoff" else 100)
            ax.hlines(y + dy, 0, v, color=c, linewidth=2)
            ax.plot(v, y + dy, m, color=c, markersize=7, markeredgecolor="white", label=name)
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_yticks(y, ORDER)
        ax.set_xlabel(f"보정 후 − 보정 전, {label}", fontsize=9)
        ax.margins(x=.12)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, frameon=False, loc="upper right", ncols=2)
    o.note = "CRSP 실제 가격, group 0 (전체 종목의 1/10), 진입 1994–2022, 다음 거래일 시가 매매, 추정 비용 후. 구간 없는 점 추정값의 변화"
    o.save(fig, "1_change", "상장폐지 수익률을 넣으면 매도 방식별 지표가 얼마나 움직이는가 (강세 진입, 최대 250일)")


def shapes(o: Page, x: pd.DataFrame, before: pd.DataFrame) -> None:
    fig, axes = o.plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey="row", height_ratios=(2, 1))
    after, pick = o.read("main_hist"), lambda d, n: d[(d["group"] == "강세") & (d["H"] == 250) & (d["method"] == n)]
    for j, n in enumerate(("F 250일", "L 5σ", "T 8σ", "S 20일")):
        a, b = pick(after, n), pick(before, n)
        z = 100 * a["from"].to_numpy() + 5
        z[0] = -95
        axes[0, j].bar(z, 100 * a["share"], width=9, color=BLUE, label="보정 후")
        axes[0, j].step(np.r_[z - 5, z[-1] + 5], 100 * np.r_[b["share"], b["share"].iloc[-1]], where="post", color=bm.INK, linewidth=1.3, label="보정 전")
        axes[1, j].bar(z, 100 * (a["share"].to_numpy() - b["share"].to_numpy()), width=9, color=BLUE)
        axes[1, j].axhline(0, color=bm.INK, linewidth=.8)
        axes[0, j].set_title("고정 250일" if n[0] == "F" else n, fontsize=10, loc="left")
        axes[1, j].set_xticks([-100, 0, 100, 205], ["-100", "0", "100", "200+"])
        axes[1, j].set_xlabel("거래당 비용 후 수익률 (%)", fontsize=9)
    axes[0, 0].legend(fontsize=8.5, frameon=False)
    axes[0, 0].set_ylabel("거래 비율 (%)", fontsize=9)
    axes[1, 0].set_ylabel("보정 후 − 전 (%p)", fontsize=9)
    o.save(fig, "2_histogram", "손익 분포의 보정 전후 (강세 진입, 최대 250일, 10%p 간격)")


def against(o: Page, before: pd.DataFrame) -> None:
    fig, axes = o.plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    y, sets = np.arange(len(RULES))[::-1], ((before, GREY, "s", "보정 전", .24), (o.read("main_methods"), BLUE, "o", "보정 (원본 수익률)", 0), (o.read("low_methods"), ORANGE, "D", "불리한 가정", -.24))
    for ax, (k, label) in zip(axes, (("hold", "고정 250일 대비"), ("placebo", "주 대조군 대비"), ("near", "보조 대조군 대비"))):
        for m, c, mark, name, dy in sets:
            d = m[(m["group"] == "강세") & (m["H"] == 250) & (m["look"] == "전체")].set_index("method").loc[RULES]
            ax.hlines(y + dy, 100 * d[f"vs_{k}_mean_low"], 100 * d[f"vs_{k}_mean_high"], color=c, linewidth=2)
            ax.plot(100 * d[f"vs_{k}_mean"], y + dy, mark, color=c, markersize=6, markeredgecolor="white", label=name)
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_yticks(y, RULES)
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_xlabel("거래당 비용 후 평균의 차이 (%p)", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, frameon=False, loc="upper right", ncols=3)
    o.note = o.note.split(". ")[0] + ". 선 = 연도를 다시 뽑은 95% 구간"
    o.save(fig, "3_against", "평균 비교는 보정 뒤에도 그대로인가 (강세 진입, 최대 250일)")


def write_figures(public: Path, stored: Path) -> list[str]:
    o = Page(public, public / "figures", "group 0 (전체 종목의 1/10)")
    o.note = "CRSP 실제 가격, group 0 (전체 종목의 1/10), 진입 1994–2022, 다음 거래일 시가 매매, 추정 비용 후. 선 = 연도를 다시 뽑은 95% 구간"
    x = o.read("before_after")
    change(o, x)
    shapes(o, x, pd.read_csv(stored / "hist.csv"))
    against(o, pd.read_csv(stored / "methods.csv"))
    return o.made


if __name__ == "__main__":
    print(write_figures(Path(sys.argv[1]), Path(sys.argv[2])))
