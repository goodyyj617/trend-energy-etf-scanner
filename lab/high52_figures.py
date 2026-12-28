"""Charts of lab/high52_study.py (C-15), drawn from its public tables only (no prices, no names).

    python -m lab.high52_figures PUBLIC_DIR FOLDER
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import bigmove_study as bm
from .capital_figures import Page
from .high52_study import BANDS, CLOSE, AWAY, HORIZONS, RULES, SAMPLES

NOTE = "CRSP 실제 가격, 0번 묶음(1/10 표본), 1994–2022년, C-13에 저장된 거래, 비용 뒤 순수익, 거래마다 같은 금액"
GREY = "#a9a79f"
COLORS = {"강세 신호": bm.ORANGE, "전체 적격": bm.BLUE}
WHEN = ("전체", "1994–2003", "2004–2013", "2014–2022", "2009–2022", "1998·1999·2020 제외")
SHORT = {"먼 1/3 제외": "먼 1/3", "−10% 미만 제외": "10%보다\n먼 후보", "−30% 미만 제외": "30%보다\n먼 후보"}
BAND = dict(zip(BANDS, ("신고가", "10% 안", "10–30%\n아래", "30%보다\n아래")))


def exchange(o: Page) -> None:
    t = o.read("ledger").set_index(["sample", "horizon", "rule"])
    fig, axes = o.plt.subplots(2, 4, figsize=(14, 7.2), width_ratios=(1, 1, 1, 1))
    x = np.arange(len(RULES))
    for i, name in enumerate(SAMPLES):
        for j, h in enumerate(HORIZONS):
            r = t.loc[(name, h)].loc[list(RULES)]
            ax = axes[i, 2 * j]
            for k, c, side, word in (("loss_avoided", GREY, -.2, "피한 손실"), ("gain_forgone", bm.ORANGE, .2, "포기한 이익")):
                v = 100 * r[k] / r["n"]
                ax.bar(x + side, v, width=.38, color=c, label=word)
                for a, b in zip(x, v):
                    ax.annotate(f"{b:.1f}", (a + side, b), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
            ax.set_title(f"{name}, {h}거래일", loc="left")
            ax.set_ylabel("처음 거래 1건당 (%p)", fontsize=9)
            ax.set_xticks(x, [SHORT[k] for k in RULES])
            ax.grid(axis="x", visible=False)
            ax.margins(y=.3 if not i and not j else .14)
            if not i and not j:
                ax.legend(frameon=False, fontsize=8.5, loc="upper right")
            ax = axes[i, 2 * j + 1]
            ax.axhline(100 * r["mean_all"].iloc[0], color=bm.INK, linewidth=1.1, label="모두 삼")
            for k, mark, c, word in (("mean_kept", "o", bm.BLUE, "남은 거래의 평균"), ("with_others", "D", "#1baf7a", "같은 달 남은 후보로 채움"), ("with_cash", "s", GREY, "현금으로 둠")):
                ax.plot(x, 100 * r[k], mark, color=c, markersize=8, markeredgecolor="white", label=word)
            ax.set_title("거래당 평균", loc="left")
            ax.set_ylabel("%", fontsize=9)
            ax.set_xticks(x, [SHORT[k] for k in RULES])
            ax.set_xlim(-.5, len(x) - .5)
            ax.grid(axis="x", visible=False)
            ax.margins(y=.2)
    handles = axes[0, 1].get_legend_handles_labels()
    fig.legend(*handles, frameon=False, fontsize=8.5, loc="upper right", ncols=4)
    o.save(fig, "1_exchange", "고가에서 먼 후보를 빼면: 피한 손실과 포기한 이익, 그리고 남는 평균", "같은 달로 채우는 계산은 사후 산술이며 실행 가능한 매매가 아님")


def leaves(o: Page) -> None:
    t = o.read("ledger").set_index(["sample", "horizon", "rule"])
    fig, axes = o.plt.subplots(1, 4, figsize=(14, 3.9), sharey=True)
    for ax, (name, h) in zip(axes, [(n, h) for n in SAMPLES for h in HORIZONS]):
        r = t.loc[(name, h)].loc[list(RULES)]
        x = np.arange(len(r))
        for k, c, side, word in (("share_removed", "#dcdad2", -.27, "거래"), ("share_of_fail_removed", GREY, 0, "실패"), ("share_of_win_removed", bm.ORANGE, .27, "큰 승자")):
            ax.bar(x + side, 100 * r[k], width=.25, color=c, label=word)
            for a, b in zip(x, 100 * r[k]):
                ax.annotate(f"{b:.0f}", (a + side, b), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
        ax.set_xticks(x, [SHORT[k] for k in RULES])
        ax.set_title(f"{name}, {h}거래일", loc="left")
        ax.grid(axis="x", visible=False)
        ax.margins(y=.14)
    axes[0].set_ylabel("전체에서 빠지는 비율 (%)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    o.save(fig, "2_leaves", "고가에서 먼 후보를 빼면 거래 · 실패 · 큰 승자가 얼마나 빠지나", "실패와 큰 승자의 막대가 거래 막대와 같으면 아무렇게나 뺀 것과 같음")


def rows(ax, t, k: str, names, c: str, up: float) -> None:
    for i, w in enumerate(names):
        r = t.loc[w]
        y = -i + up
        ax.plot([100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"]], [y, y], color=c, linewidth=1.9)
        ax.plot(100 * r[k], y, "o", color=c, markersize=7.5, markeredgecolor="white")


def periods(o: Page) -> None:
    t = o.read("gaps")
    t = t[t["gap"] == f"{CLOSE} − {AWAY}"].set_index(["sample", "horizon", "look"])
    fig, axes = o.plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    for i, h in enumerate(HORIZONS):
        for ax, (k, word) in zip(axes[i], (("fail", "실패율의 차이"), ("net", "평균 순수익의 차이"), ("rel", "상대수익의 차이 (비교 종목을 뺀 뒤)"))):
            for name, up in zip(SAMPLES, (.14, -.14)):
                rows(ax, t.loc[(name, h)], k, WHEN, COLORS[name], up)
            ax.axvline(0, color=bm.INK, linewidth=.9)
            ax.set_yticks([-j for j in range(len(WHEN))], WHEN)
            ax.set_title(f"{h}거래일 {word}", loc="left")
            ax.set_xlabel("%p" + (" (왼쪽 = 고가에 가까운 쪽의 실패가 적음)" if k == "fail" else " (오른쪽 = 고가에 가까운 쪽이 나음)"), fontsize=8.5)
            ax.grid(axis="y", visible=False)
    for name in SAMPLES:
        axes[0, 0].plot([], [], "o-", color=COLORS[name], label=name)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncols=2)
    o.save(fig, "3_periods", "고가 10% 안의 후보에서 10%보다 먼 후보를 뺀 차이: 시기마다", "선 = 월 묶음을 다시 뽑은 95% 구간 (참고)")


def choice(o: Page) -> None:
    t = o.read("choice")
    t = t[t["at_least"] == 2].set_index(["sample", "horizon", "look"])
    fig, axes = o.plt.subplots(2, 4, figsize=(14.5, 6.6), sharey="row")
    for i, name in enumerate(SAMPLES):
        n = t.loc[(name, HORIZONS[0])]["days"]
        for j, h in enumerate(HORIZONS):
            for ax, k, word in ((axes[i, 2 * j], "over_random_net", "순수익"), (axes[i, 2 * j + 1], "over_random_fail", "실패율")):
                rows(ax, t.loc[(name, h)], k, WHEN, COLORS[name], 0)
                ax.axvline(0, color=bm.INK, linewidth=.9)
                ax.set_yticks([-m for m in range(len(WHEN))], [f"{w} ({int(n[w]):,}일)" for w in WHEN])
                ax.set_title(f"{name}, {h}거래일 {word}", loc="left")
                ax.set_xlabel("%p", fontsize=8.5)
                ax.grid(axis="y", visible=False)
    o.save(fig, "4_choice", "같은 날 여러 후보 가운데 고가에 가장 가까운 것을 고르면: 그날 후보의 평균과의 차이", "날마다 같은 무게, 후보가 2건 이상인 날. 0 = 아무거나 고른 것과 같음")


def bands(o: Page) -> None:
    t = o.read("bands").set_index(["sample", "horizon", "band"])
    fig, axes = o.plt.subplots(2, 4, figsize=(14, 6.8))
    x = np.arange(len(BANDS))
    for i, h in enumerate(HORIZONS):
        for ax, (k, word) in zip(axes[i], (("fail", "실패 (%)"), ("win", "큰 승자 (%)"), ("mean", "평균 순수익 (%)"), ("rel", "상대수익 (%p)"))):
            for name, side in zip(SAMPLES, (-.2, .2)):
                v = 100 * t.loc[(name, h)].loc[list(BANDS), k]
                ax.bar(x + side, v, width=.38, color=COLORS[name], label=name)
                for a, b in zip(x, v):
                    ax.annotate(f"{b:.1f}", (a + side, b), xytext=(0, 2 if b >= 0 else -2), textcoords="offset points", ha="center", va="bottom" if b >= 0 else "top", fontsize=8, color=bm.INK)
            ax.axhline(0, color=bm.INK, linewidth=.8)
            ax.set_xticks(x, [BAND[b] for b in BANDS])
            ax.set_title(f"{h}거래일 {word}", loc="left")
            ax.grid(axis="x", visible=False)
            ax.margins(y=.16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncols=2)
    n = t.loc[("강세 신호", HORIZONS[0])].loc[list(BANDS), "n"]
    o.save(fig, "5_bands", "52주 고가까지의 거리 네 칸", "강세 신호 " + " / ".join(f"{int(v):,}" for v in n) + "건. 거리만 나눈 것이며 돌파 · 유지 · 회복을 가른 것이 아님")


def write_figures(public: Path, folder: Path, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    exchange(o), leaves(o), periods(o), choice(o), bands(o)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]))
