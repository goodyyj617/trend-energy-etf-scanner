"""Charts of lab/breadth_study.py (C-14), drawn from its public tables only (no prices, no names).

    python -m lab.breadth_figures PUBLIC_DIR FOLDER
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from .breadth_study import COMMON, FEW, HORIZONS, MIDDLE, RARE, REST, SIDES, bin_names
from .capital_figures import Page

NOTE = "CRSP 실제 가격, 0번 묶음(1/10 표본), 1994–2022년 강세 신호 4,182건, 비용 뒤 순수익, 거래마다 같은 금액"
GREY, LIGHT = "#a9a79f", "#dcdad2"
COLORS = {RARE: bm.ORANGE, MIDDLE: GREY, COMMON: bm.BLUE, REST: bm.BLUE}
DAY = {RARE: "드문 날", MIDDLE: "보통인 날", COMMON: "흔한 날", REST: "나머지 날"}


def when(o: Page) -> None:
    d, e = o.read("days"), o.read("episodes")
    d["date"] = pd.to_datetime(d["date"])
    fig, axes = o.plt.subplots(3, 1, figsize=(13, 8.6), sharex=True, height_ratios=(1.5, 1, 1))
    ax = axes[0]
    rare = (d["state"] == RARE).to_numpy()
    top = 100 * d["share"].max()
    ax.fill_between(d["date"], 0, top * 1.04, where=rare, color="#fbd9c6", linewidth=0, step="mid", label="드문 날 (지난 5년의 하위 1/3)")
    ax.plot(d["date"], 100 * d["share"], color=bm.INK, linewidth=.9, label="60일에 50% 이상 오른 종목의 비율")
    ax.set_ylim(0, top * 1.04)
    ax.set_ylabel("적격 종목의 %", fontsize=9)
    ax.set_title("강세 종목의 비율과 드문 날", loc="left")
    ax.legend(facecolor="white", edgecolor="none", framealpha=.9, fontsize=8.5, loc="upper right")
    fig.align_ylabels(axes)
    for ax, h in zip(axes[1:], HORIZONS):
        z = e[(e["horizon"] == h) & (e["episode"] != FEW)].copy()
        z["from"], z["to"] = pd.to_datetime(z["from"]), pd.to_datetime(z["to"])
        width = np.maximum((z["to"] - z["from"]).dt.days, 25)
        ax.bar(z["from"], 100 * z["part_rel"], width=width, align="edge", color=[bm.ORANGE if v > 0 else GREY for v in z["part_rel"]], edgecolor="white", linewidth=.8)
        few = z[z["n"] < 5]
        ax.plot(few["from"], np.zeros(len(few)), "|", color=GREY, markersize=9, label="신호가 5건 미만인 시기 (건수만 공개)")
        ax.axhline(0, color=bm.INK, linewidth=.8)
        total = 100 * z["part_rel"].sum() + 100 * e.loc[(e["horizon"] == h) & (e["episode"] == FEW), "part_rel"].sum()
        ax.set_title(f"{h}거래일 상대수익 {total:+.1f}%p를 만든 시기 (막대를 모두 더하면 평균)", loc="left")
        ax.set_ylabel("기여 (%p)", fontsize=9)
        ax.legend(facecolor="white", edgecolor="none", framealpha=.9, fontsize=8.5, loc="upper right")
    o.save(fig, "1_when", "강세 종목이 드문 날의 신호는 언제 비교 종목보다 많이 벌었나", "막대 폭 = 드문 날의 신호가 60거래일 넘게 끊기지 않고 이어진 시기")


def years(o: Page) -> None:
    t = o.read("years")
    fig, axes = o.plt.subplots(2, 2, figsize=(13, 7.4), sharex=True)
    for i, h in enumerate(HORIZONS):
        z = t[(t["horizon"] == h) & (t["state"] == RARE)]
        few, y = z[z["year"] == FEW], z[z["year"] != FEW].astype({"year": int}).set_index("year").reindex(range(1994, 2023))
        for ax, k, what in ((axes[i, 0], "part_net", "순수익"), (axes[i, 1], "part_rel", "비교 종목 대비 상대수익")):
            v = 100 * y[k]
            ax.bar(y.index, v, color=[bm.ORANGE if a > 0 else GREY for a in v], width=.78)
            counted = y.index[(y["n"] < 5).to_numpy()]
            ax.plot(counted, np.zeros(len(counted)), "o", color="white", markeredgecolor=GREY, markersize=5, label="신호 5건 미만 (건수만)")
            none = y.index[y["n"].isna().to_numpy()]
            ax.plot(none, np.zeros(len(none)), "x", color=GREY, markersize=5, label="신호 없음")
            rest = 100 * few[k].sum()
            ax.axhline(0, color=bm.INK, linewidth=.8)
            ax.set_title(f"{h}거래일 {what}: 해마다의 기여", loc="left")
            ax.text(.99, .97, f"합계 {v.sum() + rest:+.1f}%p, 그중 5건 미만인 해 {rest:+.1f}%p", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=bm.INK)
            ax.margins(y=.18)
            ax.set_ylabel("%p", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0, 0].set_xticks(range(1995, 2023, 5))
    o.save(fig, "2_years", "드문 날의 강세 신호: 어느 해가 평균을 만들었나", "기여 = 그 해 거래의 수익 합 ÷ 드문 날의 신호 전체 건수")


def shape(o: Page) -> None:
    t, b, q = o.read("hist"), o.read("bins"), o.read("quantiles").set_index(["horizon", "who", "state"])
    for h in HORIZONS:
        fig, axes = o.plt.subplots(2, 2, figsize=(13, 8.4), height_ratios=(1.15, 1))
        for i, k in enumerate((RARE, REST)):
            ax = axes[0, i]
            for who, c in (("비교 종목 하나하나", GREY), ("강세 신호", bm.ORANGE if k == RARE else bm.BLUE)):
                d = t[(t["horizon"] == h) & (t["state"] == k) & (t["who"] == who)]
                a = np.r_[-1.0, d["from"].to_numpy()[1:]]
                ax.stairs(100 * d["share"], 100 * np.r_[a, a[-1] + .1], color=c, linewidth=1.9, label=who, fill=who != "강세 신호", alpha=.45 if who != "강세 신호" else 1)
            s, p = q.loc[(h, "강세 신호", k)], q.loc[(h, "비교 종목 하나하나", k)]
            ax.text(.98, .95, "\n".join(f"{n}: {100 * s[c]:+.1f}% (비교 {100 * p[c]:+.1f}%)" for n, c in (("평균", "mean"), ("중앙값", "q50"), ("하위 10% 지점", "q10"), ("상위 10% 지점", "q90"), ("상위 5% 지점", "q95"))), transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=bm.INK)
            ax.axvline(0, color=bm.INK, linewidth=.8)
            ax.set_title(f"{DAY[k]}의 신호 {int(s['n']):,}건", loc="left")
            ax.set_xlabel(f"{h}거래일 순수익 (%), 오른쪽 끝 칸은 그 이상을 모두 모은 것", fontsize=8.5)
            ax.set_ylabel("거래의 %", fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="center right")
            ax = axes[1, i]
            x = np.arange(len(bin_names(h)))
            for who, c, side in (("비교 종목 하나하나", GREY, .2), ("강세 신호", bm.ORANGE if k == RARE else bm.BLUE, -.2)):
                d = b[(b["horizon"] == h) & (b["state"] == k) & (b["who"] == who)].set_index("bin").reindex(bin_names(h))
                ax.bar(x + side, 100 * d["part_net"], width=.38, color=c, label=who)
                for j, (n, v) in enumerate(zip(d["n"], d["part_net"])):
                    ax.annotate(f"{100 * v:+.1f}" if np.isfinite(v) else f"{int(n)}건", (j + side, 100 * v if np.isfinite(v) else 0), xytext=(0, 3 if not v < 0 else -3), textcoords="offset points", ha="center", va="bottom" if not v < 0 else "top", fontsize=7.8, color=bm.INK)
            ax.axhline(0, color=bm.INK, linewidth=.8)
            ax.set_xticks(x, [n.replace(" – ", "\n– ").replace(" 이", "\n이") for n in bin_names(h)], fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.margins(y=.15)
            ax.set_title("평균을 만든 수익 구간 (막대를 더하면 평균)", loc="left")
            ax.set_ylabel("기여 (%p)", fontsize=9)
        for row in axes:
            lo, hi = min(a.get_ylim()[0] for a in row), max(a.get_ylim()[1] for a in row)
            for a in row:
                a.set_ylim(lo, hi)
        o.save(fig, f"3_shape_{h}", f"{h}거래일 수익의 분포: 우위는 어느 구간에서 나왔나", "비교 종목 하나하나 = 같은 날 · 같은 변동성 종목을 신호마다 같은 무게로 센 것 (비교 집단 평균의 분포가 아님)")


def spy(o: Page) -> None:
    t = o.read("spy")
    names = [(w, s) for w, v in SIDES.items() for s in v]
    y, at = 0.0, {}
    for i, (w, s) in enumerate(names):
        y -= 1.0 if i and names[i - 1][0] == w else 1.5
        at[w, s] = y
    fig, axes = o.plt.subplots(1, 4, figsize=(14.5, 6.4), sharey=True)
    for i, h in enumerate(HORIZONS):
        for ax, k, what in ((axes[2 * i], "net", "순수익의 평균"), (axes[2 * i + 1], "rel", "상대수익의 평균과 95% 구간")):
            for state, up in ((RARE, .24), (MIDDLE, 0), (COMMON, -.24)):
                d = t[(t["horizon"] == h) & (t["state"] == state)].set_index(["spy_state", "side"])
                for key, y in at.items():
                    r = d.loc[key]
                    if not r["read"]:
                        ax.plot(0, y + up, "x", color=COLORS[state], markersize=5)
                        continue
                    if k == "rel":
                        ax.plot([100 * r["rel_lo"], 100 * r["rel_hi"]], [y + up] * 2, color=COLORS[state], linewidth=1.8)
                    else:
                        ax.plot(100 * r["spy"], y + up, "|", color=bm.INK, markersize=8, markeredgewidth=1.4)
                    ax.plot(100 * r[k], y + up, "o", color=COLORS[state], markersize=7.5, markeredgecolor="white")
            ax.axvline(0, color=bm.INK, linewidth=.8)
            ax.set_title(f"{h}거래일 {what}", loc="left")
            ax.set_xlabel("%" if k == "net" else "%p", fontsize=9)
            ax.grid(axis="y", visible=False)
    n = t[t["horizon"] == HORIZONS[0]].set_index(["spy_state", "side", "state"])["n"]
    axes[0].set_yticks(list(at.values()), [f"{w}\n{s}\n({' / '.join(f'{int(n.loc[(w, s, k)]):,}' for k in (RARE, MIDDLE, COMMON))}건)" for w, s in at], fontsize=8)
    for k in (RARE, MIDDLE, COMMON):
        axes[0].plot([], [], "o", color=COLORS[k], label=DAY[k])
    axes[0].plot([], [], "|", color=bm.INK, markersize=8, markeredgewidth=1.4, label="같은 기간 SPY 보유 (종가, 비용 없음)")
    axes[0].plot([], [], "x", color=GREY, label="20건 미만: 읽지 않음")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="upper right", ncols=5)
    o.save(fig, "4_spy", "강세 종목이 드문 날의 신호와 SPY의 상태", "SPY 보유는 종가 기준이고 비용이 없어, 다음 날 시가에 사는 종목 거래와 같은 조건이 아님")


def write_figures(public: Path, folder: Path, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    when(o), years(o), shape(o), spy(o)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]))
