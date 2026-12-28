"""Charts of lab/winner_study.py (C-13), drawn from its public tables only (no prices, no names).

    python -m lab.winner_figures PUBLIC_DIR FOLDER [NULL_COMPARE_CSV]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from .capital_figures import Page
from .winner_study import FEATURES, HORIZONS

NOTE = "CRSP 실제 가격, 0번 묶음, 1994–2022년 신호, 비용 뒤 순수익, 95% 구간은 월 묶음 재표집"
COLORS = {"강세 신호": bm.ORANGE, "전체 적격": bm.BLUE}
GREY = "#b0aea6"
LINES = {250: ("+100% 이상", "−30% 이하"), 60: ("+50% 이상", "−20% 이하")}
SHORT = {"high": "52주 고가까지 거리\n(상위 = 고가에 가까움)", "low": "52주 저가 대비 상승", "before": "앞선 190일 수익률", "calm": "앞선 변동성 ÷ 최근 변동성\n(상위 = 최근이 조용함)", "market": "시장과의 상관", "r63": "63일 수익률", "er63": "ER63 (경로 효율)", "te63": "TE63 (수익률 × ER)",
         "jump": "가장 큰 하루의 몫"}


def whisker(ax, x, lo, hi, y, color, open_: bool) -> None:
    ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
    ax.plot(x, y, "o", color="white" if open_ else color, markeredgecolor=color if open_ else "white", markersize=8, markeredgewidth=1.6 if open_ else 1)


def years(o: Page) -> None:
    t = o.read("years")
    fig, axes = o.plt.subplots(2, 2, figsize=(12.5, 7), sharex=True)
    for i, h in enumerate(HORIZONS):
        d = t[t["horizon"] == h]
        for ax, k, what, line in ((axes[i, 0], "win", "큰 승자", LINES[h][0]), (axes[i, 1], "fail", "실패", LINES[h][1])):
            ax.vlines(d["year"], 100 * d[f"pool_{k}"], 100 * d[f"signal_{k}"], color="#d9d7cf", linewidth=2)
            ax.plot(d["year"], 100 * d[f"pool_{k}"], "o", color=GREY, markersize=6, label="같은 날 · 같은 변동성의 다른 종목")
            ax.plot(d["year"], 100 * d[f"signal_{k}"], "o", color=bm.ORANGE, markersize=7, markeredgecolor="white", label="강세 신호 (60일 +50% 첫 돌파)")
            ax.set_title(f"{h}거래일 뒤 {what}의 비율 ({line})", loc="left")
            ax.set_ylabel("%", fontsize=9)
            ax.set_ylim(0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right")
    axes[0, 0].set_xticks(range(1995, 2023, 5))
    o.save(fig, "1_years", "해마다 큰 승자와 실패가 얼마나 나왔나: 강세 신호와 그날의 다른 종목", "점 하나 = 신호가 나온 해. 두 점 사이의 거리 = 강세라는 조건이 그날의 다른 종목에 더한 것")


def forest(o: Page, null: pd.DataFrame | None) -> None:
    t = o.read("labels")
    for n, h in enumerate(HORIZONS):
        d = t[(t["horizon"] == h) & (t["how"] != "같은 해 신호끼리의 값")].set_index(["sample", "feature"])
        fig, axes = o.plt.subplots(1, 4, figsize=(14, 7), sharey=True)
        for ax, (k, name, unit) in zip(axes, (("fail", f"실패의 비율 ({LINES[h][1]})", 100), ("win", f"큰 승자의 비율 ({LINES[h][0]})", 100), ("net", "평균 순수익", 100), ("tilt", "방향 (폭의 변화를 뺀 것)", 1))):
            for i, f in enumerate(FEATURES):
                for s, up in (("전체 적격", .16), ("강세 신호", -.16)):
                    y = -i + up
                    if null is not None:
                        z = null.loc[(s, h, f)]
                        ax.fill_betweenx([y - .13, y + .13], unit * z[f"{k}_q05"], unit * z[f"{k}_q95"], color="#e4e2da", linewidth=0)
                    r = d.loc[(s, f)]
                    lo, hi = r[f"{k}_lo"], r[f"{k}_hi"]
                    whisker(ax, unit * r[k], unit * lo, unit * hi, y, COLORS[s], lo <= 0 <= hi)
            ax.axvline(0, color=bm.INK, linewidth=.8)
            ax.set_title(name, loc="left")
            ax.set_xlabel("상위 1/3 − 하위 1/3" + (" (%p)" if unit == 100 else " (로그 비)"), fontsize=8.5)
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(-np.arange(len(FEATURES)), [SHORT[f] for f in FEATURES])
        for s, x in (("전체 적격", 0), ("강세 신호", 1)):
            axes[3].plot([], [], "o-", color=COLORS[s], label=s)
        fig.legend(*axes[3].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right")
        o.save(fig, f"2_features_{h}", f"아홉 특징의 상위 1/3과 하위 1/3은 {h}거래일 뒤에 얼마나 다른가", "같은 날 · 같은 변동성 종목의 평균을 뺀 차이. 채운 점 = 95% 구간이 0을 포함하지 않음" + (", 회색 띠 = 정보가 없는 가상 가격 20벌의 5–95% (참고)" if null is not None else ""))


def levels(o: Page) -> None:
    t = o.read("thirds")
    order = ["하위 1/3", "가운데 1/3", "상위 1/3"]
    for h in HORIZONS:
        fig, axes = o.plt.subplots(3, 3, figsize=(12, 9), sharey=True)
        for ax, f in zip(axes.ravel(), FEATURES):
            for s, dash in (("전체 적격", (0, (4, 2))), ("강세 신호", "-")):
                d = t[(t["sample"] == s) & (t["horizon"] == h) & (t["feature"] == f)].set_index("third").reindex(order)
                for k, c in (("fail", bm.ORANGE), ("win", bm.BLUE)):
                    ax.plot(range(3), 100 * d[k], color=c, linestyle=dash, linewidth=2, marker="o", markersize=6, markeredgecolor="white")
            ax.set_xticks(range(3), ["하위", "가운데", "상위"])
            ax.set_xlim(-.3, 2.3)
            ax.set_title(SHORT[f].split("\n")[0], loc="left")
        for name, c, dash in ((f"실패 ({LINES[h][1]})", bm.ORANGE, "-"), (f"큰 승자 ({LINES[h][0]})", bm.BLUE, "-"), ("실선 = 강세 신호", bm.INK, "-"), ("점선 = 전체 적격", bm.INK, (0, (4, 2)))):
            axes[0, 0].plot([], [], color=c, linestyle=dash, linewidth=2, label=name)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="upper right", ncols=2)
        for ax in axes[:, 0]:
            ax.set_ylabel("거래의 %", fontsize=9)
        axes[0, 0].set_ylim(0, 108 * t.loc[(t["horizon"] == h) & t["feature"].notna() & t["third"].isin(order), ["fail", "win"]].max().max())
        o.save(fig, f"3_levels_{h}", f"특징의 1/3 구간마다 {h}거래일 뒤 큰 승자와 실패의 비율", "시장 상황을 빼지 않은 실제 비율")


def hist(o: Page) -> None:
    t, lab = o.read("hist"), o.read("features")
    lab = lab[(lab["look"] == "전체") & (lab["how"] != "같은 해 신호끼리의 값")].set_index(["sample", "horizon", "feature"])
    n = 0
    for s in COLORS:
        for h in HORIZONS:
            fig, axes = o.plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
            for ax, f in zip(axes.ravel(), FEATURES):
                for third, c in (("하위 1/3", GREY), ("상위 1/3", bm.BLUE)):
                    d = t[(t["sample"] == s) & (t["horizon"] == h) & (t["feature"] == f) & (t["third"] == third)]
                    a = np.r_[-1.0, d["from"].to_numpy()[1:]]
                    ax.stairs(100 * d["share"], 100 * np.r_[a, a[-1] + .1], color=c, linewidth=1.8, label=third)
                r = lab.loc[(s, h, f)]
                say = lambda k: f"{100 * r[k]:+.1f} ({100 * r[f'{k}_lo']:+.1f}, {100 * r[f'{k}_hi']:+.1f})"
                ax.set_title(SHORT[f].split("\n")[0], loc="left")
                ax.text(.98, .95, f"상위 − 하위, %p (95%)\n실패 {say('fail')}\n승자 {say('win')}\n평균 {say('net')}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=bm.INK)
                ax.axvline(0, color=bm.INK, linewidth=.7)
            axes[0, 0].legend(frameon=False, fontsize=8.5, loc="center right")
            for ax in axes[-1]:
                ax.set_xlabel("거래 하나의 순수익 (%), 맨 오른쪽 칸 = 그 이상 전부", fontsize=8.5)
            for ax in axes[:, 0]:
                ax.set_ylabel("거래의 %", fontsize=9)
            n += 1
            o.save(fig, f"4_hist_{'signal' if s == '강세 신호' else 'all'}_{h}", f"{s}: 거래 하나의 {h}거래일 순수익 분포, 특징의 상위 1/3과 하위 1/3", "")


def pairs(o: Page, null: pd.DataFrame | None) -> None:
    t = o.read("pairs")
    t = t[t.get("n", pd.Series(np.nan, t.index)).notna()]
    if not len(t):
        return
    rows = [(s, r, p, h) for h in HORIZONS for s in ("전체 적격", "강세 신호") for r in (0.0, .3) for p in ("모든 짝", "ER 차이가 큰 1/3")]
    d = t.set_index(["sample", "r63_above", "part", "horizon"])
    rows = [k for k in rows if k in d.index]
    fig, axes = o.plt.subplots(1, 3, figsize=(13, 1.6 + .5 * len(rows)), sharey=True)
    for ax, (k, name) in zip(axes, (("fail", "실패의 비율"), ("win", "큰 승자의 비율"), ("net", "평균 순수익"))):
        for i, key in enumerate(rows):
            r = d.loc[key]
            if null is not None and key in null.index:
                ax.fill_betweenx([-i - .25, -i + .25], 100 * null.loc[key, f"{k}_q05"], 100 * null.loc[key, f"{k}_q95"], color="#e4e2da", linewidth=0)
            whisker(ax, 100 * r[k], 100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"], -i, COLORS[key[0]], r[f"{k}_lo"] <= 0 <= r[f"{k}_hi"])
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_title(name, loc="left")
        ax.set_xlabel("ER이 높은 쪽 − 낮은 쪽 (%p)", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(-np.arange(len(rows)), [f"{h}일 · {s}, {'오른 종목' if r == 0 else '63일 +30% 넘게 오른 종목'}\n{p} ({int(d.loc[(s, r, p, h), 'n']):,}쌍)" for s, r, p, h in rows])
    o.save(fig, "5_er_pairs", "63일 수익률과 변동성이 거의 같은 두 종목이라면, 경로가 매끄러운 쪽이 나은가", "같은 날 · 같은 변동성 5분위 안의 짝. 채운 점 = 95% 구간이 0을 포함하지 않음" + (", 회색 띠 = 정보가 없는 가상 가격 20벌의 5–95% (참고)" if null is not None else ""))


def states(o: Page) -> None:
    t = o.read("states")
    t = t[t["sample"] == "강세 신호"]
    order = {"SPY 200일 평균": ["위", "아래"], "SPY 52주 고가까지": ["−5% 안", "−15 – −5%", "−15% 아래"]}
    three = ["지난 5년의 상위 1/3", "가운데 1/3", "지난 5년의 하위 1/3"]
    for h in HORIZONS:
        d = t[t["horizon"] == h].set_index(["state", "value"])
        rows = [(s, v) for s in d.index.get_level_values(0).unique() for v in order.get(s, three) if (s, v) in d.index]
        at, y = [], 0.0
        for i, (s, v) in enumerate(rows):
            y -= 1.0 if i and rows[i - 1][0] == s else 1.6
            at.append(y)
        fig, axes = o.plt.subplots(1, 3, figsize=(14, 7), sharey=True)
        for ax, (k, name) in zip(axes, (("fail", f"실패의 비율 ({LINES[h][1]})"), ("win", f"큰 승자의 비율 ({LINES[h][0]})"), ("net", "평균 순수익"))):
            for y, key in zip(at, rows):
                r = d.loc[key]
                ax.plot([100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"]], [y, y], color=bm.ORANGE, linewidth=2)
                ax.plot(100 * r[f"pool_{k}"], y, "o", color=GREY, markersize=6)
                ax.plot(100 * r[k], y, "o", color=bm.ORANGE, markersize=8, markeredgecolor="white")
            ax.set_title(name, loc="left")
            ax.set_xlabel("%", fontsize=9)
            ax.grid(axis="y", visible=False)
        axes[2].axvline(0, color=bm.INK, linewidth=.8)
        axes[0].set_yticks(at, [f"{s}: {v}\n({int(d.loc[(s, v), 'n']):,}건, {int(d.loc[(s, v), 'years'])}개 해)" for s, v in rows], fontsize=8)
        axes[1].plot([], [], "o", color=bm.ORANGE, label="강세 신호")
        axes[1].plot([], [], "o", color=GREY, label="같은 날 · 같은 변동성의 다른 종목")
        fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right")
        o.save(fig, f"6_states_{h}", f"신호가 나온 날의 시장 상태와 {h}거래일 뒤의 결과 (기술 통계, 규칙이 아님)", "상태는 그날까지의 자료로만 정함. 같은 해의 날들은 서로 독립이 아님")


def write_figures(public: Path, folder: Path, null: Path | None = None, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    z = both = None
    if null is not None:
        z = pd.read_csv(null)
        z = z[z["how"] != "같은 해 신호끼리의 값"].set_index(["sample", "horizon", "feature"])
        both = pd.read_csv(Path(null).with_name(Path(null).stem + "_pairs.csv")).set_index(["sample", "r63_above", "part", "horizon"])
    years(o), forest(o, z), levels(o), hist(o), pairs(o, both), states(o)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
