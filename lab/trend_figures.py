"""Charts of lab/trend_study.py (C-09), drawn from its public tables only (no price panel, no symbols)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm

ALL, LATE, CALM = "전체", "2014–2023", "1999·2000·2009·2020년 제외"
REL = "비교 종목 대비 (%p)"


class Page:
    """One folder of charts with the same title, source line and font."""

    def __init__(self, public: Path, folder: Path, sample: str):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bm.use_fonts()
        plt.rcParams["axes.unicode_minus"] = False
        self.plt, self.public, self.folder, self.made = plt, Path(public), Path(folder), []
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = json.loads((self.public / "meta.json").read_text(encoding="utf-8"))
        self.note = "가상 가격 (계산 점검용)" if meta["source"] == "synthetic" else f"CRSP 실제 가격, {sample}, 1994–2023, 다음 거래일 시가 진입, 비용 전. 선 · 띠 = 95% 구간"

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.public / f"{name}.csv")

    def save(self, fig, name: str, title: str) -> None:
        fig.suptitle(f"{title}\n{self.note}", fontsize=11.5, x=0.01, ha="left", color=bm.INK)
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(self.folder / f"{name}.png", dpi=150)
        self.plt.close(fig)
        self.made.append(name)


def forest(ax, d: pd.DataFrame, labels, k: str = "diff_mean", low: str | None = None, high: str | None = None, color=bm.BLUE, colors=None, show=True) -> None:
    """Points with their intervals, one line per row, the first on top."""
    lo, hi, y = low or f"{k}_low", high or f"{k}_high", np.arange(len(d))[::-1]
    c = colors or [color] * len(d)
    for j, (_, r) in enumerate(d.iterrows()):
        ax.plot([100 * r[lo], 100 * r[hi]], [y[j]] * 2, color=c[j], linewidth=2, solid_capstyle="round")
        ax.plot(100 * r[k], y[j], "o", color=c[j], markersize=7, markeredgecolor="white")
        if show:
            ax.annotate(f"{100 * r[k]:+.1f}", (100 * r[k], y[j]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=bm.INK)
    ax.axvline(0, color=bm.INK, linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.set_ylim(-.6, len(d) - .3)
    ax.set_xlabel(REL, fontsize=9)


def band(ax, x, d: pd.DataFrame, color, label=None, k: str = "diff_mean") -> None:
    ax.fill_between(x, 100 * d[f"{k}_low"], 100 * d[f"{k}_high"], color=color, alpha=0.15, linewidth=0)
    ax.plot(x, 100 * d[k], "-o", color=color, markersize=5, linewidth=2, label=label)


def write_a(public: Path, folder: Path) -> list[str]:
    p = Page(public, folder, "group 1-9")
    plt, BLUE, ORANGE, GREY, INK = p.plt, bm.BLUE, bm.ORANGE, bm.GREY, bm.INK
    main, detail, groups = p.read("main"), p.read("detail"), p.read("groups")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    d = pd.concat([main.assign(label="합계 (주 평가값)"), groups.assign(label=[f"group {g}" for g in groups["group"]])])
    forest(axes[0], d, [f"{a}  n={int(n):,}" for a, n in zip(d["label"], d["n"])], colors=[ORANGE] + [BLUE] * len(groups))
    axes[0].set_title("묶음별 60거래일 상대수익률", fontsize=10, loc="left")
    d = detail[(detail["set"] == "60일 +50% 이상") & (detail["h"] == 60)]
    e = detail[(detail["set"] != "60일 +50% 이상") & (detail["h"] == 60) & (detail["look"] == ALL)]
    d = pd.concat([e.assign(look=e["set"]), d[d["look"] != ALL]])
    forest(axes[1], d, [f"{a}  n={int(n):,}" for a, n in zip(d["look"], d["n"])])
    axes[1].set_title("보조: 상승폭 · 시기 · 거래대금별 (판정에 쓰지 않음)", fontsize=10, loc="left")
    p.save(fig, "a1_main", "60일 동안 +50% 이상 오른 종목은 이후 60거래일에 비교 종목보다 더 올랐는가")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, look in zip(axes, (ALL, LATE, CALM)):
        for name, c in (("+50–90%", BLUE), ("+90% 이상", ORANGE)):
            d = detail[(detail["set"] == name) & (detail["look"] == look)].sort_values("h")
            band(ax, d["h"], d, c, f"60일 {name}")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set(xlabel="산 뒤 거래일", xticks=(5, 10, 20, 40, 60))
        ax.set_title(look, fontsize=10, loc="left")
    axes[0].set_ylabel(REL, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    p.save(fig, "a2_horizons", "보유 거래일이 늘 때의 상대수익률")

    d = p.read("years")
    fig, ax = plt.subplots(figsize=(12.5, 4.2))
    ax.bar(d["year"], 100 * d["diff_mean"], width=.75, color=[ORANGE if y in (1999, 2000, 2009, 2020) else BLUE for y in d["year"]])
    for y, v, n in zip(d["year"], d["diff_mean"], d["n"]):
        ax.annotate(f"{int(n):,}", (y, 100 * v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_ylabel(REL, fontsize=9)
    ax.set_xticks(d["year"][::2])
    p.save(fig, "a3_years", "신호 연도별 60거래일 상대수익률 (막대 위 숫자 = 관찰 행, 주황 = 1999 · 2000 · 2009 · 2020년)")

    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    d = detail[(detail["h"] == 60) & (detail["look"].isin([ALL, LATE, CALM])) & (detail["set"] == "60일 +50% 이상")]
    x = np.arange(len(d))
    for ax, (k, f, t) in zip(axes, (("win", 100, "승률 (%)"), ("payoff", 1, "손익비 (평균 이익 ÷ 평균 손실)"), ("mean", 100, "평균 수익률 (%)"), ("net_mean", 100, "비용 후 평균 (%)"))):
        for w, col, c, name in ((-.2, k, BLUE, "60일 +50% 이상"), (.2, "peer_" + k, GREY, "비교 종목")):
            v = f * d[col].to_numpy()
            ax.bar(x + w, v, width=.36, color=c, label=name)
            for a, b in zip(x + w, v):
                ax.annotate(f"{b:.2f}" if f == 1 else f"{b:.1f}", (a, b), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_title(t, fontsize=10, loc="left")
        ax.set_xticks(x, ["전체", "2014–\n2023", "네 해\n제외"][:len(d)])
        ax.margins(y=.24)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", ncols=2)
    p.save(fig, "a4_payoff", "60거래일 뒤 손익의 모양")

    d = p.read("momentum")
    d = d[(d["h"] == 60) & (d["look"] == ALL)]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    forest(ax, d, [f"{a}  n={int(n):,}" for a, n in zip(d["set"], d["n"])])
    p.save(fig, "a5_momentum", "보조: 12-1개월 Momentum 상위 10%와의 비교, 60거래일")
    return p.made


def write_b(public: Path, folder: Path) -> list[str]:
    p = Page(public, folder, "group 0")
    plt, BLUE, ORANGE, GREY, INK = p.plt, bm.BLUE, bm.ORANGE, bm.GREY, bm.INK

    d, s = p.read("overlap"), p.read("sets")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    y = np.arange(len(d))[::-1]
    for off, k, c, name in ((.19, "long_given_short", BLUE, "20일 강세 중 60일도 강세"), (-.19, "short_given_long", ORANGE, "60일 강세 중 20일도 강세")):
        axes[0].barh(y + off, 100 * d[k], height=.34, color=c, label=name)
        for a, b in zip(y + off, 100 * d[k]):
            axes[0].annotate(f"{b:.0f}%", (b, a), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    axes[0].set_yticks(y, d["pair"])
    axes[0].set_xlim(0, 105)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[0].set_title("겹침 (5거래일마다 관찰한 행)", fontsize=10, loc="left")
    e = s[(s["pair"] == "r20 ≥ 30%, r60 ≥ 50%") & (s["look"] == ALL) & (s["h"].isin([20, 60])) & s["who"].isin(["둘 다", "20일만", "60일만"])].sort_values(["h", "who"])
    forest(axes[1], e, [f"{int(h)}거래일 · {w}  n={int(n):,}" for h, w, n in zip(e["h"], e["who"], e["n"])], colors=[GREY if h == 20 else BLUE for h in e["h"]])
    axes[1].set_title("r20 ≥ 30%와 r60 ≥ 50% 중 어느 쪽이었나", fontsize=10, loc="left")
    p.save(fig, "b1_overlap", "20일 강세와 60일 강세는 얼마나 같은 종목인가")

    d = p.read("cross")
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for line, kind in enumerate(("40일 × 20일", "55일 × 5일")):
        g = d[(d["kind"] == kind) & (d["look"] == ALL) & (d["recent"] > 0)]
        for ax, h in zip(axes[line], (5, 10, 20, 60)):
            m = 100 * g[g["h"] == h].pivot(index="early", columns="recent", values="diff_mean").reindex(index=range(5, 0, -1), columns=range(1, 6))
            top = max(np.nanmax(np.abs(m.to_numpy())), .3)
            ax.grid(False)
            ax.imshow(m, cmap="PuOr_r", vmin=-top, vmax=top, aspect="auto")
            for a in range(5):
                for b in range(5):
                    ax.text(b, a, f"{m.iloc[a, b]:+.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(m.iloc[a, b]) > .65 * top else INK)
            ax.set_xticks(range(5), ["하위", "2", "3", "4", "상위"])
            ax.set_yticks(range(5), ["상위", "4", "3", "2", "하위"])
            ax.set_title(f"이후 {h}거래일", fontsize=9.5, loc="left")
            ax.set_xlabel(f"최근 {kind.split(' × ')[1]} (줄 안 5분위)", fontsize=9)
        axes[line, 0].set_ylabel(f"그 앞 {kind.split(' × ')[0]} (그날 5분위)", fontsize=9)
    p.save(fig, "b2_cross", "겹치지 않는 두 구간: 앞 추세와 최근 움직임, 비교 종목 대비 (%p)")

    d = p.read("burst")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    for ax, h in zip(axes, (5, 10, 20, 60)):
        for name, c in (("약한 앞 추세 (하위 20%)", GREY), ("강한 앞 추세 (상위 20%)", BLUE), ("앞 55일 +50% 이상", ORANGE)):
            g = d[(d["trend"] == name) & (d["look"] == ALL) & (d["h"] == h)].sort_values("r5_mid")
            band(ax, 100 * g["r5_mid"], g, c, name)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xlabel("최근 5일 수익률 (%)", fontsize=9)
        ax.set_title(f"이후 {h}거래일", fontsize=10, loc="left")
    axes[0].set_ylabel(REL, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    p.save(fig, "b3_burst", "같은 5일 움직임도 앞 55일 추세에 따라 이후가 다른가 (매 거래일 관찰)")

    d = p.read("forms")
    names = list(dict.fromkeys(d["form"]))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharey=True)
    for ax, f in zip(axes.flat, names):
        for h, c in ((5, GREY), (20, BLUE), (60, ORANGE)):
            g = d[(d["form"] == f) & (d["look"] == ALL) & (d["h"] == h)].sort_values("part")
            band(ax, g["part"], g, c, f"{h}거래일")
        g = d[(d["form"] == f) & (d["look"] == ALL) & (d["h"] == 5)].sort_values("part")
        ax.set_xticks(g["part"], [f"{v:.2f}" for v in g["value"]])
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(g["label"].iloc[0].replace("−", "-"), fontsize=9.5, loc="left")
        ax.set_xlabel("5분위의 중앙값", fontsize=8.5)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(REL, fontsize=9)
    p.save(fig, "b4_forms", "강한 앞 추세(앞 55일 상위 20%) 안에서 단기 가격 구조와 이후")

    d = p.read("shapes")
    d = d[d["look"] == ALL]
    order = list(dict.fromkeys(d["shape"]))
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, h in zip(axes, (5, 10, 20, 60)):
        g = d[d["h"] == h].set_index("shape").reindex(order).dropna(subset=["n"])
        forest(ax, g, [f"{a} ({100 * v:.0f}%)" for a, v in zip(g.index, g["share"])] if h == 5 else [""] * len(g), colors=[GREY if a in ("그 밖", "강한 앞 추세 전체") else BLUE for a in g.index])
        ax.set_title(f"이후 {h}거래일", fontsize=10, loc="left")
    p.save(fig, "b5_shapes", "강한 앞 추세 안의 네 모양 (괄호 = 강한 앞 추세 행 중 비율)")

    d = p.read("pairs")
    d = d[(d["size"] == "모든 쌍") & (d["look"] == ALL)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.4))
    for ax, h in zip(axes, (5, 10, 20, 60)):
        g = d[d["h"] == h]
        forest(ax, g, [f"{a}\n({b})" for a, b in zip(g["pair"], g["who"])] if h == 5 else [""] * len(g), k="mean", colors=[BLUE if a * b > 0 else GREY for a, b in zip(g["mean_low"], g["mean_high"])])
        ax.set_xlabel("큰 쪽 - 작은 쪽 (%p)", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"이후 {h}거래일", fontsize=10, loc="left")
    p.save(fig, "b6_pairs", "같은 날 · 같은 변동성 · 같은 앞 추세인 두 종목의 차이 (파랑 = 구간이 0을 제외)")
    return p.made
