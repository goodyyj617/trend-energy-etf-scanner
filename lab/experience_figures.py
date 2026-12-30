"""Charts of lab/experience_study.py (C-16 step 1, supplement), drawn from its public tables only (no prices, no names).

    python -m lab.experience_figures PUBLIC_DIR FOLDER
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import bigmove_study as bm
from .capital_figures import Page
from .opportunity_figures import GREY, NOTE, RED, _label

SIZES = ("5–10%", "10–20%", "20–30%", "30–50%", "50% 이상")
KINDS = ("지속 하락", "거짓 상승", "장기 정체", "급락 뒤 회복", "급락 뒤 미회복", "상승 뒤 반납", "반복 헛신호", "가격이 끝남", "크게 오르고 유지")
PALE = "#9cc4f3"


def _stack(ax, y, parts, height=.62, legend=True):
    left = 0
    for v, c, word, ink in parts:
        ax.barh(y, 100 * v, left=left, height=height, color=c, edgecolor="white", linewidth=1.5, label=word if legend else None)
        if v > .045:
            ax.text(left + 50 * v, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=9, color=ink)
        left += 100 * v


def kept(o: Page) -> None:
    t = o.read("bands").query("look == '전체'").set_index(["window", "band"])
    fig, axes = o.plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    for ax, m in zip(axes, (20, 60, 250)):
        for i, b in enumerate(SIZES):
            r = t.loc[(m, b)]
            _stack(ax, -i, ((r["kept_half"], bm.BLUE, "최고 상승폭의 절반 이상을 지님", "white"), (1 - r["kept_half"] - r["end_loss"], PALE, "절반보다 적게 남음", bm.INK), (r["end_loss"], bm.ORANGE, "산 가격 아래", bm.INK)), legend=not i and m == 20)
        ax.set_yticks([-i for i in range(len(SIZES))], [f"+{b}" for b in SIZES])
        ax.set_title(f"산 뒤 {m}거래일째", loc="left")
        ax.set_xlim(0, 100)
        ax.set_xlabel("매수일의 %\n\n")
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel("그 기간 안의 최고 종가")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, 0))
    o.save(fig, "1_kept", "250거래일 동안 최고 +10–20%에 그친 매수일은 마지막에 절반 넘게 산 가격 아래였다", "최고 종가의 크기로 나눈 매수일이 기간의 마지막 날에 어디에 있었나")


def meaning(o: Page) -> None:
    t = o.read("bands").query("window == 20")
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 4.4))
    x, looks = np.arange(5), [f"변동성 {q}분위" for q in range(1, 6)]
    p = t.pivot(index="look", columns="band", values="share").loc[looks]
    ax = axes[0]
    for side, names, c, word in ((-.2, SIZES[1:], PALE, "+10% 이상"), (.2, SIZES[2:], bm.BLUE, "+20% 이상")):
        v = 100 * p[list(names)].sum(axis=1).to_numpy()
        ax.bar(x + side, v, width=.38, color=c, label=word)
        for a, b in zip(x, v):
            _label(ax, a + side, b, f"{b:.0f}" if b >= 10 else f"{b:.1f}")
    ax.set_ylabel("20거래일 안에 닿은 매수일의 %")
    ax.set_title("닿은 빈도", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    s = t.pivot(index="look", columns="band", values="sigmas").loc[looks]
    for b, c in (("10–20%", PALE), ("20–30%", bm.BLUE), ("30–50%", "#123f73")):
        ax.plot(x, s[b], "-o", color=c, linewidth=2, markersize=6)
        ax.annotate(f"+{b}", (0, s[b].iloc[0]), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=bm.INK)
        _label(ax, 4, s[b].iloc[-1], f"{s[b].iloc[-1]:.1f}", dy=6)
        _label(ax, 0, s[b].iloc[0], f"{s[b].iloc[0]:.1f}", dy=6)
    ax.axhline(1, color=GREY, linewidth=1)
    ax.annotate("1 = 20일 동안 흔히 흔들리는 폭", (2, 1), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
    ax.set_xlim(-.95, 4.3)
    ax.set_ylim(0, 3.5)
    ax.set_ylabel("그 종목의 평소 흔들림의 몇 배")
    ax.set_title("같은 상승률의 무게", loc="left")
    for ax in axes:
        ax.set_xticks(x, ["낮음", "2", "3", "4", "높음"])
        ax.set_xlabel("산 날의 변동성 5분위")
        ax.grid(axis="x", visible=False)
    o.save(fig, "2_meaning", "같은 +10–20%라도 조용한 종목에서는 드문 사건, 많이 흔들리는 종목에서는 평범한 움직임이다")


def missed(o: Page) -> None:
    f = o.read("filter").query("window == 20").pivot(index="band", columns="condition", values="outside")
    r = o.read("filter_rises").set_index("size")
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=(1.5, 1))
    ax, x = axes[0], np.arange(len(SIZES))
    for c, side, color, word in (("60일 +50% 이상", -.2, bm.BLUE, "최근 60일 +50% 이상만 볼 때"), ("60일 저점 +20% 이상", .2, bm.ORANGE, "60일 저점보다 +20% 이상만 볼 때")):
        v = 100 * f.loc[list(SIZES), c].to_numpy()
        ax.bar(x + side, v, width=.38, color=color, label=word)
        for a, b in zip(x, v):
            _label(ax, a + side, b, f"{b:.0f}")
        base = 100 * f.loc["모든 매수일", c]
        ax.plot([-.5, 4.45], [base, base], color=color, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"모든 매수일 {base:.0f}", (4.45, base), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.5, color=bm.INK, annotation_clip=False)
    ax.set_xticks(x, [f"+{b}" for b in SIZES])
    ax.set_xlabel("산 뒤 20거래일 안의 최고 종가")
    ax.set_ylabel("조건 밖에 있던 매수일의 %")
    ax.set_ylim(0, 118)
    ax.set_xlim(-.5, 5.35)
    ax.set_title("후보 조건이 보지 못한 매수일", loc="left")
    ax.legend(frameon=False, fontsize=9, ncols=2, loc="upper left")
    ax = axes[1]
    v = 100 * r["never_marked"].to_numpy()
    ax.bar(np.arange(3), v, width=.5, color=bm.BLUE)
    for a, b, n in zip(range(3), v, r["buyable"]):
        _label(ax, a, b, f"{b:.0f}")
    ax.set_xticks(range(3), [f"{k}\n({int(n):,}번)" for k, n in zip(r.index, r["buyable"])])
    ax.set_xlabel("저점에서 최고 종가까지의 상승 (한 번씩 셈)")
    ax.set_ylabel("끝까지 한 번도 60일 +50%가 아니었던 %")
    ax.set_ylim(0, 118)
    ax.set_title("'최근 60일 +50%'가 켜지지 않은 상승", loc="left")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    o.save(fig, "3_missed", "'최근 60일 +50%'로 후보를 고르면 작고 빠른 상승은 거의 모두 보이지 않는다")


def kinds(o: Page) -> None:
    a, b = (o.read(k).set_index("kind") for k in ("kinds", "ref2_kinds"))
    fig, axes = o.plt.subplots(1, 2, figsize=(12.5, 4.9), width_ratios=(1.25, 1), sharey=True)
    ax, y = axes[0], -np.arange(len(KINDS))
    v, w = 100 * a.loc[list(KINDS), "share"], 100 * b.loc[list(KINDS), "share"]
    ax.barh(y, v, height=.58, color=[*[bm.ORANGE] * 8, bm.BLUE])
    ax.plot(w, y, "D", color=bm.INK, markersize=5, linestyle="none")
    for p, q, r in zip(y, v, w):
        ax.annotate(f"{q:.0f}", (max(q, r), p), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=bm.INK)
    ax.set_yticks(y, KINDS)
    ax.set_xlabel("매수일의 % (서로 겹침)")
    ax.set_xlim(0, 36)
    ax.set_title("얼마나 자주 (◆ 하루 움직임의 순서만 섞은 참고 가격)", loc="left")
    ax = axes[1]
    for p, k in zip(y, KINDS):
        lo, hi, end = (100 * a.loc[k, c] for c in ("min", "max", "end"))
        ax.plot([lo, hi], [p, p], color=GREY, linewidth=5, solid_capstyle="round", zorder=1)
        ax.plot(end, p, "o", color=bm.BLUE if end > 0 else RED, markersize=9, markeredgecolor="white", zorder=2)
        _label(ax, end, p, f"{end:+.0f}".replace("-", "−"), dy=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": .6})
    ax.axvline(0, color=bm.INK, linewidth=.8)
    ax.set_xlabel("산 가격 대비 % (중앙값)")
    ax.set_title("회색: 최저 종가 – 최고 종가, 점: 250거래일째", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    o.save(fig, "4_kinds", "실패의 모습은 한 가지가 아니었고, 같은 매수일이 여러 유형에 걸쳤다")


def early(o: Page) -> None:
    t, y = o.read("early").set_index("start"), o.read("early_years")
    fig, axes = o.plt.subplots(1, 2, figsize=(12.5, 4.4), width_ratios=(1, 1.25))
    ax = axes[0]
    words = {"처음에 밀림": ("20일째 −15% 이하", "산 가격 +20% 이상까지 오름", "산 가격을 되찾지 못함"), "처음에 오름": ("20일째 +10% 이상", "+30% 이상까지 오름", "산 가격 아래로, +30% 못 감")}
    for i, (k, (name, good, bad)) in enumerate(words.items()):
        r = t.loc[k]
        _stack(ax, -i, ((r["good"], bm.BLUE, None, "white"), (1 - r["good"] - r["bad"], "#d9d7cf", None, bm.INK), (r["bad"], bm.ORANGE, None, bm.INK)), height=.4, legend=False)
        ax.text(0, -i + .27, good, fontsize=8.5, color=bm.INK, ha="left")
        ax.text(100, -i - .33, bad, fontsize=8.5, color=bm.INK, ha="right")
    ax.set_yticks([0, -1], [f"{k}\n{v[0]}\n{int(t.loc[k, 'n']):,}일" for k, v in words.items()])
    ax.set_ylim(-1.5, .5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("21–250거래일째에 일어난 일 (매수일의 %)")
    ax.grid(axis="y", visible=False)
    ax.set_title("처음 20일 뒤의 갈림", loc="left")
    ax = axes[1]
    for k, c in (("처음에 밀림", bm.ORANGE), ("처음에 오름", bm.BLUE)):
        g = y[y["start"] == k]
        ax.plot(g["year"], 100 * g["good"], "-o", color=c, linewidth=2, markersize=4)
        ax.annotate(k, (g["year"].iloc[-1], 100 * g["good"].iloc[-1]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=bm.INK, annotation_clip=False)
    ax.set_xlim(1993, 2027.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("좋은 쪽으로 간 매수일의 %")
    ax.set_xlabel("산 해")
    ax.set_title("같은 출발이라도 산 해에 따라", loc="left")
    o.save(fig, "5_early", "처음에 크게 밀린 매수일 셋 중 하나는 나중에 +20%를 넘겼다. 갈림은 산 시기에 따라 크게 달랐다")


def write_figures(public: Path, folder: Path, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    kept(o), meaning(o), missed(o), kinds(o), early(o)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]))
