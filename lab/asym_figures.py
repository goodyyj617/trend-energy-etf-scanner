"""Charts of lab/asym_study.py, drawn from its public tables only (no price panel, no symbols)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm

ALL, LATE, CALM = "전체", "2014–2023", "1999·2000·2009·2020년 제외"
AXES = {"r1": "하루 수익률 (%)", "z1": "하루 움직임 (σ)", "r5": "5일 수익률 (%)", "z5": "5일 움직임 (σ)", "r20": "20일 수익률 (%)", "z20": "20일 움직임 (σ)", "r60": "60일 수익률 (%)", "z60": "60일 움직임 (σ)"}
STATE = {"cum": "누적 수익", "mae": "최저 종가", "dd": "고점 대비 낙폭", "rs": "비교 종목 대비", "er": "ER20"}


def write_figures(public: Path, folder: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bm.use_fonts()
    BLUE, ORANGE, GREY, INK = bm.BLUE, bm.ORANGE, bm.GREY, bm.INK
    public, folder = Path(public), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = json.loads((public / "meta.json").read_text(encoding="utf-8"))
    note = "가상 가격 (계산 점검용)" if meta["source"] == "synthetic" else "CRSP 실제 가격, group 0, 1994–2023"
    read = lambda n: pd.read_csv(public / f"{n}.csv")
    made = []

    def finish(fig, name, title):
        fig.suptitle(f"{title}\n{note}", fontsize=12, x=0.01, ha="left", color=INK)
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)
        made.append(name)

    # 1. response curves: what followed moves of every size
    d = read("curves")
    d = d[(d["how"] == "고정 간격") & (d["look"] == ALL)]
    marks = {"r1": (10,), "z1": (2, 3), "r5": (10, 20), "z5": (2, 3), "r20": (-10, 20), "z20": (2, 3), "r60": (-10, 20), "z60": (2, 3)}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharey="col")
    for col, n in enumerate((1, 5, 20, 60)):
        h = 5 if n <= 5 else 60
        for line, kind in enumerate("rz"):
            ax, axis = axes[line, col], f"{kind}{n}"
            g = d[(d["axis"] == axis) & (d["h"] == h)].sort_values("bin")
            x = g["value_mid"] * (100 if kind == "r" else 1)
            for m in marks[axis]:
                ax.axvline(m, color=GREY, linewidth=1, linestyle=":")
            ax.axhline(0, color=INK, linewidth=0.8)
            if len(g):
                ax.fill_between(x, 100 * g["diff_mean_low"], 100 * g["diff_mean_high"], color=BLUE, alpha=0.18, linewidth=0)
                ax.plot(x, 100 * g["diff_mean"], "-o", color=BLUE, markersize=4.5, linewidth=1.8)
            ax.set_xlabel(f"앞선 {AXES[axis]}", fontsize=9)
            ax.set_title(f"이후 {h}거래일", fontsize=9.5, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("비교 종목 대비 평균 수익 (%p)", fontsize=9)
    finish(fig, "curves", "앞선 움직임의 크기와 이후 수익 (같은 날 · 같은 변동성 종목 대비, 띠 = 95% 구간, 점선 = 기존 문턱)")

    # 2. rise before the high x distance from it
    d = read("slump")
    d = d[(d["look"] == ALL) & (d["h"] == 60) & (d["unit"] == "depth") & (d["prior_from"] >= 0)]
    rows, cols = sorted(d["prior_from"].unique()), sorted(d["from"].unique(), reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, what, title, fmt in ((axes[0], "diff_mean", "비교 종목 대비 평균 수익 (%p)", "{:+.1f}"), (axes[1], "diff_payoff", "비교 종목 대비 손익비 차이", "{:+.2f}")):
        scale = 100 if what == "diff_mean" else 1
        a = d.pivot(index="prior_from", columns="from", values=what).reindex(index=rows, columns=cols) * scale
        low, high = (d.pivot(index="prior_from", columns="from", values=f"{what}_{s}").reindex(index=rows, columns=cols) for s in ("low", "high"))
        top = np.nanmax(np.abs(a.to_numpy())) if a.size and np.isfinite(a.to_numpy()).any() else 1
        ax.imshow(a, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [ORANGE, "#f3f3f1", BLUE]), vmin=-top, vmax=top, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(cols)):
                if np.isfinite(a.iloc[i, j]):
                    sure = low.iloc[i, j] > 0 or high.iloc[i, j] < 0
                    ax.text(j, i, fmt.format(a.iloc[i, j]) + ("*" if sure else ""), ha="center", va="center", fontsize=9.5, color="white" if abs(a.iloc[i, j]) > 0.72 * top else INK)
        up, dn = d.drop_duplicates("prior_from").set_index("prior_from")["prior_to"], d.drop_duplicates("from").set_index("from")["to"]
        ax.set_yticks(range(len(rows)), [f"{100 * k:.0f}% 이상" if not np.isfinite(up[k]) else f"{100 * k:.0f}–{100 * up[k]:.0f}%" for k in rows])
        ax.set_xticks(range(len(cols)), [f"{-100 * dn[k]:.0f}% 넘게 아래" if k < -1 else f"{0 if dn[k] >= 1 else -100 * dn[k]:.0f}–{-100 * k:.0f}% 아래" for k in cols])
        ax.set_xlabel("오늘 종가의 고점 대비 위치", fontsize=9)
        ax.set_ylabel("고점까지의 앞 상승", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
    finish(fig, "slump", "앞 상승의 크기 × 조정의 깊이와 이후 60거래일 (* = 95% 구간이 0을 제외)")

    # 3. payoff of events and of the names beside them
    d = read("payoffs")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    names = list(dict.fromkeys(d["event"]))
    for ax, look in zip(axes, (ALL, LATE, CALM)):
        g = pd.concat([d[(d["event"] == n) & (d["h"] == (5 if n.startswith("하루") else 60)) & (d["look"] == look)] for n in names]).set_index("event").reindex(names)
        y = np.arange(len(names))[::-1]
        ax.errorbar(g["payoff"], y + 0.12, xerr=np.clip(np.array([g["payoff"] - g["payoff_low"], g["payoff_high"] - g["payoff"]]), 0, None), fmt="o", color=BLUE, markersize=7, linewidth=1.6, label="사건 (95% 구간)")
        ax.plot(g["peer_payoff"], y - 0.12, "o", color=ORANGE, markersize=7, label="같은 날 · 같은 변동성 종목")
        ax.plot(g["even"], y, "|", color=INK, markersize=20, markeredgewidth=1.6, label="평균이 0이 되는 손익비")
        ax.set_yticks(y, [f"{n}\n({5 if n.startswith('하루') else 60}일)" for n in names])
        ax.set_title(look, fontsize=10, loc="left")
        ax.set_xlabel("손익비 (평균 이익 ÷ 평균 손실)", fontsize=9)
        ax.grid(axis="x", color="#e6e6e3", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.99, 0.9), ncol=3, fontsize=8.5, frameon=False)
    finish(fig, "payoffs", "정해진 날에 끝낸 손익비: 사건과 비교 종목")

    # 4. first touch
    d = read("touch")
    d = d[d["look"] == ALL]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, (h, pair) in zip(axes, ((60, "+20% / -20%"), (60, "+30% / -15%"), (60, "1σ"))):
        g = d[(d["h"] == h) & (d["pair"] == pair)].set_index("event").reindex(names)
        y = np.arange(len(names))[::-1]
        for dy, k, c, lab in ((0.19, "", BLUE, "사건"), (-0.19, "peer_", ORANGE, "같은 날 · 같은 변동성 종목")):
            ax.barh(y + dy, 100 * g[f"{k}up_first"], height=0.34, color=c, label=f"{lab}: 위에 먼저")
            ax.barh(y + dy, -100 * g[f"{k}down_first"], height=0.34, color=c, alpha=0.45, label=f"{lab}: 아래에 먼저")
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_yticks(y, names)
        ax.set_title(f"{pair if '%' in pair else '±1σ (60일 변동성 단위)'}, {h}거래일 안", fontsize=10, loc="left")
        ax.set_xlabel("← 아래에 먼저 닿은 비율 (%) · 위에 먼저 닿은 비율 (%) →", fontsize=8.5)
        ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.99, 0.9), ncol=4, fontsize=8, frameon=False)
    finish(fig, "touch", "종가 기준으로 어느 눈금에 먼저 닿았나 (진입가 대비, 나머지는 어느 쪽도 아님)")

    # 5. what leaves with the lowest third: falls against rises
    d = read("reading")
    d = d[(d["look"] == ALL) & d["feature"].isin(list(STATE))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, name in zip(axes.flat, names):
        g = d[d["event"] == name]
        ks = sorted(g["k"].unique())
        for i, (f, lab) in enumerate(STATE.items()):
            for j, k in enumerate(ks):
                v = g[(g["feature"] == f) & (g["k"] == k)]
                if v.empty:
                    continue
                v, y = v.iloc[0], (len(STATE) - 1 - i) * 4 + (len(ks) - 1 - j)
                ax.plot([100 * v["balance_low"], 100 * v["balance_high"]], [y, y], color=BLUE, linewidth=1.8)
                ax.plot(100 * v["balance"], y, "o", color=BLUE, markersize=6, label="사건 (95% 구간)" if i + j == 0 else None)
                ax.plot(100 * v["peer_balance"], y, "D", color=ORANGE, markersize=5, label="비교 종목에 같은 제외" if i + j == 0 else None)
                ax.text(1.01, y, f"{k}일", transform=ax.get_yaxis_transform(), fontsize=7.5, va="center", color=INK)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_yticks([(len(STATE) - 1 - i) * 4 + (len(ks) - 1) / 2 for i in range(len(STATE))], list(STATE.values()))
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlabel("빠진 큰 하락 - 빠진 큰 상승 (%p)", fontsize=8.5)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.99, 0.945), ncol=2, fontsize=8.5, frameon=False)
    finish(fig, "balance", "산 뒤의 상태가 나쁜 1/3을 뺐을 때: 오른쪽일수록 큰 하락이 더 많이 빠짐")

    # 6. exchange curve by the return since the entry
    d = read("exchange")
    d = d[(d["look"] == ALL) & (d["feature"] == "cum")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        g = d[d["event"] == name]
        ax.plot([0, 100], [0, 100], color=GREY, linewidth=1, linestyle=":")
        for k, c in zip(sorted(g["k"].unique()), (BLUE, ORANGE, INK)):
            v = g[g["k"] == k].sort_values("cut")
            ax.plot(np.r_[0, 100 * v["rises_removed"], 100], np.r_[0, 100 * v["falls_removed"], 100], "-o", color=c, markersize=4, linewidth=1.6, label=f"{k}일째에 판단")
        ax.set_title(name, fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("함께 빠진 큰 상승 (%)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("빠진 큰 하락 (%)", fontsize=9)
    finish(fig, "exchange", "누적 수익이 낮은 순서로 10%씩 뺄 때 (점선 = 아무 정보가 없을 때, 위쪽일수록 좋음)")

    # 7. what was left by the state since the entry
    d = read("states")
    d = d[(d["look"] == ALL) & (d["feature"] == "cum")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, name in zip(axes.flat, names):
        g = d[d["event"] == name]
        k = 2 if name.startswith("하루") else 10
        v = g[g["k"] == k].sort_values("part")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.plot(v["part"], 100 * v["mean"], "-o", color=BLUE, markersize=6, label="사건: 평균")
        ax.plot(v["part"], 100 * v["median"], "--o", color=BLUE, markersize=4, alpha=0.6, label="사건: 중앙값")
        ax.plot(v["part"], 100 * v["peer_mean"], "-D", color=ORANGE, markersize=5, label="같은 날 · 같은 변동성: 평균")
        if "alike_mean" in v:
            ax.plot(v["part"], 100 * v["alike_mean"], "-s", color=GREY, markersize=5, label="과거 수익률도 비슷한 종목: 평균")
        ax.set_xticks(v["part"], [f"{int(p)}\n({100 * c:+.0f}%)" for p, c in zip(v["part"], v["cum_mid"])])
        ax.set_title(f"{name}: {k}일째 → {5 if name.startswith('하루') else 60}일째", fontsize=10, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("산 뒤 누적 수익 5분위 (괄호 = 그때까지의 중앙값)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("다음 날 시가부터 남은 수익 (%)", fontsize=9)
    axes.flat[0].legend(fontsize=8, frameon=False)
    finish(fig, "left", "산 뒤 오른 종목과 내린 종목에 그 뒤로 남은 수익")

    # 8. years
    d = read("years")
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.6), sharex=True)
    for ax, name in zip(axes.flat, names):
        g = d[d["event"] == name]
        x = 100 * g["n"] * g["ret5" if name.startswith("하루") else "ret60"] / g["n"].sum()
        ax.bar(g["year"], x, color=np.where(g["year"].isin((1999, 2000, 2009, 2020)), ORANGE, BLUE), width=0.75)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(f"{name} ({5 if name.startswith('하루') else 60}일)", fontsize=10, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("전체 평균에 보탠 몫 (%p)", fontsize=9)
    finish(fig, "years", "해마다 전체 평균 수익에 보탠 몫 (주황 = 1999 · 2000 · 2009 · 2020)")
    return made
