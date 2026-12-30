"""Two charts for the design of C-13, from tables that are already in the repository (no prices, no new calculation of returns).

    python scripts/select_01_figures.py [FOLDER]          # default docs/research/lab/figures/select_01_design

1_when.png   C-10 (2026-12-24_exit_01/years.csv): in which years the big winners were bought, and the same days' ordinary names
2_path.png   C-09 (2026-12-24_trend_01/B/forms.csv.gz): names in a strong trend by the efficiency of their 60-session path
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import bigmove_study as bm  # noqa: E402

LAB = ROOT / "docs" / "research" / "lab"
GREY = "#b0aea6"
LOOKS = {"전체": "1994–2023년", "2014–2023": "2014–2023년", "1999·2000·2009·2020년 제외": "1999 · 2000 · 2009 · 2020년 제외"}


def when(plt, folder: Path) -> None:
    y = pd.read_csv(LAB / "2026-12-24_exit_01" / "years.csv")
    s, o = (y[y["group"] == g].set_index("year") for g in ("강세", "일반"))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 7.4), sharex=True)
    ax.bar(s.index - .2, s["n"] / s["n"].sum() * 100, .38, color=GREY, label=f"전체 진입 {s['n'].sum():,}건 가운데 그해의 몫")
    ax.bar(s.index + .2, s["winners"] / s["winners"].sum() * 100, .38, color=bm.ORANGE, label=f"큰 승자 {s['winners'].sum()}건 가운데 그해의 몫")
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("큰 승자는 몇 해에 몰려 있었다", fontsize=10, loc="left")
    bx.axhline(0, color=GREY, linewidth=.8)
    bx.plot(s.index, s["hold250"] * 100, color=bm.ORANGE, linewidth=2, marker="o", markersize=4, label="60일 +50%를 넘은 종목")
    bx.plot(o.index, o["hold250"] * 100, color=bm.BLUE, linewidth=2, marker="o", markersize=4, label="같은 날 · 같은 변동성의 일반 종목")
    bx.set_ylabel("산 해별 250거래일 평균 손익 (%)")
    bx.legend(frameon=False, fontsize=9, loc="upper center")
    bx.set_title(f"두 묶음은 같은 해에 벌고 같은 해에 잃었다 (연도별 평균의 상관 {np.corrcoef(s['hold250'], o['hold250'])[0, 1]:.2f})", fontsize=10, loc="left")
    bx.set_xticks(range(1994, 2023, 2))
    finish(plt, fig, folder / "1_when.png", "언제 샀는가: C-10의 저장된 집계 (0번 묶음, 1994–2022년 진입, 비용 뒤)\n큰 승자 = 250일 보유 손익의 상위 5% (+155% 이상). 결과를 알고 고른 것")


def path(plt, folder: Path) -> None:
    f = pd.read_csv(LAB / "2026-12-24_trend_01" / "B" / "forms.csv.gz")
    f = f[(f["form"] == "er60") & (f["h"] == 60)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    a = f[f["look"] == "전체"].sort_values("part")
    for k, c, name in (("dn60_20", bm.ORANGE, "−20%에 닿음"), ("up30", bm.BLUE, "+30%에 닿음")):
        v = a[k].to_numpy() * 100
        ax.plot(a["part"], v, color=c, linewidth=2, marker="o", markersize=5)
        ax.annotate(name, (5, v[-1]), xytext=(9, -3), textcoords="offset points", fontsize=9, color=bm.INK)
        for x, w in zip(a["part"], v):
            ax.annotate(f"{w:.0f}", (x, w), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
    ax.set_ylim(0, 42), ax.set_xlim(.7, 6.1)
    ax.set_ylabel("산 뒤 60거래일 안에 (%)")
    ax.set_title("고르게 오른 종목은 실패도, 큰 상승도 드물다", fontsize=10, loc="left")
    for z, (k, name) in enumerate(LOOKS.items()):
        d = f[f["look"] == k].sort_values("part")
        x, c = d["part"] + (z - 1) * .2, (bm.INK, bm.BLUE, bm.ORANGE)[z]
        bx.errorbar(x, d["diff_mean"] * 100, [(d["diff_mean"] - d["diff_mean_low"]) * 100, (d["diff_mean_high"] - d["diff_mean"]) * 100], fmt="o", color=c, markersize=5, linewidth=1.4, label=name)
    bx.axhline(0, color=GREY, linewidth=.8)
    bx.set_ylabel("같은 날 · 같은 변동성 종목과의 차이 (%p)")
    bx.legend(frameon=False, fontsize=8.5, loc="upper left")
    bx.set_title("60거래일 평균 수익의 차이와 95% 구간", fontsize=10, loc="left")
    for q in (ax, bx):
        q.set_xticks(range(1, 6), ["1\n가장 들쭉날쭉", "2", "3", "4", "5\n가장 고름"])
        q.set_xlabel("60일 경로 효율 ER60의 5분위")
    finish(plt, fig, folder / "2_path.png", "어떻게 올랐는가: C-09의 저장된 집계 (0번 묶음, 앞 55일 수익률 상위 20%인 62,828행)\n5분위마다 60일 수익률과 변동성도 다르다. 모양 35칸 가운데 눈에 띈 칸이며 확인된 결과가 아니다")


def finish(plt, fig, file: Path, title: str) -> None:
    fig.suptitle(title, fontsize=10.5, x=.01, ha="left", color=bm.INK)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(file, dpi=150)
    plt.close(fig)


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else LAB / "figures" / "select_01_design"
    folder.mkdir(parents=True, exist_ok=True)
    plt = bm.use_fonts()
    family = plt.rcParams["font.family"]
    plt.rcParams["font.family"] = [*([family] if isinstance(family, str) else family), "DejaVu Sans"]                  # for the minus sign
    when(plt, folder)
    path(plt, folder)


if __name__ == "__main__":
    main()
