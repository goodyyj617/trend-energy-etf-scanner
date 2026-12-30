"""C-13의 차트 50쌍: 20쌍은 결과까지 보는 관찰용, 30쌍은 결과를 가린 판단용. 사용자의 비공개 폴더에만 쓴다 (CRSP).

    python -m lab.winner_charts make  --panel DIR --stored FILE --fix FILE --out DIR      # after lab/winner_study.py run
    python -m lab.winner_charts score --key FILE --answers FILE                           # prints the number of right answers only

A pair = one signal that became a big winner after 250 sessions and one that failed, same volatility fifth, at most 60 sessions
apart, two different names. No name is used twice in the 50 pairs, and at most 6 pairs come from one year. Drawn with a fixed seed.
Blind pages hold the 252 sessions up to the signal only: price = 100 on the last day, volume against its own mean, sessions before
the signal instead of dates, the same axes on both sides, no name, order of pages and sides by chance. The key is a file of its own.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import winner_study as ws

SEED, OPEN, BLIND = 20261228, 20, 30
APART, PER_YEAR, H = 60, 6, 250
BACK = 252


def choose(d: pd.DataFrame, seed: int = SEED, many: int = OPEN + BLIND) -> pd.DataFrame:
    """One row per pair: number, use ('open' or 'blind'), rows of the winner and the failure, which side the winner is on."""
    rng = np.random.default_rng(seed)
    x = d[d["signal"] & d["valid"] & d[f"net{H}"].notna()]
    good, bad = x[x[f"win{H}"] == 1], x[x[f"fail{H}"] == 1]
    used, per, out = set(), {}, []
    for i in rng.permutation(good.index.to_numpy()):
        a = good.loc[i]
        if len(out) == many:
            break
        if a["col"] in used or per.get(a["year"], 0) >= PER_YEAR:
            continue
        z = bad[(bad["fifth"] == a["fifth"]) & ((bad["t"] - a["t"]).abs() <= APART) & (bad["col"] != a["col"]) & ~bad["col"].isin(used)]
        if not len(z):
            continue
        far = (np.log(z["sigma"] / a["sigma"]).abs() / .10 + (z["t"] - a["t"]).abs() / APART)
        j = far.idxmin()
        used |= {a["col"], z.loc[j, "col"]}
        per[a["year"]] = per.get(a["year"], 0) + 1
        out.append((i, j))
    p = pd.DataFrame(out, columns=["winner", "failure"])
    n = min(OPEN, int(round(len(p) * OPEN / many)))
    p["use"] = "blind"
    p.loc[rng.permutation(len(p))[:n], "use"] = "open"
    p["winner_side"] = np.where(rng.random(len(p)) < .5, "A", "B")
    p = p.iloc[rng.permutation(len(p))]
    p["number"] = p.groupby("use").cumcount() + 1
    return p.sort_values(["use", "number"]).reset_index(drop=True)


def before(w: ws.World, t: int, col: int) -> pd.DataFrame:
    """What a blind page may show: 252 sessions up to the evening of the signal, without dates or prices."""
    at = np.arange(t - BACK + 1, t + 1)
    c, v = w.b.c[at, col].astype(float), np.nan_to_num(w.p.volume[at, col].astype(float))
    return pd.DataFrame({"session": at - t, "price": 100 * c / c[-1], "volume": v / v.mean()})


def after(w: ws.World, t: int, col: int) -> pd.DataFrame:
    """The 250 sessions behind it, up to the last price of the series."""
    at = np.arange(t, min(t + H + 2, w.T))
    c = np.where(w.has[at, col], w.p.close[at, col], np.nan).astype(float)
    return pd.DataFrame({"session": at - t, "price": 100 * c / float(w.b.c[t, col])}).dropna()


def _fonts():
    plt = bm.use_fonts()
    family = plt.rcParams["font.family"]
    plt.rcParams["font.family"] = [*([family] if isinstance(family, str) else family), "DejaVu Sans"]              # for the minus sign
    return plt


def _panel(ax, bx, x: pd.DataFrame, y: tuple, v: float) -> None:
    ax.plot(x["session"], x["price"], color=bm.INK, linewidth=1.2)
    ax.set_yscale("log")
    ax.set_ylim(*y)
    ticks = [k for k in (5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 300, 400, 600, 1000, 1500, 2000, 3000) if y[0] <= k <= y[1]]
    ax.set_yticks(ticks, [f"{k}" for k in ticks])
    ax.minorticks_off()
    bx.bar(x["session"], np.minimum(x["volume"], v), width=1.0, color="#b0aea6")
    bx.set_ylim(0, v)
    bx.set_yticks([0, round(v / 2), round(v)])


def _limits(parts: list) -> tuple:
    p = np.concatenate([x["price"].to_numpy() for x in parts])
    p = p[p > 0]
    return max(p.min() / 1.06, 1), p.max() * 1.06


def draw_blind(w: ws.World, d: pd.DataFrame, pairs: pd.DataFrame, file: Path) -> None:
    from matplotlib.backends.backend_pdf import PdfPages
    plt = _fonts()
    with PdfPages(file, metadata={"Title": "blind", "CreationDate": None, "ModDate": None}) as pdf:
        for q in pairs.itertuples():
            two = {q.winner_side: q.winner, "B" if q.winner_side == "A" else "A": q.failure}
            x = {k: before(w, int(d.at[i, "t"]), int(d.at[i, "col"])) for k, i in two.items()}
            y, v = _limits(list(x.values())), float(np.ceil(max(np.percentile(z["volume"], 98) for z in x.values())))
            fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.6), sharex=True, height_ratios=(3.4, 1))
            for k, side in enumerate("AB"):
                _panel(axes[0, k], axes[1, k], x[side], y, v)
                axes[0, k].set_title(side, loc="left", fontsize=15)
                axes[1, k].set_xlabel("신호일까지 남은 거래일 (0 = 신호가 나온 날 저녁)", fontsize=9)
            axes[0, 0].set_ylabel("신호일 종가 = 100 (로그 눈금)", fontsize=9)
            axes[1, 0].set_ylabel("거래량 (1년 평균 = 1)", fontsize=9)
            fig.suptitle(f"문제 {q.number} / {len(pairs)}   250거래일 뒤 한쪽은 +100% 이상, 다른 쪽은 −30% 이하였습니다. 어느 쪽이 올랐을까요?", x=.01, ha="left", fontsize=12)
            fig.text(.01, .012, "먼저 이유를 적고 고르세요.   이유:                                                                                                         선택:  A  /  B", fontsize=10)
            fig.tight_layout(rect=(0, .04, 1, .97))
            pdf.savefig(fig)
            plt.close(fig)


def draw_open(w: ws.World, d: pd.DataFrame, pairs: pd.DataFrame, names: dict, file: Path) -> None:
    from matplotlib.backends.backend_pdf import PdfPages
    plt = _fonts()
    with PdfPages(file) as pdf:
        for q in pairs.itertuples():
            rows = [d.loc[q.winner], d.loc[q.failure]]
            b, a = [before(w, int(r["t"]), int(r["col"])) for r in rows], [after(w, int(r["t"]), int(r["col"])) for r in rows]
            y, v = _limits([*b, *a]), float(np.ceil(max(np.percentile(z["volume"], 98) for z in b)))
            fig, axes = plt.subplots(3, 2, figsize=(11.7, 8.2), sharex=True, height_ratios=(3.4, 1, .75))
            for k, (r, what, c) in enumerate(zip(rows, ("큰 승자", "실패"), (bm.BLUE, bm.ORANGE))):
                _panel(axes[0, k], axes[1, k], b[k], y, v)
                axes[0, k].plot(a[k]["session"], a[k]["price"].clip(lower=y[0]), color=c, linewidth=1.5)
                for ax in axes[:2, k]:
                    ax.axvline(0, color=bm.INK, linewidth=.8, linestyle=(0, (4, 2)))
                s = w.p.symbols[int(r["col"])]
                axes[0, k].set_title(f"{what}: {names.get(s, s)} (PERMNO {s}), 신호일 {w.p.dates[int(r['t'])].date()}\n250거래일 순수익 {r[f'net{H}']:+.0%}, 60거래일 {r['net60']:+.0%}", loc="left", fontsize=10)
                axes[1, k].tick_params(labelbottom=True)
                axes[2, k].axis("off")
                shown = [f"{ws.FEATURES[f]} {r[f]:+.0%}" if f in ("high", "low", "before", "r63", "jump") else f"{ws.FEATURES[f]} {r[f]:.2f}" for f in ws.FEATURES]
                axes[2, k].text(0, .95, "\n".join("   |   ".join(shown[i:i + 3]) for i in (0, 3, 6)), transform=axes[2, k].transAxes, fontsize=7.8, va="top", color="#55534d", linespacing=1.6)
                axes[1, k].set_xlabel("신호일부터의 거래일", fontsize=9)
            axes[0, 0].set_ylabel("신호일 종가 = 100 (로그 눈금)", fontsize=9)
            axes[1, 0].set_ylabel("거래량 (이전 1년 평균 = 1)", fontsize=9)
            fig.suptitle(f"관찰 {q.number} / {len(pairs)}   점선 왼쪽 = 살 때 보이던 것, 오른쪽 = 그 뒤", x=.01, ha="left", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, .97))
            pdf.savefig(fig)
            plt.close(fig)


def score(key: pd.DataFrame, answers: pd.DataFrame) -> dict:
    """answers: number, choice (A or B). Only totals come out; which page was right stays in the key."""
    a = answers.assign(choice=answers["choice"].astype(str).str.strip().str.upper()).set_index("number")["choice"]
    a = a[a.isin(["A", "B"])]
    if a.index.duplicated().any():
        raise ValueError("같은 문제에 답이 둘 이상 있음")
    k = key.set_index("number")["winner_side"].reindex(a.index)
    if k.isna().any():
        raise ValueError("정답표에 없는 문제 번호가 있음")
    n, right = len(a), int((a == k).sum())
    return {"answered": n, "right": right, "chance_of_this_many_or_more": sum(comb(n, i) for i in range(right, n + 1)) / 2 ** n if n else None}


def make(w: ws.World, d: pd.DataFrame, names: dict, folder: Path) -> pd.DataFrame:
    folder.mkdir(parents=True, exist_ok=True)
    hidden = folder / "정답 (블라인드 판단 뒤에 열기)"
    hidden.mkdir(exist_ok=True)
    p = choose(d)
    first, second = p[p["use"] == "open"], p[p["use"] == "blind"]
    draw_open(w, d, first, names, folder / "1_관찰용_20쌍_결과공개.pdf")
    draw_blind(w, d, second, folder / "2_블라인드_30쌍.pdf")
    pd.DataFrame({"number": second["number"], "choice": "", "reason": ""}).to_csv(folder / "3_답안지.csv", index=False, encoding="utf-8-sig")
    tell = lambda i, k: {f"{k}_symbol": w.p.symbols[int(d.at[i, "col"])], f"{k}_name": names.get(w.p.symbols[int(d.at[i, "col"])], ""), f"{k}_date": str(w.p.dates[int(d.at[i, "t"])].date()), f"{k}_net250": round(float(d.at[i, f"net{H}"]), 4)}
    pd.DataFrame([{"number": q.number, "winner_side": q.winner_side, **tell(q.winner, "winner"), **tell(q.failure, "failure")} for q in second.itertuples()]).to_csv(hidden / "blind_key.csv", index=False, encoding="utf-8-sig")
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="승자와 실패의 차트 50쌍 (C-13)")
    ap.add_argument("what", choices=("make", "score"))
    for k in ("panel", "stored", "fix", "out", "key", "answers"):
        ap.add_argument(f"--{k}", type=Path)
    a = ap.parse_args(argv)
    if a.what == "score":
        print(json.dumps(score(pd.read_csv(a.key), pd.read_csv(a.answers)), ensure_ascii=False))
        return
    if not (a.out / "public" / "DONE").exists():
        raise SystemExit("C-13을 먼저 돌려야 함")
    folder = a.out / "charts_private"
    if folder.exists():
        raise SystemExit("차트가 이미 있음: 다시 만들지 않음")
    w, _ = ws.crsp_world(a.panel, a.stored, a.fix, a.out / "private", False)
    d = pd.read_parquet(a.out / "private" / "rows.parquet")
    if (w.p.symbols[d["col"]].astype(str) != d["symbol"].astype(str).to_numpy()).any() or (w.p.dates[d["t"]] != pd.DatetimeIndex(d["date"])).any():
        raise SystemExit("저장된 행과 가격 자료가 맞지 않음")
    names = pd.read_csv(a.panel / "info.csv", dtype={"symbol": str}).set_index("symbol")["name"].dropna().astype(str).to_dict()
    p = make(w, d, names, folder)
    t = lambda k: d.loc[p[k], "t"].to_numpy()
    s = lambda k: d.loc[p[k], "sigma"].to_numpy()
    e = d.loc[p["winner"], "year"].to_numpy()
    public = {"pairs": p["use"].value_counts().to_dict(), "names": int(pd.concat([d.loc[p["winner"], "col"], d.loc[p["failure"], "col"]]).nunique()), "years": int(len(set(e))), "largest_year": int(pd.Series(e).value_counts().max()), "median_sessions_apart": float(np.median(np.abs(t("winner") - t("failure")))),
              "median_abs_ln_sigma_gap": float(np.median(np.abs(np.log(s("winner") / s("failure")))))}
    (a.out / "public" / "charts.json").write_text(json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(public, ensure_ascii=False))


if __name__ == "__main__":
    main()
