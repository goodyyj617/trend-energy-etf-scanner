"""C-05의 세 질문을 나머지 아홉 묶음에서 한 번 확인한다 (C-06). Not a strategy: no exit rule, no pass mark for a system.

    python -m lab.edge_confirm --panel DIR --eligible FILE --out DIR --rehearse     # group 0, the sample the questions came from
    python -m lab.edge_confirm --panel DIR --eligible FILE --out DIR --confirm      # groups 1-9, once, approved 2026-12-22

One number per question (`questions`): return from the next session's normal open to the close of the 20th session.

Q1  first close 20% above the lowest close of 60 sessions. Largest day >= 50% of the rise (log) minus the others.
Q2  first close 10% below the 60-session high after a rise of 30% or more. Largest day >= 25% of that rise minus the others.
Q3  day of +10% whose close is within 2% of the highest close of 252 sessions, minus the mean of the names of the same day,
    volatility fifth and third of distance to that high.

Q1/Q2: every return first loses the mean of its day and volatility fifth, then the two sides are compared inside cells of
rise x volatility fifth x length, cells weighted n1*n0/(n1+n0), days pooled. Baselines are taken inside each hash group.
A signal is decided on what the day's close shows; a signal without a normal open on the very next session, or with fewer
than 60 sessions left before 2024, has no outcome and is counted in `funnel.csv` (G134).

Everything else written here is read beside the three numbers and changes no answer.
out/public = tables without symbols. out/private = one row per event (licensed: stays on the user's drive), so that the
readings never need the panel again.
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import edge_study as es
from .edge_study import H, Board, block_of, cells_of, direct, interval, pullback_cells

MAIN, LEVEL = 20, 1 - 0.05 / 3        # one window, three questions: 98.3% intervals
NEAR = -0.02
QUESTIONS = {"Q1": ("초기 +20%: 최대 하루가 상승의 50% 이상 - 미만", -1), "Q2": ("+30% 상승 뒤 첫 -10%: 최대 하루가 앞 상승의 25% 이상 - 미만", -1),
             "Q3": ("52주 최고 종가 2% 안의 +10% 날 - 같은 날·변동성·고가 거리의 종목", +1)}
SIDES = {"Q1": ("하루 집중 (50% 이상)", "나머지"), "Q2": ("하루 집중 (25% 이상)", "나머지")}
PLACES = ((NEAR, 1.0, "고가 2% 안"), (-0.10, NEAR, "2–10% 아래"), (-0.30, -0.10, "10–30% 아래"), (-1.01, -0.30, "30% 넘게 아래"))
BIG = {5: (0.10, -0.10), 20: (0.20, -0.15), 60: (0.30, -0.20)}
ERAS = (("1994–2003", 1994, 2003), ("2004–2013", 2004, 2013), ("2014–2023", 2014, 2023))
CAPS = (("시총 1–500위", 0, 500), ("시총 501–1,000위", 500, 1000), ("시총 1,001–2,000위", 1000, 2000), ("시총 2,001위 아래", 2000, 1e9))
MONEY = (("하루 거래대금 500만 달러 미만", 0, 5e6), ("하루 거래대금 500만–2,000만 달러", 5e6, 2e7), ("하루 거래대금 2,000만 달러 이상", 2e7, 1e18))
# one-way cost in bp by era and size (docs/research/lab/2026-11-11_stage_t/cost_era_cap.csv, half_bp). That estimate failed
# its own check for the largest names, so it is read as a rough size of the cost and shown beside a flat 20 bp.
COST_YEARS = (2001, 2008)
COST = np.array([[18.6, 37.1, 71.8, 132.5, 333.5], [22.0, 21.5, 40.7, 76.3, 199.5], [20.5, 21.6, 32.2, 78.4, 203.2]])


# --------------------------------------------------------------------------- events

def nonjump_peers(b: Board, far: np.ndarray, t: np.ndarray, col: np.ndarray) -> dict:
    """The other way to say "same place": names of the same day and fifth that also closed within 2% of their high and did
    not gain 10% that day."""
    out = {h: np.full(len(t), np.nan) for h in H} | {"peers": np.zeros(len(t), int)}
    with np.errstate(invalid="ignore"):
        ok = b.live & (far >= NEAR) & ~(b.g >= np.log(1 + es.DAY))
    for i, (a, j) in enumerate(zip(t, col)):
        c = np.flatnonzero(ok[a] & (b.fifth[a] == b.fifth[a, j]))
        out["peers"][i] = len(c)
        if len(c) >= 5:
            for h in H:
                out[h][i] = b.fwd[h][a, j] - b.fwd[h][a, c].mean(dtype="float64")
    return out


def cell_of_place(b: Board, far: np.ndarray, t: np.ndarray, col: np.ndarray) -> pd.DataFrame:
    """What Q3 is compared with: size and distances of the names in the same day x fifth x third of distance."""
    rows = []
    for a, j in zip(t, col):
        day = np.flatnonzero(b.signal[a] & (b.fifth[a] == b.fifth[a, j]))
        part = es.thirds_in(far[a, day], np.zeros(len(day)))
        c = day[(part == part[day == j][0]) & b.live[a, day]]
        with np.errstate(invalid="ignore"):
            rows.append((len(c), np.median(far[a, c]), (far[a, c] >= NEAR).mean(), (b.g[a, c] >= np.log(1 + es.DAY)).mean()))
    return pd.DataFrame(rows, columns=["cell_n", "cell_far", "cell_near", "cell_jump"])


def collect(b: Board, group: int, raw_money: np.ndarray | None = None, coverage: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(events with an outcome, the two other rises of C-05, what happened to every signal)."""
    far = es.distance(b)
    ev = bm.states(b.p, least=bm.LOW_WINDOW)                             # G132: the low needs 60 observed closes
    first = ev[ev["state"] == "초기"]
    first = first[b.signal[first["t"], first["col"]]]
    pulled = es.pullbacks(b)
    pulled = pulled[pulled["state"] == "조정"]
    jt, jc = es.first_days(b, signals=True)
    funnel = []
    for q, t, col in (("Q1", first["t"].to_numpy(), first["col"].to_numpy()), ("Q2", pulled["t"].to_numpy(int), pulled["col"].to_numpy(int)),
                      ("Q3", jt[far[jt, jc] >= NEAR], jc[far[jt, jc] >= NEAR]), ("+10% 날 전체", jt, jc)):
        why, n = np.unique(b.why_not(t, col), return_counts=True)
        funnel += [{"question": q, "what": k or "평가 가능", "n": int(v)} for k, v in zip(why, n)]
    every = es.rises(b, ev, least=bm.LOW_WINDOW)
    kept = every[every["event"] == "초기"].assign(question="Q1")
    p = es.pullback_events(b)
    p = p[p["state"] == "조정"].assign(question="Q2")
    p["one"] = p["share"] >= es.PULL_SHARE
    t, col = es.first_days(b)
    j = es.add_looks(b, b.outcome(t, col).assign(high=far[t, col]), far, t, col).assign(question="Q3")
    j["one"] = j["high"] < -0.30                                         # what C-05 would leave out among +10% days
    near = np.flatnonzero(j["high"].to_numpy() >= NEAR)
    peers = nonjump_peers(b, far, t[near], col[near])
    for h in H:
        j[f"peer{h}"] = np.nan
        j.iloc[near, j.columns.get_loc(f"peer{h}")] = peers[h]
    j["peers"] = 0
    j.iloc[near, j.columns.get_loc("peers")] = peers["peers"]
    if coverage and len(near):
        place = cell_of_place(b, far, t[near], col[near]).set_index(j.index[near])
        j = j.join(place)
    # length of the rise and its cell, in one column for all questions
    kept["cell"], p["cell"] = cells_of(kept), pullback_cells(p)
    out = pd.concat([kept, p.drop(columns=["low", "seen", "top"]), j], ignore_index=True)
    out["cap"] = b.p.cap_rank[out["t"], out["col"]] if b.p.cap_rank is not None else np.nan
    m = raw_money if raw_money is not None else es.roll(b.p.close * b.p.volume, 20, "mean", 10)
    out["money"] = m[out["t"], out["col"]]
    out["group"], out["symbol"], out["date"] = group, b.p.symbols[out["col"]], b.p.dates[out["t"]]
    return out, every.assign(group=group), pd.DataFrame(funnel)


# --------------------------------------------------------------------------- the three numbers

def questions(d: pd.DataFrame) -> pd.DataFrame:
    h, rows = MAIN, []
    for q, (text, sign) in QUESTIONS.items():
        e = d[d["question"] == q]
        if q == "Q3":
            e = e[e["high"] >= NEAR]
            v, lo, hi = interval(e[f"beside{h}"], block_of(e, h), 5000, LEVEL)
            r = {"difference": v, "low": lo, "high": hi, "n_one": int(np.isfinite(e[f"beside{h}"]).sum())}
        else:
            r = direct(e[f"rel{h}"].to_numpy(), e["one"].to_numpy(), e["cell"].to_numpy(), block_of(e, h), 5000, LEVEL)
        answer = "예상 방향이고 구간이 0을 제외" if sign * r["low"] > 0 and sign * r["high"] > 0 else "구간이 0을 제외하지만 예상과 반대" if r["low"] * r["high"] > 0 else "구간이 0을 포함"
        rows.append({"question": q, "text": text, "expected": "+" if sign > 0 else "-", **r, "answer": answer})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- read beside them

def split(d: pd.DataFrame) -> dict:
    out = {}
    for q, (a, z) in SIDES.items():
        e = d[d["question"] == q]
        out[q, a], out[q, z], out[q, "전체"] = e[e["one"]], e[~e["one"]], e
    j = d[d["question"] == "Q3"]
    for lo, hi, name in PLACES:
        out["Q3", name] = j[(j["high"] >= lo) & (j["high"] < hi)]
    out["Q3", "+10% 날 전체"] = j
    return out


def looks_of(e: pd.DataFrame) -> dict:
    return ({"전체": e} | {k: e[(e["y"] >= a) & (e["y"] <= z)] for k, a, z in ERAS} | {k: e[(e["cap"] > a) & (e["cap"] <= z)] for k, a, z in CAPS}
            | {k: e[(e["money"] >= a) & (e["money"] < z)] for k, a, z in MONEY})


def one_way(e: pd.DataFrame) -> np.ndarray:
    """Rough one-way cost of each event as a fraction."""
    size = np.searchsorted((500, 1000, 2000, 3000), np.where(np.isfinite(e["cap"]), e["cap"], 9999), side="left")
    return COST[np.searchsorted(COST_YEARS, e["y"], side="right"), size] / 1e4


def table_sides(d: pd.DataFrame, sessions: int) -> pd.DataFrame:
    """Absolute and relative returns, their spread, room and adverse move of each side."""
    rows = []
    for (q, side), whole in split(d).items():
        for look, e in looks_of(whole).items():
            if len(e) < 30:
                continue
            years = max(e["y"].nunique(), 1)
            r = {"question": q, "side": side, "look": look, "n": len(e), "per_year": len(e) / years, "per_day": len(e) / (sessions * years / d["y"].nunique()), "gone": e["gone"].mean(),
                 "cost_one_way_bp": 1e4 * one_way(e).mean()}
            for h in H:
                x, y = e[f"ret{h}"], e[f"rel{h}"]
                r |= {f"ret{h}": x.mean(), f"median{h}": x.median(), f"won{h}": (x > 0).mean()} | {f"p{int(100 * k)}_{h}": x.quantile(k) for k in (.05, .10, .25, .75, .90, .95)}
                r[f"rel{h}"], r[f"rel{h}_low"], r[f"rel{h}_high"] = interval(y, block_of(e, h))
                r[f"relmedian{h}"] = y.median()
                r |= {f"up{h}": e[f"up{h}"].median(), f"dn{h}": e[f"dn{h}"].median(), f"hit_up{h}": (e[f"up{h}"] >= BIG[h][0]).mean(), f"hit_dn{h}": (e[f"dn{h}"] <= BIG[h][1]).mean()}
                r |= {f"net20bp{h}": x.mean() - 0.004, f"net{h}": (x - 2 * one_way(e)).mean(), f"netmedian{h}": (x - 2 * one_way(e)).median(), f"netrel{h}": (y - 2 * one_way(e)).mean()}
            r["up60_50"] = (e["up60"] >= 0.50).mean()
            rows.append(r)
    return pd.DataFrame(rows)


def table_effects(d: pd.DataFrame) -> pd.DataFrame:
    """The same three comparisons for the other windows, measures, years and sizes (95% intervals, not adjusted for their number)."""
    rows = []
    for q in QUESTIONS:
        whole = d[d["question"] == q]
        whole = whole[whole["high"] >= NEAR] if q == "Q3" else whole
        for look, e in ({**looks_of(whole), "120거래일 안에 끝난 종목 제외 (사후)": whole[~whole["gone"]]}).items():
            for h in H:
                kinds = {"상대": f"rel{h}"} if q != "Q3" else {"상대": f"beside{h}", "날짜·변동성만 맞춤": f"rel{h}", "고가 2% 안의 급등하지 않은 종목 대비": f"peer{h}"}
                if look == "전체":
                    kinds |= {"절대": f"ret{h}", "최고 종가까지": f"up{h}", "최저 종가까지": f"dn{h}"} if q != "Q3" else {}
                    kinds |= {"하루 늦게": f"late{h}"} if q != "Q1" else {}
                for kind, k in kinds.items():
                    if k not in e or np.isfinite(e[k]).sum() < 60:
                        continue
                    if q == "Q3":
                        v, lo, hi = interval(e[k], block_of(e, h))
                        r = {"difference": v, "low": lo, "high": hi, "n_one": int(np.isfinite(e[k]).sum())}
                    elif min(e["one"].sum(), (~e["one"].astype(bool)).sum()) < 30:
                        continue
                    else:
                        r = direct(e[k].to_numpy(), e["one"].to_numpy(), e["cell"].to_numpy(), block_of(e, h))
                    rows.append({"question": q, "look": look, "h": h, "kind": kind, **r})
    return pd.DataFrame(rows)


def table_years(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q in QUESTIONS:
        for y, e in d[d["question"] == q].groupby("y"):
            if q == "Q3":
                e = e[e["high"] >= NEAR]
                v, n = e[f"beside{MAIN}"].mean(), len(e)
            else:
                r = direct(e[f"rel{MAIN}"].to_numpy(), e["one"].to_numpy(), e["cell"].to_numpy(), block_of(e, MAIN), 2)
                v, n = r["difference"], r["n_one"]
            rows.append({"question": q, "year": int(y), "n": n, "difference": v, "ret": e.loc[e["one"].astype(bool) if q != "Q3" else e.index, f"ret{MAIN}"].mean()})
    return pd.DataFrame(rows)


def table_exclusion(d: pd.DataFrame, every: pd.DataFrame) -> pd.DataFrame:
    """Leaving the concentrated rises (or the +10% days far below the high) out: mean of what stays, and which winners and
    losers leave. Without information all three shares equal the share of names removed."""
    sets = {"Q1 초기 상승에서 하루 집중 제외": d[d["question"] == "Q1"], "Q2 첫 조정에서 하루 집중 제외": d[d["question"] == "Q2"],
            "Q3 +10% 날에서 고가 30% 넘게 아래 제외": d[d["question"] == "Q3"], "5일 +15%에서 하루 집중 제외": every[every["event"] == "5일"], "60일 +30%에서 하루 집중 제외": every[every["event"] == "60일"]}
    rows = []
    for name, e in sets.items():
        out = e["one"].to_numpy(bool)
        for h in H:
            ret, rel, up, dn = (e[f"{k}{h}"].to_numpy("float64") for k in ("ret", "rel", "up", "dn"))
            ok, (big, bad) = np.isfinite(rel), BIG[h]
            t = pd.DataFrame({"b": block_of(e, h), "all": rel, "n": 1.0, "kept": np.where(out, 0, rel), "m": ~out}, dtype="float64")[ok].groupby("b").sum().to_numpy()
            s = t[np.random.default_rng(bm.SEED).integers(0, len(t), (1000, len(t)))].sum(axis=1)
            gain = s[:, 2] / s[:, 3] - s[:, 0] / s[:, 1]
            share = lambda m: out[m].mean() if m.any() else np.nan
            rows.append({"rule": name, "h": h, "n": len(e), "removed": out.mean(), "ret_all": ret.mean(), "ret_kept": ret[~out].mean(), "ret_removed": ret[out].mean(), "rel_all": rel[ok].mean(),
                         "rel_kept": rel[ok & ~out].mean(), "gain": rel[ok & ~out].mean() - rel[ok].mean(), "gain_low": np.quantile(gain, .025), "gain_high": np.quantile(gain, .975),
                         "winner_line": big, "loser_line": bad, "winners": int((up >= big).sum()), "winners_removed": share(up >= big), "losers_removed": share(dn <= bad),
                         "up50_removed": share(up >= .5), "ended_up_removed": share(ret >= big), "ended_down_removed": share(ret <= bad), "top5_removed": share(ret >= np.quantile(ret, .95)),
                         "median_all": np.median(ret), "median_kept": np.median(ret[~out])})
    return pd.DataFrame(rows)


def table_days(d: pd.DataFrame, sessions: int) -> pd.DataFrame:
    """How many candidates a day brings (in the groups that were read)."""
    rows = []
    for (q, side), e in split(d).items():
        n = np.zeros(sessions)
        c = e["date"].value_counts().to_numpy()
        n[:len(c)] = c
        rows.append({"question": q, "side": side, "n": len(e), "mean": n.mean(), "median": np.median(n), "p90": np.quantile(n, .9), "max": n.max(), "days_without": (n == 0).mean()})
    return pd.DataFrame(rows)


def table_spread(d: pd.DataFrame) -> pd.DataFrame:
    """Histogram of the 20-session return, absolute and relative (last bins open)."""
    edges = np.r_[-np.inf, np.arange(-0.50, 0.501, 0.05), np.inf]
    rows = []
    for (q, side), e in split(d).items():
        for kind in ("ret", "rel"):
            x = e[f"{kind}{MAIN}"].dropna()
            n = np.histogram(x, edges)[0]
            rows += [{"question": q, "side": side, "kind": kind, "from": a, "to": z, "share": v / len(x)} for a, z, v in zip(edges[:-1], edges[1:], n)]
    return pd.DataFrame(rows)


def table_coverage(d: pd.DataFrame) -> pd.DataFrame:
    j = d[(d["question"] == "Q3") & (d["high"] >= NEAR)]
    r = {"n": len(j), "far_median": j["high"].median(), "beside_covered": np.isfinite(j[f"beside{MAIN}"]).mean(), "peer_covered": np.isfinite(j[f"peer{MAIN}"]).mean(), "peers_median": j["peers"].median()}
    for k in ("cell_n", "cell_far", "cell_near", "cell_jump"):
        r[k] = j[k].median() if k in ("cell_n", "cell_far") else j[k].mean()
    for q in ("Q1", "Q2"):
        e = d[d["question"] == q]
        both = e.groupby("cell")["one"].agg(lambda x: 0 < x.sum() < len(x))
        r[f"{q}_cells"], r[f"{q}_cells_both"], r[f"{q}_used"] = len(both), int(both.sum()), e["cell"].map(both).mean()
    return pd.DataFrame([r])


# --------------------------------------------------------------------------- figures from the public tables only

def write_figures(public: Path, folder: Path, before: Path | None = None) -> None:
    """`before` = the public folder of the rehearsal, drawn beside the confirmation."""
    plt = bm.use_fonts()
    folder.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(public / f"{n}.csv")
    BLUE, ORANGE, GREY, INK, LIGHT = bm.BLUE, bm.ORANGE, bm.GREY, bm.INK, "#86b9e3"

    q = read("questions").set_index("question")
    old = pd.read_csv(before / "questions.csv").set_index("question") if before else None
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    names = {"Q1": "Q1 초기 +20%\n하루 집중 - 나머지", "Q2": "Q2 첫 -10% 조정\n하루 집중 - 나머지", "Q3": "Q3 고가 근처 +10% 날\n- 같은 위치의 종목"}
    for i, k in enumerate(names):
        for dy, t, color, label in ((-0.13, old, "#7a7a7a", "group 0 (질문이 나온 표본, 1,331종목)"), (0.13, q, BLUE, "group 1–9 (이번 확인, 11,928종목)")):
            if t is None:
                continue
            v, lo, hi = 100 * t.loc[k, ["difference", "low", "high"]].astype(float)
            ax.errorbar(v, i + dy, xerr=[[v - lo], [hi - v]], fmt="o", color=color, linewidth=2, markersize=6, label=label if i == 0 else None)
            ax.annotate(f"{v:+.2f}", (hi, i + dy), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=color, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(range(3), names.values())
    ax.invert_yaxis()
    ax.set_xlabel("다음 정상 시가부터 20거래일, 상대 수익률의 차이 (%p, 98.3% 구간)")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    fig.tight_layout()
    fig.savefig(folder / "questions.png", dpi=130)
    plt.close(fig)

    e = read("effects")
    e = e[e["kind"] == "상대"]
    looks = ["전체"] + [x[0] for x in ERAS] + [x[0] for x in CAPS] + [x[0] for x in MONEY]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.4), sharey=True)
    for ax, k in zip(axes, QUESTIONS):
        for dy, h, color in ((-0.22, 5, LIGHT), (0, 20, BLUE), (0.22, 60, INK)):
            g = e[(e["question"] == k) & (e["h"] == h)].set_index("look").reindex(looks)
            v, lo, hi = (100 * g[c].to_numpy(float) for c in ("difference", "low", "high"))
            ax.errorbar(v, np.arange(len(g)) + dy, xerr=np.array([v - lo, hi - v]), fmt="o", color=color, linewidth=1.5, markersize=4, label=f"{h}거래일")
        ax.axvline(0, color=INK, linewidth=1)
        for edge in (0.5, 3.5, 7.5):
            ax.axhline(edge, color=GREY, linewidth=0.6)
        ax.set_title(names[k].replace("\n", " ") if k == "Q3" else names[k].replace("\n", ": "), loc="left", fontsize=9)
        ax.set_xlabel("%p (95% 구간)")
    axes[0].set_yticks(range(len(looks)), looks)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(-0.02, 0))
    fig.tight_layout()
    fig.savefig(folder / "effects.png", dpi=130)
    plt.close(fig)

    d = read("spread")
    d = d[d["kind"] == "ret"]
    s = read("sides")
    s = s[s["look"] == "전체"].set_index(["question", "side"])
    pairs = [("Q1", *SIDES["Q1"]), ("Q2", *SIDES["Q2"]), ("Q3", PLACES[0][2], PLACES[3][2])]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True)
    for ax, (k, a, z) in zip(axes, pairs):
        for side, color in ((z, GREY), (a, BLUE)):
            g = d[(d["question"] == k) & (d["side"] == side)]
            x = np.r_[-52.5, 100 * (g["from"].to_numpy()[1:-1] + g["to"].to_numpy()[1:-1]) / 2, 52.5]
            r = s.loc[(k, side)]
            ax.step(x, 100 * g["share"], where="mid", color=color, linewidth=2, label=f"{side}: 평균 {100 * r['ret20']:+.1f}%, 중앙값 {100 * r['median20']:+.1f}% ({int(r['n']):,}건)")
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title({"Q1": "Q1 초기 +20% 확인 뒤", "Q2": "Q2 첫 -10% 조정 뒤", "Q3": "Q3 +10% 날 뒤, 52주 고가까지 거리별"}[k], loc="left")
        ax.set_xlabel("이후 20거래일 절대 수익률 (%, 양 끝은 ±50% 밖)")
        ax.set_ylim(0, 1.45 * 100 * d["share"].max())
        ax.legend(framealpha=1, edgecolor="none", fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("후보 중 비율 (%)")
    fig.tight_layout()
    fig.savefig(folder / "spread.png", dpi=130)
    plt.close(fig)

    x = read("exclusion")
    x = x[x["h"] == 60]
    fig, ax = plt.subplots(figsize=(12.5, 3.9))
    for dx, k, color, label in ((-0.27, "removed", GREY, "제외되는 후보"), (0, "losers_removed", ORANGE, "제외되는 하락 (60거래일 안 종가 -20% 이하 도달)"), (0.27, "winners_removed", BLUE, "제외되는 상승 (+30% 이상 도달)")):
        ax.bar(np.arange(len(x)) + dx, 100 * x[k], width=0.25, color=color, label=label)
        for i, v in enumerate(100 * x[k]):
            ax.annotate(f"{v:.0f}", (i + dx, v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(x)), [r.replace("에서 ", "에서\n") for r in x["rule"]], fontsize=8)
    ax.set_ylim(0, 1.35 * 100 * x[["removed", "losers_removed", "winners_removed"]].to_numpy().max())
    ax.set_ylabel("전체 중 비율 (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(folder / "exclusion.png", dpi=130)
    plt.close(fig)

    y = read("years")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.2))
    for ax, k in zip(axes, QUESTIONS):
        g = y[y["question"] == k]
        ax.bar(g["year"], 100 * g["difference"], color=[BLUE if v > 0 else ORANGE for v in g["difference"]], width=0.75)
        ax.axhline(0, color=INK, linewidth=1)
        ax.set_title(f"{names[k].splitlines()[0]}: 해마다의 20거래일 차이 (%p)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "years.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- run

def money_of(panel: Path, p: bm.Prices) -> np.ndarray | None:
    """20-session mean of the actual price x actual volume, where the panel holds them."""
    if not (panel / "extra_raw_close.parquet").exists():
        return None
    get = lambda f: bm.read_wide(panel / f"{f}.parquet", list(p.symbols))[list(p.symbols)].to_numpy("float32")
    return es.roll(get("extra_raw_close") * get("extra_raw_volume"), 20, "mean", 10)


def changed(now: pd.DataFrame, then: pd.DataFrame) -> pd.DataFrame:
    """Events that appear only with or only without the separation of signal and outcome."""
    rows = []
    for q in QUESTIONS:
        a, z = (set(map(tuple, d.loc[(d["question"] == q) & ((q != "Q3") | (d["high"] >= NEAR)), ["group", "col", "t"]].to_numpy())) for d in (now, then))
        rows.append({"question": q, "now": len(a), "before": len(z), "only_now": len(a - z), "only_before": len(z - a)})
    return pd.DataFrame(rows)


def run(panel: Path, eligible: Path, out: Path, groups, compare: bool = False, before: Path | None = None, log=print) -> None:
    began, public, private = time.time(), Path(out) / "public", Path(out) / "private"
    if (public / "questions.csv").exists() and not compare:
        raise SystemExit(f"이미 실행한 결과가 있습니다: {public} (확인은 한 번만)")
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    parts, others, funnels, old, names, sessions = [], [], [], [], 0, 0
    for k in groups:
        done = private / f"group_{k}.json"
        if done.exists() and not compare:                          # an interrupted run goes on where it stopped
            e, other, f = (pd.read_parquet(private / f"{n}_{k}.parquet") for n in ("events", "rises", "funnel"))
            m = json.loads(done.read_text(encoding="utf-8"))
            parts, others, funnels, names, sessions = parts + [e], others + [other], funnels + [f], names + m["symbols"], m["sessions"]
            continue
        p = es.load_group(panel, eligible, k)
        none, shape = np.full(p.close.shape, np.nan, "float32"), bm.volatility(p)
        b = Board(p, none, none, *shape)
        e, other, f = collect(b, k, money_of(panel, p))
        parts.append(e)
        others.append(other)
        funnels.append(f)
        names, sessions = names + len(p.symbols), int(((p.dates >= bm.START)).sum())
        if compare:
            old.append(collect(Board(p, none, none, *shape, hindsight=True), k, coverage=False)[0])
        for n, x in (("events", e), ("rises", other), ("funnel", f)):
            x.to_parquet(private / f"{n}_{k}.parquet")
        done.write_text(json.dumps({"symbols": len(p.symbols), "sessions": sessions}), encoding="utf-8")
        log(f"[{time.time() - began:5.0f}초] 묶음 {k}: 종목 {len(p.symbols):,}개, 사건 {len(e):,}개")
        del b, p, none, shape
    d, every = pd.concat(parts, ignore_index=True), pd.concat(others, ignore_index=True)
    tables(d, every, pd.concat(funnels), sessions, public)
    if compare:
        o = pd.concat(old, ignore_index=True)
        questions(o).to_csv(public / "questions_before_g134.csv", index=False)
        changed(d, o).to_csv(public / "changed_by_g134.csv", index=False)
    (public / "meta.json").write_text(json.dumps({"source": "CRSP panel_daily3000", "sample": f"groups {min(groups)}-{max(groups)} of 10", "symbols": names, "sessions": sessions, "from": bm.START, "to": bm.END,
                                                 "seconds": round(time.time() - began), "seed": bm.SEED, "level": LEVEL, "window": MAIN}, ensure_ascii=False, indent=2), encoding="utf-8")
    if find_spec("matplotlib"):
        write_figures(public, public / "figures", before)
    log(f"[{time.time() - began:5.0f}초] 끝: {public}")


def tables(d: pd.DataFrame, every: pd.DataFrame, funnel: pd.DataFrame, sessions: int, public: Path) -> None:
    questions(d).to_csv(public / "questions.csv", index=False)
    funnel.groupby(["question", "what"], sort=False)["n"].sum().reset_index().to_csv(public / "funnel.csv", index=False)
    for name, t in (("sides", table_sides(d, sessions)), ("effects", table_effects(d)), ("years", table_years(d)), ("exclusion", table_exclusion(d, every)), ("days", table_days(d, sessions)),
                    ("spread", table_spread(d)), ("coverage", table_coverage(d)), ("direct", es.table_direct(every))):
        t.to_csv(public / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="C-05의 세 질문을 나머지 아홉 묶음에서 한 번 확인")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--eligible", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--before", type=Path, help="예행 결과의 public 폴더 (그림에 함께 그림)")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--rehearse", action="store_true", help="이미 읽은 0번 묶음")
    which.add_argument("--confirm", action="store_true", help="나머지 아홉 묶음, 한 번")
    a = ap.parse_args(argv)
    run(a.panel, a.eligible, a.out, range(1, 10) if a.confirm else range(1), a.rehearse, a.before)


if __name__ == "__main__":
    main()
