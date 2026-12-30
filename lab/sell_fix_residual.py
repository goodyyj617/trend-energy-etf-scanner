"""What the open points of C-11 could still move in C-10, from the stored trades only (no price is read, nothing is rerun).

    python -m lab.sell_fix_residual --work DIR --stored DIR --fixed DIR --out DIR

undecided  names whose daily RET and DLRET on the delisting day agree within 0.01%p (DLRET above 0.1%): maybe one return twice
uncorrected names whose delisting return is still missing in the panel
Scenarios change only trades held into the delisting; entries, planned days and placebo shuffles stay those of C-10.
--work holds table.parquet (lab.delist_fix, with the csv status) and tails.parquet, --stored C-10, --fixed C-11. Out: tables without names.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import delist_fix as df
from . import sell_study as ss

CLASS = {2: "합병 등 (200대)", 3: "교환 (300대)", 4: "청산 (400대)", 5: "기타 (500대, 성과 부진 아님)"}
NAMES = [f"F {h}일" for h in ss.FIXED] + list(ss.RULES)


def undecided(tails: pd.DataFrame) -> set:
    k = tails[tails["DLSTCD"] >= 200].sort_values("date").drop_duplicates("PERMNO", keep="last")
    a, b = (pd.to_numeric(k[c], errors="coerce") for c in ("RET", "DLRET"))
    return set(k["PERMNO"][(b.abs() > 1e-3) & ((a - b).abs() <= 1e-4)])


def scenarios(d: pd.DataFrame, net: np.ndarray, end: np.ndarray, t: pd.DataFrame, twice: set) -> tuple[dict, np.ndarray, np.ndarray]:
    """{name: net like `net`}, trades of undecided and of uncorrected names. gross + 1 of a trade held into the delisting is
    (last close / entry) x (1 + the delisting return already in the panel)."""
    s, cost = d["symbol"].astype(str), d["cost"].to_numpy()[:, None]
    how, dl = t["how"].reindex(s).to_numpy(), t["dlret"].reindex(s).to_numpy(float)
    open_ = how == "none"
    two = s.isin(twice).to_numpy() & ~open_                      # an uncorrected name has no DLRET in the panel to remove
    held = end >= ss.DELISTED
    base = net.astype("float64")
    def new(rows, factor):
        x = base.copy()
        at = held & rows[:, None]
        x[at] = ((base + cost + 1) * factor[:, None] - 1 - cost)[at]
        return x
    one = np.ones(len(d))
    out = {"main": base, "undecided_dlret_0": new(two, np.where(two, 1 / np.where(two, 1 + dl, 1), 1)), "uncorrected_source": new(open_, np.where(open_, 1 + np.nan_to_num(dl), 1)),
           "uncorrected_-30": new(open_, .70 * one), "uncorrected_-100": new(open_, 0 * one)}
    return out, two, open_


class Means:
    """Weighted means of a method, of holding to H and of both placebos, with the resampled entry years of C-10."""

    def __init__(self, d: pd.DataFrame, plan: dict):
        self.d, self.plan, self.w, self.n = d, plan, d["w"].to_numpy(), np.arange(len(d))
        self.near, self.far = ss.shuffles(ss.cells(d)[0]), ss.far_shuffles(d)[0]
        self.year = {}
        for g in ss.GROUPS:
            m = (d["group"] == g).to_numpy()
            u, block = np.unique(d["y"].to_numpy()[m], return_inverse=True)
            self.year[g] = m, block, len(u), ss.draws(len(u))

    def of(self, net: np.ndarray) -> pd.DataFrame:
        rows = []
        for H in ss.HS:
            hold = net[:, H]
            for name in [x for x in NAMES if (H, x) in self.plan]:
                p = self.plan[H, name]
                x = {"": net[self.n, p], "hold": hold}
                if name in ss.RULES:
                    x |= {"far": np.mean([net[self.n, p[who]] for who in self.far], axis=0), "near": np.mean([net[self.n, p[who]] for who in self.near], axis=0)}
                for g, (m, block, size, pick) in self.year.items():
                    w = self.w[m]
                    sw = np.bincount(block, w, size)
                    s = {k: np.bincount(block, w * v[m], size) for k, v in x.items()}
                    r = {"group": g, "H": H, "method": name, "mean": s[""].sum() / sw.sum()}
                    for k in list(s)[1:]:
                        z = s[""] - s[k]
                        r[f"vs_{k}"] = z.sum() / sw.sum()
                        r[f"vs_{k}_low"], r[f"vs_{k}_high"] = np.quantile((pick @ z) / (pick @ sw), [.025, .975])
                    rows.append(r)
        return pd.DataFrame(rows)


def counts(b: Means, net: np.ndarray, end: np.ndarray, sets: dict) -> pd.DataFrame:
    """Trades actually held into the delisting, for the method and per shuffle on average for the placebos."""
    rows, held = [], end >= ss.DELISTED
    for H in ss.HS:
        for name in [x for x in NAMES if (H, x) in b.plan]:
            p = b.plan[H, name]
            h = {"": held[b.n, p]}
            if name in ss.RULES:
                h |= {k: np.mean([held[b.n, p[who]] for who in f], axis=0) for k, f in (("far", b.far), ("near", b.near))}
            for g, (m, *_) in b.year.items():
                for k, rows_of in sets.items():
                    at = m & rows_of
                    x = at & h[""]
                    y = net[b.n, p][x]
                    rows.append({"group": g, "H": H, "method": name, "names": k, "n": int(m.sum()), "in_these_names": int(at.sum()), "held_to_end": int(x.sum()), "distinct_names": int(b.d["symbol"][x].nunique()),
                                 **{f"held_to_end_{o}": float(h[o][at].sum()) for o in ("far", "near") if o in h}, "weight_share": b.w[x].sum() / b.w[m].sum(),
                                 "their_mean": np.average(y, weights=b.w[x]) if x.any() else np.nan, "part_of_mean": (b.w[x] * y).sum() / b.w[m].sum()})
    return pd.DataFrame(rows)


def policy(t: pd.DataFrame) -> pd.DataFrame:
    perf = df.performance(t["code"])
    kind = np.where(perf, "성과 부진 퇴출 (500, 520–584)", (t["code"] // 100).map(CLASS))
    say = {"zero": "관측 0%", "nonzero": "관측 0% 아님"}
    x = pd.DataFrame({"panel": t["how"].map({"normal": "코드가 이미 있음", "replace": "막대 값을 바꿈", "add": "막대를 새로 넣음", "none": "보정하지 않음"}), "kind": kind,
                      "source": t["status"].map(lambda s: say.get(s, s.replace("missing", "결측"))), "names": 1})
    none, dl = (t["how"] == "none").to_numpy(), np.where(t["status"] == "nonzero", "원본 값", "0%")
    x["main_run"] = np.where(none, "없음", dl)
    x["minus30_run"] = np.where(none, "없음", np.where(t["bad"], "−30%", dl))
    x["standard"] = np.where(none, "없음", np.where(t["assumed"], "−30%", dl))
    return x.groupby([c for c in x if c != "names"], as_index=False)["names"].sum()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="C-11 잔여 영향 (저장된 거래만)")
    for k in ("work", "stored", "fixed", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    t0, lines = time.time(), []
    def log(m):
        lines.append(m)
        print(m)
    targets = [a.out / f for f in ("residual_counts.csv", "residual_effects.csv", "residual_policy.csv", "residual_log.txt")]
    if any(f.exists() for f in targets):
        raise SystemExit("이미 있는 파일은 덮어쓰지 않습니다")
    t = pd.read_parquet(a.work / "table.parquet").set_index("symbol", drop=False)
    twice = undecided(pd.read_parquet(a.work / "tails.parquet"))
    d = pd.read_parquet(a.stored / "private" / "trades.parquet")
    z, low = (np.load(a.fixed / "private" / f"paid_{k}.npz") for k in ("main", "low"))
    net, end = z["net"], z["end"]
    plan = {(H, n): d[f"{H} {n}"].to_numpy() for H in ss.HS for n in ss.RULES} | {(H, f"F {h}일"): np.full(len(d), h) for H in ss.HS for h in ss.FIXED if h <= H}
    log(f"가려내지 못한 종목 {len(twice)}개 (이미 맞던 종목 {(t.loc[list(twice), 'how'] == 'normal').sum()}, 미보정과 겹침 {(t.loc[list(twice), 'how'] == 'none').sum()}), 미보정 종목 {(t['how'] == 'none').sum()}개")
    new, two, open_ = scenarios(d, net, end, t, twice)
    b = Means(d, plan)
    was = pd.read_csv(a.fixed / "public" / "main_methods.csv").query("look == '전체'").set_index(["group", "H", "method"])
    res = {k: b.of(x) for k, x in new.items()}
    now = res["main"].set_index(["group", "H", "method"])
    for mine, theirs in (("mean", "mean"), ("vs_hold", "vs_hold_mean"), ("vs_far", "vs_placebo_mean"), ("vs_far_low", "vs_placebo_mean_low"), ("vs_far_high", "vs_placebo_mean_high"), ("vs_near", "vs_near_mean"), ("vs_near_low", "vs_near_mean_low")):
        gap = (now[mine] - was[theirs].reindex(now.index)).abs().max()
        log(f"저장된 C-11 표와 같은가: {theirs} 가장 큰 차이 {gap:.1e}")
        if not gap < 2e-5:
            raise SystemExit("저장된 표가 재현되지 않아 중단")
    out = pd.concat([x.assign(scenario=k) for k, x in res.items()], ignore_index=True)
    ref = out["scenario"].eq("main")
    base = out[ref].set_index(["group", "H", "method"])
    at = pd.MultiIndex.from_frame(out[["group", "H", "method"]])
    for c in ("mean", "vs_hold", "vs_far", "vs_near"):
        out[f"change_{c}"] = out[c].to_numpy() - base[c].reindex(at).to_numpy()
    cnt = counts(b, net, end, {"가려내지 못한 143": two, "미보정 47": open_})
    s = d["symbol"].astype(str)
    ass, held = t["assumed"].reindex(s).fillna(False).to_numpy(bool) & ~open_, end >= ss.DELISTED
    same = np.where(held & ass[:, None], ((net.astype("float64") + d["cost"].to_numpy()[:, None] + 1) * .70 - 1 - d["cost"].to_numpy()[:, None]), net)
    log(f"표준 정책으로 바꾼 C-10 거래 손익과 저장된 −30% 실행의 가장 큰 차이 {np.abs(same - low['net']).max():.1e} (두 계산이 같으면 0에 가까움)")
    a.out.mkdir(parents=True, exist_ok=True)
    cnt.to_csv(targets[0], index=False, float_format="%.6g")
    out[["scenario"] + [c for c in out if c != "scenario"]].to_csv(targets[1], index=False, float_format="%.6g")
    policy(t).to_csv(targets[2], index=False, encoding="utf-8")
    log(f"끝 [{time.time() - t0:.0f}s]")
    targets[3].write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
