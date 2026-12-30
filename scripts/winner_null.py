"""C-13의 표를 정보가 없는 가상 가격 30년에서 만듭니다: 우연만으로 특징의 차이와 '단서' 표시가 얼마나 나오는지 (참고용, 통과 관문이 아님).

    python -m scripts.winner_null SEED OUT_DIR        # seed 1–20
    python -m scripts.winner_null collect OUT_DIR FILE

Prices as in scripts/capital_null.py: expected return 0 for everyone and every day, no memory, volatility differs between names and
never changes, a common market step, halts, delistings with a mean of 0. No feature can say anything about the later return except
through the volatility of the name. The fifth is made from 60 days, so a little of the true volatility is left inside it, and
features that hint at it (calm, jump, market, high) change winners AND failures here as well: that size is what the reference is for.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lab import bigmove_study as bm
from lab import capital_study as cs
from lab import winner_study as ws

WIDE, SHARE = 3, .05
UNIT = 1 / np.sqrt(1 - SHARE + SHARE * WIDE ** 2)


def world(seed: int, n: int = 210, first: str = "1992-06-01") -> ws.World:
    rng = np.random.default_rng(7000 + seed)
    dates = pd.bdate_range(first, "2023-12-29")
    T = len(dates)

    def steps(sd, shape):
        a = np.broadcast_to(sd * UNIT, (1, shape[1]))
        x = rng.standard_normal(shape) * a * np.where(rng.random(shape) < SHARE, WIDE, 1)
        return x - np.log((1 - SHARE) * np.exp(a ** 2 / 2) + SHARE * np.exp((WIDE * a) ** 2 / 2))

    vol, gap = rng.uniform(.015, .055, n), steps(np.full(n, .003), (T, n))
    market = steps(np.full(1, .010), (T, 1))
    c = 20 * np.exp(np.cumsum(steps(vol, (T, n)) + market + gap, axis=0))
    o = np.vstack([c[:1], c[:-1]]) * np.exp(gap)
    v = np.where(rng.random((T, n)) < .003, 0, 1e6)
    event = np.full(n, cs.NEVER)
    for j in range(0, n, 3):
        at = rng.integers(400, T - 5)
        last = c[at, j] * rng.choice([.4, 1.6])
        v[at, j] = 1e6
        c[at + 1:, j], o[at + 1:, j], v[at + 1:, j] = np.nan, np.nan, 0
        c[at + 1, j] = o[at + 1, j] = last
        event[j] = at + 1
    el = (np.arange(T)[:, None] > 260) & np.isfinite(c) & (v > 0)
    spy = 100 * np.exp(np.cumsum(market[:, 0] + .0003))
    p = bm.Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), o.astype("float32"), c.astype("float32"), v.astype("float32"), el, {}, spy, cap_rank=np.full((T, n), 1500, "float32"))
    return ws.World(p, event)


def collect(folder: Path, out: Path) -> None:
    """Over the worlds: the 5–95% range and the largest size of every difference, and how many marks a world gets."""
    t = pd.concat([pd.read_csv(f).assign(seed=int(f.stem.split("_")[1])) for f in sorted(folder.glob("labels_*.csv"))])
    key = ["sample", "how", "horizon", "feature"]
    rows = []
    for k, g in t.groupby(key, sort=False):
        row = dict(zip(key, k)) | {"worlds": g["seed"].nunique()}
        for v in (*ws.OUT, "balance", "tilt"):
            row |= {f"{v}_q05": g[v].quantile(.05), f"{v}_q95": g[v].quantile(.95), f"{v}_largest": g[v].abs().max(), f"{v}_outside": int(((g[f"{v}_lo"] > 0) | (g[f"{v}_hi"] < 0)).sum())}
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    marks = t.assign(**{k: t[k].notna() for k in ("avoid", "capture", "unsure", "strong")}).groupby([*key[:3], "seed"])[["avoid", "capture", "unsure", "strong"]].sum()
    n = marks.groupby(level=[0, 1, 2]).agg(["mean", "max"])
    n.columns = [f"{a}_{b}" for a, b in n.columns]
    n.reset_index().to_csv(out.with_name(out.stem + "_marks.csv"), index=False, float_format="%.6g")
    print(n.to_string())
    t = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("pairs_*.csv"))])
    g = t[t["n"].notna()].groupby(["sample", "r63_above", "part", "horizon"], sort=False)
    z = pd.concat([g.size().rename("worlds"), *(x.rename(f"{v}_{k}") for v in ws.OUT for k, x in (("q05", g[v].quantile(.05)), ("q95", g[v].quantile(.95))))], axis=1)
    z.reset_index().to_csv(out.with_name(out.stem + "_pairs.csv"), index=False, float_format="%.6g")


def main() -> None:
    if sys.argv[1] == "collect":
        return collect(Path(sys.argv[2]), Path(sys.argv[3]))
    seed, folder, began = int(sys.argv[1]), Path(sys.argv[2]), time.time()
    tables, d = ws.study(world(seed))
    for k in ("labels", "features", "pairs", "direct", "versus", "thirds"):
        tables[k].to_csv(folder / f"{k}_{seed}.csv", index=False)
    print(seed, round(time.time() - began), "초, 신호", int(d["signal"].sum()), "행", len(d), flush=True)


if __name__ == "__main__":
    main()
