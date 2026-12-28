"""C-14의 집계를 정보가 없는 가상 가격 30년에서 끝까지 돌립니다: 코드 검산과 참고 분포 (통과 관문이 아님).

    python -m scripts.breadth_null SEED OUT_DIR        # seed 1–20: 파일까지 만드는 예행
    python -m scripts.breadth_null collect OUT_DIR FILE

The prices of scripts/winner_null.py: expected return 0 for everyone on every day, so no state of the market can make strong names
better than their pool. What the differences look like here is what the code and luck make by themselves.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

from lab import breadth_figures as bf
from lab import breadth_study as bs
from lab import winner_study as ws
from scripts.winner_null import world


def rehearse(seed: int, folder: Path) -> None:
    w, out, began = world(seed), folder / f"world_{seed}", time.time()
    sig = ws.signals(w)
    d = ws.outcomes(w, ws.place(ws.rows_of(w, sig)))
    d["date"] = w.p.dates[d["t"]]
    for k in ("public", "private"):
        (out / k).mkdir(parents=True, exist_ok=True)
    ws.table_states(w, d, ws.Boot()).to_csv(out / "states.csv", index=False, float_format="%.6g")
    trades = out / "trades.parquet"
    d.to_parquet(trades)
    days = bs.daily(w.p, w.b)
    days.to_parquet(out / "private" / "days.parquet")
    counts = {"rows": len(d), "signals": len(bs.sample(bs.join(d, days), 250)), "sessions": len(days), "signal_days_open": len(bs.signal_days(days)), "eligible_cells_1994_on": int(w.p.eligible[w.s0:].sum())}
    bs.EXPECTED = counts
    (out / "private" / "meta_states.json").write_text(json.dumps({"task": "C-14 가상 가격", "counts": counts, "inputs": {trades.name: bs.sha(trades)}}), encoding="utf-8")
    bs.tables(trades, out, out, lambda *_: None)
    if seed == 1:
        bf.write_figures(out / "public", out / "figures", "정보가 없는 가상 가격 (코드 검산용, 실제 시장이 아님)")
    trades.unlink()
    print(seed, round(time.time() - began), "초, 신호", counts["signals"], flush=True)


def collect(folder: Path, out: Path) -> None:
    t = pd.concat([pd.read_csv(f / "public" / "reference.csv").assign(seed=int(f.name.split("_")[1])) for f in sorted(folder.glob("world_*"))])
    rows = []
    for (h, v), g in t.groupby(["horizon", "value"], sort=False):
        x = g["rare_minus_rest"]
        rows.append({"horizon": h, "value": v, "worlds": len(g), "mean": x.mean(), "sd": x.std(), "q05": x.quantile(.05), "q95": x.quantile(.95), "largest": x.abs().max(), "zero_outside_block": int(((g["block_lo"] > 0) | (g["block_hi"] < 0)).sum()), "outside_shift_5_95": int(((g["shifts_below"] < .05) | (g["shifts_below"] > .95)).sum())})
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    collect(Path(sys.argv[2]), Path(sys.argv[3])) if sys.argv[1] == "collect" else rehearse(int(sys.argv[1]), Path(sys.argv[2]))
