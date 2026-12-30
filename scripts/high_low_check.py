"""Can the high and the low of the CRSP panel be used (C-16)? Counts only, on the eligible days of group 0; nothing after a day is read.

    python scripts/high_low_check.py PANEL_DIR ELIGIBLE_PARQUET OUT_CSV
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import bigmove_study as bm

ERAS = {"전체": (1994, 2023), "1994–2003": (1994, 2003), "2004–2013": (2004, 2013), "2014–2023": (2014, 2023)}


def table(o, h, l, c, v, el, year) -> pd.DataFrame:
    rows = []
    for name, (a, b) in ERAS.items():
        m = el & ((year >= a) & (year <= b))[:, None]
        O, H, L, C, V = (x[m].astype(float) for x in (o, h, l, c, v))
        n, traded = len(C), V > 0
        fin = np.isfinite(H) & np.isfinite(L)
        body_top, body_low = np.fmax(O, C), np.fmin(O, C)
        real = traded & fin & (H > L)
        with np.errstate(all="ignore"):
            up, dn = H / body_top - 1, 1 - L / body_low
        rows.append({"period": name, "days": n, "no_trade": (~traded).sum(), "no_open": (traded & ~np.isfinite(O)).sum(), "no_high_low": (traded & ~fin).sum(), "one_price": (traded & fin & (H <= L)).sum(), "usable": real.sum(),
                     "high_under_body": (real & (up < -1e-4)).sum(), "low_over_body": (real & (dn < -1e-4)).sum(), "high_20_over": (real & (up > .2)).sum(), "high_50_over": (real & (up > .5)).sum(), "low_20_under": (real & (dn > .2)).sum(), "low_50_under": (real & (dn > .5)).sum(),
                     "median_up": np.median(up[real]), "p99_up": np.quantile(up[real], .99), "median_dn": np.median(dn[real]), "p99_dn": np.quantile(dn[real], .99)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t0, panel = time.time(), Path(sys.argv[1])
    el = pd.read_parquet(sys.argv[2])
    names = [s for s in el.columns if str(s) != bm.BENCHMARK]
    x = [bm.read_wide(panel / f"{f}.parquet", names).reindex(index=el.index, columns=names).to_numpy("float32") for f in ("open", "high", "low", "close", "volume")]
    t = table(*x, el[names].to_numpy(bool), np.asarray(el.index.year))
    t.to_csv(sys.argv[3], index=False)
    print(t.T.to_string(), f"\n{len(names)} names, {el.index[0].date()} to {el.index[-1].date()}, {time.time() - t0:.1f} s")
