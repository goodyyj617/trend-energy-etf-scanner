"""C-11의 잔여 영향 계산 (가상 거래): 상장폐지까지 들고 간 거래만, 비용은 연구의 정의대로 바뀐다."""
import numpy as np
import pandas as pd

from lab import sell_fix_residual as sr
from lab import sell_study as ss


def test_scenarios_change_only_trades_held_into_the_delisting():
    t = pd.DataFrame({"how": ["replace", "none", "replace"], "dlret": [.25, -.5, .1]}, index=["1", "2", "3"])
    d = pd.DataFrame({"symbol": ["1", "2", "3"], "cost": [.01, .02, .03]})
    gross = np.array([[1.1, 1.2 * 1.25], [.9, .8], [1.0, 1.3 * 1.1]])          # value per 1 paid, the last day held into the end
    net = (gross - 1 - d["cost"].to_numpy()[:, None]).astype("float32")
    end = np.array([[0, ss.DELISTED], [0, ss.UNFILLED], [0, ss.DELISTED]])
    new, two, open_ = sr.scenarios(d, net, end, t, {"1"})
    assert two.tolist() == [True, False, False] and open_.tolist() == [False, True, False]
    want = {"main": net[:, 1], "undecided_dlret_0": [1.2 - 1.01, net[1, 1], net[2, 1]], "uncorrected_source": [net[0, 1], .8 * .5 - 1.02, net[2, 1]],
            "uncorrected_-30": [net[0, 1], .8 * .7 - 1.02, net[2, 1]], "uncorrected_-100": [net[0, 1], -1.02, net[2, 1]]}
    for k, x in new.items():
        np.testing.assert_allclose(x[:, 1], want[k], atol=1e-6)
        np.testing.assert_allclose(x[:, 0], net[:, 0], atol=1e-7)


def test_undecided_needs_a_delisting_return_that_matches():
    x = pd.DataFrame({"PERMNO": list("abcd"), "date": pd.Timestamp("2001-03-01"), "DLSTCD": [233., 233., 233., np.nan], "RET": [.002, .002, 0., .002], "DLRET": [.00205, .01, 0., .002]})
    assert sr.undecided(x) == {"a"}


def test_policy_table():
    t = pd.DataFrame({"how": ["normal", "replace", "replace", "none"], "code": [580, 574, 233, 574], "status": ["missing T", "zero", "missing S", "nonzero"], "bad": [True, True, False, False], "assumed": [True, False, False, False]})
    p = sr.policy(t).set_index("source")
    assert p.loc["결측 T", ["main_run", "minus30_run", "standard"]].tolist() == ["0%", "−30%", "−30%"]
    assert p.loc["관측 0%", ["main_run", "minus30_run", "standard"]].tolist() == ["0%", "−30%", "0%"]
    assert p.loc["결측 S", "standard"] == "0%" and p.loc["관측 0% 아님", "standard"] == "없음"
