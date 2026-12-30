"""Synthetic DAA-G12 signals, canary protection and realized returns."""

import pandas as pd
import pytest

from taaportfolios.daa import DAA_G12, NotEnoughDataError

RISK = [f"R{i}" for i in range(10)] + ["VWO", "LQD_r"]
CASH = ["LQD_c", "IEF", "SHY"]


def prices(months: int = 13) -> pd.DataFrame:
    dates = pd.period_range("2019-12", periods=months, freq="M")
    return pd.DataFrame(100.0, index=dates.astype(str), columns=RISK + CASH + ["BND"])


def strategy(data: pd.DataFrame) -> DAA_G12:
    return DAA_G12(data[RISK + CASH], RISK, CASH, data[["BND", "VWO"]])


@pytest.mark.parametrize(
    ("bnd", "vwo", "slots"),
    [(110, 110, 6), (90, 110, 3), (110, 90, 3), (90, 90, 0)],
)
def test_canary_protection_and_ties(bnd: int, vwo: int, slots: int) -> None:
    data = prices()
    data.loc["2020-12", RISK] = 110
    data.loc["2020-12", ["BND", "VWO"]] = [bnd, vwo]
    data.loc["2020-12", ["LQD_r", "LQD_c", "IEF", "SHY"]] = [95, 95, 98, 98]
    model = strategy(data)
    selected = model.selected().iloc[0]
    assert selected[selected == 1].index.tolist() == RISK[:slots] + ["IEF"]
    weights = model.allocations().iloc[0]
    assert weights[RISK[:slots]].tolist() == pytest.approx([1 / 6] * slots)
    assert weights["IEF"] == pytest.approx(1 - slots / 6)
    assert weights.sum() == pytest.approx(1)


def test_unused_risk_slots_stay_unallocated() -> None:
    data = prices()
    data.loc["2020-12", RISK] = 90
    data.loc["2020-12", ["BND", "R0", "R1", "R2"]] = [110, 120, 110, 100]
    model = strategy(data)
    # One bad canary allows three positions, but only two qualify.
    weights = model.allocations().iloc[0]
    assert weights[RISK[:2]].tolist() == pytest.approx([1 / 6, 1 / 6])
    assert (weights[RISK[2:]] == 0).all()
    assert weights[CASH].sum() == pytest.approx(0.5)
    assert weights.sum() == pytest.approx(5 / 6)


def test_lqd_and_vwo_roles() -> None:
    data = prices()
    data.loc["2020-12", ["BND", "VWO", "R0", "LQD_r", "LQD_c"]] = [
        90,
        110,
        115,
        120,
        120,
    ]
    model = strategy(data)
    profile = model.month_profile("2020-12")
    assert profile.at["LQD_r", "%"] == pytest.approx(100 / 6)
    assert profile.at["LQD_c", "%"] == pytest.approx(50)
    assert profile.at["VWO", "%"] == pytest.approx(100 / 6)
    assert profile.at["VWO", "13612W"] == profile.at[" VWO", "13612W"]
    assert profile.loc[[" BND", " VWO"], ["Ranking", "%"]].isna().all().all()
    assert model.month_profile_cnry("2020-12").index.tolist() == ["BND", "VWO"]


def test_previous_signal_and_annual_compounding() -> None:
    data = prices(25)
    data.loc["2020-12":, ["VWO", "BND"]] = 90
    data.loc["2020-12", "IEF"] = 110
    data.loc["2021-01":, "IEF"] = 99
    data.loc["2021-01", "SHY"] = 120
    data.loc["2021-02":, "SHY"] = 132
    model = strategy(data)
    contributions = model.returns()
    assert contributions.at["2021-01", "IEF"] == pytest.approx(-0.1)
    assert contributions.at["2021-02", "SHY"] == pytest.approx(0.1)
    assert model.yearly_returns().at[2021] == pytest.approx(-0.01)


def test_history_limits() -> None:
    with pytest.raises(NotEnoughDataError):
        strategy(prices(12))
    assert strategy(prices(14)).returns().index.tolist() == ["2021-01"]


@pytest.mark.parametrize("fullyears", [True, False])
def test_one_signal_without_returns(fullyears: bool) -> None:
    model = strategy(prices())
    assert len(model.allocations()) == 1
    assert model.returns().empty
    pd.testing.assert_series_equal(
        model.yearly_returns(fullyears=fullyears), pd.Series(dtype="float64")
    )


def test_strategy_name() -> None:
    assert "Defensive Asset Allocation" in str(strategy(prices()))


def test_short_canary_history_identifies_daa() -> None:
    data = prices()
    model = DAA_G12(data[RISK + CASH], RISK, CASH, data[["BND", "VWO"]].iloc[:12])
    with pytest.raises(ValueError, match="DAA"):
        model.w13612_cnry()


@pytest.mark.parametrize(
    ("bnd", "vwo", "cash"),
    [
        (100, 110, 0.5),
        (110, 100, 0.5),
        (100, 100, 1.0),
        (100, 90, 1.0),
        (100.0001, 110, 0.0),
        (99.9999, 110, 0.5),
    ],
)
def test_canary_zero_before_rounding(bnd: float, vwo: float, cash: float) -> None:
    data = prices()
    data.loc["2020-12", RISK] = 110
    data.loc["2020-12", ["BND", "VWO"]] = [bnd, vwo]
    model = strategy(data)
    assert 0 in model.month_profile_cnry("2020-12")["13612W"].values
    assert model.percents().at["2020-12", "BF"] == pytest.approx(cash)
    assert model.selected().iloc[0][RISK].sum() == 6 * (1 - cash)
    assert model.allocations().iloc[0][CASH].sum() == pytest.approx(cash)
