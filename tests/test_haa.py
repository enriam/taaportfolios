"""Synthetic HAA signals and realized returns without private market data."""

import pandas as pd
import pytest

from taaportfolios.haa import HAA_G8, HAA_U1, NotEnoughDataError

type Variant = type[HAA_G8 | HAA_U1]
VARIANTS = (HAA_G8, HAA_U1)
RISK = ["SPY", "IWM", "VEA", "VWO", "DBC", "VNQ", "TLT", "IEF_r"]
CASH = ["BIL", "IEF_c"]


def prices(months: int = 14) -> pd.DataFrame:
    dates = pd.period_range("2019-12", periods=months, freq="M")
    return pd.DataFrame(
        100.0, index=dates.astype(str), columns=RISK[:-1] + ["BIL", "IEF", "TIP"]
    )


def strategy(cls: Variant, data: pd.DataFrame) -> HAA_G8 | HAA_U1:
    if cls is HAA_G8:
        investments = data.assign(IEF_r=data["IEF"], IEF_c=data["IEF"])
        return HAA_G8(investments[RISK + CASH], RISK, CASH, data[["TIP"]])
    return HAA_U1(data[["SPY", "BIL", "IEF"]], ["SPY"], ["BIL", "IEF"], data[["TIP"]])


@pytest.mark.parametrize("tip", [90.0, 100.0, 110.0])
@pytest.mark.parametrize("spy", [90.0, 100.0, 110.0])
def test_u1_requires_positive_tip_and_spy(tip: float, spy: float) -> None:
    data = prices()
    data.loc["2020-12", ["TIP", "SPY", "IEF"]] = [tip, spy, 105]
    model = strategy(HAA_U1, data)
    expected = 1.0 if tip > 100 and spy > 100 else 0.0
    assert model.selected().at["2020-12", "SPY"] == float(spy > 100)
    assert model.percents().iloc[0].tolist() == [1 - expected, expected]
    assert model.allocations().iloc[0].tolist() == [expected, 0.0, 1 - expected]
    assert model.month_profile("2020-12").at["SPY", "%"] == 100 * expected


@pytest.mark.parametrize("positive", [0, 1, 2, 3, 4, 5])
def test_g8_replaces_empty_positions_with_cash(positive: int) -> None:
    data = prices()
    data.loc["2020-12", "TIP"] = 110
    data.loc["2020-12", RISK[:positive]] = 105
    # Tied negative cash scores select the first asset. Zero risk scores fail.
    data.loc["2020-12", ["BIL", "IEF"]] = 95
    model = strategy(HAA_G8, data)
    count = min(positive, 4)
    weights = model.allocations().iloc[0]
    assert weights[RISK].tolist() == [0.25] * count + [0.0] * (8 - count)
    assert weights[CASH].tolist() == [1 - count / 4, 0.0]
    assert model.percents().iloc[0].tolist() == [1 - count / 4, count / 4]
    assert weights.sum() == 1


@pytest.mark.parametrize("tip", [100, 90])
def test_g8_defensive_canary_overrides_candidates(tip: int) -> None:
    data = prices()
    data.loc["2020-12", RISK[:4]] = 110
    data.loc["2020-12", "TIP"] = tip
    model = strategy(HAA_G8, data)
    assert model.selected().iloc[0][RISK].sum() == 4
    assert model.allocations().at["2020-12", "BIL"] == 1


def test_g8_ief_has_two_roles() -> None:
    data = prices()
    data.loc["2020-12", ["TIP", "SPY", "IEF"]] = [110, 115, 105]
    model = strategy(HAA_G8, data)
    weights = model.allocations().iloc[0]
    assert weights["IEF_r"] == 0.25
    assert weights["IEF_c"] == 0.5
    profile = model.month_profile("2020-12")
    assert profile.at["IEF_r", "%"] == 25
    assert profile.at["IEF_c", "%"] == 50
    assert profile.loc["TIP", ["Ranking", "%"]].isna().all()


@pytest.mark.parametrize("cls", VARIANTS)
@pytest.mark.parametrize("asset", ["TIP", "SPY"])
@pytest.mark.parametrize("close", [99.9999, 100.0001])
def test_full_precision_signal(cls: Variant, asset: str, close: float) -> None:
    data = prices()
    data.loc["2020-12", ["TIP", "SPY"]] = 110
    data.loc["2020-12", asset] = close
    profile = strategy(cls, data).month_profile("2020-12")
    assert profile.at[asset, "13612U"] == 0
    target = 25 if cls is HAA_G8 else 100
    assert profile.at["SPY", "%"] == (target if close > 100 else 0)


@pytest.mark.parametrize("cls", VARIANTS)
def test_previous_signal_and_compounding(cls: Variant) -> None:
    data = prices(25)
    data.loc["2020-12", "IEF"] = 110
    before = strategy(cls, data).allocations().iloc[0]
    data.loc["2021-01":, "IEF"] = 99
    data.loc["2021-01", "BIL"] = 120
    data.loc["2021-02":, "BIL"] = 132
    model = strategy(cls, data)
    pd.testing.assert_series_equal(model.allocations().iloc[0], before)
    contributions = model.returns()
    cash = "IEF_c" if cls is HAA_G8 else "IEF"
    assert contributions.at["2021-01", cash] == pytest.approx(-0.1)
    assert contributions.at["2021-02", "BIL"] == pytest.approx(0.1)
    assert model.yearly_returns().at[2021] == pytest.approx(-0.01)


@pytest.mark.parametrize("cls", VARIANTS)
def test_history_limits(cls: Variant) -> None:
    with pytest.raises(NotEnoughDataError):
        strategy(cls, prices(12))
    assert strategy(cls, prices(14)).returns().index.tolist() == ["2021-01"]


@pytest.mark.parametrize("cls", VARIANTS)
def test_first_signal(cls: Variant) -> None:
    data = prices(13)
    data.loc["2020-12", ["TIP", "SPY"]] = [110, 105]
    model = strategy(cls, data)
    weight = 0.25 if cls is HAA_G8 else 1.0
    assert model.percents().at["2020-12", "RF"] == weight
    assert model.allocations().at["2020-12", "SPY"] == weight
    assert model.month_profile("2020-12").at["SPY", "%"] == weight * 100
    assert model.month_profile_cnry("2020-12").at["TIP", "13612U"] == 10
    assert model.returns().empty
    for full in (True, False):
        pd.testing.assert_series_equal(
            model.yearly_returns(fullyears=full), pd.Series(dtype="float64")
        )


@pytest.mark.parametrize(("cls", "label"), [(HAA_G8, "HAA-G8"), (HAA_U1, "HAA-U1")])
def test_strategy_name(cls: Variant, label: str) -> None:
    assert str(strategy(cls, prices())) == f"Class {label} - Hybrid Asset Allocation"
