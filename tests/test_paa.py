"""Synthetic PAA2 examples independent of private market data."""

import pandas as pd
import pytest

from taaportfolios.paa import PAA, NotEnoughDataError

RISK = [f"R{i}" for i in range(12)]
CASH = ["IEF", "SHY"]


def prices(months: int) -> pd.DataFrame:
    dates = pd.period_range("2019-12", periods=months, freq="M")
    return pd.DataFrame(100.0, index=dates.astype(str), columns=RISK + CASH)


@pytest.mark.parametrize(
    ("positive", "bond_weight"),
    [(0, 1.0), (6, 1.0), (7, 5 / 6), (9, 0.5), (12, 0.0)],
)
def test_breadth_and_selection(positive: int, bond_weight: float) -> None:
    data = prices(13)
    # Equal gains tie at the cutoff. Unchanged assets have exactly zero MOM.
    data.iloc[-1, :positive] = 110.0
    data.loc["2020-12", CASH] = [80.0, 90.0]
    strategy = PAA(data, CASH)

    selected = strategy.selected().iloc[0]
    assert selected[selected == 1].index.tolist() == RISK[: min(positive, 6)] + ["SHY"]
    fractions = strategy.percents().iloc[0]
    assert fractions["BF"] == pytest.approx(bond_weight)
    assert fractions["RF"] == pytest.approx((1 - bond_weight) / 6)
    weights = strategy.allocations().iloc[0]
    assert weights.sum() == pytest.approx(1.0)
    assert weights["SHY"] == pytest.approx(bond_weight)
    assert weights["IEF"] == 0
    assert weights[RISK[:6]].tolist() == pytest.approx([(1 - bond_weight) / 6] * 6)


def test_selection_uses_unrounded_momentum() -> None:
    data = prices(13)
    data.iloc[-1, :7] = 110.0
    data.iat[-1, 6] = 110.001
    profile = PAA(data, CASH).month_profile("2020-12")
    assert profile.loc["R5", "MOM"] == profile.loc["R6", "MOM"]
    assert profile.loc["R5", "%"] == 0
    assert profile.at["R6", "%"] == pytest.approx(100 / 36)


def test_first_return_uses_previous_weights() -> None:
    data = prices(14)
    data.loc["2020-12", "IEF"] = 110.0
    signal = PAA(data.iloc[:-1], CASH).allocations()
    data.loc["2021-01", CASH] = [99.0, 150.0]
    strategy = PAA(data, CASH)
    pd.testing.assert_frame_equal(strategy.allocations().iloc[:1], signal)
    contributions = strategy.returns()
    assert contributions.index.tolist() == ["2021-01"]
    assert contributions.loc["2021-01", "IEF"] == pytest.approx(-0.1)
    assert contributions.loc["2021-01", "SHY"] == 0


def test_annual_compounding() -> None:
    data = prices(25)
    data.loc["2021-01", CASH] = 110.0
    data.loc["2021-02":, CASH] = 99.0
    annual = PAA(data, CASH).yearly_returns()
    assert annual.index.tolist() == [2021]
    assert annual.loc[2021] == pytest.approx(-0.01)  # 1.10 * 0.90 - 1


def test_insufficient_history() -> None:
    with pytest.raises(NotEnoughDataError):
        PAA(prices(12), CASH)


@pytest.mark.parametrize("fullyears", [True, False])
def test_one_signal_without_returns(fullyears: bool) -> None:
    strategy = PAA(prices(13), CASH)
    assert len(strategy.allocations()) == 1
    assert strategy.returns().empty
    pd.testing.assert_series_equal(
        strategy.yearly_returns(fullyears=fullyears), pd.Series(dtype="float64")
    )


def test_default_cash_assets() -> None:
    data = prices(25)
    data.loc["2020-12", RISK[:9]] = 110.0
    data.loc["2020-12", "SHY"] = 105.0
    explicit = PAA(data, CASH)
    implicit = PAA(data)
    for name in ("MOMs", "selected", "percents", "allocations", "returns"):
        pd.testing.assert_frame_equal(
            getattr(implicit, name)(), getattr(explicit, name)()
        )
    pd.testing.assert_series_equal(implicit.yearly_returns(), explicit.yearly_returns())
    pd.testing.assert_frame_equal(
        implicit.month_profile("2020-12"), explicit.month_profile("2020-12")
    )
