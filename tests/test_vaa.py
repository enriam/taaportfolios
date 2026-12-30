"""Synthetic VAA examples independent of private market data."""

import pandas as pd
import pytest

from taaportfolios.vaa import VAA_G4, VAA_G12, NotEnoughDataError

type Variant = type[VAA_G4 | VAA_G12]
VARIANTS = (VAA_G4, VAA_G12)
CASH = ["LQD_c", "IEF", "SHY"]


def prices(cls: Variant, months: int = 13) -> pd.DataFrame:
    risk = [f"R{i}" for i in range(4 if cls is VAA_G4 else 12)]
    dates = pd.period_range("2019-12", periods=months, freq="M")
    return pd.DataFrame(100.0, index=dates.astype(str), columns=risk + CASH)


@pytest.mark.parametrize(
    ("cls", "top", "cash_weights"),
    [
        (VAA_G4, 1, [0, 1, 1, 1, 1]),
        (VAA_G4, 2, [0, 1, 1, 1, 1]),
        (VAA_G12, 2, [0, 0, 0.5, 0.5, 1]),
        (VAA_G12, 5, [0, 0.2, 0.4, 0.6, 1]),
    ],
)
def test_easy_trading(cls: Variant, top: int, cash_weights: list[float]) -> None:
    data = prices(cls)
    risk = data.columns[:-3].tolist()
    # All cash assets fall. The two best tie, so IEF wins by input order.
    data.loc["2020-12", CASH] = [95, 98, 98]
    for bad, bond_weight in enumerate(cash_weights):
        data.loc["2020-12", risk] = [90] * bad + [110] * (len(risk) - bad)
        strategy = cls(data, risk, CASH, top)
        slots = round(top * (1 - bond_weight))
        selected = strategy.selected().iloc[0]
        assert selected[selected == 1].index.tolist() == risk[bad : bad + slots] + [
            "IEF"
        ]
        fractions = strategy.percents().iloc[0]
        assert fractions["BF"] == pytest.approx(bond_weight)
        assert fractions["RF"] == pytest.approx(1 / top if slots else 0)
        weights = strategy.allocations().iloc[0]
        assert weights["IEF"] == pytest.approx(bond_weight)
        assert weights.sum() == pytest.approx(1.0)


def test_lqd_can_receive_both_weights() -> None:
    data = prices(VAA_G12).rename(columns={"R0": "LQD_r"})
    risk = data.columns[:-3].tolist()
    data.loc["2020-12", risk] = 110
    data.loc["2020-12", "R1"] = 90
    data.loc["2020-12", ["LQD_r", "LQD_c"]] = 120
    weights = VAA_G12(data, risk, CASH, 5).allocations().iloc[0]
    assert weights["LQD_r"] == pytest.approx(0.2)
    assert weights["LQD_c"] == pytest.approx(0.2)


@pytest.mark.parametrize("cls", VARIANTS)
def test_top_limits(cls: Variant) -> None:
    data = prices(cls)
    risk = data.columns[:-3].tolist()
    for top in (0, len(risk) + 1):
        with pytest.raises(ValueError):
            cls(data, risk, CASH, top)
    data.loc["2020-12", risk] = 110
    weights = cls(data, risk, CASH, len(risk)).allocations().iloc[0]
    assert weights[risk].tolist() == pytest.approx([1 / len(risk)] * len(risk))


@pytest.mark.parametrize("cls", VARIANTS)
def test_contributions_and_compounding(cls: Variant) -> None:
    data = prices(cls, 25)
    risk = data.columns[:-3].tolist()
    data.loc[:, risk] = [[100 - i] * len(risk) for i in range(25)]
    data.loc["2020-12", "IEF"] = 110
    data.loc["2021-01":, "IEF"] = 99
    data.loc["2021-01", "SHY"] = 120
    data.loc["2021-02":, "SHY"] = 132
    strategy = cls(data, risk, CASH, 2)
    contributions = strategy.returns()
    assert contributions.index[0] == "2021-01"
    assert contributions.at["2021-01", "IEF"] == pytest.approx(-0.1)
    assert contributions.at["2021-02", "SHY"] == pytest.approx(0.1)
    assert strategy.yearly_returns().at[2021] == pytest.approx(-0.01)


@pytest.mark.parametrize("cls", VARIANTS)
def test_history_limits(cls: Variant) -> None:
    data = prices(cls, 14)
    risk = data.columns[:-3].tolist()
    with pytest.raises(NotEnoughDataError):
        cls(data.iloc[:12], risk, CASH, 2)
    data.loc["2020-12", risk] = 110
    assert len(cls(data, risk, CASH, 2).returns()) == 1


@pytest.mark.parametrize("cls", VARIANTS)
@pytest.mark.parametrize("fullyears", [True, False])
def test_one_signal_without_returns(cls: Variant, fullyears: bool) -> None:
    data = prices(cls)
    risk = data.columns[:-3].tolist()
    data.loc["2020-12", risk] = 110
    strategy = cls(data, risk, CASH, 2)
    assert len(strategy.allocations()) == 1
    assert strategy.returns().empty
    pd.testing.assert_series_equal(
        strategy.yearly_returns(fullyears=fullyears), pd.Series(dtype="float64")
    )
