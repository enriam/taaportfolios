"""VAA counts non-positive risk momentum before any display rounding."""

import pandas as pd
import pytest

from taaportfolios.vaa import VAA_G4, VAA_G12

type Variant = type[VAA_G4 | VAA_G12]


def strategy(cls: Variant, top: int, closes: list[float]) -> VAA_G4 | VAA_G12:
    risk = [f"R{i}" for i in range(len(closes))]
    cash = ["LQD", "IEF", "SHY"]
    months = pd.period_range("2020-01", periods=13, freq="M").astype(str)
    prices = pd.DataFrame(100.0, index=months, columns=risk + cash)
    prices.loc["2021-01", risk] = closes
    return cls(prices, risk, cash, top)


@pytest.mark.parametrize(
    ("cls", "size", "top"),
    [(VAA_G4, 4, 1), (VAA_G4, 4, 2), (VAA_G12, 12, 2), (VAA_G12, 12, 5)],
)
def test_flat_prices_allocate_all_capital_to_cash(
    cls: Variant, size: int, top: int
) -> None:
    model = strategy(cls, top, [100.0] * size)
    assert model.percents().iloc[0].tolist() == [1.0, 0.0]
    weights = model.allocations().iloc[0]
    assert weights["LQD"] == 1
    assert weights.sum() == 1


@pytest.mark.parametrize(
    ("cls", "top", "closes", "cash_weight"),
    [
        (VAA_G4, 2, [100.0] + [110.0] * 3, 1.0),
        (VAA_G12, 2, [90.0, 100.0] + [110.0] * 10, 0.5),
        (VAA_G12, 5, [100.0] + [110.0] * 11, 0.2),
        (VAA_G12, 5, [90.0] * 3 + [100.0] + [110.0] * 8, 1.0),
    ],
)
def test_exact_zero_counts_towards_cash_threshold(
    cls: Variant, top: int, closes: list[float], cash_weight: float
) -> None:
    model = strategy(cls, top, closes)
    assert model.percents().at["2021-01", "BF"] == pytest.approx(cash_weight)
    assert model.month_profile("2021-01").at["LQD", "%"] == pytest.approx(
        cash_weight * 100
    )
    assert model.allocations().iloc[0].sum() == pytest.approx(1.0)


@pytest.mark.parametrize(("close", "cash_weight"), [(100.0001, 0.0), (99.9999, 1.0)])
def test_rounded_zero_preserves_the_underlying_sign(
    close: float, cash_weight: float
) -> None:
    model = strategy(VAA_G4, 2, [close, 110.0, 110.0, 110.0])
    profile = model.month_profile("2021-01")
    assert profile.at["R0", "13612W"] == 0
    assert profile.at["LQD", "%"] == cash_weight * 100
