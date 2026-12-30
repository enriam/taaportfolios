"""Inspect a PAA2 signal when nine risk assets have positive momentum."""

from math import isclose

import pandas as pd

from taaportfolios.paa import PAA


def main() -> None:
    """Show the weights for January 2025 using the December 2024 close."""
    risk = [
        "SPY",
        "QQQ",
        "IWM",
        "EWJ",
        "VGK",
        "EEM",
        "GLD",
        "GSG",
        "IYR",
        "HYG",
        "LQD",
        "TLT",
    ]
    cash = ["IEF", "SHY"]
    months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
    prices = pd.DataFrame(100.0, index=months, columns=risk + cash)

    # Synthetic closes. Nine ETFs rise and both cash ETFs fall.
    close = months[-1]
    prices.loc[close, risk] = range(109, 97, -1)
    prices.loc[close, cash] = [98.0, 99.0]

    strategy = PAA(prices, cash_assets=cash, protection=2)
    weights = strategy.allocations().loc[close]
    profile = strategy.month_profile(close)

    assert isclose(weights.sum(), 1.0)
    assert isclose(weights["SHY"], 0.5)
    assert weights.index[weights > 0].tolist() == risk[:6] + ["SHY"]
    assert all(isclose(weight, 1 / 12) for weight in weights[risk[:6]])
    pd.testing.assert_series_equal(profile["%"], weights * 100, check_names=False)

    print("January 2025 target weights from the December 2024 close")
    print(profile.loc[profile["%"] > 0].sort_values("Ranking").round(2))


if __name__ == "__main__":
    main()
