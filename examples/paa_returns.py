"""Compute portfolio returns from PAA2 contributions on synthetic prices."""

from math import isclose, prod

import pandas as pd

from taaportfolios.paa import PAA


def main() -> None:
    """Compare a full calendar year with a partial year."""
    risk = [f"R{i}" for i in range(1, 13)]
    months = pd.period_range("2022-12", periods=27, freq="M").astype(str)
    prices = pd.DataFrame(100.0, index=months, columns=risk + ["IEF", "SHY"])

    # Flat risk assets keep the portfolio in cash. Both cash ETFs move alike.
    prices.loc["2024-01", ["IEF", "SHY"]] = 110.0
    prices.loc["2024-02":"2024-12", ["IEF", "SHY"]] = 99.0
    prices.loc["2025-01":, ["IEF", "SHY"]] = 103.95

    strategy = PAA(prices)  # The final two columns are cash assets.
    contributions = strategy.returns()
    monthly = contributions.sum(axis=1)
    full = strategy.yearly_returns()
    partial = strategy.yearly_returns(fullyears=False)

    assert monthly.index[0] == "2024-01"
    assert len(monthly) == 14
    assert full.index.tolist() == [2024]
    assert isclose(full.loc[2024], 1.10 * 0.90 - 1)
    assert isclose(partial.loc[2025], 0.05)
    assert isclose(prod(1 + monthly) - 1, prod(1 + partial) - 1)

    print("First two monthly portfolio returns")
    print(monthly.head(2).map("{:.2%}".format))
    print("Calendar returns including the partial year through February 2025")
    print(partial.map("{:.2%}".format))


if __name__ == "__main__":
    main()
