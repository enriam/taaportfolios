"""Compare two VAA-G4 portfolios before and after a defensive signal."""

from math import isclose

import pandas as pd

from taaportfolios.vaa import VAA_G4


def main() -> None:
    """Apply December weights to January returns, then inspect February targets."""
    risk = ["VOO", "VEA", "VWO", "BND"]
    cash = ["LQD", "IEF", "SHY"]
    months = pd.period_range("2023-12", periods=14, freq="M").astype(str)
    prices = pd.DataFrame(100.0, index=months, columns=risk + cash)
    # All four risk assets have positive momentum in December.
    prices.loc["2024-12", risk] = [120, 110, 105, 102]
    # VOO gains 10%, VEA stays flat, and BND turns negative in January.
    prices.loc["2025-01", risk] = [132, 110, 105, 90]
    prices.loc["2025-01", "IEF"] = 103

    for top in (1, 2):
        strategy = VAA_G4(prices, risk_assets=risk, cash_assets=cash, T=top)
        weights = strategy.allocations()
        january = weights.iloc[0]
        february = weights.iloc[1]
        realized = strategy.returns().sum(axis=1).at["2025-01"]

        assert january[january > 0].index.tolist() == risk[:top]
        assert isclose(realized, 0.10 / top)
        assert february["IEF"] == 1.0
        assert february[risk].sum() == 0.0
        print(
            f"T={top} | January return {realized:.2%} | February IEF {february['IEF']:.0%}"
        )


if __name__ == "__main__":
    main()
