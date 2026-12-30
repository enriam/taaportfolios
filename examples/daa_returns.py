"""Measure unallocated capital and next-month DAA-G12 return contributions."""

from math import isclose

import pandas as pd

from taaportfolios.daa import DAA_G12


def main() -> None:
    """Track a vacant risk position from the signal to the realized return."""
    risk = ["TLT", "GLD", "VWO"] + [f"R{i}" for i in range(1, 10)]
    cash = ["LQD", "IEF", "SHY"]
    months = pd.period_range("2023-12", periods=14, freq="M").astype(str)
    raw = pd.DataFrame(100.0, index=months, columns=risk + cash + ["BND"])

    # One defensive canary allows three positions. Only TLT and GLD qualify.
    raw.loc["2024-12", ["BND", "VWO"]] = [105, 90]
    raw.loc["2024-12", ["TLT", "GLD", "IEF"]] = [110, 120, 105]
    raw.loc["2025-01", ["TLT", "GLD", "IEF"]] = [121, 114, 107.10]

    strategy = DAA_G12(raw[risk + cash], risk, cash, raw[["BND", "VWO"]])
    weights = strategy.allocations().iloc[0]
    unallocated = 1 - weights.sum()
    assert isclose(weights["TLT"], 1 / 6)
    assert isclose(weights["GLD"], 1 / 6)
    assert isclose(weights["IEF"], 1 / 2)
    assert isclose(unallocated, 1 / 6)

    # The December signal applies to January. The unused sixth earns zero.
    contributions = strategy.returns()
    january = contributions.sum(axis=1).at["2025-01"]
    assert isclose(january, 0.10 / 6 - 0.05 / 6 + 0.02 / 2)
    assert strategy.yearly_returns().empty
    assert isclose(strategy.yearly_returns(fullyears=False).at[2025], january)

    print(
        f"December signal | Invested {weights.sum():.2%} | Unallocated {unallocated:.2%}"
    )
    print(f"January portfolio return {january:.4%}")


if __name__ == "__main__":
    main()
