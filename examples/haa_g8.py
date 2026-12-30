"""Trace the two roles of IEF from an HAA-G8 signal to a realized return."""

from math import isclose

import pandas as pd

from taaportfolios.haa import HAA_G8


def main() -> None:
    """Combine the risk and defensive weights of a single ETF for reporting."""
    risk = ["SPY", "IWM", "VEA", "VWO", "DBC", "VNQ", "TLT", "IEF_r"]
    cash = ["BIL", "IEF_c"]
    months = pd.period_range("2023-12", periods=14, freq="M").astype(str)
    raw = pd.DataFrame(100.0, index=months, columns=risk[:-1] + ["IEF", "BIL", "TIP"])

    # TIP allows risk, but only SPY and IEF have positive investment scores.
    raw.loc["2024-12", ["SPY", "IEF", "TIP"]] = [110, 105, 102]
    raw.loc["2025-01", ["SPY", "IEF", "TIP"]] = [121, 102.9, 90]
    prices = raw.assign(IEF_r=raw["IEF"], IEF_c=raw["IEF"])[risk + cash]
    strategy = HAA_G8(prices, risk, cash, canary_prices=raw[["TIP"]])

    weights = strategy.allocations().iloc[0]
    assert weights["SPY"] == weights["IEF_r"] == 0.25
    assert weights["IEF_c"] == 0.50
    assert weights.sum() == 1.0
    combined = weights["IEF_r"] + weights["IEF_c"]
    print(f"December signal | SPY {weights['SPY']:.0%} | Combined IEF {combined:.0%}")

    # January earns the December weights times SPY's +10% and IEF's -2%.
    monthly = strategy.returns().sum(axis=1)
    assert isclose(monthly.at["2025-01"], 0.25 * 0.10 - 0.75 * 0.02)
    print(f"January portfolio return {monthly.at['2025-01']:.2%}")

    # January's defensive TIP signal affects February only.
    profile = strategy.month_profile("2025-01")
    assert strategy.u13612_cnry()["TIP"].iloc[-1] < 0
    assert profile.at["SPY", "%"] == 0
    assert profile.at["IEF_r", "%"] == 0
    assert profile.at["IEF_c", "%"] == 100
    print("February target 100% IEF (defensive)")


if __name__ == "__main__":
    main()
