"""Compare VAA-G12 cash weights and combined LQD exposure."""

from math import isclose

import pandas as pd

from taaportfolios.vaa import VAA_G12


def main() -> None:
    """Build two role columns from a single synthetic LQD price series."""
    risk = [
        "VOO",
        "QQQ",
        "IWM",
        "VGK",
        "EWJ",
        "VWO",
        "GSG",
        "GLD",
        "VNQ",
        "HYG",
        "TLT",
        "LQD_r",
    ]
    cash = ["LQD_c", "IEF", "SHY"]
    months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
    raw = pd.DataFrame(100.0, index=months, columns=risk[:-1] + ["LQD", "IEF", "SHY"])
    close = "2024-12"
    # Only TLT has non-positive momentum. LQD leads both groups.
    raw.loc[close, risk[:-1]] = [115, 114, 113, 112, 111, 110, 109, 108, 107, 106, 95]
    raw.loc[close, "LQD"] = 120
    prices = raw.assign(LQD_r=raw["LQD"], LQD_c=raw["LQD"])[risk + cash]

    for top, expected_cash in [(2, 0.0), (5, 0.2)]:
        strategy = VAA_G12(prices, risk_assets=risk, cash_assets=cash, T=top)
        weights = strategy.allocations().iloc[-1]
        combined = weights[["LQD_r", "LQD_c"]].sum()
        assert isclose(weights.sum(), 1.0)
        assert isclose(weights["LQD_r"], 1 / top)
        assert isclose(weights["LQD_c"], expected_cash)
        assert isclose(combined, 1 / top + expected_cash)

        profile = strategy.month_profile(close)
        print(f"T={top} | Cash {weights[cash].sum():.0%} | Combined LQD {combined:.0%}")
        print(profile.loc[["LQD_r", "LQD_c"]])


if __name__ == "__main__":
    main()
