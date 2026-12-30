"""Compare the three DAA-G12 protection levels on synthetic monthly prices."""

from math import isclose

import pandas as pd

from taaportfolios.daa import DAA_G12


def main() -> None:
    """Vary the two canary closes while keeping at least six risk ETFs eligible."""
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
    close = "2024-12"
    raw = pd.DataFrame(
        100.0, index=months, columns=risk[:-1] + ["LQD", "IEF", "SHY", "BND"]
    )
    raw.loc[close, risk[:-1]] = range(115, 104, -1)
    raw.loc[close, "LQD"] = 120

    # A close of 100 gives exactly zero momentum after twelve flat closes.
    for bnd, vwo, expected_cash in [(105, 110, 0.0), (100, 110, 0.5), (95, 90, 1.0)]:
        raw.loc[close, ["BND", "VWO"]] = [bnd, vwo]
        prices = raw.assign(LQD_r=raw["LQD"], LQD_c=raw["LQD"])[risk + cash]
        strategy = DAA_G12(prices, risk, cash, canary_prices=raw[["BND", "VWO"]])

        signals = strategy.w13612_cnry().iloc[-1]
        weights = strategy.allocations().iloc[-1]
        positions = int((weights[risk] > 0).sum())
        assert positions == 6 * (1 - expected_cash)
        assert isclose(weights["LQD_c"], expected_cash)
        assert isclose(weights.sum(), 1.0)
        print(
            f"BND {signals['BND']:+.2f} | VWO {signals['VWO']:+.2f} | "
            f"Risk positions {positions} | Cash {weights[cash].sum():.0%}"
        )
        if expected_cash == 0.5:
            profile = strategy.month_profile(close)
            print(profile.loc[["LQD_r", "LQD_c"]].round(2))
            assert isclose(weights["LQD_r"] + weights["LQD_c"], 2 / 3)


if __name__ == "__main__":
    main()
