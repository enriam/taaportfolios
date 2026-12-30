"""Show when the HAA-U1 portfolio can hold SPY."""

from itertools import product

import pandas as pd

from taaportfolios.haa import HAA_U1


def main() -> None:
    """Check all nine sign combinations for SPY and its TIP canary."""
    months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
    cash = ["BIL", "IEF"]
    close = "2024-12"
    print("TIP score | SPY score | January holding")
    for tip, spy in product((90, 100, 110), repeat=2):
        # Each scenario starts from twelve flat monthly closes at 100.
        raw = pd.DataFrame(100.0, index=months, columns=["SPY", "BIL", "IEF", "TIP"])
        raw.loc[close, ["TIP", "SPY", "IEF"]] = [tip, spy, 103]
        model = HAA_U1(raw[["SPY", *cash]], ["SPY"], cash, raw[["TIP"]])

        tip_score = model.u13612_cnry()["TIP"].iloc[-1]
        spy_score = model.u13612()["SPY"].iloc[-1]
        weights = model.allocations().iloc[0]
        expected = "SPY" if tip > 100 and spy > 100 else "IEF"
        assert weights[expected] == 1.0
        assert weights.sum() == 1.0
        print(f"{tip_score:+8.2f}% | {spy_score:+8.2f}% | {expected}")


if __name__ == "__main__":
    main()
