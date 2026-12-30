# taaportfolios

Compute monthly Tactical Asset Allocation signals and historical portfolio
returns from adjusted ETF closes. Each strategy takes pandas data supplied by
the caller. The package includes PAA2, VAA-G4, VAA-G12, DAA-G12, HAA-G8 and
HAA-U1.

## Getting started

Use Python 3.14 or later and [uv](https://docs.astral.sh/uv/). From the
repository root, install the locked dependencies and run the examples.

```bash
uv sync --frozen
uv run --frozen python examples/paa_signal.py
uv run --frozen python examples/paa_returns.py
uv run --frozen python examples/vaa_g4.py
uv run --frozen python examples/vaa_g12.py
uv run --frozen python examples/daa_canaries.py
uv run --frozen python examples/daa_returns.py
uv run --frozen python examples/haa_g8.py
uv run --frozen python examples/haa_u1.py
```

All examples use synthetic prices and check their results. After setup they
run offline without market data files or API credentials.

## Protective Asset Allocation (PAA2)

PAA2 counts how many of 12 risk assets have positive momentum. With six or
fewer, the entire allocation goes to the stronger of two cash ETFs. Above
six, the six strongest risk assets share a growing fraction of the portfolio.

This example builds 13 monthly closes. Nine risk assets rise at the final
close, so the next month's allocation is split equally between risk and cash.

```python
import pandas as pd

from taaportfolios.paa import PAA

risk = [f"R{i}" for i in range(1, 13)]
cash = ["IEF", "SHY"]
months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
prices = pd.DataFrame(100.0, index=months, columns=risk + cash)
prices.loc["2024-12", risk[:9]] = range(109, 100, -1)
prices.loc["2024-12", "IEF"] = 101.0

strategy = PAA(prices, cash_assets=cash, protection=2)
weights = strategy.allocations().loc["2024-12"]
print(f"January 2025 cash weight: {weights[cash].sum():.1%}")
```

Expected output is `January 2025 cash weight: 50.0%`. The row is dated by
the signal close. A fourteenth close is needed to measure the first return.

- [PAA2 guide](docs/strategies/paa.md) covers inputs, rules, units and limitations.
- [Inspect a monthly signal](examples/paa_signal.py) shows individual ETF weights.
- [Calculate historical returns](examples/paa_returns.py) covers full and partial years.

## Vigilant Asset Allocation (VAA-G4 and VAA-G12)

VAA ranks ETFs using weighted returns over 1, 3, 6 and 12 months. A risk
asset with zero or negative momentum counts toward the cash threshold.

| Variant | When does it move to cash? | Example |
| --- | --- | --- |
| VAA-G4 | One non-positive score among four risk ETFs moves the entire portfolio to cash. | [Compare January returns and February weights](examples/vaa_g4.py) |
| VAA-G12 | Cash increases in steps up to 100% at four non-positive scores among twelve risk ETFs. | [Combine both LQD weights](examples/vaa_g12.py) |

This G4 example uses a flat BND price to trigger full cash protection.
IEF has the highest cash momentum at the December close.

```python
import pandas as pd

from taaportfolios.vaa import VAA_G4

risk = ["VOO", "VEA", "VWO", "BND"]
cash = ["LQD", "IEF", "SHY"]
months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
prices = pd.DataFrame(100.0, index=months, columns=risk + cash)
prices.loc["2024-12", risk] = [110, 108, 105, 100]
prices.loc["2024-12", "IEF"] = 102

strategy = VAA_G4(prices, risk_assets=risk, cash_assets=cash, T=2)
print(f"January 2025 IEF weight: {strategy.allocations().at['2024-12', 'IEF']:.0%}")
```

Expected output is `January 2025 IEF weight: 100%`. See the
[VAA guide](docs/strategies/vaa.md) for the cash allocation table, input
columns, return timing and the two roles of LQD in G12.

## Defensive Asset Allocation (DAA-G12)

DAA-G12 uses two canary ETFs, BND and VWO, to set the cash weight.
Each canary with zero or negative momentum adds 50 percentage points to
cash. Only risk assets with positive momentum can fill the remaining
positions. Unfilled positions stay unallocated.

In this example BND is flat and VWO rises. The December signal reserves
half the portfolio for the strongest cash ETF and allows three risk positions.

```python
import pandas as pd

from taaportfolios.daa import DAA_G12

risk = ["VWO"] + [f"R{i}" for i in range(1, 12)]
cash = ["LQD", "IEF", "SHY"]
months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
raw = pd.DataFrame(100.0, index=months, columns=risk + cash + ["BND"])
raw.loc["2024-12", ["VWO", "R1", "R2", "IEF"]] = [110, 108, 106, 102]

strategy = DAA_G12(raw[risk + cash], risk, cash, raw[["BND", "VWO"]])
weights = strategy.allocations().iloc[-1]
print(f"January 2025 IEF weight: {weights['IEF']:.0%}")
```

Expected output is `January 2025 IEF weight: 50%`.

- [DAA-G12 guide](docs/strategies/daa.md) explains the two price tables and all nine methods.
- [Canary signals](examples/daa_canaries.py) compares cash weights of 0%, 50% and 100%.
- [Return contributions](examples/daa_returns.py) traces a vacant risk position through the following month.

## Hybrid Asset Allocation (HAA-G8 and HAA-U1)

Both variants use TIP as a canary. If its momentum is zero or negative,
the entire portfolio goes to the stronger of BIL and IEF. With positive TIP
momentum, G8 can hold up to four risk ETFs at 25% each. Every vacant position
goes to the best cash ETF. U1 holds SPY only when **both TIP and SPY have
positive momentum**.

In this U1 example, TIP rises but SPY stays flat. IEF has higher momentum
than BIL, so it receives the entire allocation for January.

```python
import pandas as pd

from taaportfolios.haa import HAA_U1

months = pd.period_range("2023-12", periods=13, freq="M").astype(str)
prices = pd.DataFrame(100.0, index=months, columns=["SPY", "BIL", "IEF", "TIP"])
prices.loc["2024-12", ["TIP", "IEF"]] = [110, 103]

strategy = HAA_U1(
    prices[["SPY", "BIL", "IEF"]], ["SPY"], ["BIL", "IEF"], prices[["TIP"]]
)
weights = strategy.allocations().iloc[-1]
print(f"January 2025 IEF weight: {weights['IEF']:.0%}")
```

Expected output is `January 2025 IEF weight: 100%`.

- [HAA guide](docs/strategies/haa.md) covers momentum, allocation rules and the API.
- [G8 example](examples/haa_g8.py) combines both IEF roles and checks the next month's return.
- [U1 example](examples/haa_u1.py) checks all nine combinations of TIP and SPY momentum signs.

## Tests

Run `uv run --frozen python -m pytest -q`. The synthetic tests work in a
fresh checkout. Regression tests for all four strategies require private snapshots
under `.references/phase1/` and are skipped if that directory is absent.
