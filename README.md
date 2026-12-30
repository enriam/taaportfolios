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
```

Both examples use synthetic prices and check their results. After setup they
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

## Tests

Run `uv run --frozen python -m pytest -q`. The synthetic tests work in a
fresh checkout. The PAA2 regression tests require private phase 1 snapshots
under `.references/phase1/` and are skipped if that directory is absent.
