# Defensive Asset Allocation (DAA-G12)

DAA-G12 uses BND and VWO as **canaries**. Their momentum determines the
weight of the defensive ETF and the maximum number of risk positions.
A separate ranking determines which risk ETFs qualify for those positions.

This implementation follows the canary mechanism in Keller and Keuning's
[Defensive Asset Allocation (2018)](https://ssrn.com/abstract=3212862),
pages 2–3 and 23. It adds a **strictly positive momentum requirement** for
risk assets. The paper ranks risk assets by relative strength even when
their momentum is negative (pages 18–19). Here, an unfilled position stays
unallocated. This can leave the portfolio weights below 100%.

## Prepare the two price tables

Import `DAA_G12` from `taaportfolios.daa`. Its constructor takes
`DAA_G12(prices, risk_assets, cash_assets, canary_prices)`. The strategy fixes
the maximum number of risk positions at six and the canary threshold at two.

Use monthly adjusted closes in a common currency. Both DataFrames should have
the same consecutive, unique `YYYY-MM` labels in chronological order. Check
for missing, non-finite or non-positive prices before constructing the model.
Lookbacks count rows, and missing values can remove signal dates. The
constructor does not check every alignment or data-quality condition.

| Argument | Expected input | Example labels in order |
| --- | --- | --- |
| `prices` | 15 investment columns | The risk and cash labels below |
| `risk_assets` | List of 12 risk labels | VOO, QQQ, IWM, VGK, EWJ, VWO, GSG, GLD, VNQ, HYG, TLT, LQD_r |
| `cash_assets` | List of three defensive labels | LQD_c, IEF, SHY |
| `canary_prices` | Two signal columns | BND, VWO |

Two ETFs have multiple roles in this example.

- **LQD** can earn a weight in both groups. Copy its price series into
  `LQD_r` and `LQD_c` in `prices`. Add their final weights to report total
  LQD exposure. Keep the two columns separate when computing the signal.
- **VWO** appears in both price tables. Use the same observations in each.
  Its canary signal affects protection. Only its risk role can receive a
  portfolio weight.

An incorrect risk or cash group size raises `NumberOfAssetsError`.
Fewer than 13 investment closes raise `NotEnoughDataError`. A short canary
history raises `ValueError` when its momentum is requested. With 13 aligned
closes the first signal is available and returns are empty. The fourteenth
close provides the first realized monthly return.

## Calculate a signal

For each investment and canary ETF, let `r_k` be the current close divided
by the close k months earlier, minus one. The score is in percentage units.

```text
13612W = 100 × (12 × r_1 + 4 × r_3 + 2 × r_6 + r_12) / 4
```

Count only the canaries with **13612W ≤ 0**. An exact zero counts toward
protection. A positive value displayed as 0.00 still counts as positive.

| Non-positive canaries | Cash weight BF | Maximum risk positions | Weight RF per eligible position |
| ---: | ---: | ---: | ---: |
| 0 | 0% | 6 | 1/6 |
| 1 | 50% | 3 | 1/6 |
| 2 | 100% | 0 | 0 |

Allocate BF to the strongest cash ETF, even if all cash scores are negative.
Rank the risk assets with strictly positive scores and fill up to the
available number of positions. Exact selection ties favor the earlier label
in each input list.

**BF and unallocated capital are different.** BF depends only on the two
canaries. When a position stays vacant, the other positions keep their
weights and BF remains unchanged. To measure the actual risk allocation,
sum the risk columns of `allocations()`. To measure the unused fraction,
compute `1 - strategy.allocations().sum(axis=1)`. The return calculation
assigns no gain or loss to this fraction.

## Read the results

| Method | Result |
| --- | --- |
| `w13612()` | Unrounded investment momentum percentages by month and role. |
| `w13612_cnry()` | Unrounded canary momentum percentages by month. |
| `selected()` | Binary candidate mask. The best cash ETF appears even if BF is zero. |
| `percents()` | Decimal fractions BF for the cash ETF and RF for each selected risk ETF. |
| `allocations()` | Decimal weights at each close for the following month. |
| `month_profile("2024-12")` | Combined ETF and canary table with `13612W`, `Ranking` and weight in percentage points (`%`). |
| `month_profile_cnry("2024-12")` | Canary scores rounded to two decimals, indexed by BND and VWO. |
| `returns()` | Decimal contributions per ETF role for each realized month. Sum across columns for the portfolio return. |
| `yearly_returns()` | Compounded decimal returns for full calendar years. Pass `fullyears=False` to include partial years without annualizing them. |

The combined profile prefixes canary labels with a space (`" BND"` and
`" VWO"`) and leaves their rank and weight empty. Use `month_profile_cnry()`
for labels without the prefix. Display ranks start at 1 for risk and 101
for cash. They use rounded scores, while selection uses full precision.

## Run the examples

After [setup](../../README.md#getting-started), run the scripts from the
repository root. Both use synthetic prices and verify the results locally.

### Compare three protection levels

```bash
uv run --frozen python examples/daa_canaries.py
```

The [canary example](../../examples/daa_canaries.py) varies the final
closes for BND and VWO. The three scenarios produce six, three and zero
risk positions. In the middle scenario BND has exactly zero momentum and
VWO is positive. LQD leads both groups, so its combined weight is
`1/6 + 1/2 = 2/3` of the portfolio.

### Trace a vacant position through the next month

```bash
uv run --frozen python examples/daa_returns.py
```

In the [returns example](../../examples/daa_returns.py), the December 2024
signal allows three risk positions, but only TLT and GLD qualify. Each gets
1/6 and IEF gets 1/2. The invested fraction is 83.33%, leaving 16.67% unused.

| ETF | December weight | January change | Contribution in percentage points |
| --- | ---: | ---: | ---: |
| TLT | 1/6 | +10% | +1.6667 |
| GLD | 1/6 | −5% | −0.8333 |
| IEF | 1/2 | +2% | +1.0000 |

Using unrounded values, January's return is `0.10/6 − 0.05/6 + 0.02/2`,
or **1.8333%**. The method `returns()` already applies the one-month lag.
Only January is available for 2025, so the default annual series is empty
and `yearly_returns(fullyears=False)` includes that single monthly return.
