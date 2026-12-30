# Vigilant Asset Allocation (VAA-G4 and VAA-G12)

Both variants use the same momentum score to decide how much to hold in cash
and which ETFs to select. G4 moves fully into cash as soon as one risk asset
has non-positive momentum. G12 reduces risk in steps and reaches full cash
at four such assets.

The rules follow Keller and Keuning's [Breadth Momentum and Vigilant Asset
Allocation (2017)](https://ssrn.com/abstract=3002624), especially pages 3–7
for momentum and Easy Trading, 12–14 for G12 and 18–20 for G4. The examples
use synthetic closes and the ticker sets below.

## Prepare the input

Import `VAA_G4` or `VAA_G12` from `taaportfolios.vaa`. Both constructors take
`(prices, risk_assets, cash_assets, T)`. Pass ordered lists of column labels for
both asset groups. The required integer `T` sets the maximum number of risk
positions. The class fixes the breadth threshold `B`.

| Class | Risk columns | Cash columns | B | T in examples |
| --- | --- | --- | ---: | --- |
| `VAA_G4` | VOO, VEA, VWO, BND | LQD, IEF, SHY | 1 | 1, 2 |
| `VAA_G12` | VOO, QQQ, IWM, VGK, EWJ, VWO, GSG, GLD, VNQ, HYG, TLT, LQD_r | LQD_c, IEF, SHY | 4 | 2, 5 |

Use a pandas DataFrame of adjusted closing prices in a common currency.
Supply one row per completed month in chronological order, indexed by unique
`YYYY-MM` strings. Check for missing months, duplicate labels, missing values
and non-positive or non-finite prices before calling the strategy. Lookbacks
count rows. Missing values can remove signal dates.

- Supply exactly 4 or 12 risk labels and 3 cash labels. Incorrect counts raise
  `NumberOfAssetsError`. A `T` outside 1 through the risk group size raises
  `ValueError`.
- Fewer than 13 closes raise `NotEnoughDataError`. With 13 closes, there is
  one signal and both return methods produce empty results. The fourteenth
  close gives the first realized return.
- In G12, create `LQD_r` and `LQD_c` from the same LQD price series. This
  gives 15 distinct column labels for 14 ETFs. Keep both columns through
  selection and weighting. Sum their final weights for exposure to LQD.

## Calculate a signal

For each ETF, let `r_k` be the current close divided by the close k months
earlier, minus one. The score returned by `w13612()` is a percentage.

```text
13612W = 100 × (12 × r_1 + 4 × r_3 + 2 × r_6 + r_12) / 4
```

1. Count risk assets with **13612W ≤ 0**. Call the count `b`. An exactly
   flat price history counts toward protection. A tiny positive score that
   displays as 0.00 still counts as positive.
2. Reserve `k = min(T, floor(b × T / B))` of the T positions for cash.
   This rounding rule is called Easy Trading. It moves whole positions to cash.
3. Allocate `BF = k / T` to the highest-scoring cash ETF even if all three
   cash scores are negative.
4. Select the strongest `T − k` positive risk assets. Each receives `RF = 1 / T`
   when there are risk positions. Otherwise RF is zero. Exact selection ties
   favor the earlier entry in the corresponding asset list.

### Cash weight by number of non-positive risk scores

| Configuration | b = 0 | b = 1 | b = 2 | b = 3 | b ≥ 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G4, T = 1 or 2 | 0% | 100% | 100% | 100% | 100% |
| G12, T = 2 | 0% | 0% | 50% | 50% | 100% |
| G12, T = 5 | 0% | 20% | 40% | 60% | 100% |

For example, with G12 and one non-positive score, T = 2 reserves
`floor(2 / 4) = 0` positions for cash. T = 5 reserves `floor(5 / 4) = 1`.
That leaves four risk positions at 20% each and one cash position at 20%.

## Read the results

| Method | Result |
| --- | --- |
| `w13612()` | DataFrame of unrounded momentum percentages by month and ETF role. |
| `selected()` | Binary candidate mask. The strongest cash ETF is selected even when its weight is zero. |
| `percents()` | Decimal weights BF for cash and RF for **each** risk position. Total risk exposure is `1 - BF`. |
| `allocations()` | Decimal weights dated by the close that produced the signal, effective the following month. |
| `month_profile("2024-12")` | ETF rows with `13612W`, `Ranking` and `%`. A weight of 0.2 appears as 20. |
| `returns()` | Decimal contributions per ETF role dated by the realized month. Sum across columns for the portfolio return. |
| `yearly_returns()` | Series of compounded portfolio returns for complete calendar years. Pass `fullyears=False` to include partial years without annualizing them. |

The profile ranks risk assets from 1 and cash assets from 101 using scores
rounded to two decimals. The allocation uses full precision. Use the weight
column to identify holdings when displayed scores tie.

## Run the examples

After [setup](../../README.md#getting-started), run both scripts from the
repository root. Each checks its expected results with assertions.

### G4 · From a signal to the next return

```bash
uv run --frozen python examples/vaa_g4.py
```

In the [G4 example](../../examples/vaa_g4.py), VOO and VEA lead at the
December 2024 close. During January, VOO gains 10% and VEA is flat. The
portfolio earns 10% with T = 1 or 5% with T = 2. BND turns negative at the
January close, so both variants target 100% IEF for February. The January
return still uses December weights. The method `returns()` already applies
this lag.

### G12 · Two roles for one ETF

```bash
uv run --frozen python examples/vaa_g12.py
```

In the [G12 example](../../examples/vaa_g12.py), only TLT has non-positive
momentum. LQD leads both groups. The two rows in the profile explain how
the same ETF contributes to both sides of the portfolio.

| T | LQD_r | LQD_c | Combined LQD |
| ---: | ---: | ---: | ---: |
| 2 | 50% | 0% | 50% |
| 5 | 20% | 20% | 40% |

For T = 5, reporting only the cash row would understate LQD exposure by
20 percentage points. The combined weight is a reporting total. Adding it
as a third position would double-count the ETF.
