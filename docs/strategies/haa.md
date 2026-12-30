# Hybrid Asset Allocation (HAA-G8 and HAA-U1)

HAA uses the momentum of TIP to decide whether risk assets can receive any
capital. A positive TIP score opens the door to risk, but each risk ETF must
also have positive momentum. The strongest of BIL and IEF receives all unused
capital.

The two variants implement HAA-Balanced and HAA-Simple from Keller and
Keuning's [Hybrid Asset Allocation (2023)](https://ssrn.com/abstract=4346906).
See pages 6–7 for G8, pages 10–12 for U1 and page 13 for the monthly rules.

## Prepare the input

Import `HAA_G8` or `HAA_U1` from `taaportfolios.haa`. Both constructors take
`(prices, risk_assets, cash_assets, canary_prices)`. The class sets the
maximum number of risk positions T.

| Class | Risk columns in example order | Cash columns | T |
| --- | --- | --- | ---: |
| `HAA_G8` | SPY, IWM, VEA, VWO, DBC, VNQ, TLT, IEF_r | BIL, IEF_c | 4 |
| `HAA_U1` | SPY | BIL, IEF | 1 |

- Supply `prices` as a DataFrame of adjusted closes in a common currency.
  Pass the two groups of column names as ordered lists. In G8, copy the same
  IEF series into `IEF_r` and `IEF_c` so each role has a unique label.
- Supply `canary_prices` as a one-column DataFrame for TIP. For example,
  `raw[["TIP"]]` preserves the table shape. TIP controls exposure and does
  not receive a portfolio weight.
- Use the same unique, consecutive `YYYY-MM` strings in ascending order for
  both tables. Check alignment and positive, finite prices before calling the
  class. Lookbacks count rows, and missing values can remove signal dates.
- Incorrect investment group sizes raise `NumberOfAssetsError`. Fewer than
  13 investment closes raise `NotEnoughDataError`. A short TIP history raises
  `ValueError` when calculating canary momentum.

With 13 aligned closes, one signal and both profiles are available. Monthly
and annual returns are empty. The fourteenth close provides the first
realized return.

## Calculate the allocation

For each asset, let `r_k` be the current close divided by the close k months
earlier, minus one. HAA gives all four horizons equal weight.

```text
13612U = 100 × (r_1 + r_3 + r_6 + r_12) / 4
```

At the monthly close, rank the positive risk scores and keep at most T.
Select the higher-scoring cash ETF even if both cash scores are negative.
Exact selection ties favor the earlier label in the corresponding list.
Apply the following rules to the full-precision scores before rounding.

### G8 · Four positions of 25% each

If TIP is zero or negative, the best cash ETF receives 100%. Otherwise each
selected risk ETF receives 25%, and every vacant position goes to the same
cash ETF. The two roles of IEF can both receive capital.

| Positive risk scores with TIP positive | Total risk weight RF | Cash weight BF |
| ---: | ---: | ---: |
| 0 | 0% | 100% |
| 1 | 25% | 75% |
| 2 | 50% | 50% |
| 3 | 75% | 25% |
| 4 or more | 100% | 0% |

### U1 · Two conditions for holding SPY

| TIP momentum | SPY momentum | Next-month holding |
| --- | --- | --- |
| Positive | Positive | 100% SPY |
| Positive | Zero or negative | 100% in the stronger of BIL and IEF |
| Zero or negative | Any | 100% in the stronger of BIL and IEF |

A small positive score displayed as 0.00 still qualifies. An exact zero
fails the positive-momentum condition.

## Read the results

| Method | Result |
| --- | --- |
| `u13612()` | Unrounded investment momentum percentages by close and ETF role. |
| `u13612_cnry()` | Unrounded TIP momentum percentages by close. |
| `selected()` | Binary candidate mask before applying the TIP signal. A candidate can have zero final weight. |
| `percents()` | Decimal fractions BF for total cash and RF for **total risk**. In G8, RF = 0.75 means three positions of 0.25 each. |
| `allocations()` | Decimal weights by role, dated by the close that determines next month's holdings. |
| `month_profile("2024-12")` | Rounded `13612U`, `Ranking` and weight in percentage points (`%`). TIP has no rank or weight. |
| `month_profile_cnry("2024-12")` | TIP score rounded to two decimals for the specified close. |
| `returns()` | Decimal contributions by role for each realized month. Sum across columns for the portfolio return. |
| `yearly_returns()` | Compounded portfolio returns for complete calendar years. Pass `fullyears=False` to include partial years without annualizing them. |

Display ranks start at 1 for risk and 101 for cash and use rounded momentum.
Use `allocations()` to identify holdings. The return calculation already
applies a one-month lag. It does not deduct trading costs or taxes.

## Run the examples

After [setup](../../README.md#getting-started), run both scripts from the
repository root. Each uses synthetic monthly prices and checks its results.

### G8 · Combine IEF exposure and trace the return

```bash
uv run --frozen python examples/haa_g8.py
```

In the [G8 example](../../examples/haa_g8.py), TIP is positive at the
December 2024 close. Only SPY and IEF qualify for risk positions. SPY and
IEF_r receive 25% each and IEF_c receives the unused 50%. The portfolio
therefore holds 25% SPY and 75% IEF. The combined IEF weight is a reporting
total and should not be added as a third position.

In January, SPY gains 10% and IEF loses 2%. The portfolio earns
`0.25 × 10% + 0.75 × (−2%) = 1%`. At the January close, TIP turns negative.
IEF still has stronger four-horizon momentum than BIL, so the February
allocation is 100% IEF in its defensive role.

### U1 · Check every combination of signs

```bash
uv run --frozen python examples/haa_u1.py
```

The [U1 example](../../examples/haa_u1.py) starts each scenario with twelve
closes at 100. The final TIP and SPY closes vary independently among 90, 100
and 110. Only the pair (110, 110) produces an SPY holding. In the other eight
scenarios IEF wins the defensive comparison against BIL.
