# Protective Asset Allocation (PAA2)

Use `PAA` to answer two questions. What weights does a monthly close imply for
the following month? How much did each ETF contribute during a completed month?
The dates differ by one month, which matters when aligning signals and returns.

This guide covers `protection=2` and the two-bond alternative in Keller and
Keuning's [Protective Asset Allocation (2016)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2759734).
The paper uses IEF as its baseline and compares switching between SHY and
IEF on page 18, figure 12. The examples below use synthetic prices.

## Prepare the input

Import `PAA` from `taaportfolios.paa`. The constructor is
`PAA(prices, cash_assets=None, protection=2)`.

Supply a DataFrame with one column per ETF and one row per completed month.
Use adjusted closing prices in a common currency, with unique, consecutive
`YYYY-MM` strings in ascending order. The reference universe uses USD.

| Role | Example tickers in input order |
| --- | --- |
| 12 risk assets | SPY, QQQ, IWM, EWJ, VGK, EEM, GLD, GSG, IYR, HYG, LQD, TLT |
| 2 cash assets | IEF, SHY |

The tickers are configurable. Pass `cash_assets=["IEF", "SHY"]` explicitly
or put the two cash columns last. The remaining columns form the risk universe.
The constructor raises `NumberOfAssetsError` for incorrect group sizes and
`NotEnoughDataError` for fewer than 13 observations. Check dates, unique
symbols and positive, finite prices before calling the class. It does not
validate every gap or missing value. A rolling window counts rows.

| Number of monthly closes | Available results |
| ---: | --- |
| 13 | First signal, empty monthly contributions and empty annual series |
| 14 | Two signals and the first realized monthly return |
| 25 starting in December | First complete calendar year of returns |

## From a close to the next allocation

1. For each ETF, compute `MOM = 100 × (close / SMA13 − 1)`. The average
   includes the current close and the preceding 12 closes.
2. Count the risk assets with strictly positive MOM. Call this count **n**.
   The cash weight **BF** is 1 when n ≤ 6 and `(12 − n) / 6` otherwise.
3. Give each of the six strongest positive risk assets **RF** equal to
   `(1 − BF) / 6`. When fewer than six qualify, all risk weights are zero.
4. Allocate BF to the higher-momentum cash ETF, even when both momenta are
   negative. Exact ties favor the earlier risk column or the earlier entry
   in the cash list.

| Positive risk assets | Cash weight BF | Total risk weight | RF per selected risk ETF |
| ---: | ---: | ---: | ---: |
| 6 | 100% | 0% | 0% |
| 7 | 83.33% | 16.67% | 2.78% |
| 9 | 50% | 50% | 8.33% |
| 12 | 0% | 100% | 16.67% |

Percentages in the table are rounded for display. In `percents()`, RF is
the weight of **one** selected risk ETF. Use `1 - BF` for total risk exposure.

## Read the results

| Method | Return value and units |
| --- | --- |
| `MOMs()` | DataFrame of momentum percentages by month and ETF. A value of 5 means 5%. |
| `selected()` | DataFrame of candidate indicators (0 or 1). A candidate can have zero weight. |
| `percents()` | DataFrame with decimal fractions BF and RF. A value of 0.05 means 5%. |
| `allocations()` | DataFrame of decimal weights indexed by signal month. |
| `month_profile("2024-12")` | DataFrame indexed by ETF with rounded MOM, Ranking and next-month weight in percentage points (`%`). |
| `returns()` | DataFrame of decimal contributions by ETF, indexed by realized month. |
| `yearly_returns(fullyears=True)` | Series of compounded decimal portfolio returns indexed by calendar year. Use `False` to include partial years. |

The profile ranks risk assets from 1 to 12 and cash assets from 101 to 102
using momentum rounded to two decimals. Selection uses full precision. If
displayed values tie, read the actual positions from `allocations()`.

## Worked examples

Run the following commands from the repository root after
[setup](../../README.md#getting-started).

### Inspect a signal

```bash
uv run --frozen python examples/paa_signal.py
```

In the [signal example](../../examples/paa_signal.py), nine risk assets have
positive momentum in December 2024. SPY, QQQ, IWM, EWJ, VGK and EEM each
receive 1/12 of the portfolio for January 2025. SHY receives 50% because it
declined less than IEF. Its negative MOM does not disqualify it.

### Measure realized returns

```bash
uv run --frozen python examples/paa_returns.py
```

The [returns example](../../examples/paa_returns.py) starts in December 2022.
The December 2023 weights apply to January 2024. Each contribution equals
the prior close's weight times the ETF's monthly price change in decimal
terms. Use `strategy.returns().sum(axis=1)` to get the portfolio return.
The method already applies the one-month lag.

The first two months return +10% and −10%, followed by ten flat months.
Compounding gives `1.10 × 0.90 − 1 = −1%` for 2024. The example ends in
February 2025. With `fullyears=False`, the result also includes the 5%
return over January and February 2025, without annualizing it. The calculation
does not deduct transaction costs or taxes.

## Scope of protection levels

The default level 2 is the variant covered by the regression snapshots.
The class also accepts level 1. With four or five positive risk assets, that
branch currently leaves part of the capital unallocated because it divides
the risk fraction by six. Other protection values fall back to level 2,
including 0. The paper's PAA0 variant is therefore unavailable in this class.
