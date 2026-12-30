# An implementation of the "Protective Asset Allocation" quantitative investing
# strategy developed by Wouter J. Keller y Jan W. Keuning
# Ref: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2759734
# Copyright 2023 Enrique Amat Arocas (http://github.com/enriam)
# Licensed under the terms of the MIT license.

import pandas as pd


# PAA Exceptions
class NumberOfAssetsError(Exception):
    def __init__(self, assets: list[str], message: str) -> None:
        super().__init__(message)
        self.assets = assets


class AssetMismatchError(Exception):
    def __init__(self, asset1: str, asset2: str, message: str) -> None:
        super().__init__(message)
        self.assets = (asset1, asset2)


class NotEnoughDataError(Exception):
    def __init__(self, asset: list[str], message: str) -> None:
        super().__init__(message)
        self.assets = asset


class PAA:
    """Protective Asset Allocation with monthly rebalancing.

    Parameters
    ----------
    prices : pandas.DataFrame
        Monthly adjusted closes in chronological order, indexed by YYYY-MM.
        Supply at least 13 months for 12 risk assets and two cash assets.
    cash_assets : list of str, optional
        Cash tickers, defaulting to the last two columns.
    protection : int, default 2
        Protection level. Values other than 1 and 2 fall back to 2.
    """

    _sma = 13  # simple moving average period for MOM calculation
    _N = 12  # number of risk assets
    _C = 2  # number of cash assets
    _T = 6  # max number of risk assets invested simultaneously

    def __init__(
        self,
        prices: pd.DataFrame,
        cash_assets: list[str] | None = None,
        protection: int = 2,
    ) -> None:
        # assignments
        self._prices = prices
        self._paa_level = protection if protection in [1, 2] else 2
        self._n1 = self._N * self._paa_level / 4  # threshold for good assets

        if cash_assets is None:
            self._c_assets = prices.columns[-2:].tolist()
            self._r_assets = prices.columns[:-2].tolist()
        else:
            self._c_assets = cash_assets
            self._r_assets = [
                ticker for ticker in prices.columns if ticker not in cash_assets
            ]

        # input validation
        if len(self._r_assets) != self._N:
            msg = f"Invalid number of Risk Assets, {self._N} are required."
            raise NumberOfAssetsError(self._r_assets, msg)

        if len(self._c_assets) != self._C:
            msg = f"Invalid number of Cash Assets, {self._C} are required."
            raise NumberOfAssetsError(self._c_assets, msg)

        _error_assets = []
        for ticker in self._r_assets + self._c_assets:
            if len(prices[ticker]) < self._sma:
                _error_assets.append(ticker)
        if len(_error_assets) > 0:
            msg = "Not enough history, at least 13 months are required."
            raise NotEnoughDataError(_error_assets, msg)

    def __str__(self) -> str:
        return "Class PAA - Protective Asset Allocation"

    def MOMs(self) -> pd.DataFrame:
        """Return percentage momentum relative to the 13-close average."""
        average = self._prices.rolling(window=self._sma).mean()
        start = self._sma - 1
        return (self._prices.iloc[start:] / average.iloc[start:] - 1) * 100

    @staticmethod
    def _top_n_in_row(
        momentum: pd.DataFrame, count: int, *, allow_negative: bool = False
    ) -> pd.DataFrame:
        """Select candidates, breaking ties in input column order."""
        mask = pd.DataFrame(0.0, index=momentum.index, columns=momentum.columns)
        for month, row in momentum.iterrows():
            candidates = row if allow_negative else row[row > 0]
            top = candidates.nlargest(count).index
            mask.loc[month] = momentum.columns.isin(top).astype(float)
        return mask

    def _selection(self, momentum: pd.DataFrame) -> pd.DataFrame:
        risk = self._top_n_in_row(momentum[self._r_assets], self._T)
        cash = self._top_n_in_row(momentum[self._c_assets], 1, allow_negative=True)
        return pd.concat([risk, cash], axis=1)

    def selected(self) -> pd.DataFrame:
        """Return a binary candidate mask, including zero-weight selections."""
        return self._selection(self.MOMs())

    def _fractions(self, momentum: pd.DataFrame) -> pd.DataFrame:
        positive = momentum[self._r_assets].gt(0).sum(axis=1)
        bond = ((self._N - positive) / (self._N - self._n1)).where(
            positive > self._n1, 1.0
        )
        return pd.DataFrame({"BF": bond, "RF": (1 - bond) / self._T})

    def percents(self) -> pd.DataFrame:
        """Return decimal weights for cash (BF) and each risk asset (RF)."""
        return self._fractions(self.MOMs())

    def _weights(self, momentum: pd.DataFrame) -> pd.DataFrame:
        selected = self._selection(momentum)
        fractions = self._fractions(momentum)
        risk = selected[self._r_assets].mul(fractions["RF"], axis=0)
        cash = selected[self._c_assets].mul(fractions["BF"], axis=0)
        return pd.concat([risk, cash], axis=1)

    def allocations(self) -> pd.DataFrame:
        """Return decimal weights at each close for the following month."""
        return self._weights(self.MOMs())

    def returns(self) -> pd.DataFrame:
        """Return each ETF's decimal contribution using prior-month weights."""
        weights = self.allocations().shift(1)
        changes = self._prices.pct_change().iloc[self._sma :]
        return (changes[weights.columns] * weights).dropna()

    def yearly_returns(self, *, fullyears: bool = True) -> pd.Series:
        """Compound monthly portfolio returns, excluding partial years by default."""
        # monthly total return
        monthly_returns = self.returns().sum(axis=1)
        if len(self._prices) == self._sma:
            return pd.Series(dtype="float64")
        # convert the index to a datetime index if not already
        monthly_returns.index = pd.to_datetime(
            monthly_returns.index,
            format="%Y-%m",
        )
        min_year = monthly_returns.index.min().year
        max_year = (monthly_returns.index.max() + pd.DateOffset(years=1)).year

        yearly_returns = pd.Series(
            index=range(min_year, max_year),
            dtype=float,
        )

        # iterate through each year to calculate yearly return
        for year in range(min_year, max_year):
            # start and end dates for each year
            start = pd.to_datetime(f"{year}-01-01")
            end = pd.to_datetime(f"{year + 1}-01-01") - pd.DateOffset(days=1)
            # extract returns for the year
            returns_for_year = monthly_returns[start:end]
            # if full years are required skip incomplete years
            month_in_year = 12
            if fullyears and len(returns_for_year) < month_in_year:
                continue
            cumulative_returns = (1 + returns_for_year).cumprod() - 1
            yearly_returns.at[year] = cumulative_returns.iloc[-1]
        # delete rows with NaN
        return yearly_returns.dropna()

    def month_profile(self, month: str) -> pd.DataFrame:
        """Return MOM, Ranking and next-month weight (%) for a YYYY-MM close."""
        momentum = self.MOMs().loc[[month]]
        profile = momentum.iloc[0].round(2).to_frame("MOM")
        profile.index.name = "ETF"

        # Display ranks use rounded MOM. Portfolio weights use full precision.
        risk = profile.loc[self._r_assets].sort_values("MOM", ascending=False)
        cash = profile.loc[self._c_assets].sort_values("MOM", ascending=False)
        profile["Ranking"] = pd.concat(
            [
                pd.Series(range(1, self._N + 1), index=risk.index),
                pd.Series([101, 102], index=cash.index),
            ]
        )
        profile["%"] = self._weights(momentum).iloc[0] * 100
        return profile
