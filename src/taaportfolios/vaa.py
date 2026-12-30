# An implementation of the "Vigilant Asset Allocation" quantitative investing
# strategy developed by Wouter J. Keller y Jan W. Keuning
# Ref: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3002624
# Copyright 2023 Enrique Amat Arocas (http://github.com/enriam)

import pandas as pd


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


class _VAA:
    """Vigilant Asset Allocation with monthly Easy Trading rebalancing.

    Parameters
    ----------
    prices : pandas.DataFrame
        At least 13 monthly adjusted closes indexed by YYYY-MM in time order.
    risk_assets, cash_assets : list of str
        Ordered column labels for risk and cash. Use distinct labels for
        shared ETFs, such as LQD_r and LQD_c.
    T : int
        Maximum number of risk positions, from one to the universe size.
    """

    _N: int
    _B: int
    _nmin = 13
    _C = 3

    def __init__(
        self,
        prices: pd.DataFrame,
        risk_assets: list[str],
        cash_assets: list[str],
        T: int,
    ) -> None:
        if not 1 <= T <= self._N:
            msg = f"Invalid number of assets to invest T = {T}. Required T <= {self._N}"
            raise ValueError(msg)
        if len(risk_assets) != self._N:
            msg = f"Invalid number of Risk Assets, {self._N} are required."
            raise NumberOfAssetsError(risk_assets, msg)
        if len(cash_assets) != self._C:
            msg = f"Invalid number of Cash Assets, {self._C} are required."
            raise NumberOfAssetsError(cash_assets, msg)
        short = [
            asset
            for asset in risk_assets + cash_assets
            if len(prices[asset]) < self._nmin
        ]
        if short:
            msg = "Not enough history, at least 13 months are required."
            raise NotEnoughDataError(short, msg)

        self._prices = prices
        self._r_assets = risk_assets
        self._c_assets = cash_assets
        self._T = T

    def __str__(self) -> str:
        return "Class VAA - Vigilant Asset Allocation"

    def w13612(self) -> pd.DataFrame:
        """Return weighted momentum in percent after 12 warm-up months."""
        if len(self._prices) < self._nmin:
            msg = f"At least {self._nmin} prices are required to evaluate VAA."
            raise ValueError(msg)
        prices = self._prices
        weighted = (
            12 * (prices / prices.shift(1) - 1)
            + 4 * (prices / prices.shift(3) - 1)
            + 2 * (prices / prices.shift(6) - 1)
            + (prices / prices.shift(12) - 1)
        ) / 4
        return (weighted * 100).dropna()

    def _risk_slots(self, momentum: pd.DataFrame) -> pd.Series:
        """Reserve whole positions for cash according to market breadth."""
        # Count exact zeros as defensive signals before display rounding.
        bad = momentum[self._r_assets].le(0).sum(axis=1)
        cash_slots = (bad * self._T // self._B).clip(upper=self._T)
        return (self._T - cash_slots).astype(int)

    def _selection(self, momentum: pd.DataFrame, slots: pd.Series) -> pd.DataFrame:
        # Keep the original integer risk mask and floating-point cash mask.
        risk = pd.DataFrame(0, index=momentum.index, columns=self._r_assets)
        cash = pd.DataFrame(0.0, index=momentum.index, columns=self._c_assets)
        for month, row in momentum[self._r_assets].iterrows():
            top = row[row > 0].nlargest(slots.at[month]).index
            risk.loc[month] = risk.columns.isin(top).astype(int)
        for month, row in momentum[self._c_assets].iterrows():
            # Pick the strongest cash asset even if all three are negative.
            cash.loc[month] = cash.columns.isin(row.nlargest(1).index).astype(float)
        return pd.concat([risk, cash], axis=1)

    def selected(self) -> pd.DataFrame:
        """Return binary candidates, including cash when its weight is zero."""
        momentum = self.w13612()
        return self._selection(momentum, self._risk_slots(momentum))

    def _fractions(self, slots: pd.Series) -> pd.DataFrame:
        cash = (1 / self._T) * (self._T - slots)
        risk = (1 - cash).div(slots.where(slots > 0)).fillna(0.0)
        return pd.DataFrame({"BF": cash, "RF": risk})

    def percents(self) -> pd.DataFrame:
        """Return decimal weights for cash (BF) and each risk position (RF)."""
        return self._fractions(self._risk_slots(self.w13612()))

    def _weights(self, momentum: pd.DataFrame) -> pd.DataFrame:
        slots = self._risk_slots(momentum)
        selected = self._selection(momentum, slots)
        fractions = self._fractions(slots)
        risk = selected[self._r_assets].mul(fractions["RF"], axis=0)
        cash = selected[self._c_assets].mul(fractions["BF"], axis=0)
        return pd.concat([risk, cash], axis=1)

    def allocations(self) -> pd.DataFrame:
        """Return decimal weights for the following month at each close."""
        return self._weights(self.w13612())

    def returns(self) -> pd.DataFrame:
        """Return monthly ETF contributions using prior closing weights."""
        weights = self.allocations().shift(1)
        changes = self._prices.pct_change().iloc[self._nmin :]
        return (changes[weights.columns] * weights).dropna()

    def yearly_returns(self, *, fullyears: bool = True) -> pd.Series:
        """Compound portfolio returns by year, skipping partial years by default."""
        if len(self._prices) == self._nmin:
            return pd.Series(dtype="float64")

        monthly_returns = self.returns().sum(axis=1)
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
        """Show momentum, rank and next-month weight in percent for a close."""
        momentum = self.w13612().loc[[month]]
        profile = momentum.iloc[0].round(2).to_frame("13612W")
        profile.index.name = "ETF"
        # Rank displayed values but select assets using unrounded momentum.
        risk = profile.loc[self._r_assets].sort_values("13612W", ascending=False)
        cash = profile.loc[self._c_assets].sort_values("13612W", ascending=False)
        profile["Ranking"] = pd.concat(
            [
                pd.Series(range(1, self._N + 1), index=risk.index),
                pd.Series(range(101, 101 + self._C), index=cash.index),
            ]
        )
        profile["%"] = self._weights(momentum).iloc[0] * 100
        return profile


class VAA_G12(_VAA):
    """Global 12-asset VAA with full cash protection at four bad assets."""

    _N = 12
    _B = 4


class VAA_G4(_VAA):
    """Global four-asset VAA with full cash protection at one bad asset."""

    _N = 4
    _B = 1
