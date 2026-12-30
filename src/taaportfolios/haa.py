# An implementation of the "Hybrid Asset Allocation" quantitative tactical
# asset allocation strategy developed by Wouter J. Keller y Jan W. Keuning
# Ref: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4346906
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


class _HAA:
    """Hybrid Asset Allocation with a single TIP canary.

    Parameters
    ----------
    prices : pandas.DataFrame
        At least 13 monthly adjusted closes indexed by YYYY-MM in time order.
    risk_assets, cash_assets : list of str
        Ordered risk and cash labels. Use IEF_r and IEF_c for the two G8
        roles of IEF. Ties favor the first label within each group.
    canary_prices : pandas.DataFrame
        Monthly TIP closes aligned with the investment universe.
    """

    _nmin = 13
    _C = 2
    _N: int
    _T: int
    _label: str

    def __init__(
        self,
        prices: pd.DataFrame,
        risk_assets: list[str],
        cash_assets: list[str],
        canary_prices: pd.DataFrame,
    ) -> None:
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
        self._canary_prices = canary_prices

    def __str__(self) -> str:
        return f"Class {self._label} - Hybrid Asset Allocation"

    def _u13612(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Average four unweighted returns after 12 warm-up months."""
        if len(prices) < self._nmin:
            msg = f"At least {self._nmin} prices are required to evaluate HAA."
            raise ValueError(msg)
        momentum = (
            (prices / prices.shift(1) - 1)
            + (prices / prices.shift(3) - 1)
            + (prices / prices.shift(6) - 1)
            + (prices / prices.shift(12) - 1)
        ) / 4
        return (momentum * 100).dropna()

    def u13612(self) -> pd.DataFrame:
        """Return unrounded investment momentum in percent."""
        return self._u13612(self._prices)

    def u13612_cnry(self) -> pd.DataFrame:
        """Return unrounded canary momentum in percent."""
        return self._u13612(self._canary_prices)

    def _risk_candidates(self, momentum: pd.DataFrame) -> pd.DataFrame:
        risk = momentum[self._r_assets]
        ranks = risk.rank(axis=1, method="first", ascending=False)
        return risk.gt(0) & ranks.le(self._T)

    def _cash_candidate(self, momentum: pd.DataFrame) -> pd.DataFrame:
        cash = momentum[self._c_assets]
        return cash.rank(axis=1, method="first", ascending=False).eq(1)

    def selected(self) -> pd.DataFrame:
        """Return binary candidates before applying the TIP signal."""
        momentum = self.u13612()
        risk = self._risk_candidates(momentum)
        cash = self._cash_candidate(momentum)
        return pd.concat([risk, cash], axis=1).astype(float)

    def _risk_weights(
        self, momentum: pd.DataFrame, canary: pd.DataFrame
    ) -> pd.DataFrame:
        # In U1 the single candidate must be positive as well as TIP.
        candidates = self._risk_candidates(momentum)
        # Select the column explicitly to keep the index for a single close.
        (tip,) = canary.columns
        positive_tip = canary[tip].loc[momentum.index].gt(0)
        return candidates.mul(positive_tip, axis=0).astype(float) / self._T

    def percents(self) -> pd.DataFrame:
        """Return total cash (BF) and total risk (RF) as decimal fractions."""
        risk = self._risk_weights(self.u13612(), self.u13612_cnry())
        exposure = risk.sum(axis=1)
        return pd.DataFrame({"BF": 1 - exposure, "RF": exposure})

    def _weights(self, momentum: pd.DataFrame, canary: pd.DataFrame) -> pd.DataFrame:
        risk = self._risk_weights(momentum, canary)
        cash = self._cash_candidate(momentum).mul(1 - risk.sum(axis=1), axis=0)
        return pd.concat([risk, cash], axis=1)

    def allocations(self) -> pd.DataFrame:
        """Return next-month weights, moving every vacant position to cash."""
        return self._weights(self.u13612(), self.u13612_cnry())

    def returns(self) -> pd.DataFrame:
        """Return monthly ETF contributions using prior closing weights."""
        weights = self.allocations().shift(1)
        changes = self._prices.pct_change().iloc[self._nmin :]
        return (changes[weights.columns] * weights).dropna()

    def yearly_returns(self, *, fullyears: bool = True) -> pd.Series:
        """Compound portfolio returns by year, skipping partial years by default."""
        monthly_returns = self.returns().sum(axis=1)
        if monthly_returns.empty:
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

    @staticmethod
    def _profile(momentum: pd.DataFrame) -> pd.DataFrame:
        """Format one month of momentum for display."""
        profile = momentum.iloc[0].round(2).to_frame("13612U")
        profile.index.name = "ETF"
        return profile

    def month_profile(self, month: str) -> pd.DataFrame:
        """Show ranks, next-month weights (%) and the canary for a YYYY-MM close."""
        momentum = self.u13612().loc[[month]]
        canaries = self.u13612_cnry().loc[[month]]
        profile = self._profile(momentum)
        # Rank displayed values but select assets using unrounded momentum.
        risk = profile.loc[self._r_assets].sort_values("13612U", ascending=False)
        cash = profile.loc[self._c_assets].sort_values("13612U", ascending=False)
        profile["Ranking"] = pd.concat(
            [
                pd.Series(range(1, self._N + 1), index=risk.index),
                pd.Series(range(101, 101 + self._C), index=cash.index),
            ]
        )
        profile["%"] = self._weights(momentum, canaries).iloc[0] * 100
        return pd.concat([profile, self._profile(canaries)])

    def month_profile_cnry(self, month: str) -> pd.DataFrame:
        """Return rounded TIP momentum for the requested close."""
        return self._profile(self.u13612_cnry().loc[[month]])


class HAA_G8(_HAA):
    """HAA-Balanced with four equal positions across eight risk assets."""

    _N = 8
    _T = 4
    _label = "HAA-G8"


class HAA_U1(_HAA):
    """HAA-Simple holds SPY only when both SPY and TIP momentum are positive."""

    _N = 1
    _T = 1
    _label = "HAA-U1"
