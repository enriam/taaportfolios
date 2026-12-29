# An implementation of the "Protective Asset Allocation" quantitative investing
# strategy developed by Wouter J. Keller y Jan W. Keuning
# Ref: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2759734
# Copyright 2023 Enrique Amat Arocas (http://github.com/enriam)
# Licensed under the terms of the MIT license.

import pandas as pd


# PAA Exceptions
class NumberOfAssetsError(Exception):
    def __init__(self, assets, message):
        Exception.__init__(self, message)
        self.assets = assets


class AssetMismatchError(Exception):
    def __init__(self, asset1, asset2, message):
        Exception.__init__(self, message)
        self.assets = (asset1, asset2)


class NotEnoughDataError(Exception):
    def __init__(self, asset, message):
        Exception.__init__(self, message)
        self.assets = asset


# PAA Class
class PAA:
    _sma = 13  # simple moving average period for MOM calculation
    _N = 12  # number of risk assets
    _C = 2  # number of cash assets
    _T = 6  # max number of risk assets invested simultaneously

    def __init__(self, prices, cash_assets=None, protection=2):
        # assignments
        self._prices = prices
        self._paa_level = protection if protection in [1, 2] else 2
        self._n1 = self._N * self._paa_level / 4  # threshold for good assets

        if cash_assets is None:
            self._c_assets = prices.columns[-2:]
            self._r_assets = prices.columns[:-2]
        else:
            self._c_assets = cash_assets
            self._r_assets = list(
                filter(lambda x: x not in set(cash_assets), prices.columns),
            )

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

    def __str__(self):
        return "Class PAA - Protective Asset Allocation"

    def _top_n_in_row(self, df, moms, *, allowneg=False):
        """
        Returns a dataframe filled with 0 or 1 based on MOM values:
            - 1 is assigned if value belongs to the n largest values; only
            positive values are taken into account except if allowneg=True
            - 0 is assigned otherwise.

        Parameter allowneg is meant for cash assets, for which sometimes
        you have to allocate capital to the strongest one even if its MOM is
        negative.
        """

        # Note: in the following dataframe creation, if dtype is not set, then
        # when calculating returns() the values are not floats, which causes
        # an exception when trying to round() decimals.
        top_n_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=int)

        for index, row in df.iterrows():
            # get indices of the top n positive values
            if allowneg:
                top_idxs = row.nlargest(moms).index
            else:
                top_idxs = row[row > 0].nlargest(moms).index
            # set 1 for top_indices and 0 for the rest
            top_n_df.loc[index] = df.columns.isin(top_idxs).astype(int)

        return top_n_df

    def selected(self):
        """
        Returns a dataframe with 1 for the assets that shall be allocated
        capital and 0 for those that shall not.
        """
        selected_r = self._top_n_in_row(
            self.MOMs()[self._r_assets],
            moms=self._T,
        )
        selected_c = self._top_n_in_row(
            self.MOMs()[self._c_assets],
            moms=1,
            allowneg=True,
        )

        return pd.concat([selected_r, selected_c], axis=1)

    def MOMs(self):
        """
        Returns a dataframe with MOM values for all rows (=months) for all
        columns (=tickers).
        """
        # Simple Moving Average (period = 13)
        SMAs = self._prices.rolling(window=self._sma).mean()
        # calculate MOM table (remove first sma=13 rows: NaNs in SMAs)
        return (
            self._prices.iloc[self._sma - 1 :] / SMAs[self._sma - 1 :] - 1
        ) * 100

    def percents(self):
        # remove cash assets
        df_risk_moms = self.MOMs().drop(self._c_assets, axis=1)

        # count n = number of positive MOMs
        n = df_risk_moms.apply(lambda row: row[row > 0].count(), axis=1)

        # calculate BF based on PAA formula
        df_percents = pd.DataFrame(
            index=df_risk_moms.index,
            columns=["BF", "RF"],
            dtype=float,
        )
        df_percents["BF"] = 1.0
        df_percents.loc[n > self._n1, "BF"] = (self._N - n) / (
            self._N - self._n1
        )

        # calculate RF -> IMPORTANT: valid only for protection levels 1 and 2
        df_percents["RF"] = (1 - df_percents["BF"]) / self._T

        return df_percents

    def returns(self):
        """
        Returns a dataframe with the PAA total monthly returns and the
        contribution of each asset to it.
        """
        # calculate returns for all assets
        asset_returns = self._prices.pct_change()
        # filter asset returns by rank of good assets
        df1 = asset_returns[self._sma :] * self.selected().shift(1)
        # risk assets
        risk_returns = df1[self._r_assets].mul(
            self.percents()["RF"].shift(1),
            axis=0,
        )
        # cash assets
        cash_returns = df1[self._c_assets].mul(
            self.percents()["BF"].shift(1),
            axis=0,
        )
        # paa all together
        paa_returns = pd.concat([risk_returns, cash_returns], axis=1)
        return paa_returns.dropna()  # first row is NaN

    def yearly_returns(self, *, fullyears=True):
        """
        Convert monthly returns in yearly returns
        """
        # monthly total return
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
            yearly_returns.loc[year] = cumulative_returns.iloc[-1]
        # delete rows with NaN
        return yearly_returns.dropna()

    def allocations(self):
        """
        Returns a dataframe with asset allocations for each row (=months).
        """
        df_allocations = self.selected().copy()
        df_allocations[self._r_assets] = df_allocations[self._r_assets].mul(
            self.percents()["RF"],
            axis=0,
        )
        df_allocations[self._c_assets] = df_allocations[self._c_assets].mul(
            self.percents()["BF"],
            axis=0,
        )
        return df_allocations

    def month_profile(self, month):
        """
        Returns a dataframe with ETF assets as index and MOM, Rank, Percentage
        and Capital as columns, with the last known value for those parameters.
        This dataframe is useful to see the details of next month allocations.
        """
        # create next month allocation dataframe
        profile = pd.DataFrame(round(self.MOMs().loc[month, :], 2))
        profile.columns = ["MOM"]
        profile.index.name = "ETF"

        # rank c assets: sort by mom and assign rank
        c_sorted = profile.loc[self._c_assets, :].sort_values(
            by="MOM",
            ascending=False,
        )
        c_sorted["c_ranks"] = [101, 102]

        # rank r assets: sort by mom and assign rank
        r_sorted = profile.loc[self._r_assets, :].sort_values(
            by="MOM",
            ascending=False,
        )
        r_sorted["r_ranks"] = list(range(1, self._N + 1))

        # add to allocations df
        profile["Ranking"] = pd.concat(
            [r_sorted["r_ranks"], c_sorted["c_ranks"]],
        )

        # percent allocations = selected assets x BF/RF percent
        c_percents = (
            self.selected().loc[month, self._c_assets]
            * self.percents().loc[month, "BF"]
        )
        r_percents = (
            self.selected().loc[month, self._r_assets]
            * self.percents().loc[month, "RF"]
        )
        # add to allocations df
        profile["%"] = pd.concat([r_percents, c_percents]) * 100

        return profile
