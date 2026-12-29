# An implementation of the "Hybrid Asset Allocation" quantitative tactical
# asset allocation strategy developed by Wouter J. Keller y Jan W. Keuning
# Ref: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4346906
# Copyright 2023 Enrique Amat Arocas (http://github.com/enriam)

# ruff: no noqa: N803
import pandas as pd


# TAA Exceptions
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


class HAA_G8:
    _nmin = 13  # min number of historical prices needed
    _N = 8  # number of risk assets
    _C = 2  # number of cash assets
    _c = 1  # max number of cash assets to invest simultaneously
    _T = 4  # max num of risk assets to invest simultaneously

    def __init__(self, prices, risk_assets, cash_assets, canary_prices):
        """
        prices: DataFrame with prices series for all tickers in columns
        cash_assets: list with tickers for the cash assets to identify
            them as column names in "prices".
        T: int number of risk assets to invest simultaneously
        B: max num of bad assets before sending all capital to cash
        """
        # assignments
        self._prices = prices
        self._c_assets = cash_assets  # note: IEF is also in risk_assets
        self._r_assets = risk_assets
        self._canary_prices = canary_prices

        # input validation
        if len(self._r_assets) != self._N:
            msg = f"Invalid number of Risk Assets, {self._N} are required."
            raise NumberOfAssetsError(self._r_assets, msg)

        if len(self._c_assets) != self._C:
            msg = f"Invalid number of Cash Assets, {self._C} are required."
            raise NumberOfAssetsError(self._c_assets, msg)

        _error_assets = []
        for ticker in self._r_assets + self._c_assets:
            if len(prices[ticker]) < self._nmin:
                _error_assets.append(ticker)
        if len(_error_assets) > 0:
            msg = "Not enough history, at least 13 months are required."
            raise NotEnoughDataError(_error_assets, msg)

    def __str__(self):
        return "Class HAA-G8 - Vigilant Asset Allocation"

    def _const_n_top(self, df, n, *, allowneg=False):
        """
        Returns a dataframe filled with 0 or 1 based on u13612 values:
            - 1 is assigned if value belongs to the n largest values; only
            positive values are taken into account except if allowneg=True
            - 0 is assigned otherwise.

        Parameter allowneg is meant for cash assets, for which sometimes
        you have to allocate capital to the strongest one even if its w13612
        is negative.
        """

        # Note: in the following dataframe creation, if dtype is not set, then
        # when calculating returns() the values are not floats, which causes
        # an exception when trying to round() decimals.
        top_n_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=int)

        for index, row in df.iterrows():
            # get indices of the top n positive values
            if allowneg:
                top_idxs = row.nlargest(n).index
            else:
                top_idxs = row[row > 0].nlargest(n).index
            # set 1 for top_indices and 0 for the rest
            top_n_df.loc[index] = df.columns.isin(top_idxs).astype(int)

        return top_n_df

    def selected(self):
        """
        Returns a dataframe with 1 for the assets that shall be allocated
        capital and 0 for those that shall not.
        """
        selected_r = self._const_n_top(
            self.u13612()[self._r_assets],
            n=self._T,
        )
        selected_c = self._const_n_top(
            self.u13612()[self._c_assets],
            n=self._c,
            allowneg=True,
        )

        return pd.concat([selected_r, selected_c], axis=1)

    def _u13612(self, prices):
        """
        Calculates the 13612W indicator for a DataFrame with series of
        prices. Any row that contains one or more NaNs will be dropped,
        usually this will only be the oldest 13 rows.
        """
        if len(prices) < self._nmin:
            msg = (
                f"A series of at least {self._nmin} prices are required"
                "to evaluate the HAA model."
            )
            raise ValueError(msg)

        # # shift prices
        p0 = prices
        p1 = prices.shift(1)
        p3 = prices.shift(3)
        p6 = prices.shift(6)
        p12 = prices.shift(12)

        u_13612 = (
            (p0 / p1 - 1) + (p0 / p3 - 1) + (p0 / p6 - 1) + (p0 / p12 - 1)
        ) / 4
        # drop NaNs, convert to percent format and round
        return (u_13612 * 100).dropna()

    def u13612(self):
        """Wrapper function for w13612 for the investment universe"""
        return self._u13612(self._prices)

    def u13612_cnry(self):
        """Wrapper function for w13612 for canary assets"""
        return self._u13612(self._canary_prices)

    def percents(self):
        """Returns a dataframe with the percentage allocations for bond
        fraction and risk fraction."""

        # Calculate u13612 momentum for risk and canary assets
        u13612_cnry = self.u13612_cnry().squeeze()
        u13612 = self.u13612()
        u13612_r = u13612[self._r_assets]

        # -- Calculate BF and RF percents
        percents = pd.DataFrame(
            index=u13612_r.index,
            columns=["BF", "RF"],
            dtype=float,
        )
        percents["BF"] = 1.0
        # percents["RF"] = 0.0

        # calculate num of top T risk assets with negative momentum
        r_negatives = pd.Series(
            0,
            index=u13612_r.index,
            name="Negs",
            dtype=int,
        )

        r_negatives = u13612_r.apply(
            lambda row: row.nlargest(self._T)[
                row.nlargest(self._T) <= 0
            ].count(),
            axis=1,
        )

        for idx in percents.index:
            if u13612_cnry.loc[idx] > 0:
                percents.loc[idx, "BF"] = round(
                    (1 / self._T) * r_negatives[idx], 2
                )
            else:
                percents.loc[idx, "BF"] = 1.0

        percents["RF"] = round(1 - percents["BF"], 2)

        return percents

    def returns(self):
        """
        Returns a dataframe with the HAA total monthly returns and the
        contribution of each asset to it.
        """
        # calculate returns for all assets
        asset_returns = self._prices.pct_change()
        # filter asset returns by rank of good assets
        df1 = asset_returns[self._nmin :] * self.selected().shift(1)
        # risk assets
        good_assets = self.selected()[self._r_assets].shift(1).sum(axis=1)
        risk_returns = df1[self._r_assets].mul(
            self.percents()["RF"].shift(1) / good_assets,
            axis=0,
        )
        # control NaN values due to division by zero (good_assets = 0)
        risk_returns = risk_returns.fillna(0)

        # cash assets
        cash_returns = df1[self._c_assets].mul(
            self.percents()["BF"].shift(1),
            axis=0,
        )
        # paa all together
        haa_returns = pd.concat([risk_returns, cash_returns], axis=1)
        return haa_returns.dropna()  # first row is NaN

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
        # delete rows with NaN and return
        return yearly_returns.dropna()

    def allocations(self):
        """
        Returns a dataframe with asset allocations for each row (=months).
        """
        df_allocations_r = self.selected()[self._r_assets]
        df_allocations_c = self.selected()[self._c_assets]

        good_assets = df_allocations_r.sum(axis=1)

        df_allocations_c = df_allocations_c.mul(self.percents()["BF"], axis=0)
        df_allocations_r = df_allocations_r.mul(
            self.percents()["RF"] / good_assets, axis=0
        )
        # control NaN values due to division by zero (good_assets = 0)
        df_allocations_r = df_allocations_r.fillna(0)

        return pd.concat([df_allocations_r, df_allocations_c], axis=1)

    def month_profile(self, month):
        """
        Returns a dataframe with ETF assets as index and 13612W, Rank,
        Percentage and Capital as columns, with the last known value for
        those parameters. This dataframe is useful to see the details of
        next month allocations.
        """
        # create next month profile dataframe
        profile = pd.DataFrame(
            round(self.u13612().loc[month, :], 2),
        )

        profile.columns = ["13612U"]
        profile.index.name = "ETF"

        # rank c assets: sort by w13612 and assign rank
        c_sorted = profile.loc[self._c_assets, :].sort_values(
            by="13612U",
            ascending=False,
        )
        ranks = [100 + i for i in range(1, self._C + 1)]
        c_sorted["c_ranks"] = ranks  # [101, 102, 103, ...]

        # rank r assets: sort by w13612 and assign rank
        r_sorted = profile.loc[self._r_assets, :].sort_values(
            by="13612U",
            ascending=False,
        )
        r_sorted["r_ranks"] = list(range(1, self._N + 1))

        # add to profile df
        profile["Ranking"] = pd.concat(
            [r_sorted["r_ranks"], c_sorted["c_ranks"]],
        )

        # percent profile = selected assets x BF/RF percent
        # c_percents = (
        #     self.selected().loc[month, self._c_assets]
        #     * self.percents().loc[month, "BF"]
        # )
        # r_percents = (
        #     self.selected().loc[month, self._r_assets]
        #     * self.percents().loc[month, "RF"]
        # )
        # add to profile df
        # profile["%"] = pd.concat([r_percents, c_percents]) * 100
        profile["%"] = self.allocations().loc[month, :] * 100

        # Canary assets profile
        profile_cnry = pd.DataFrame(
            round(self.u13612_cnry().loc[month, :], 2),
        )
        profile_cnry = profile_cnry.rename({"BND": " BND", "VWO": " VWO"})
        profile_cnry.columns = ["13612U"]
        profile_cnry.index.name = "ETF"
        # profile_cnry["Ranking"] = {" BND": "", " VWO": ""}
        # profile_cnry["%"] = {" BND": "", " VWO": ""}

        return pd.concat([profile, profile_cnry], axis=0)

    def month_profile_cnry(self, month):
        """
        Returns a dataframe with canary ETFs and their 13612W values for
        the specified month.
        """
        profile = pd.DataFrame(
            round(self.u13612_cnry().loc[month, :], 2),
        )
        profile.columns = ["13612U"]
        profile.index.name = "ETF"

        return profile


class HAA_U1:
    _nmin = 13  # min number of historical prices needed
    _N = 1  # number of risk assets
    _C = 2  # number of cash assets
    _c = 1  # max number of cash assets to invest simultaneously
    _T = 1  # max num of risk assets to invest simultaneously

    def __init__(self, prices, risk_assets, cash_assets, canary_prices):
        """
        prices: DataFrame with prices series for all tickers in columns
        cash_assets: list with tickers for the cash assets to identify
            them as column names in "prices".
        T: int number of risk assets to invest simultaneously
        B: max num of bad assets before sending all capital to cash
        """
        # assignments
        self._prices = prices
        self._c_assets = cash_assets  # note: IEF is also in risk_assets
        self._r_assets = risk_assets
        self._canary_prices = canary_prices

        # input validation
        if len(self._r_assets) != self._N:
            msg = f"Invalid number of Risk Assets, {self._N} are required."
            raise NumberOfAssetsError(self._r_assets, msg)

        if len(self._c_assets) != self._C:
            msg = f"Invalid number of Cash Assets, {self._C} are required."
            raise NumberOfAssetsError(self._c_assets, msg)

        _error_assets = []
        for ticker in self._r_assets + self._c_assets:
            if len(prices[ticker]) < self._nmin:
                _error_assets.append(ticker)
        if len(_error_assets) > 0:
            msg = "Not enough history, at least 13 months are required."
            raise NotEnoughDataError(_error_assets, msg)

    def __str__(self):
        return "Class HAA-G8 - Vigilant Asset Allocation"

    def _const_n_top(self, df, n, *, allowneg=False):
        """
        Returns a dataframe filled with 0 or 1 based on u13612 values:
            - 1 is assigned if value belongs to the n largest values; only
            positive values are taken into account except if allowneg=True
            - 0 is assigned otherwise.

        Parameter allowneg is meant for cash assets, for which sometimes
        you have to allocate capital to the strongest one even if its w13612
        is negative.
        """

        # Note: in the following dataframe creation, if dtype is not set, then
        # when calculating returns() the values are not floats, which causes
        # an exception when trying to round() decimals.
        top_n_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=int)

        for index, row in df.iterrows():
            # get indices of the top n positive values
            if allowneg:
                top_idxs = row.nlargest(n).index
            else:
                top_idxs = row[row > 0].nlargest(n).index
            # set 1 for top_indices and 0 for the rest
            top_n_df.loc[index] = df.columns.isin(top_idxs).astype(int)

        return top_n_df

    def selected(self):
        """
        Returns a dataframe with 1 for the assets that shall be allocated
        capital and 0 for those that shall not.
        """
        selected_r = self._const_n_top(
            self.u13612()[self._r_assets],
            n=self._T,
        )
        selected_c = self._const_n_top(
            self.u13612()[self._c_assets],
            n=self._c,
            allowneg=True,
        )

        return pd.concat([selected_r, selected_c], axis=1)

    def _u13612(self, prices):
        """
        Calculates the 13612W indicator for a DataFrame with series of
        prices. Any row that contains one or more NaNs will be dropped,
        usually this will only be the oldest 13 rows.
        """
        if len(prices) < self._nmin:
            msg = (
                f"A series of at least {self._nmin} prices are required"
                "to evaluate the HAA model."
            )
            raise ValueError(msg)

        # # shift prices
        p0 = prices
        p1 = prices.shift(1)
        p3 = prices.shift(3)
        p6 = prices.shift(6)
        p12 = prices.shift(12)

        u_13612 = (
            (p0 / p1 - 1) + (p0 / p3 - 1) + (p0 / p6 - 1) + (p0 / p12 - 1)
        ) / 4
        # drop NaNs, convert to percent format and round
        return (u_13612 * 100).dropna()

    def u13612(self):
        """Wrapper function for w13612 for the investment universe"""
        return self._u13612(self._prices)

    def u13612_cnry(self):
        """Wrapper function for w13612 for canary assets"""
        return self._u13612(self._canary_prices)

    def percents(self):
        """Returns a dataframe with the percentage allocations for bond
        fraction and risk fraction."""

        # Calculate u13612 momentum for risk and canary assets
        u13612_cnry = self.u13612_cnry().squeeze()
        u13612_r = self.u13612()[self._r_assets].squeeze()

        # -- Calculate BF and RF percents
        percents = pd.DataFrame(
            index=u13612_r.index,
            columns=["BF", "RF"],
            dtype=float,
        )
        percents["BF"] = 1.0

        for idx in percents.index:
            if u13612_cnry.loc[idx] > 0 and u13612_r.loc[idx] > 0:
                percents.loc[idx, "BF"] = 0.0

        percents["RF"] = round(1 - percents["BF"], 2)

        return percents

    def returns(self):
        """
        Returns a dataframe with the HAA total monthly returns and the
        contribution of each asset to it.
        """
        # calculate returns for all assets
        asset_returns = self._prices.pct_change()
        # filter asset returns by rank of good assets
        df1 = asset_returns[self._nmin :] * self.selected().shift(1)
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
        haa_returns = pd.concat([risk_returns, cash_returns], axis=1)
        return haa_returns.dropna()  # first row is NaN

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
        # delete rows with NaN and return
        return yearly_returns.dropna()

    def allocations(self):
        """
        Returns a dataframe with asset allocations for each row (=months).
        """
        df_allocations_r = self.selected()[self._r_assets]
        df_allocations_c = self.selected()[self._c_assets]

        df_allocations_c = df_allocations_c.mul(self.percents()["BF"], axis=0)
        df_allocations_r = df_allocations_r.mul(self.percents()["RF"], axis=0)

        return pd.concat([df_allocations_r, df_allocations_c], axis=1)

    def month_profile(self, month):
        """
        Returns a dataframe with ETF assets as index and 13612W, Rank,
        Percentage and Capital as columns, with the last known value for
        those parameters. This dataframe is useful to see the details of
        next month allocations.
        """
        # create next month allocation dataframe
        profile = pd.DataFrame(
            round(self.u13612().loc[month, :], 2),
        )

        profile.columns = ["13612U"]
        profile.index.name = "ETF"

        # rank c assets: sort by w13612 and assign rank
        c_sorted = profile.loc[self._c_assets, :].sort_values(
            by="13612U",
            ascending=False,
        )
        ranks = [100 + i for i in range(1, self._C + 1)]
        c_sorted["c_ranks"] = ranks  # [101, 102, 103, ...]

        # rank r assets: sort by w13612 and assign rank
        r_sorted = profile.loc[self._r_assets, :].sort_values(
            by="13612U",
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

        # Canary assets profile
        profile_cnry = pd.DataFrame(
            round(self.u13612_cnry().loc[month, :], 2),
        )
        profile_cnry = profile_cnry.rename({"BND": " BND", "VWO": " VWO"})
        profile_cnry.columns = ["13612U"]
        profile_cnry.index.name = "ETF"
        # profile_cnry["Ranking"] = {" BND": "", " VWO": ""}
        # profile_cnry["%"] = {" BND": "", " VWO": ""}

        return pd.concat([profile, profile_cnry], axis=0)

    def month_profile_cnry(self, month):
        """
        Returns a dataframe with canary ETFs and their 13612W values for
        the specified month.
        """
        profile = pd.DataFrame(
            round(self.u13612_cnry().loc[month, :], 2),
        )
        profile.columns = ["13612U"]
        profile.index.name = "ETF"

        return profile
