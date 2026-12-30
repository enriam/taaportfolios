"""Verify DAA-G12 and its canaries against the offline phase 1 snapshots."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from taaportfolios.daa import DAA_G12

REFERENCES = Path(__file__).resolve().parents[1] / ".references" / "phase1"
WINDOWS = ("2018-12_2021-12", "2021-06_2025-12")
MONTHLY = ("w13612", "w13612_cnry", "selected", "percents", "allocations", "returns")
PROFILES = ("month_profile", "month_profile_cnry")
type Case = tuple[DAA_G12, dict[str, dict[str, Any]], list[str]]


def read_prices(path: Path, assets: list[str], months: pd.Index) -> pd.DataFrame:
    """Preserve float precision and require the complete ordered monthly index."""
    prices = pd.read_csv(
        path, index_col="date", converters={asset: float for asset in assets}
    )
    assert prices.columns.tolist() == assets
    assert prices.index.equals(months)
    return prices


@pytest.fixture(params=WINDOWS)
def daa_case(request: pytest.FixtureRequest) -> Case:
    if not REFERENCES.exists():
        pytest.skip("Private phase 1 snapshots required in .references/phase1")

    directory = f"DAA_G12_{request.param}"
    folder = REFERENCES / directory
    manifest = json.loads((REFERENCES / "manifest.json").read_text())
    cases = {case["directory"]: case for case in manifest["cases"]}
    args = cases[directory]["arguments"]
    assert args["strategy"] == "DAA_G12"
    assert (args["start"], args["end"]) == tuple(request.param.split("_"))
    assert args["canaries"] == ["BND", "VWO"]

    months = pd.period_range(args["start"], args["end"], freq="M").astype(str)
    risk, cash = args["risk_assets"], args["cash_assets"]
    prices = read_prices(folder / "prices.csv", risk + cash, months)
    canaries = read_prices(folder / "canaries.csv", args["canaries"], months)
    # Each ETF with two roles must use the same underlying price series.
    assert prices["VWO"].equals(canaries["VWO"])
    assert prices["LQD_r"].equals(prices["LQD_c"])
    strategy = DAA_G12(
        prices, risk_assets=risk, cash_assets=cash, canary_prices=canaries
    )

    expected = json.loads((folder / "expected.json").read_text())
    profiles = [months[12], months[-1]]
    assert set(expected) == {
        *MONTHLY,
        "yearly_returns",
        "yearly_partial",
        *(f"{method}_{month}" for method in PROFILES for month in profiles),
    }
    return strategy, expected, profiles


def expected_frame(snapshot: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(snapshot, orient="tight")
    frame.index = frame.index.astype(snapshot["index_dtype"])
    return frame.astype(dict(zip(frame.columns, snapshot["dtypes"], strict=True)))


@pytest.mark.parametrize("method", MONTHLY)
def test_monthly_outputs(daa_case: Case, method: str) -> None:
    strategy, expected, _ = daa_case
    pd.testing.assert_frame_equal(
        getattr(strategy, method)(),
        expected_frame(expected[method]),
        check_exact=method == "selected",
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("fullyears", [True, False], ids=["full", "partial"])
def test_yearly_returns(daa_case: Case, fullyears: bool) -> None:
    strategy, expected, _ = daa_case
    snapshot = expected["yearly_returns" if fullyears else "yearly_partial"]
    reference = expected_frame(snapshot).iloc[:, 0].rename(snapshot["name"])
    actual = (
        strategy.yearly_returns()
        if fullyears
        else strategy.yearly_returns(fullyears=False)
    )
    pd.testing.assert_series_equal(actual, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", PROFILES)
@pytest.mark.parametrize("position", [0, -1], ids=["first", "last"])
def test_month_profile(daa_case: Case, method: str, position: int) -> None:
    strategy, expected, profiles = daa_case
    month = profiles[position]
    reference = expected_frame(expected[f"{method}_{month}"])
    actual = getattr(strategy, method)(month)
    if method == "month_profile":
        # The combined profile prefixes canary labels and leaves ranks empty.
        pd.testing.assert_series_equal(
            actual["Ranking"], reference["Ranking"], check_exact=True
        )
    pd.testing.assert_frame_equal(actual, reference, rtol=1e-12, atol=1e-12)
