"""Compare PAA2 with the private, offline phase 1 snapshots."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from taaportfolios.paa import PAA

REFERENCES = Path(__file__).resolve().parents[1] / ".references" / "phase1"
WINDOWS = ("PAA2_2018-12_2021-12", "PAA2_2021-06_2025-12")
MONTHLY = ("MOMs", "selected", "percents", "allocations", "returns")
type Case = tuple[PAA, dict[str, dict[str, Any]], list[str]]


@pytest.fixture(params=WINDOWS)
def paa_case(request: pytest.FixtureRequest) -> Case:
    if not REFERENCES.exists():
        pytest.skip("Private phase 1 snapshots required in .references/phase1")

    manifest = json.loads((REFERENCES / "manifest.json").read_text())
    cases = {case["directory"]: case for case in manifest["cases"]}
    case = cases[request.param]
    args = case["arguments"]
    folder = REFERENCES / request.param
    assets = args["risk_assets"] + args["cash_assets"]
    # Parse each price with Python float to preserve the original precision.
    prices = pd.read_csv(
        folder / "prices.csv",
        index_col="date",
        converters={asset: float for asset in assets},
    )
    assert prices.columns.tolist() == assets
    assert args["strategy"] == "PAA" and args["protection"] == 2
    strategy = PAA(prices, cash_assets=args["cash_assets"], protection=2)
    expected = json.loads((folder / "expected.json").read_text())
    months = [prices.index[12], prices.index[-1]]
    assert set(expected) == {
        *MONTHLY,
        "yearly_returns",
        "yearly_partial",
        *(f"month_profile_{month}" for month in months),
    }
    return strategy, expected, months


def expected_frame(snapshot: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(snapshot, orient="tight")
    frame.index = frame.index.astype(snapshot["index_dtype"])
    return frame.astype(dict(zip(frame.columns, snapshot["dtypes"], strict=True)))


@pytest.mark.parametrize("method", MONTHLY)
def test_monthly_outputs(paa_case: Case, method: str) -> None:
    strategy, expected, _ = paa_case
    actual = getattr(strategy, method)()
    pd.testing.assert_frame_equal(
        actual,
        expected_frame(expected[method]),
        check_exact=method == "selected",
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("fullyears", [True, False], ids=["full", "partial"])
def test_yearly_returns(paa_case: Case, fullyears: bool) -> None:
    strategy, expected, _ = paa_case
    snapshot = expected["yearly_returns" if fullyears else "yearly_partial"]
    reference = expected_frame(snapshot).iloc[:, 0].rename(snapshot["name"])
    actual = (
        strategy.yearly_returns()
        if fullyears
        else strategy.yearly_returns(fullyears=False)
    )
    pd.testing.assert_series_equal(
        actual,
        reference,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("position", [0, -1], ids=["first", "last"])
def test_month_profile(paa_case: Case, position: int) -> None:
    strategy, expected, months = paa_case
    month = months[position]
    reference = expected_frame(expected[f"month_profile_{month}"])
    actual = strategy.month_profile(month)
    pd.testing.assert_series_equal(
        actual["Ranking"], reference["Ranking"], check_exact=True
    )
    pd.testing.assert_frame_equal(actual, reference, rtol=1e-12, atol=1e-12)
