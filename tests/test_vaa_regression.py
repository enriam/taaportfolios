"""Verify VAA-G4 and VAA-G12 against the offline phase 1 snapshots."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from taaportfolios.vaa import VAA_G4, VAA_G12

REFERENCES = Path(__file__).resolve().parents[1] / ".references" / "phase1"
WINDOWS = ("2018-12_2021-12", "2021-06_2025-12")
CONFIGURATIONS = ((VAA_G4, 1), (VAA_G4, 2), (VAA_G12, 2), (VAA_G12, 5))
MONTHLY = ("w13612", "selected", "percents", "allocations", "returns")
type Case = tuple[VAA_G4 | VAA_G12, dict[str, dict[str, Any]], list[str]]


@pytest.fixture(
    params=[
        pytest.param((cls, top, window), id=f"{cls.__name__}_T{top}_{window}")
        for cls, top in CONFIGURATIONS
        for window in WINDOWS
    ]
)
def vaa_case(request: pytest.FixtureRequest) -> Case:
    if not REFERENCES.exists():
        pytest.skip("Private phase 1 snapshots required in .references/phase1")

    cls, top, window = request.param
    directory = f"{cls.__name__}_T{top}_{window}"
    folder = REFERENCES / directory
    manifest = json.loads((REFERENCES / "manifest.json").read_text())
    cases = {case["directory"]: case for case in manifest["cases"]}
    args = cases[directory]["arguments"]
    assert args["strategy"] == cls.__name__
    assert args["T"] == top
    assert (args["start"], args["end"]) == tuple(window.split("_"))

    risk, cash = args["risk_assets"], args["cash_assets"]
    # Preserve the original precision and distinct risk/cash aliases for LQD.
    prices = pd.read_csv(
        folder / "prices.csv",
        index_col="date",
        converters={asset: float for asset in risk + cash},
    )
    assert prices.columns.tolist() == risk + cash
    months = pd.period_range(args["start"], args["end"], freq="M").astype(str)
    assert prices.index.equals(months)
    strategy = cls(prices, risk_assets=risk, cash_assets=cash, T=top)
    expected = json.loads((folder / "expected.json").read_text())
    profiles = [months[12], months[-1]]
    assert set(expected) == {
        *MONTHLY,
        "yearly_returns",
        "yearly_partial",
        *(f"month_profile_{month}" for month in profiles),
    }
    return strategy, expected, profiles


def expected_frame(snapshot: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(snapshot, orient="tight")
    frame.index = frame.index.astype(snapshot["index_dtype"])
    return frame.astype(dict(zip(frame.columns, snapshot["dtypes"], strict=True)))


@pytest.mark.parametrize("method", MONTHLY)
def test_monthly_outputs(vaa_case: Case, method: str) -> None:
    strategy, expected, _ = vaa_case
    pd.testing.assert_frame_equal(
        getattr(strategy, method)(),
        expected_frame(expected[method]),
        check_exact=method == "selected",
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("fullyears", [True, False], ids=["full", "partial"])
def test_yearly_returns(vaa_case: Case, fullyears: bool) -> None:
    strategy, expected, _ = vaa_case
    snapshot = expected["yearly_returns" if fullyears else "yearly_partial"]
    reference = expected_frame(snapshot).iloc[:, 0].rename(snapshot["name"])
    actual = (
        strategy.yearly_returns()
        if fullyears
        else strategy.yearly_returns(fullyears=False)
    )
    pd.testing.assert_series_equal(actual, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("position", [0, -1], ids=["first", "last"])
def test_month_profile(vaa_case: Case, position: int) -> None:
    strategy, expected, profiles = vaa_case
    month = profiles[position]
    reference = expected_frame(expected[f"month_profile_{month}"])
    actual = strategy.month_profile(month)
    pd.testing.assert_series_equal(
        actual["Ranking"], reference["Ranking"], check_exact=True
    )
    pd.testing.assert_frame_equal(actual, reference, rtol=1e-12, atol=1e-12)
