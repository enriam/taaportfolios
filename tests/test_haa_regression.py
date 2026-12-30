"""Verify HAA-G8 and HAA-U1 against the offline phase 1 snapshots."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from taaportfolios.haa import HAA_G8, HAA_U1

REFERENCES = Path(__file__).resolve().parents[1] / ".references" / "phase1"
WINDOWS = ("2018-12_2021-12", "2021-06_2025-12")
MONTHLY = ("u13612", "u13612_cnry", "selected", "percents", "allocations", "returns")
PROFILES = ("month_profile", "month_profile_cnry")
type Case = tuple[HAA_G8 | HAA_U1, dict[str, dict[str, Any]], list[str]]


def read_prices(path: Path, assets: list[str], months: pd.Index) -> pd.DataFrame:
    """Preserve float precision and require the complete ordered monthly index."""
    prices = pd.read_csv(
        path, index_col="date", converters={asset: float for asset in assets}
    )
    assert prices.columns.tolist() == assets
    assert prices.index.equals(months)
    return prices


@pytest.fixture(
    params=[
        pytest.param((cls, window), id=f"{cls.__name__}_{window}")
        for cls in (HAA_G8, HAA_U1)
        for window in WINDOWS
    ]
)
def haa_case(request: pytest.FixtureRequest) -> Case:
    if not REFERENCES.exists():
        pytest.skip("Private phase 1 snapshots required in .references/phase1")

    cls, window = request.param
    directory = f"{cls.__name__}_{window}"
    folder = REFERENCES / directory
    manifest = json.loads((REFERENCES / "manifest.json").read_text())
    cases = {case["directory"]: case for case in manifest["cases"]}
    args = cases[directory]["arguments"]
    assert args["strategy"] == cls.__name__
    assert (args["start"], args["end"]) == tuple(window.split("_"))
    assert args["canaries"] == ["TIP"]

    months = pd.period_range(args["start"], args["end"], freq="M").astype(str)
    risk, cash = args["risk_assets"], args["cash_assets"]
    prices = read_prices(folder / "prices.csv", risk + cash, months)
    canaries = read_prices(folder / "canaries.csv", args["canaries"], months)
    if cls is HAA_G8:
        # G8 uses IEF in both groups, with distinct role labels.
        assert "IEF_r" in risk and "IEF_c" in cash
        assert prices["IEF_r"].equals(prices["IEF_c"])
    else:
        assert risk == ["SPY"] and cash == ["BIL", "IEF"]
    strategy = cls(prices, risk_assets=risk, cash_assets=cash, canary_prices=canaries)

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
def test_monthly_outputs(haa_case: Case, method: str) -> None:
    strategy, expected, _ = haa_case
    pd.testing.assert_frame_equal(
        getattr(strategy, method)(),
        expected_frame(expected[method]),
        check_exact=method == "selected",
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("fullyears", [True, False], ids=["full", "partial"])
def test_yearly_returns(haa_case: Case, fullyears: bool) -> None:
    strategy, expected, _ = haa_case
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
def test_month_profile(haa_case: Case, method: str, position: int) -> None:
    strategy, expected, profiles = haa_case
    month = profiles[position]
    reference = expected_frame(expected[f"{method}_{month}"])
    actual = getattr(strategy, method)(month)
    if method == "month_profile":
        # TIP is a signal only and has no rank in the combined profile.
        pd.testing.assert_series_equal(
            actual["Ranking"], reference["Ranking"], check_exact=True
        )
    pd.testing.assert_frame_equal(actual, reference, rtol=1e-12, atol=1e-12)
