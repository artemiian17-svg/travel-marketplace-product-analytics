from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def require(path: Path) -> None:
    if not path.exists():
        raise AssertionError(f"Missing required artifact: {path}")


def main() -> None:
    require(ROOT / "data" / "processed" / "travel_marketplace.sqlite")
    require(ROOT / "outputs" / "report.html")
    require(ROOT / "notebooks" / "product_analytics_case.ipynb")

    report = (ROOT / "outputs" / "report.html").read_text(encoding="utf-8")
    if "data:image/png;base64," not in report:
        raise AssertionError("HTML report must embed chart images as base64 data URIs")
    if "Executive Summary" not in report:
        raise AssertionError("HTML report must include an executive summary")

    funnel = pd.read_csv(ROOT / "outputs" / "tables" / "funnel.csv")
    if set(funnel["platform_group"]) != {"desktop", "mobile"}:
        raise AssertionError("Funnel output should contain desktop and mobile segments")
    if not (funnel["session_to_booking_rate"].between(0, 1).all()):
        raise AssertionError("Funnel rates should be valid percentages")

    ab = pd.read_csv(ROOT / "outputs" / "tables" / "ab.csv")
    if set(ab["variant"]) != {"control", "treatment"}:
        raise AssertionError("A/B output should contain control and treatment variants")

    print("Smoke check passed")


if __name__ == "__main__":
    main()
