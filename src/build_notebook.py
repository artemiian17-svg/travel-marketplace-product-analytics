from __future__ import annotations

from pathlib import Path
import textwrap

import nbformat as nbf
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "product_analytics_case.ipynb"


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


def md(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb["metadata"]["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    nb.cells = [
        md(
            """
            # Travel Marketplace Product Analytics

            ## tl;dr

            This notebook is a reproducible companion to the HTML report. It loads the generated SQLite database, executes the SQL queries in `sql/`, and shows the key product metrics used in the stakeholder readout.
            """
        ),
        md(
            """
            ## Context & Methods

            The dataset is synthetic and models a travel-experience marketplace: users, sessions, bookings, marketing spend, and a checkout simplification experiment. The goal is to decide where the product team should focus to improve booking growth while preserving marketplace quality.

            Key assumptions:
            - Session-to-booking rate is the main conversion metric.
            - Gross revenue is gross booking value, not net margin.
            - A/B-test inference uses a simple two-proportion z-test approximation.
            """
        ),
        code(
            """
            from pathlib import Path
            import math
            import sqlite3

            import pandas as pd

            ROOT = Path.cwd()
            DB_PATH = ROOT / "data" / "processed" / "travel_marketplace.sqlite"
            SQL_DIR = ROOT / "sql"

            def read_sql_file(name: str) -> pd.DataFrame:
                with sqlite3.connect(DB_PATH) as conn:
                    return pd.read_sql_query((SQL_DIR / name).read_text(encoding="utf-8"), conn)

            def z_test_rate(success_a: int, n_a: int, success_b: int, n_b: int):
                p_a = success_a / n_a
                p_b = success_b / n_b
                pooled = (success_a + success_b) / (n_a + n_b)
                se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
                diff = p_b - p_a
                z = diff / se if se else 0
                p_value = math.erfc(abs(z) / math.sqrt(2))
                return diff, p_value, diff - 1.96 * se, diff + 1.96 * se
            """
        ),
        md("## Data"),
        code(
            """
            with sqlite3.connect(DB_PATH) as conn:
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)
                row_counts = {
                    row["name"]: pd.read_sql_query(f"SELECT COUNT(*) AS rows FROM {row['name']}", conn)["rows"].iloc[0]
                    for _, row in tables.iterrows()
                }
            pd.DataFrame(row_counts.items(), columns=["table", "rows"])
            """
        ),
        md("## Results"),
        code(
            """
            funnel = read_sql_file("01_funnel_by_platform.sql")
            funnel
            """
        ),
        code(
            """
            channel = read_sql_file("02_channel_efficiency.sql")
            channel
            """
        ),
        code(
            """
            retention = read_sql_file("03_retention_cohorts.sql")
            retention.head(12)
            """
        ),
        code(
            """
            ab = read_sql_file("04_checkout_ab_test.sql")
            rows = []
            for platform, part in ab.groupby("platform_group"):
                control = part[part["variant"] == "control"].iloc[0]
                treatment = part[part["variant"] == "treatment"].iloc[0]
                diff, p_value, ci_low, ci_high = z_test_rate(
                    int(control["bookings"]), int(control["sessions"]),
                    int(treatment["bookings"]), int(treatment["sessions"]),
                )
                rows.append({
                    "platform_group": platform,
                    "booking_lift_pp": diff * 100,
                    "ci_low_pp": ci_low * 100,
                    "ci_high_pp": ci_high * 100,
                    "p_value": p_value,
                })
            pd.DataFrame(rows)
            """
        ),
        code(
            """
            supply = read_sql_file("05_supply_quality.sql")
            supply.head(10)
            """
        ),
        md(
            """
            ## Takeaways

            - Mobile has the clearest conversion gap versus desktop and should be treated as the next product focus.
            - Paid search brings volume, but channel-level economics need campaign and destination cuts before scaling spend.
            - The checkout experiment should be interpreted by platform rather than rolled out globally.
            - Supply quality is not uniform; high-cancellation country/category combinations deserve monitoring before demand is scaled.
            """
        ),
    ]
    return nb


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    executed = client.execute()
    nbf.write(executed, NOTEBOOK_PATH)
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
