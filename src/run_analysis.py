from __future__ import annotations

import base64
import math
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "travel_marketplace.sqlite"
SQL_DIR = ROOT / "sql"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_PATH = OUTPUT_DIR / "report.html"

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
BLUE = {"xlight": "#EAF1FE", "light": "#CEDFFE", "base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"}
GOLD = {"xlight": "#FFF4C2", "light": "#FFEA8F", "base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"}
ORANGE = {"xlight": "#FFEDDE", "light": "#FFBDA1", "base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"}
OLIVE = {"xlight": "#D8ECBD", "light": "#BEEB96", "base": "#A3D576", "mid": "#71B436", "dark": "#386411"}


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "figure.edgecolor": "none",
            "savefig.facecolor": TOKENS["surface"],
            "savefig.edgecolor": "none",
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
            "patch.linewidth": 1.0,
        },
    )


def add_chart_header(fig, ax, title: str, subtitle: str) -> None:
    if not title or not subtitle:
        raise ValueError("Chart title and subtitle are required")
    ax.set_title("")
    fig.subplots_adjust(top=0.82)
    left = ax.get_position().x0
    fig.text(left, 0.985, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=TOKENS["ink"])
    fig.text(left, 0.93, subtitle, ha="left", va="top", fontsize=9, color=TOKENS["muted"])
    sns.despine(ax=ax)


def read_sql(name: str, conn: sqlite3.Connection) -> pd.DataFrame:
    query = (SQL_DIR / name).read_text(encoding="utf-8")
    return pd.read_sql_query(query, conn)


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def money(value: float) -> str:
    return f"${value / 1000:.1f}k" if abs(value) >= 1000 else f"${value:.0f}"


def z_test_rate(success_a: int, n_a: int, success_b: int, n_b: int) -> tuple[float, float, float, float]:
    p_a = success_a / n_a
    p_b = success_b / n_b
    pooled = (success_a + success_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    diff = p_b - p_a
    if se == 0:
        return diff, 0.0, diff, diff
    z = diff / se
    p_value = math.erfc(abs(z) / math.sqrt(2))
    ci_low = diff - 1.96 * se
    ci_high = diff + 1.96 * se
    return diff, p_value, ci_low, ci_high


def save_chart(fig, filename: str) -> Path:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def image_to_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_funnel_chart(funnel: pd.DataFrame) -> Path:
    plot_df = funnel.sort_values("session_to_booking_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = [ORANGE["base"] if p == "mobile" else BLUE["base"] for p in plot_df["platform_group"]]
    edges = [ORANGE["dark"] if p == "mobile" else BLUE["dark"] for p in plot_df["platform_group"]]
    bars = ax.barh(plot_df["platform_group"], plot_df["session_to_booking_rate"], color=colors, edgecolor=edges)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Session-to-booking rate")
    ax.set_ylabel("")
    for bar, value in zip(bars, plot_df["session_to_booking_rate"]):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, pct(value), va="center", fontsize=9, color=TOKENS["ink"])
    add_chart_header(
        fig,
        ax,
        "Booking conversion by platform",
        "Synthetic travel marketplace sessions, March-May 2026; bookings divided by all sessions.",
    )
    return save_chart(fig, "booking_conversion_by_platform.png")


def build_channel_chart(channel: pd.DataFrame) -> Path:
    plot_df = channel[channel["marketing_spend"] > 0].sort_values("roas", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    sns.barplot(data=plot_df, y="channel", x="roas", ax=ax, color=GOLD["base"], edgecolor=GOLD["dark"], linewidth=1.0)
    ax.set_xlabel("ROAS")
    ax.set_ylabel("")
    for patch, value in zip(ax.patches, plot_df["roas"]):
        ax.text(value + 0.05, patch.get_y() + patch.get_height() / 2, f"{value:.2f}x", va="center", fontsize=9)
    add_chart_header(
        fig,
        ax,
        "Marketing efficiency by channel",
        "Revenue divided by recorded channel spend; organic channels excluded from ROAS ranking.",
    )
    return save_chart(fig, "marketing_efficiency_by_channel.png")


def build_retention_chart(retention: pd.DataFrame) -> Path:
    recent = retention.copy()
    recent["cohort_week"] = pd.to_datetime(recent["cohort_week"]).dt.strftime("%b %d")
    matrix = recent.pivot(index="cohort_week", columns="week_number", values="retention_rate").sort_index()
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    cmap = sns.blend_palette([TOKENS["panel"], BLUE["xlight"], BLUE["light"], BLUE["base"], BLUE["mid"]], as_cmap=True)
    sns.heatmap(matrix, ax=ax, cmap=cmap, linewidths=1.0, linecolor=TOKENS["panel"], annot=True, fmt=".0%", cbar_kws={"format": mticker.PercentFormatter(1.0)})
    ax.set_xlabel("Weeks after signup")
    ax.set_ylabel("Signup cohort")
    add_chart_header(
        fig,
        ax,
        "New-user weekly retention",
        "Active users by signup cohort; week 0 is the signup week.",
    )
    return save_chart(fig, "new_user_retention_heatmap.png")


def build_ab_chart(ab_summary: pd.DataFrame) -> Path:
    rows = []
    for platform, part in ab_summary.groupby("platform_group"):
        control = part[part["variant"] == "control"].iloc[0]
        treatment = part[part["variant"] == "treatment"].iloc[0]
        diff, p_value, ci_low, ci_high = z_test_rate(
            int(control["bookings"]),
            int(control["sessions"]),
            int(treatment["bookings"]),
            int(treatment["sessions"]),
        )
        rows.append(
            {
                "platform_group": platform,
                "booking_lift_pp": diff * 100,
                "ci_low_pp": ci_low * 100,
                "ci_high_pp": ci_high * 100,
                "p_value": p_value,
            }
        )
    lift = pd.DataFrame(rows).sort_values("booking_lift_pp")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axvline(0, color=TOKENS["ink"], linestyle=":", linewidth=1.0)
    for _, row in lift.iterrows():
        color = OLIVE["base"] if row["booking_lift_pp"] >= 0 else ORANGE["base"]
        edge = OLIVE["dark"] if row["booking_lift_pp"] >= 0 else ORANGE["dark"]
        ax.errorbar(
            row["booking_lift_pp"],
            row["platform_group"],
            xerr=[[row["booking_lift_pp"] - row["ci_low_pp"]], [row["ci_high_pp"] - row["booking_lift_pp"]]],
            fmt="o",
            color=edge,
            markerfacecolor=color,
            markeredgecolor=edge,
            linewidth=1.0,
            capsize=3,
        )
    ax.set_xlabel("Treatment lift in booking rate, percentage points")
    ax.set_ylabel("")
    add_chart_header(
        fig,
        ax,
        "Checkout experiment lift by platform",
        "Treatment minus control booking rate with approximate 95% confidence intervals.",
    )
    return save_chart(fig, "checkout_experiment_lift.png")


def build_html_report(metrics: dict[str, pd.DataFrame], chart_paths: dict[str, Path]) -> None:
    funnel = metrics["funnel"]
    channel = metrics["channel"]
    ab = metrics["ab"]
    supply = metrics["supply"]

    mobile_rate = float(funnel.loc[funnel["platform_group"] == "mobile", "session_to_booking_rate"].iloc[0])
    desktop_rate = float(funnel.loc[funnel["platform_group"] == "desktop", "session_to_booking_rate"].iloc[0])
    mobile_gap_pp = (desktop_rate - mobile_rate) * 100

    paid = channel[channel["channel"] == "paid_search"].iloc[0]
    crm = channel[channel["channel"] == "crm"].iloc[0]
    social = channel[channel["channel"] == "social"].iloc[0]

    ab_rows = []
    for platform, part in ab.groupby("platform_group"):
        control = part[part["variant"] == "control"].iloc[0]
        treatment = part[part["variant"] == "treatment"].iloc[0]
        diff, p_value, ci_low, ci_high = z_test_rate(
            int(control["bookings"]),
            int(control["sessions"]),
            int(treatment["bookings"]),
            int(treatment["sessions"]),
        )
        ab_rows.append((platform, diff, p_value, ci_low, ci_high))
    ab_copy = " ".join(
        f"{platform}: {diff * 100:+.2f} pp lift, p={p_value:.3f}."
        for platform, diff, p_value, _, _ in ab_rows
    )

    riskiest = supply.iloc[0]
    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Travel Marketplace Growth Readout</title>
  <style>
    body {{ margin: 0; background: #f6f7fb; color: #1f2430; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 40px 22px 56px; }}
    header {{ margin-bottom: 28px; }}
    h1 {{ font-size: 34px; line-height: 1.08; margin: 0 0 8px; }}
    h2 {{ font-size: 22px; margin: 34px 0 12px; }}
    h3 {{ font-size: 18px; margin: 24px 0 8px; }}
    p, li {{ font-size: 16px; line-height: 1.58; }}
    .muted {{ color: #667085; }}
    .card {{ background: #fff; border: 1px solid #e6e8f0; border-radius: 10px; padding: 22px; margin: 18px 0; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
    .summary li {{ margin-bottom: 10px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 18px; }}
    .kpi {{ background: #fff; border: 1px solid #e6e8f0; border-radius: 10px; padding: 16px; }}
    .kpi strong {{ display: block; font-size: 24px; margin-bottom: 4px; }}
    img {{ width: 100%; height: auto; border: 1px solid #e6e8f0; border-radius: 10px; background: #fcfcfd; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #e6e8f0; text-align: left; padding: 10px 8px; }}
    th {{ color: #475467; }}
    code {{ background: #eef2ff; padding: 2px 5px; border-radius: 4px; }}
    @media (max-width: 720px) {{ .kpis {{ grid-template-columns: 1fr; }} h1 {{ font-size: 28px; }} }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Travel Marketplace Growth Readout</h1>
    <p class="muted">Synthetic product analytics case. Scope: March-May 2026 sessions, bookings, marketing spend, and checkout experiment data.</p>
  </header>

  <section class="card">
    <h2>Executive Summary</h2>
    <ul class="summary">
      <li><strong>Mobile is the clearest conversion opportunity.</strong> Desktop converts at {pct(desktop_rate)}, while mobile converts at {pct(mobile_rate)}, leaving a {mobile_gap_pp:.1f} percentage-point gap at the session-to-booking level.</li>
      <li><strong>Paid search brings volume but weaker economics.</strong> Paid search generated {int(paid['sessions']):,} sessions and {money(paid['gross_revenue'])} revenue, but its ROAS is {paid['roas']:.2f}x versus CRM at {crm['roas'] if pd.notna(crm['roas']) else 0:.2f}x where spend is limited.</li>
      <li><strong>The checkout test should not be rolled out uniformly yet.</strong> {ab_copy} Desktop is the stronger rollout candidate; mobile needs UX follow-up before a broad launch.</li>
      <li><strong>Marketplace quality needs targeted monitoring.</strong> {riskiest['country']} / {riskiest['category']} has the highest observed cancellation risk among qualifying segments at {pct(float(riskiest['cancellation_rate']))}.</li>
    </ul>
  </section>

  <section>
    <h2>Mobile funnel leakage is large enough to own the next product sprint</h2>
    <p><strong>The main booking gap appears before completed checkout.</strong> Mobile users search and view tours, but they advance from tour view to checkout less often than desktop users. This makes mobile tour-detail clarity, date availability, trust signals, and checkout entry points better candidates than broad top-of-funnel acquisition work.</p>
    <img src="{image_to_data_uri(chart_paths['funnel'])}" alt="Booking conversion by platform">
  </section>

  <section>
    <h2>Channel quality differs more than top-line traffic suggests</h2>
    <p><strong>Spend should be rebalanced toward channels that create completed bookings efficiently.</strong> Paid search is useful for scale, but the next analysis should split campaigns by geography and intent before increasing budget. CRM and organic sources are smaller levers but bring higher-intent traffic.</p>
    <img src="{image_to_data_uri(chart_paths['channel'])}" alt="Marketing efficiency by channel">
  </section>

  <section>
    <h2>Retention confirms the need to segment new users early</h2>
    <p><strong>Most cohorts decay quickly after week 0, which is normal for travel booking, but stronger early repeat activity appears in several March and April cohorts.</strong> The product implication is to trigger post-search and post-booking journeys based on destination/category intent, not only signup date.</p>
    <img src="{image_to_data_uri(chart_paths['retention'])}" alt="New-user retention heatmap">
  </section>

  <section>
    <h2>Checkout simplification looks promising on desktop, inconclusive on mobile</h2>
    <p><strong>The experiment should move to a platform-specific decision.</strong> Desktop shows the more credible positive lift, while mobile has a weaker effect. A single global rollout could hide unresolved mobile usability issues.</p>
    <img src="{image_to_data_uri(chart_paths['ab'])}" alt="Checkout experiment lift by platform">
  </section>

  <section class="card">
    <h2>Recommended Next Steps</h2>
    <ol>
      <li>Prioritize a mobile funnel sprint focused on tour-detail trust signals, date availability clarity, and checkout entry friction.</li>
      <li>Roll out checkout simplification to desktop if operationally safe; keep mobile in test-and-iterate mode.</li>
      <li>Break paid search into campaign-level cohorts before increasing spend; optimize for booking rate and contribution quality, not sessions.</li>
      <li>Create a supply-quality monitor for high-cancellation country/category combinations before scaling demand in those segments.</li>
    </ol>
  </section>

  <section>
    <h2>Further Questions</h2>
    <ul>
      <li>Which mobile step causes the largest abandonment: tour detail, calendar availability, account step, or payment?</li>
      <li>Do paid-search economics improve for specific destination/category combinations?</li>
      <li>Does guide quality explain cancellation risk after controlling for destination and category?</li>
    </ul>
  </section>

  <section>
    <h2>Caveats and Assumptions</h2>
    <p>This is a synthetic portfolio dataset. The analysis demonstrates product analytics workflow and interpretation, not real Sputnik8 or market performance. Revenue is gross booking value, cancellations are modeled, and experiment inference uses a simple two-proportion z-test approximation.</p>
  </section>
</main>
</body>
</html>"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def write_tables(metrics: dict[str, pd.DataFrame]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in metrics.items():
        frame.to_csv(TABLE_DIR / f"{name}.csv", index=False)


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}. Run src/generate_data.py first.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    use_chart_theme()

    with sqlite3.connect(DB_PATH) as conn:
        metrics = {
            "funnel": read_sql("01_funnel_by_platform.sql", conn),
            "channel": read_sql("02_channel_efficiency.sql", conn),
            "retention": read_sql("03_retention_cohorts.sql", conn),
            "ab": read_sql("04_checkout_ab_test.sql", conn),
            "supply": read_sql("05_supply_quality.sql", conn),
        }

    write_tables(metrics)

    chart_paths = {
        "funnel": build_funnel_chart(metrics["funnel"]),
        "channel": build_channel_chart(metrics["channel"]),
        "retention": build_retention_chart(metrics["retention"]),
        "ab": build_ab_chart(metrics["ab"]),
    }
    build_html_report(metrics, chart_paths)

    print(f"Wrote {REPORT_PATH}")
    for name, path in chart_paths.items():
        print(f"Chart {name}: {path}")


if __name__ == "__main__":
    main()
