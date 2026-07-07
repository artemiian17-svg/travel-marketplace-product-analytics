from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXPORT_DIR = DATA_DIR / "exports"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = PROCESSED_DIR / "travel_marketplace.sqlite"

RNG = np.random.default_rng(42)


COUNTRIES = ["Italy", "Turkey", "Spain", "UAE", "Georgia", "Thailand"]
CATEGORIES = ["City tour", "Food", "Museum", "Nature", "Adventure", "Local life"]
CHANNELS = ["organic", "seo", "paid_search", "social", "crm", "partners"]
PLATFORMS = ["mobile_web", "desktop", "ios", "android"]


def choose(values: list[str], probs: list[float], size: int) -> np.ndarray:
    return RNG.choice(values, size=size, p=np.array(probs) / np.sum(probs))


def make_users(n_users: int = 6500) -> pd.DataFrame:
    signup_dates = pd.date_range("2026-03-01", "2026-05-20", freq="D")
    users = pd.DataFrame(
        {
            "user_id": [f"u-{i:05d}" for i in range(1, n_users + 1)],
            "signup_date": RNG.choice(signup_dates, size=n_users),
            "country": choose(COUNTRIES, [0.22, 0.18, 0.17, 0.15, 0.13, 0.15], n_users),
            "acquisition_channel": choose(CHANNELS, [0.22, 0.21, 0.22, 0.14, 0.11, 0.10], n_users),
            "preferred_platform": choose(PLATFORMS, [0.38, 0.28, 0.18, 0.16], n_users),
        }
    )
    users["signup_date"] = pd.to_datetime(users["signup_date"]).dt.date.astype(str)
    return users


def make_guides(n_guides: int = 140) -> pd.DataFrame:
    guides = pd.DataFrame(
        {
            "guide_id": [f"g-{i:04d}" for i in range(1, n_guides + 1)],
            "country": choose(COUNTRIES, [0.22, 0.18, 0.17, 0.15, 0.13, 0.15], n_guides),
            "quality_tier": choose(["gold", "standard", "new"], [0.22, 0.58, 0.20], n_guides),
        }
    )
    return guides


def make_excursions(guides: pd.DataFrame, n_excursions: int = 360) -> pd.DataFrame:
    guide_rows = guides.sample(n_excursions, replace=True, random_state=42).reset_index(drop=True)
    base_price = {
        "City tour": 54,
        "Food": 72,
        "Museum": 44,
        "Nature": 85,
        "Adventure": 110,
        "Local life": 63,
    }
    categories = choose(CATEGORIES, [0.26, 0.17, 0.15, 0.17, 0.10, 0.15], n_excursions)
    excursions = pd.DataFrame(
        {
            "excursion_id": [f"x-{i:04d}" for i in range(1, n_excursions + 1)],
            "guide_id": guide_rows["guide_id"],
            "country": guide_rows["country"],
            "category": categories,
        }
    )
    excursions["base_price"] = [
        max(18, round(base_price[cat] * RNG.normal(1.0, 0.18), 2)) for cat in excursions["category"]
    ]
    return excursions


def platform_group(platform: str) -> str:
    return "mobile" if platform in {"mobile_web", "ios", "android"} else "desktop"


def make_sessions(users: pd.DataFrame, excursions: pd.DataFrame, n_sessions: int = 52000) -> tuple[pd.DataFrame, pd.DataFrame]:
    user_sample = users.sample(n_sessions, replace=True, random_state=7).reset_index(drop=True)
    session_dates = []
    for signup in pd.to_datetime(user_sample["signup_date"]):
        max_days = max(1, (pd.Timestamp("2026-05-31") - signup).days)
        session_dates.append((signup + pd.Timedelta(days=int(RNG.integers(0, max_days + 1)))).date().isoformat())

    sessions = pd.DataFrame(
        {
            "session_id": [f"s-{i:06d}" for i in range(1, n_sessions + 1)],
            "user_id": user_sample["user_id"],
            "session_date": session_dates,
            "country": user_sample["country"],
            "channel": user_sample["acquisition_channel"],
            "platform": user_sample["preferred_platform"],
        }
    )

    # Some repeat sessions arrive through a different channel/platform.
    channel_shift = RNG.random(n_sessions) < 0.22
    sessions.loc[channel_shift, "channel"] = choose(CHANNELS, [0.28, 0.25, 0.16, 0.08, 0.15, 0.08], channel_shift.sum())
    platform_shift = RNG.random(n_sessions) < 0.18
    sessions.loc[platform_shift, "platform"] = choose(PLATFORMS, [0.40, 0.26, 0.18, 0.16], platform_shift.sum())
    sessions["platform_group"] = sessions["platform"].map(platform_group)

    channel_search = sessions["channel"].map(
        {
            "organic": 0.68,
            "seo": 0.73,
            "paid_search": 0.77,
            "social": 0.55,
            "crm": 0.62,
            "partners": 0.66,
        }
    )
    mobile_penalty = np.where(sessions["platform_group"] == "mobile", -0.05, 0.03)
    sessions["searched"] = RNG.binomial(1, np.clip(channel_search + mobile_penalty, 0.20, 0.95))

    country_view_bonus = sessions["country"].map(
        {"Italy": 0.05, "Turkey": 0.03, "Spain": 0.02, "UAE": -0.02, "Georgia": -0.01, "Thailand": 0.01}
    )
    view_prob = 0.60 + country_view_bonus + np.where(sessions["searched"] == 1, 0.13, -0.20)
    sessions["viewed_tour"] = RNG.binomial(1, np.clip(view_prob, 0.05, 0.95))

    experiment_start = pd.Timestamp("2026-04-15")
    in_experiment = pd.to_datetime(sessions["session_date"]) >= experiment_start
    variants = np.where(RNG.random(n_sessions) < 0.5, "treatment", "control")
    variants = np.where(in_experiment, variants, "not_in_experiment")

    base_checkout = sessions["channel"].map(
        {
            "organic": 0.28,
            "seo": 0.30,
            "paid_search": 0.24,
            "social": 0.19,
            "crm": 0.34,
            "partners": 0.29,
        }
    )
    platform_checkout = np.where(sessions["platform_group"] == "mobile", -0.075, 0.045)
    treatment_effect = np.where((variants == "treatment") & (sessions["platform_group"] == "desktop"), 0.030, 0.0)
    treatment_effect += np.where((variants == "treatment") & (sessions["platform_group"] == "mobile"), 0.006, 0.0)
    checkout_prob = base_checkout + platform_checkout + treatment_effect
    checkout_prob = np.where(sessions["viewed_tour"] == 1, checkout_prob, 0.0)
    sessions["checkout_start"] = RNG.binomial(1, np.clip(checkout_prob, 0.0, 0.80))

    booking_prob = 0.58 + np.where(sessions["platform_group"] == "mobile", -0.075, 0.025)
    booking_prob += sessions["channel"].map({"crm": 0.06, "organic": 0.02, "seo": 0.01, "paid_search": -0.02, "social": -0.05, "partners": 0.00})
    booking_prob = np.where(sessions["checkout_start"] == 1, booking_prob, 0.0)
    sessions["booking_completed"] = RNG.binomial(1, np.clip(booking_prob, 0.0, 0.90))

    booked = sessions[sessions["booking_completed"] == 1].copy()
    excursion_sample = excursions.sample(len(booked), replace=True, random_state=13).reset_index(drop=True)
    revenue_noise = RNG.normal(1.0, 0.22, len(booked))
    booked["excursion_id"] = excursion_sample["excursion_id"].values
    booked["category"] = excursion_sample["category"].values
    booked["gross_revenue"] = np.maximum(18, excursion_sample["base_price"].values * revenue_noise).round(2)
    sessions = sessions.merge(booked[["session_id", "excursion_id", "category", "gross_revenue"]], on="session_id", how="left")
    sessions["gross_revenue"] = sessions["gross_revenue"].fillna(0.0)

    ab_assignments = pd.DataFrame(
        {
            "session_id": sessions.loc[in_experiment, "session_id"].values,
            "experiment_name": "checkout_simplification",
            "variant": variants[in_experiment],
            "assigned_at": sessions.loc[in_experiment, "session_date"].values,
        }
    )

    return sessions, ab_assignments


def make_bookings(sessions: pd.DataFrame, excursions: pd.DataFrame) -> pd.DataFrame:
    bookings = sessions[sessions["booking_completed"] == 1].copy().reset_index(drop=True)
    bookings = bookings.merge(excursions[["excursion_id", "guide_id", "base_price"]], on="excursion_id", how="left")
    bookings["booking_id"] = [f"b-{i:06d}" for i in range(1, len(bookings) + 1)]

    cancel_base = bookings["country"].map(
        {"Italy": 0.065, "Turkey": 0.070, "Spain": 0.060, "UAE": 0.090, "Georgia": 0.110, "Thailand": 0.085}
    )
    cancel_base += bookings["category"].map({"Adventure": 0.035, "Nature": 0.020, "Food": -0.010, "Museum": -0.015, "City tour": 0.0, "Local life": 0.005})
    bookings["cancelled"] = RNG.binomial(1, np.clip(cancel_base, 0.01, 0.25))
    rating_base = 4.62 - bookings["cancelled"] * 0.65
    rating_base += bookings["category"].map({"Food": 0.08, "Local life": 0.06, "Adventure": -0.03, "Nature": 0.01, "Museum": 0.00, "City tour": 0.02})
    bookings["rating"] = np.clip(RNG.normal(rating_base, 0.22), 2.2, 5.0).round(2)
    return bookings[
        [
            "booking_id",
            "session_id",
            "user_id",
            "excursion_id",
            "guide_id",
            "session_date",
            "country",
            "category",
            "platform_group",
            "channel",
            "gross_revenue",
            "cancelled",
            "rating",
        ]
    ].rename(columns={"session_date": "booking_date"})


def make_marketing_spend() -> pd.DataFrame:
    dates = pd.date_range("2026-03-01", "2026-05-31", freq="D")
    rows = []
    for date in dates:
        for channel in CHANNELS:
            if channel in {"organic", "seo", "crm"}:
                spend = {"organic": 0, "seo": 320, "crm": 80}[channel] * RNG.normal(1.0, 0.08)
            elif channel == "paid_search":
                spend = 1450 * RNG.normal(1.0 + 0.20 * (date.month == 5), 0.16)
            elif channel == "social":
                spend = 720 * RNG.normal(1.0 + 0.10 * (date.month == 4), 0.20)
            else:
                spend = 430 * RNG.normal(1.0, 0.14)
            rows.append({"spend_date": date.date().isoformat(), "channel": channel, "spend": round(max(0, spend), 2)})
    return pd.DataFrame(rows)


def write_outputs(tables: dict[str, pd.DataFrame]) -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        for name, table in tables.items():
            table.to_sql(name, conn, index=False)
            table.to_csv(EXPORT_DIR / f"{name}.csv", index=False)


def main() -> None:
    users = make_users()
    guides = make_guides()
    excursions = make_excursions(guides)
    sessions, ab_assignments = make_sessions(users, excursions)
    bookings = make_bookings(sessions, excursions)
    marketing_spend = make_marketing_spend()

    write_outputs(
        {
            "users": users,
            "guides": guides,
            "excursions": excursions,
            "sessions": sessions,
            "bookings": bookings,
            "marketing_spend": marketing_spend,
            "ab_assignments": ab_assignments,
        }
    )
    print(f"Wrote {DB_PATH}")
    print(f"Users: {len(users):,} | Sessions: {len(sessions):,} | Bookings: {len(bookings):,}")


if __name__ == "__main__":
    main()
