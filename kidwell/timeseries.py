"""
Synthetic per-child daily time series (28 days from "day one").

The DataPort file has ONE survey row per child. The method needs repeated observations
(sleep regularity, weekday vs weekend, trend views), so each child's survey answers are
used as the *baseline profile* of a seeded generator that produces a daily log.

These are SYNTHETIC observations of synthetic children - they are not measurements and
are never linked to MHMS or CMI participants (Sec. IV-B).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _seed_for(child_id: str) -> int:
    # deterministic per-child seed derived from the global seed + numeric suffix
    digits = "".join(ch for ch in str(child_id) if ch.isdigit()) or "0"
    return C.GLOBAL_SEED + int(digits[-6:])


def generate_daily_log(p: pd.Series, n_days: int = C.N_DAYS, start: str | None = None,
                       seed: int | None = None) -> pd.DataFrame:
    """p = one cleaned (and imputed) baseline row."""
    rng = np.random.default_rng(_seed_for(p["child_id"]) if seed is None else seed)
    dates = pd.date_range(start or C.START_DATE, periods=n_days, freq="D")
    weekend = dates.dayofweek >= 5
    young = p["age"] <= 5

    # ---- latent child traits (stay fixed over the 4 weeks)
    regularity = rng.uniform(0.25, 0.8)                     # SD of sleep (h) - routine irregularity
    trend = rng.normal(0, 0.006)                            # slow drift per day (h)
    active_p = np.clip(p["active_days_base"] / 7.0, 0.03, 0.97)
    lo, hi = C.DURATION_BINS.get(p["duration_bin"], (16, 30))
    intensity = p["intensity"] if p["intensity"] in C.INTENSITY_MET else rng.choice(["Light", "Moderate"])
    listed = [m for m in C.ALL_MEALS if m in str(p["meals_listed"])]

    rows = []
    for d, (date, we) in enumerate(zip(dates, weekend)):
        # ---------------- sleep (night before this date)
        base = p["sleep_weekend_base"] if we else p["sleep_weekday_base"]
        sleep_h = float(np.clip(base + trend * d + rng.normal(0, regularity), 3.5, 14))
        wake = (8.0 if we else (7.0 if young else 6.5)) + rng.normal(0, 0.3)
        bedtime = (wake - sleep_h) % 24                     # clock hour, e.g. 21.75 = 21:45
        woke = rng.random() < p["wakings_per_week_base"] / 7.0
        quality = float(np.clip(round(p["sleep_quality_base"] + rng.normal(0, 0.6) - (0.8 if woke else 0)), 1, 5))

        # ---------------- screen
        screen = float(np.clip(p["screen_base"] + (0.6 if we else 0) + rng.normal(0, 0.4), 0, 8))

        # ---------------- activity
        active_today = rng.random() < (min(active_p * 1.15, 0.98) if we else active_p)
        if active_today:
            minutes = float(rng.uniform(lo, hi) * rng.uniform(0.85, 1.15))
            today_int = intensity if rng.random() < 0.7 else rng.choice(list(C.INTENSITY_MET))
        else:
            minutes, today_int = float(rng.uniform(0, 10)), "Light"
        if young:
            today_int = "Light" if today_int == "Vigorous" and rng.random() < 0.5 else today_int
        met = C.INTENSITY_MET[today_int]
        mvpa = minutes if today_int in ("Moderate", "Vigorous") else 0.0

        # ---------------- meals & water
        eaten = {m: rng.random() < (0.9 if m in listed else 0.1) for m in C.ALL_MEALS}
        water = float(np.clip(round(p["water_base"] + rng.normal(0, 1.0)), 0, 12))

        rows.append({
            "child_id": p["child_id"], "day": d + 1, "date": date.date(), "is_weekend": bool(we),
            "sleep_hours": round(sleep_h, 2), "bedtime_hour": round(bedtime, 2),
            "wake_hour": round(wake, 2), "night_waking": int(woke), "sleep_quality": quality,
            "screen_hours": round(screen, 2), "activity_minutes": round(minutes, 1),
            "activity_intensity": today_int, "mvpa_minutes": round(mvpa, 1),
            "met_minutes_proxy": round(met * minutes, 1),
            "breakfast": int(eaten["Breakfast"]), "lunch": int(eaten["Lunch"] or eaten["Tiffin/school lunch"]),
            "dinner": int(eaten["Dinner"]), "evening_snack": int(eaten["Evening snacks"]),
            "water_glasses": water,
        })
    return pd.DataFrame(rows)


def generate_cohort(baseline: pd.DataFrame, start: str | None = None) -> pd.DataFrame:
    return pd.concat([generate_daily_log(r, start=start) for _, r in baseline.iterrows()], ignore_index=True)


def aggregate_features(log: pd.DataFrame) -> pd.DataFrame:
    """Daily log -> one engineered feature vector per child (Feature Engineering stage)."""
    def _bedtime_sd(x):
        # bedtimes wrap around midnight; shift so 18:00 -> 0
        return float(np.std((x - 18) % 24))

    g = log.groupby("child_id")
    wk = log[~log["is_weekend"]].groupby("child_id")
    we = log[log["is_weekend"]].groupby("child_id")
    weeks = log.groupby("child_id")["day"].count() / 7.0
    f = pd.DataFrame({
        "sleep_weekday_mean": wk["sleep_hours"].mean(),          # school-night sleep h (Eq. 2)
        "sleep_weekend_mean": we["sleep_hours"].mean(),
        "sleep_sd": g["sleep_hours"].std(),
        "bedtime_sd": g["bedtime_hour"].apply(_bedtime_sd),
        "wakings_per_week": g["night_waking"].sum() / weeks,
        "sleep_quality_mean": g["sleep_quality"].mean(),
        "screen_hours_mean": g["screen_hours"].mean(),
        "qualifying_days_per_week": g["activity_minutes"].apply(lambda x: (x >= C.QUALIFYING_MINUTES).sum()) / weeks,
        "activity_minutes_mean": g["activity_minutes"].mean(),
        "mvpa_minutes_mean": g["mvpa_minutes"].mean(),
        "met_minutes_proxy_mean": g["met_minutes_proxy"].mean(),
        "breakfast_rate": g["breakfast"].mean(),
        "main_meal_coverage": g[["breakfast", "lunch", "dinner"]].mean().mean(axis=1),
        "snack_rate": g["evening_snack"].mean(),
        "water_mean": g["water_glasses"].mean(),
    })
    f["social_jetlag_h"] = f["sleep_weekend_mean"] - f["sleep_weekday_mean"]
    return f.reset_index()
