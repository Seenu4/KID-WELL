"""
Stage 1 - Data collection, validation and cleaning (Sec. IV-C, V-A, V-J).

* The original CSV is never modified; a cleaned copy + a preprocessing log are produced.
* Ambiguous answers are mapped to missing (NaN) and LOGGED, never silently guessed.
* Imputation happens later, inside the pipeline, using TRAIN statistics only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"water_glasses_per_day": str})
    df.columns = [c.strip() for c in df.columns]
    return df


def audit(df: pd.DataFrame) -> dict:
    """Data-quality report: duplicates, invalid labels, missingness, inconsistencies."""
    rep = {"n_rows": len(df), "n_cols": df.shape[1]}
    rep["duplicate_ids"] = int(df["synthetic_record_id"].duplicated().sum())
    rep["duplicate_rows_excl_id"] = int(df.drop(columns=["synthetic_record_id"]).duplicated().sum())

    invalid = {}
    for col, valid in C.VALID_CATEGORIES.items():
        bad = df.loc[~df[col].astype(str).isin(valid), col]
        if len(bad):
            invalid[col] = bad.value_counts().to_dict()
    rep["invalid_category_values"] = invalid

    rep["age_out_of_range"] = int((~df["age_years"].between(3, 18)).sum())
    rep["sleep_quality_out_of_range"] = int((~df["sleep_quality_1_to_5"].between(1, 5)).sum())
    rep["missing_per_column"] = df.isna().sum().to_dict()

    ad = df["active_days_response"].astype(str)
    rep["active_days_unparseable"] = ad[~ad.isin(C.ACTIVE_DAYS_MAP)].value_counts().to_dict()
    rep["intensity_not_reported"] = int((df["dominant_activity_intensity"] == "Not reported").sum())

    contradictory = df["regular_physical_activities"].str.contains("No regular physical activity") & \
        df["regular_physical_activities"].str.contains(",")
    rep["contradictory_activity_answers"] = int(contradictory.sum())

    listed_main = df["daily_meals"].apply(lambda s: sum(m in s for m in C.MAIN_MEALS))
    rep["meal_count_mismatch"] = int((listed_main != df["main_meals_per_day"].clip(upper=3)).sum())
    return rep


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Map raw survey answers to typed baseline features. Returns (clean_df, log)."""
    log: list[dict] = []
    out = pd.DataFrame({"child_id": df["synthetic_record_id"], "age": df["age_years"].astype(float)})
    out["age_group"] = out["age"].apply(C.age_group)
    for col in C.AUDIT_ONLY:
        out[col] = df[col]

    out["sleep_weekday_base"] = df["weekday_sleep_duration"].map(C.SLEEP_BINS)
    out["sleep_weekend_base"] = df["weekend_sleep_duration"].map(C.SLEEP_BINS)
    out["wakings_per_week_base"] = df["night_waking_frequency"].map(C.WAKING_BINS)
    out["sleep_quality_base"] = df["sleep_quality_1_to_5"].astype(float)
    out["screen_base"] = df["daily_screen_time"].map(C.SCREEN_BINS)

    ad = df["active_days_response"].astype(str).str.strip()
    out["active_days_base"] = ad.map(C.ACTIVE_DAYS_MAP).astype(float)
    for rid, raw in zip(df["synthetic_record_id"], ad):
        if raw not in C.ACTIVE_DAYS_MAP:
            log.append({"child_id": rid, "field": "active_days_response", "raw": raw,
                        "action": "set to missing (answer does not state days/week); imputed later from TRAIN median"})

    out["duration_bin"] = df["daily_activity_duration"]
    inten = df["dominant_activity_intensity"].str.split(" ").str[0]
    out["intensity"] = inten.where(inten.isin(C.INTENSITY_MET), "Missing")
    for rid, raw in zip(df["synthetic_record_id"], df["dominant_activity_intensity"]):
        if raw == "Not reported":
            log.append({"child_id": rid, "field": "dominant_activity_intensity", "raw": raw,
                        "action": "explicit 'Missing' category (generator samples Light/Moderate)"})

    acts = df["regular_physical_activities"]
    out["no_regular_activity"] = acts.str.fullmatch("No regular physical activity").astype(int)
    for rid, raw in zip(df["synthetic_record_id"], acts):
        if "No regular physical activity" in raw and "," in raw:
            log.append({"child_id": rid, "field": "regular_physical_activities", "raw": raw,
                        "action": "contradiction flagged; the listed activity is kept, 'No regular' ignored"})
    out["activity_types"] = acts.str.replace(r",?\s*No regular physical activity", "", regex=True).str.strip(", ")

    out["meals_listed"] = df["daily_meals"]
    out["main_meals_reported"] = df["main_meals_per_day"].astype(float)
    out["water_base"] = df["water_glasses_per_day"].astype(str).map(C.WATER_BINS)
    return out, log


def profile_table(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Compact data profile (Sec. IV-C): numeric summaries + missingness."""
    num = clean_df.select_dtypes("number")
    t = num.describe(percentiles=[.25, .5, .75]).T
    t["missing_%"] = num.isna().mean() * 100
    return t.round(2)
