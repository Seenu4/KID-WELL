"""
Knowledge base of candidate recommendations (Sec. V-N).

Each candidate has: domain, age range, target behaviour (used for de-duplication),
an evidence note, a caution field, and a *relevance* function that returns a severity in
[0, 1] from the child's engineered features (0 = the pattern this advice targets is absent).
Wording is neutral, non-stigmatising, with no weight or restrictive-diet language (Sec. V-Q).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C


def _clip(x):
    return float(np.clip(x, 0.0, 1.0))


def _sleep_gap(r):           # hours below the age target (school nights)
    return max(0.0, C.SLEEP_TARGET[r["age_group"]][0] - r["sleep_weekday_mean"])


def _screen_excess(r):
    return max(0.0, r["screen_hours_mean"] - C.SCREEN_LIMIT[r["age_group"]])


@dataclass(frozen=True)
class Candidate:
    cid: str
    domain: str
    min_age: int
    max_age: int
    target: str
    text: str
    evidence: str
    caution: str
    relevance: Callable[[pd.Series], float]
    safe: Callable[[pd.Series], bool] = lambda r: True


KB: list[Candidate] = [
    # ------------------------------------------------------------------ SLEEP
    Candidate("S1", "sleep", 3, 18, "sleep_timing",
              "Move bedtime about 15 minutes earlier each week until school-night sleep reaches the age target.",
              "AASM/AAP age-specific sleep duration recommendations.", "Change gradually; avoid abrupt shifts.",
              lambda r: _clip(_sleep_gap(r) / 2.0)),
    Candidate("S2", "sleep", 3, 18, "sleep_regularity",
              "Keep the same bedtime and wake-up time on school days and weekends (within about 1 hour).",
              "Regular sleep timing is linked with better sleep in children.", "None.",
              lambda r: _clip((r["bedtime_sd"] - 0.5) / 1.0) * 0.6 + _clip((r["social_jetlag_h"] - 1.0) / 2.0) * 0.4),
    Candidate("S3", "sleep", 6, 18, "screen_before_bed",
              "Switch off phones, tablets and TV about an hour before bed and keep devices out of the bedroom.",
              "Evening screen use is associated with shorter sleep.", "None.",
              lambda r: _clip(_screen_excess(r) / 2.0) * (1.0 if _sleep_gap(r) > 0 else 0.5)),
    Candidate("S4", "sleep", 3, 18, "bedtime_routine",
              "Use a calm bedtime routine (bath, reading, dim lights) to help settle and stay asleep.",
              "Consistent routines support sleep onset and continuity.",
              "If night waking is frequent or persistent, talk to a doctor.",
              lambda r: _clip(r["wakings_per_week"] / 3.0) * 0.6 + _clip((3.5 - r["sleep_quality_mean"]) / 2.0) * 0.4),
    Candidate("S5", "sleep", 3, 18, "sleep_maintain",
              "Sleep pattern looks good - keep the current bedtime routine going.",
              "Positive reinforcement of an on-target behaviour.", "None.",
              lambda r: 0.6 if r["S_sleep"] >= C.TAU_H else 0.0),
    # ------------------------------------------------------------------ ACTIVITY
    Candidate("A1", "activity", 3, 8, "active_play",
              "Add short bursts of active play (tag, ball games, dancing) spread through the day.",
              "WHO: young children benefit from varied active play across the day.", "Supervise outdoor play.",
              lambda r: _clip((5 - r["qualifying_days_per_week"]) / 5.0)),
    Candidate("A2", "activity", 6, 18, "activity_volume",
              "Gradually build up to about 60 minutes of moderate activity on most days (add 10 minutes at a time).",
              "WHO 2020: average 60 min/day moderate-to-vigorous activity for 5-17 y.",
              "Adapt for any disability or health condition; increase gradually.",
              lambda r: _clip((5 - r["qualifying_days_per_week"]) / 5.0) * 0.7 + _clip((45 - r["mvpa_minutes_mean"]) / 45.0) * 0.3),
    Candidate("A3", "activity", 8, 18, "vigorous",
              "Include something that gets you out of breath (running, football, skipping) on about 3 days a week.",
              "WHO 2020: vigorous activity at least 3 days/week.", "Warm up first; not advised if unwell.",
              lambda r: _clip((30 - r["mvpa_minutes_mean"]) / 30.0) * (1.0 if r["qualifying_days_per_week"] >= 1 else 0.4),
              safe=lambda r: r["age"] >= 8),
    Candidate("A4", "activity", 10, 18, "active_travel",
              "Walk or cycle for short trips (to school, the shop, a friend's house) when it is safe.",
              "Active travel adds daily activity without extra time.", "Only on safe routes; road safety first.",
              lambda r: _clip((4 - r["qualifying_days_per_week"]) / 4.0) * 0.8),
    Candidate("A5", "activity", 3, 18, "screen_swap",
              "Swap 30 minutes of daily screen time for active play or a family walk.",
              "Replacing sedentary time with activity is a common guideline strategy.", "None.",
              lambda r: _clip(_screen_excess(r) / 1.5) * (1.0 if r["S_activity"] < C.TAU_H else 0.5)),
    Candidate("A6", "activity", 3, 18, "activity_maintain",
              "Great activity habits - keep mixing different sports and play.",
              "Positive reinforcement of an on-target behaviour.", "None.",
              lambda r: 0.6 if r["S_activity"] >= C.TAU_H else 0.0),
    # ------------------------------------------------------------------ NUTRITION
    Candidate("N1", "nutrition", 3, 18, "breakfast",
              "Have breakfast every day - even something quick like fruit, curd, idli or a sandwich.",
              "Regular breakfast is associated with better diet quality in children.", "None.",
              lambda r: _clip((0.85 - r["breakfast_rate"]) / 0.6)),
    Candidate("N2", "nutrition", 3, 18, "meal_regularity",
              "Aim for three regular main meals a day at roughly the same times.",
              "Regular meal patterns support steady energy through the school day.", "None.",
              lambda r: _clip((0.85 - r["main_meal_coverage"]) / 0.5)),
    Candidate("N3", "nutrition", 3, 18, "hydration",
              "Carry a water bottle to school and drink a glass of water with each meal.",
              "Adequate fluid intake supports concentration and activity.",
              "Follow medical advice if fluids are restricted.",
              lambda r: _clip((6 - r["water_mean"]) / 4.0)),
    Candidate("N4", "nutrition", 3, 18, "snack_quality",
              "For evening snacks, pick fruit, sprouts, nuts or roasted chana more often than packaged snacks.",
              "Whole-food snacks improve overall diet quality.", "Check for nut allergies.",
              lambda r: 0.5 * r["snack_rate"] + 0.3 * (1 if r["breakfast_rate"] < 0.6 else 0)),
    Candidate("N5", "nutrition", 3, 18, "nutrition_maintain",
              "Eating pattern looks regular - keep it up and try adding one new vegetable each week.",
              "Positive reinforcement of an on-target behaviour.", "None.",
              lambda r: 0.6 if r["S_nutrition"] >= C.TAU_H else 0.0),
    # ------------------------------------------------------------------ GENERAL
    Candidate("G1", "general", 3, 18, "family_screen",
              "Make mealtimes screen-free and eat together as a family where possible.",
              "Screen-free meals reduce total screen time and support routines.", "None.",
              lambda r: _clip(_screen_excess(r) / 2.0) * 0.8),
]
KB_BY_ID = {c.cid: c for c in KB}
CANDIDATE_IDS = [c.cid for c in KB]
DOMAINS = ["sleep", "activity", "nutrition", "general"]


def kb_table() -> pd.DataFrame:
    return pd.DataFrame([{"id": c.cid, "domain": c.domain, "ages": f"{c.min_age}-{c.max_age}",
                          "target_behaviour": c.target, "recommendation": c.text,
                          "evidence_note": c.evidence, "caution": c.caution} for c in KB])
