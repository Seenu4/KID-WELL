"""
KID-WELL configuration: data dictionary, guideline bounds and policy parameters.

Every number here is a documented *policy* choice (Sec. V-H of the paper: thresholds are
taken from public-health guidance, not learned from the survey).
"""

GLOBAL_SEED = 20261102          # same seed as the DataPort synthetic file
N_DAYS = 28                     # length of each synthetic daily log (4 weeks)
START_DATE = "2026-10-05"       # "day one" of every log (a Monday)
SPLIT = (0.8, 0.1, 0.1)         # train / validation / test, at child level (Sec. V-A, V-J)
TOP_K = 4                       # recommendations shown per child

# ---------------------------------------------------------------- data dictionary
# Raw categorical answer -> numeric value (midpoint of the range), used ONLY to seed
# the daily-log generator. Unknown/ambiguous answers map to None -> treated as missing.
SLEEP_BINS = {
    "Less than 6 hours": 5.5, "6 to 7 hours": 6.5, "7 to 8 hours": 7.5,
    "8 to 9 hours": 8.5, "9 to 10 hours": 9.5, "More than 10 hours": 10.5,
}
WAKING_BINS = {"Never": 0.1, "1 to 2 times a week": 1.5, "3 to 4 times a week": 3.5,
               "Most nights": 5.5}
SCREEN_BINS = {"Less than 1 hour": 0.6, "1 to 2 hours": 1.5, "2 to 3 hours": 2.5,
               "3 to 4 hours": 3.5, "More than 4 hours": 4.5}
DURATION_BINS = {"1 to 15 minutes": (5, 15), "16 to 30 minutes": (16, 30),
                 "31 to 60 minutes": (31, 60), "61 to 90 minutes": (61, 90),
                 "More than 90 minutes": (91, 120)}
INTENSITY_MET = {"Light": 3.0, "Moderate": 4.5, "Vigorous": 7.0}   # MET proxy only
WATER_BINS = {str(i): float(i) for i in range(0, 7)} | {"7 or more": 7.5}

# Free-text "active days" answers -> days per week. 'yes' and '2 hours per day'
# do not answer the question (frequency) and are treated as MISSING (logged).
ACTIVE_DAYS_MAP = {
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "3 to 4": 3.5, "5-6": 5.5, "3 days": 3, "Week end": 2,
    "One or two days per week.": 1.5,
}
MAIN_MEALS = ["Breakfast", "Lunch", "Dinner"]
ALL_MEALS = ["Breakfast", "Lunch", "Dinner", "Evening snacks", "Tiffin/school lunch"]

VALID_CATEGORIES = {
    "gender": {"Female", "Male"},
    "residential_area": {"Urban", "Semi - urban", "Rural"},
    "weekday_sleep_duration": set(SLEEP_BINS),
    "weekend_sleep_duration": set(SLEEP_BINS),
    "night_waking_frequency": set(WAKING_BINS),
    "daily_screen_time": set(SCREEN_BINS),
    "daily_activity_duration": set(DURATION_BINS),
    "water_glasses_per_day": set(WATER_BINS),
    "dietary_preference": {"Vegetarian", "Non-vegetarian", "Eggetarian"},
}

# ---------------------------------------------------------------- guideline bounds
def age_group(age: float) -> str:
    if age <= 5:
        return "3-5 (preschool)"
    if age <= 12:
        return "6-12 (school-age)"
    return "13-18 (teen)"

# Recommended sleep per 24 h (AASM consensus, endorsed by AAP).  (L_s, U_s) in Eq. (2)
SLEEP_TARGET = {"3-5 (preschool)": (10.0, 13.0), "6-12 (school-age)": (9.0, 12.0),
                "13-18 (teen)": (8.0, 10.0)}
SLEEP_DECAY_HOURS = 3.0   # g() falls linearly from 1 to 0 over this many hours outside range

# Activity: f_ref qualifying days (>=30 min) per week, Eq. (3).  WHO: daily activity.
ACTIVITY_FREF = {"3-5 (preschool)": 7, "6-12 (school-age)": 7, "13-18 (teen)": 7}
QUALIFYING_MINUTES = 30

# Recreational screen time ceiling (h/day): WHO/AAP <=1 h under 5; common 2 h guidance above.
SCREEN_LIMIT = {"3-5 (preschool)": 1.0, "6-12 (school-age)": 2.0, "13-18 (teen)": 2.0}

# Nutrition, Eq. (4). The DataPort file has no fruit/veg or sweetened-drink fields, so the
# three indicators are re-mapped to what IS available (documented substitution):
#   F -> main-meal coverage (share of breakfast/lunch/dinner eaten per day)
#   B -> breakfast consistency (share of days with breakfast)
#   H -> hydration (water glasses/day, min-max normalised with train-set bounds)  [beneficial]
NUTRITION_WEIGHTS = {"F": 1 / 3, "B": 1 / 3, "H": 1 / 3}

# Overall wellness, Eq. (5)/(12): equal weights (baseline, not a medical claim)
DOMAIN_WEIGHTS = {"sleep": 1 / 3, "activity": 1 / 3, "nutrition": 1 / 3}
# Band thresholds, Eq. (6): policy parameters, NOT learned and NOT clinical
TAU_L, TAU_H = 50.0, 70.0
BAND_LABELS = {"High": "Needs attention", "Moderate": "Moderate", "Low": "On track"}

# Columns kept only for subgroup / fairness audit — never fed to the model
AUDIT_ONLY = ["gender", "residential_area", "dietary_preference"]
