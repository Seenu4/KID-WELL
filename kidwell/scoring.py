"""
Stage 2 - Domain scores, overall wellness score and framework band (Eqs. 1-6, 9-12).

`WellnessScorer.fit()` learns the min-max benchmark bounds (L_j, U_j) from the TRAIN
partition only; `transform()` applies them unchanged to validation/test/new children.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def minmax(x, L, U):
    """Eq. (1)/(9): clipped min-max normalisation of a beneficial feature."""
    if U <= L:
        return np.ones_like(np.asarray(x, dtype=float))
    return np.clip((np.asarray(x, dtype=float) - L) / (U - L), 0.0, 1.0)


def reverse(z):
    """Eq. (10): direction reversal for an adverse indicator."""
    return 1.0 - z


def g_sleep(h, Ls, Us, decay=C.SLEEP_DECAY_HOURS):
    """g(.) in Eq. (2): 1 inside [Ls, Us], linear decay to 0 over `decay` hours outside."""
    h = np.asarray(h, dtype=float)
    dist = np.where(h < Ls, Ls - h, np.where(h > Us, h - Us, 0.0))
    return np.clip(1.0 - dist / decay, 0.0, 1.0)


def band(W, tau_l=C.TAU_L, tau_h=C.TAU_H):
    """Eq. (6): framework-level band (High = needs attention). NOT a diagnosis."""
    if pd.isna(W):
        return "Incomplete"
    return "High" if W < tau_l else ("Moderate" if W < tau_h else "Low")


class WellnessScorer:
    def __init__(self, nutrition_w=None, domain_w=None):
        self.nw = nutrition_w or dict(C.NUTRITION_WEIGHTS)
        self.dw = domain_w or dict(C.DOMAIN_WEIGHTS)
        self.bounds_: dict[str, tuple[float, float]] = {}

    # ---------------------------------------------------------------- fit on TRAIN only
    def fit(self, feats_train: pd.DataFrame):
        q = lambda c: (float(feats_train[c].quantile(0.05)), float(feats_train[c].quantile(0.95)))
        self.bounds_ = {
            "water_mean": q("water_mean"),
            # guideline-fixed bounds are recorded too, so the dashboard can show them
            "main_meal_coverage": (0.0, 1.0),
            "breakfast_rate": (0.0, 1.0),
        }
        return self

    # ---------------------------------------------------------------- domain scores
    def sleep_score(self, f: pd.DataFrame) -> np.ndarray:
        Ls = f["age_group"].map(lambda a: C.SLEEP_TARGET[a][0])
        Us = f["age_group"].map(lambda a: C.SLEEP_TARGET[a][1])
        return 100 * g_sleep(f["sleep_weekday_mean"], Ls.values, Us.values)        # Eq. (2)

    def activity_score(self, f: pd.DataFrame) -> np.ndarray:
        fref = f["age_group"].map(C.ACTIVITY_FREF).astype(float)
        return 100 * np.minimum(1.0, f["qualifying_days_per_week"] / fref).values  # Eq. (3)

    def nutrition_components(self, f: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "F": minmax(f["main_meal_coverage"], *self.bounds_["main_meal_coverage"]),
            "B": minmax(f["breakfast_rate"], *self.bounds_["breakfast_rate"]),
            "H": minmax(f["water_mean"], *self.bounds_["water_mean"]),
        }, index=f.index)

    def nutrition_score(self, f: pd.DataFrame) -> np.ndarray:
        comp = self.nutrition_components(f)                                      # Eq. (4)/(11)
        return 100 * (self.nw["F"] * comp["F"] + self.nw["B"] * comp["B"] + self.nw["H"] * comp["H"]).values

    # ---------------------------------------------------------------- overall
    def transform(self, f: pd.DataFrame) -> pd.DataFrame:
        out = f.copy()
        out["S_sleep"] = self.sleep_score(f)
        out["S_activity"] = self.activity_score(f)
        out["S_nutrition"] = self.nutrition_score(f)
        dom = out[["S_sleep", "S_activity", "S_nutrition"]]
        w = np.array([self.dw["sleep"], self.dw["activity"], self.dw["nutrition"]])
        # Eq. (5)/(12). If a domain is missing it is NOT silently re-weighted: the
        # score is computed over available domains and the record is flagged.
        avail = dom.notna().values
        out["W"] = np.where(avail.sum(1) > 0,
                            np.nansum(dom.values * w, 1) / np.where(avail, w, 0).sum(1), np.nan)
        out["W"] = out["W"].round(2)
        out["domains_missing"] = [", ".join(c[2:] for c, a in zip(dom.columns, r) if not a) for r in avail]
        out["band"] = out["W"].apply(band)
        out["band_label"] = out["band"].map(C.BAND_LABELS).fillna("Incomplete")
        # energy-related PROXY (Sec. V-M): MET-minutes vs. a 60-min moderate reference.
        out["energy_proxy_index"] = (100 * np.minimum(1, f["met_minutes_proxy_mean"] / (60 * 4.5))).round(1)
        out["screen_over_limit_h"] = (f["screen_hours_mean"] - f["age_group"].map(C.SCREEN_LIMIT)).clip(lower=0).round(2)
        return out


def weight_sensitivity(scored: pd.DataFrame, n: int = 300, concentration: float = 30.0, seed: int = 0):
    """Sec. V-K / VI-C: does a small change of domain weights change the ranking / bands?"""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    D = scored[["S_sleep", "S_activity", "S_nutrition"]].values
    base_W = D.mean(1)
    base_band = np.array([band(w) for w in base_W])
    rows = []
    for _ in range(n):
        w = rng.dirichlet([concentration] * 3)
        Wp = D @ w
        rows.append({"w_sleep": w[0], "w_activity": w[1], "w_nutrition": w[2],
                     "spearman_rho": spearmanr(base_W, Wp).statistic,
                     "band_change_rate": float(np.mean(base_band != np.array([band(x) for x in Wp]))),
                     "max_abs_change": float(np.abs(Wp - base_W).max())})
    return pd.DataFrame(rows)
