"""
Stage 4 - Explainability (Sec. V-G, V-P): SHAP (Eq. 8) for the Random Forest ranking, plus
rule-based plain-language reasons for every domain score. Explanations only cite inputs
that are actually present in the record and make no causal claims.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .recommender import FEATURE_TEXT, CHILD_FEATURES

try:
    import shap
    HAS_SHAP = True
except Exception:  # pragma: no cover
    HAS_SHAP = False


class RFExplainer:
    def __init__(self, model, background: pd.DataFrame):
        self.model = model
        self.ok = HAS_SHAP and hasattr(model, "estimators_")
        if self.ok:
            self.expl = shap.TreeExplainer(model)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """phi_j for class 'relevant'; rows = X rows, cols = features. Sum + phi_0 = f(x)."""
        if not self.ok:
            return pd.DataFrame(0.0, index=X.index, columns=X.columns)
        sv = self.expl.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        return pd.DataFrame(sv, index=X.index, columns=X.columns)

    def base_value(self) -> float:
        if not self.ok:
            return 0.0
        ev = np.atleast_1d(self.expl.expected_value)
        return float(ev[1] if len(ev) > 1 else ev[0])


def fmt_value(f, v):
    name, unit = FEATURE_TEXT.get(f, (f, ""))
    if f == "rule_severity":
        return f"the guideline pattern this advice targets is present (strength {v:.2f} on 0-1)"
    if unit == "share":
        return f"{name} = {v * 100:.0f}% of days"
    return f"{name} = {v:.1f} {unit}"


def plain_reason(phi: pd.Series, x: pd.Series, top: int = 3) -> list[str]:
    """Top child-level drivers of one candidate's relevance, in plain language."""
    phi = phi[[c for c in phi.index if not c.startswith("cand_")]]
    pos = phi[phi > 0].sort_values(ascending=False)
    chosen = list(pos.index[:top])            # "why" = the inputs that pushed this advice up
    if len(chosen) < top:                     # fill with the strongest opposing input, if any
        chosen += list(phi[phi <= 0].abs().sort_values(ascending=False).index[: top - len(chosen)][:1])
    out = []
    for f in chosen:
        direction = "raised" if phi[f] > 0 else "lowered"
        out.append(f"{fmt_value(f, x[f])} {direction} the priority of this suggestion")
    return out


def domain_reasons(r: pd.Series, scorer) -> dict[str, str]:
    ag = r["age_group"]
    Ls, Us = C.SLEEP_TARGET[ag]
    s = r["sleep_weekday_mean"]
    if s < Ls:
        sleep = f"School-night sleep averaged {s:.1f} h, below the {Ls:.0f}-{Us:.0f} h target for age {ag}."
    elif s > Us:
        sleep = f"School-night sleep averaged {s:.1f} h, above the {Ls:.0f}-{Us:.0f} h range for age {ag}."
    else:
        sleep = f"School-night sleep averaged {s:.1f} h, inside the {Ls:.0f}-{Us:.0f} h target for age {ag}."
    if r["bedtime_sd"] > 1.0:
        sleep += f" Bedtime varied a lot (SD {r['bedtime_sd']:.1f} h)."

    f = r["qualifying_days_per_week"]
    act = (f"{f:.1f} days/week had 30+ minutes of activity (reference {C.ACTIVITY_FREF[ag]} days). "
           f"Average moderate-to-vigorous activity: {r['mvpa_minutes_mean']:.0f} min/day.")

    comp = scorer.nutrition_components(r.to_frame().T.astype({"water_mean": float, "breakfast_rate": float,
                                                               "main_meal_coverage": float}))
    nut = (f"Breakfast on {r['breakfast_rate'] * 100:.0f}% of days, {r['main_meal_coverage'] * 100:.0f}% of main meals eaten, "
           f"water {r['water_mean']:.1f} glasses/day (hydration index {comp['H'].iloc[0]:.2f}).")

    scr = r["screen_hours_mean"]
    lim = C.SCREEN_LIMIT[ag]
    screen = (f"Screen time {scr:.1f} h/day vs {lim:.0f} h guideline - "
              + ("above the guideline." if scr > lim else "within the guideline."))
    return {"sleep": sleep, "activity": act, "nutrition": nut, "screen": screen}
