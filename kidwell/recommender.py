"""
Stage 3 - Hybrid recommendation: candidate generation -> model ranking -> rule validation
(Sec. V-F, V-N; Appendix A pseudocode).

Expert relevance labels
-----------------------
The paper requires expert-reviewed relevance labels to train the Random Forest. None exist
yet, so `simulated_expert_labels()` produces a clearly-marked STAND-IN: a simulated reviewer
who (a) starts from the knowledge-base pattern, (b) prioritises the child's weakest domain,
(c) is more cautious with maintenance advice when another domain is weak, and (d) disagrees
randomly ~10% of the time. Replace this function with real expert labels before reporting
results as evidence (Sec. VI-E).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .knowledge_base import KB, KB_BY_ID, CANDIDATE_IDS

CHILD_FEATURES = [
    "age", "sleep_weekday_mean", "sleep_weekend_mean", "sleep_sd", "bedtime_sd", "social_jetlag_h",
    "wakings_per_week", "sleep_quality_mean", "screen_hours_mean", "qualifying_days_per_week",
    "activity_minutes_mean", "mvpa_minutes_mean", "breakfast_rate", "main_meal_coverage",
    "snack_rate", "water_mean", "S_sleep", "S_activity", "S_nutrition",
]
PAIR_FEATURES = CHILD_FEATURES + ["rule_severity"] + [f"cand_{c}" for c in CANDIDATE_IDS]

FEATURE_TEXT = {  # plain-language names + units for explanations
    "age": ("age", "years"), "sleep_weekday_mean": ("school-night sleep", "h"),
    "sleep_weekend_mean": ("weekend sleep", "h"), "sleep_sd": ("night-to-night sleep variation", "h"),
    "bedtime_sd": ("bedtime variation", "h"), "social_jetlag_h": ("weekend vs school-night sleep difference", "h"),
    "wakings_per_week": ("night wakings", "per week"), "sleep_quality_mean": ("self-rated sleep quality", "/5"),
    "screen_hours_mean": ("daily screen time", "h"), "qualifying_days_per_week": ("days with 30+ min activity", "per week"),
    "activity_minutes_mean": ("average activity", "min/day"), "mvpa_minutes_mean": ("moderate-to-vigorous activity", "min/day"),
    "breakfast_rate": ("days with breakfast", "share"), "main_meal_coverage": ("main meals eaten", "share"),
    "snack_rate": ("days with evening snack", "share"), "water_mean": ("water intake", "glasses/day"),
    "S_sleep": ("sleep score", "/100"), "S_activity": ("activity score", "/100"),
    "S_nutrition": ("nutrition score", "/100"), "rule_severity": ("match with the guideline pattern", "0-1"),
}


def age_ok(c, r) -> bool:
    return c.min_age <= r["age"] <= c.max_age


# --------------------------------------------------------------------------- labels (stand-in)
def simulated_expert_labels(scored: pd.DataFrame, noise: float = 0.10, seed: int = C.GLOBAL_SEED) -> pd.DataFrame:
    rows = []
    for _, r in scored.iterrows():
        rng = np.random.default_rng(seed + int("".join(ch for ch in r["child_id"] if ch.isdigit()) or 0))
        dom = {"sleep": r["S_sleep"], "activity": r["S_activity"], "nutrition": r["S_nutrition"],
               "general": 100 - 20 * min(r["screen_hours_mean"], 5)}
        weakest = min(dom, key=dom.get)
        for c in KB:
            if not age_ok(c, r):
                continue
            sev = c.relevance(r)
            z = 4.0 * sev - 2.2
            z += 1.2 if c.domain == weakest and not c.target.endswith("maintain") else 0.0
            z += 0.8 * (1 - dom[c.domain] / 100) if c.domain != "general" else 0.0
            if c.target.endswith("maintain") and min(dom.values()) < C.TAU_L:
                z -= 1.5                                    # expert: fix the weak area first
            if c.cid == "A5" and r["S_activity"] < C.TAU_L and r["screen_hours_mean"] > 2.5:
                z += 1.0                                    # expert interaction judgement
            p = 1 / (1 + np.exp(-z))
            y = int(rng.random() < p)
            if rng.random() < noise:
                y = 1 - y                                   # reviewer disagreement
            rows.append({"child_id": r["child_id"], "cid": c.cid, "relevant": y, "expert_p": round(p, 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- pair design matrix
def build_pairs(scored: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (child, age-eligible candidate) = candidate generation step."""
    rows = []
    for _, r in scored.iterrows():
        for c in KB:
            if not age_ok(c, r):
                continue
            d = {k: r[k] for k in CHILD_FEATURES}
            d.update({"child_id": r["child_id"], "cid": c.cid, "domain": c.domain,
                      "rule_severity": c.relevance(r)})
            for cc in CANDIDATE_IDS:
                d[f"cand_{cc}"] = int(cc == c.cid)
            rows.append(d)
    P = pd.DataFrame(rows)
    if labels is not None:
        P = P.merge(labels[["child_id", "cid", "relevant"]], on=["child_id", "cid"], how="left")
    return P


# --------------------------------------------------------------------------- rule layer
def rule_filter(r: pd.Series, ranked: list[tuple[str, float]], k: int = C.TOP_K,
                already_shown: set[str] | None = None, max_per_domain: int = 2):
    """Lines 22-31 of Appendix A. Returns (final_ids, decision_log)."""
    already_shown = already_shown or set()
    final, log, targets, per_dom = [], [], set(), {}
    improved_domains = set()
    for rank, (cid, score) in enumerate(ranked, 1):
        c = KB_BY_ID[cid]
        sev = c.relevance(r)
        entry = {"rank_before_rules": rank, "id": cid, "domain": c.domain, "model_score": round(float(score), 3),
                 "rule_severity": round(sev, 3)}
        if len(final) >= k:
            entry["decision"], entry["reason"] = "not shown", f"top-{k} list already full"
        elif not age_ok(c, r):
            entry["decision"], entry["reason"] = "excluded", f"age rule: valid for {c.min_age}-{c.max_age} y"
        elif not c.safe(r):
            entry["decision"], entry["reason"] = "excluded", "safety rule"
        elif sev <= 0:
            entry["decision"], entry["reason"] = "excluded", "relevance rule: pattern not present in this child's data"
        elif cid in already_shown or c.target in targets:
            entry["decision"], entry["reason"] = "excluded", "repetition rule"
        elif c.target.endswith("maintain") and c.domain in improved_domains:
            entry["decision"], entry["reason"] = "excluded", "conflict rule: improvement advice already given for this domain"
        elif per_dom.get(c.domain, 0) >= max_per_domain:
            entry["decision"], entry["reason"] = "excluded", f"diversity rule: max {max_per_domain} per domain"
        else:
            entry["decision"], entry["reason"] = "included", "passed age, safety, relevance, repetition and diversity checks"
            final.append(cid)
            targets.add(c.target)
            per_dom[c.domain] = per_dom.get(c.domain, 0) + 1
            if not c.target.endswith("maintain"):
                improved_domains.add(c.domain)
        log.append(entry)
    return final, pd.DataFrame(log)


def rule_compliance(r: pd.Series, final_ids: list[str]) -> bool:
    return all(age_ok(KB_BY_ID[c], r) and KB_BY_ID[c].safe(r) for c in final_ids)


# --------------------------------------------------------------------------- ranking metrics
def ranking_metrics(final_ids: list[str], relevant: set[str], k: int = C.TOP_K) -> dict:
    hits = [1 if c in relevant else 0 for c in final_ids[:k]]
    p = sum(hits) / k
    rec = sum(hits) / len(relevant) if relevant else np.nan
    mrr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    ndcg = dcg / idcg if idcg > 0 else np.nan
    return {"P@k": p, "R@k": rec, "MRR": mrr, "nDCG@k": ndcg}
