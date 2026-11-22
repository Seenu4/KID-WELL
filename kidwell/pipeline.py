"""
End-to-end KID-WELL pipeline (Fig. 2 / Appendix A) and the evaluation protocol (Sec. V-S).

    raw CSV -> audit/clean -> child-level split -> impute (train stats)
            -> 28-day synthetic daily logs -> feature engineering
            -> domain scores + W + band (bounds fitted on train)
            -> candidate generation -> RF ranking -> rule layer -> SHAP reasons
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .data_audit import audit, clean, load_raw, profile_table, sha256
from .explain import RFExplainer, domain_reasons, plain_reason
from .knowledge_base import KB_BY_ID
from .recommender import (PAIR_FEATURES, build_pairs, ranking_metrics, rule_compliance,
                          rule_filter, simulated_expert_labels)
from .scoring import WellnessScorer, weight_sensitivity
from .timeseries import aggregate_features, generate_cohort

GEN_NUMERIC = ["sleep_weekday_base", "sleep_weekend_base", "wakings_per_week_base", "sleep_quality_base",
               "screen_base", "active_days_base", "water_base"]
MODEL_NAMES = {"rf": "Random Forest + rules (KID-WELL)", "gb": "Gradient boosting + rules",
               "lr": "Logistic regression + rules", "dt": "Decision tree + rules",
               "rule": "Rule-only baseline", "pop": "Non-personalised baseline"}


def make_model(name: str, rf_params: dict | None = None):
    seed = C.GLOBAL_SEED % (2**31)
    if name == "rf":
        p = {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "class_weight": "balanced"} | (rf_params or {})
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **p)
    if name == "gb":
        return GradientBoostingClassifier(random_state=seed, n_estimators=200, max_depth=3, learning_rate=0.05)
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "dt":
        return DecisionTreeClassifier(random_state=seed, max_depth=5, min_samples_leaf=5, class_weight="balanced")
    raise ValueError(name)


class KidWellPipeline:
    def __init__(self, rf_params: dict | None = None, models=("rf", "gb", "lr", "dt")):
        self.rf_params = rf_params or {}
        self.model_names = models

    # ------------------------------------------------------------------ preprocessing
    def _impute(self, base: pd.DataFrame) -> pd.DataFrame:
        b = base.copy()
        for c in GEN_NUMERIC:
            b[c] = b[c].fillna(self.impute_[c])
        b["imputed_active_days"] = base["active_days_base"].isna()
        return b

    def features(self, base: pd.DataFrame, start: str | None = None):
        b = self._impute(base)
        log = generate_cohort(b, start)
        feats = aggregate_features(log)
        keep = ["child_id", "age", "age_group", "imputed_active_days"] + C.AUDIT_ONLY
        feats = b[keep].merge(feats, on="child_id")
        return log, feats

    def score(self, base: pd.DataFrame, start: str | None = None):
        log, feats = self.features(base, start)
        return log, self.scorer.transform(feats)

    # ------------------------------------------------------------------ fit (TRAIN only)
    def fit(self, base_train: pd.DataFrame):
        self.impute_ = {c: float(base_train[c].median()) for c in GEN_NUMERIC}       # Sec. V-J
        _, feats = self.features(base_train)
        self.scorer = WellnessScorer().fit(feats)                                    # bounds from train
        scored = self.scorer.transform(feats)
        self.labels_train_ = simulated_expert_labels(scored)
        P = build_pairs(scored, self.labels_train_)
        X, y = P[PAIR_FEATURES], P["relevant"]
        self.models = {}
        for n in self.model_names:
            m = make_model(n, self.rf_params)
            m.fit(X, y)
            self.models[n] = m
        self.popularity_ = P.groupby("cid")["relevant"].mean().to_dict()
        self.explainer = RFExplainer(self.models["rf"], X) if "rf" in self.models else None
        self.train_pairs_ = P
        return self

    # ------------------------------------------------------------------ ranking
    def candidate_scores(self, P: pd.DataFrame, method: str) -> np.ndarray:
        if method == "rule":
            return P["rule_severity"].values
        if method == "pop":
            return P["cid"].map(self.popularity_).fillna(0).values
        return self.models[method].predict_proba(P[PAIR_FEATURES])[:, 1]

    def recommend(self, scored: pd.DataFrame, method: str = "rf", k: int = C.TOP_K, explain: bool = False):
        """Returns {child_id: {"final": [...], "log": DataFrame, "explanations": {...}}}."""
        P = build_pairs(scored)
        P["score"] = self.candidate_scores(P, method)
        phis = None
        if explain and method == "rf" and self.explainer is not None:
            phis = self.explainer.contributions(P[PAIR_FEATURES])
        out = {}
        for cid_child, grp in P.groupby("child_id", sort=False):
            r = scored.set_index("child_id").loc[cid_child]
            r = r.copy(); r["child_id"] = cid_child
            ranked = sorted(zip(grp["cid"], grp["score"]), key=lambda t: -t[1])
            final, dlog = rule_filter(r, ranked, k=k)
            res = {"final": final, "log": dlog}
            if phis is not None:
                res["explanations"] = {}
                for idx, row in grp.iterrows():
                    if row["cid"] in final:
                        res["explanations"][row["cid"]] = {
                            "reasons": plain_reason(phis.loc[idx], row),
                            "phi": phis.loc[idx][[c for c in PAIR_FEATURES if not c.startswith("cand_")]],
                        }
            out[cid_child] = res
        return out

    # ------------------------------------------------------------------ new child (UI form)
    def assess_new(self, raw_row: dict, start: str | None = None):
        raw = pd.DataFrame([raw_row])
        base, log = clean(raw)
        daily, scored = self.score(base, start)
        rec = self.recommend(scored, "rf", explain=True)[base["child_id"].iloc[0]]
        return base, daily, scored, rec, log


# =========================================================================== evaluation
def _eval_children(pipe: KidWellPipeline, scored: pd.DataFrame, labels: pd.DataFrame, methods) -> pd.DataFrame:
    rel = labels[labels["relevant"] == 1].groupby("child_id")["cid"].apply(set).to_dict()
    rows = []
    for m in methods:
        recs = pipe.recommend(scored, m)
        for cid_child, res in recs.items():
            r = scored.set_index("child_id").loc[cid_child]
            met = ranking_metrics(res["final"], rel.get(cid_child, set()))
            met.update({"method": m, "child_id": cid_child, "n_shown": len(res["final"]),
                        "rule_compliant": rule_compliance(r, res["final"])})
            rows.append(met)
    return pd.DataFrame(rows)


def _pair_classification(pipe, scored, labels, method="rf"):
    P = build_pairs(scored, labels)
    proba = pipe.candidate_scores(P, method)
    yhat = (proba >= 0.5).astype(int)
    y = P["relevant"].values
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "macro_F1": f1_score(y, yhat, average="macro"),
            "confusion": confusion_matrix(y, yhat, labels=[0, 1]).tolist(), "n_pairs": int(len(y))}


def split_children(base: pd.DataFrame, seed: int = C.GLOBAL_SEED):
    ids = np.asarray(base["child_id"], dtype=object)
    strat = np.asarray(base["age_group"], dtype=object)
    tr, rest, _, s_rest = train_test_split(ids, strat, test_size=0.2, random_state=seed % 2**31, stratify=strat)
    va, te = train_test_split(rest, test_size=0.5, random_state=seed % 2**31, stratify=s_rest)
    return list(tr), list(va), list(te)


def run_experiment(csv_path: str | Path, out_dir: str | Path = "artifacts", verbose: bool = True) -> dict:
    t0 = time.time()
    say = print if verbose else (lambda *a, **k: None)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 1. data audit + cleaning ----------------------------------------------------------
    raw = load_raw(csv_path)
    rep = audit(raw)
    rep["sha256"] = sha256(csv_path)
    base, prep_log = clean(raw)
    say(f"[1] audited {rep['n_rows']} rows, {len(prep_log)} preprocessing-log entries")

    # 2. child-level split ----------------------------------------------------------------
    tr, va, te = split_children(base)
    part = {c: "train" for c in tr} | {c: "validation" for c in va} | {c: "test" for c in te}
    B = base.set_index("child_id")
    b_tr, b_va, b_te = (B.loc[x].reset_index() for x in (tr, va, te))
    say(f"[2] split children train/val/test = {len(tr)}/{len(va)}/{len(te)}")

    # 3. hyper-parameter tuning on VALIDATION (test untouched) -----------------------------
    grid = [{"max_depth": d, "min_samples_leaf": l} for d in (4, 8, None) for l in (1, 3, 6)]
    tune = []
    for g in grid:
        p = KidWellPipeline(rf_params=g, models=("rf",)).fit(b_tr)
        _, s_va = p.score(b_va)
        l_va = simulated_expert_labels(s_va)
        m = _eval_children(p, s_va, l_va, ["rf"])
        tune.append(g | {"val_nDCG@k": m["nDCG@k"].mean(), "val_P@k": m["P@k"].mean()})
    tune = pd.DataFrame(tune)
    best = tune.sort_values(["val_nDCG@k", "val_P@k"], ascending=False).iloc[0]
    best_params = {"max_depth": None if pd.isna(best["max_depth"]) else int(best["max_depth"]),
                   "min_samples_leaf": int(best["min_samples_leaf"])}
    say(f"[3] tuned RF on validation -> {best_params}")

    # 4. frozen pipeline, fitted on TRAIN, test set used ONCE -----------------------------
    pipe = KidWellPipeline(rf_params=best_params).fit(b_tr)
    _, s_te = pipe.score(b_te)
    l_te = simulated_expert_labels(s_te)
    methods = ["rf", "gb", "lr", "dt", "rule", "pop"]
    test_child = _eval_children(pipe, s_te, l_te, methods)
    test_summary = test_child.groupby("method")[["P@k", "R@k", "MRR", "nDCG@k"]].mean()
    test_summary["rule_compliance_%"] = test_child.groupby("method")["rule_compliant"].mean() * 100
    test_summary = test_summary.loc[methods].rename(index=MODEL_NAMES).round(3)
    pair_cls = {MODEL_NAMES[m]: _pair_classification(pipe, s_te, l_te, m) for m in ["rf", "gb", "lr", "dt"]}
    say("[4] held-out test evaluation done")

    # 5. 5-fold child-level CV (all preprocessing inside folds) -> OOF for fairness -------
    kf = KFold(5, shuffle=True, random_state=7)
    oof = []
    ids = np.asarray(base["child_id"], dtype=object)
    for f, (i_tr, i_te) in enumerate(kf.split(ids)):
        p = KidWellPipeline(rf_params=best_params, models=("rf",)).fit(B.loc[ids[i_tr]].reset_index())
        _, s = p.score(B.loc[ids[i_te]].reset_index())
        m = _eval_children(p, s, simulated_expert_labels(s), ["rf", "rule", "pop"])
        m["fold"] = f
        oof.append(m.merge(s[["child_id", "gender", "age_group", "residential_area"]], on="child_id"))
    oof = pd.concat(oof, ignore_index=True)
    cv_summary = oof.groupby(["method", "fold"])[["P@k", "nDCG@k", "MRR"]].mean().groupby("method").agg(["mean", "std"])
    cv_summary = cv_summary.rename(index=MODEL_NAMES).round(3)
    fair = []
    for col in ["gender", "age_group", "residential_area"]:
        g = oof[oof.method == "rf"].groupby(col).agg(n=("child_id", "count"), P_at_k=("P@k", "mean"),
                                                    nDCG=("nDCG@k", "mean"), MRR=("MRR", "mean"))
        g.loc[g["n"] < 5, ["P_at_k", "nDCG", "MRR"]] = np.nan          # suppress tiny groups
        g = g.reset_index().rename(columns={col: "group"}); g.insert(0, "attribute", col)
        fair.append(g)
    fairness = pd.concat(fair, ignore_index=True).round(3)
    say("[5] 5-fold CV + subgroup checks done")

    # 6. score the whole cohort with the frozen train-fitted pipeline (dashboard) ---------
    daily, scored = pipe.score(base)
    scored["partition"] = scored["child_id"].map(part)
    recs = pipe.recommend(scored, "rf", explain=True)
    labels_all = simulated_expert_labels(scored)
    sens = weight_sensitivity(scored)

    # feature importance (global): impurity + mean |SHAP| on test pairs
    rf = pipe.models["rf"]
    imp = pd.DataFrame({"feature": PAIR_FEATURES, "impurity_importance": rf.feature_importances_})
    P_te = build_pairs(s_te)
    phi = pipe.explainer.contributions(P_te[PAIR_FEATURES])
    imp["mean_abs_SHAP"] = imp["feature"].map(phi.abs().mean())
    imp = imp.sort_values("mean_abs_SHAP", ascending=False).reset_index(drop=True)

    # explanation stability: SHAP rank correlation under small input perturbations
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    Xp = P_te[PAIR_FEATURES].copy()
    num = [c for c in PAIR_FEATURES if not c.startswith("cand_") and c != "age"]
    Xp[num] = Xp[num] * (1 + rng.normal(0, 0.02, size=Xp[num].shape))
    phi_p = pipe.explainer.contributions(Xp)
    stab = np.nanmean([spearmanr(phi.iloc[i][num], phi_p.iloc[i][num]).statistic for i in range(len(phi))])

    results = {
        "audit": rep, "prep_log": pd.DataFrame(prep_log), "profile": profile_table(base),
        "base": base, "daily": daily, "scored": scored, "recs": recs, "labels_all": labels_all,
        "partition": part, "tuning": tune, "best_params": best_params,
        "test_summary": test_summary, "test_child": test_child, "pair_cls": pair_cls,
        "cv_summary": cv_summary, "oof": oof, "fairness": fairness, "sensitivity": sens,
        "importance": imp, "shap_stability": float(stab), "pipe": pipe, "runtime_s": time.time() - t0,
    }
    # ----- persist versioned artefacts (Sec. V-R)
    scored.to_csv(out_dir / "scored_children.csv", index=False)
    daily.to_csv(out_dir / "synthetic_daily_logs_28d.csv", index=False)
    pd.DataFrame(prep_log).to_csv(out_dir / "preprocessing_log.csv", index=False)
    test_summary.to_csv(out_dir / "test_metrics.csv")
    fairness.to_csv(out_dir / "fairness_subgroups.csv", index=False)
    imp.to_csv(out_dir / "feature_importance.csv", index=False)
    rec_rows = [{"child_id": c, "rank": i + 1, "id": cid, "domain": KB_BY_ID[cid].domain,
                 "recommendation": KB_BY_ID[cid].text,
                 "reason": "; ".join(v.get("explanations", {}).get(cid, {}).get("reasons", []))}
                for c, v in recs.items() for i, cid in enumerate(v["final"])]
    pd.DataFrame(rec_rows).to_csv(out_dir / "recommendations.csv", index=False)
    meta = {"dataset_sha256": rep["sha256"], "seed": C.GLOBAL_SEED, "best_rf_params": best_params,
            "split_sizes": [len(tr), len(va), len(te)], "n_days_per_child": C.N_DAYS,
            "tau_L": C.TAU_L, "tau_H": C.TAU_H, "labels": "SIMULATED expert stand-in (not real expert labels)"}
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2))
    with open(out_dir / "results.pkl", "wb") as fh:
        pickle.dump(results, fh)
    say(f"[6] artefacts written to {out_dir.resolve()}  ({results['runtime_s']:.1f}s)")
    return results
