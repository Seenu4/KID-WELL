# KID-WELL — working implementation of the methodology

Research prototype of *KID-WELL: An AI-Driven Personalized Wellness Recommendation Framework for
School-Aged Children*. Synthetic data only — not a clinical tool.

## Run

```bash
pip install -r requirements.txt
python run_pipeline.py          # full methodology in the terminal + writes artifacts/
streamlit run app.py            # dashboard at http://localhost:8501
```
The first launch of the app runs the pipeline (~50 s) and caches it in `artifacts/results.pkl`.

## What the code does (paper section → file)

| Stage | Paper | File |
|---|---|---|
| Load, checksum, audit (duplicates, invalid labels, ambiguous answers, contradictions), preprocessing log | IV-C, V-A | `kidwell/data_audit.py` |
| Child-level 80/10/10 split (stratified by age group); imputation from TRAIN only | V-A, V-J | `kidwell/pipeline.py` |
| 28-day synthetic daily log per child, seeded from that child's survey answers ("day one" = 2026-10-05) | requested extension | `kidwell/timeseries.py` |
| Feature engineering (school-night sleep, bedtime SD, social jet-lag, qualifying active days, MVPA, meals, water, screen) | V-I | `timeseries.aggregate_features` |
| Eq. 1/9 min-max, Eq. 10 reversal, Eq. 2 sleep, Eq. 3 activity, Eq. 4 nutrition, Eq. 5/12 W, Eq. 6 bands, weight sensitivity | V-B…L | `kidwell/scoring.py` |
| Knowledge base (17 candidates: domain, ages, target, evidence, caution, relevance rule) | V-N | `kidwell/knowledge_base.py` |
| Candidate generation → RF ranking → rule layer (age, safety, relevance, repetition, conflict, diversity) with decision log | V-F, V-N, App. A | `kidwell/recommender.py` |
| SHAP (Eq. 8) + plain-language reasons, stability check | V-G, V-P | `kidwell/explain.py` |
| Baselines (GB, LR, DT, rule-only, non-personalised), P@k, R@k, MRR, nDCG@k, accuracy/precision/recall/macro-F1, 5-fold CV, subgroup check | V-S, V-T | `pipeline.run_experiment` |

## Honest caveats (keep these in the paper)
1. **Labels are simulated.** No expert-reviewed relevance labels exist, so `simulated_expert_labels()`
   stands in (KB pattern + weakest-domain priority + 10 % reviewer noise). Metrics demonstrate the
   evaluation code only. Swap in real labels before reporting results.
2. **Field substitutions.** The DataPort file has no fruit/veg or sweetened-drink fields; nutrition uses
   main-meal coverage (F), breakfast consistency (B) and hydration (H). Screen time feeds rules, not W.
3. **Energy** is a MET-minute index, never calories (Sec. V-M).
4. **Eq. 3 is strict:** only days with ≥30 min activity count, so children reporting 1–15 or 16–30 minute
   sessions score near 0 on activity. That follows the paper's definition; relax `QUALIFYING_MINUTES`
   in `config.py` if the team decides otherwise.
5. Test set = 10 children; read the 5-fold CV numbers alongside it.

## Outputs (`artifacts/`)
`scored_children.csv`, `synthetic_daily_logs_28d.csv`, `recommendations.csv`, `preprocessing_log.csv`,
`test_metrics.csv`, `fairness_subgroups.csv`, `feature_importance.csv`, `run_config.json` (checksum, seed,
params, split sizes).
