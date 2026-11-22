"""Command-line run of the full KID-WELL methodology. Usage: python run_pipeline.py [csv]"""
import sys
import pandas as pd
from kidwell.pipeline import run_experiment

if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "data/KIDWELL_Synthetic_100.csv"
    R = run_experiment(csv, "artifacts")
    pd.set_option("display.width", 160)
    print("\n=== Held-out TEST (labels = simulated expert stand-in) ===\n", R["test_summary"])
    print("\n=== 5-fold child-level CV ===\n", R["cv_summary"])
    print("\n=== Subgroup check (RF, out-of-fold) ===\n", R["fairness"])
    s = R["scored"]
    print("\n=== Cohort wellness ===\n", s[["S_sleep", "S_activity", "S_nutrition", "W"]].describe().round(1))
    print(s["band_label"].value_counts())
    print(f"\nSHAP stability (Spearman under 2% noise): {R['shap_stability']:.3f}")
    print(f"Weight sensitivity: median rho={R['sensitivity'].spearman_rho.median():.3f}, "
          f"mean band change={R['sensitivity'].band_change_rate.mean()*100:.1f}%")
