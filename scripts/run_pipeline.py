"""Single-command CLI entrypoint for the NIOSH Noise Exposure automated pipeline."""

from __future__ import annotations

from pathlib import Path
import sys


def _bootstrap_src() -> None:
    root = Path(__file__).resolve().parents[1]
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def main() -> int:
    _bootstrap_src()

    from noise_exposure.charts import generate_all_charts
    from noise_exposure.data_pipeline import load_and_clean, run_chi_square_analysis
    from noise_exposure.export_dashboard import export_all_artifacts
    from noise_exposure.models import run_all_models

    print("=" * 72)
    print("NIOSH HHE Noise Exposure Analytics & Predictive Modeling Pipeline")
    print("=" * 72)

    data = load_and_clean()
    print(
        f"[1/4] Ingested & cleaned dataset: "
        f"{data.raw_counts['company']}->{data.dedup_counts['company']} companies, "
        f"{data.raw_counts['personal']}->{data.dedup_counts['personal']} personal rows -> "
        f"{len(data.df)} analytical rows"
    )

    chi_summary = run_chi_square_analysis(data.df)
    top_feat = chi_summary.features[0]
    print(
        f"[2/4] Chi-Square feature selection complete: "
        f"top='{top_feat.feature}' (chi2={top_feat.chi2:.2f}), "
        f"NORA vs NAICS collinearity chi2={chi_summary.collinearity_nora_vs_naics['chi2']:.2f}"
    )

    results = run_all_models(data)
    b7 = results.baseline_depth7_metrics
    e5 = results.enhanced_depth5_metrics
    e7 = results.enhanced_depth7_metrics
    rf = results.random_forest_metrics
    print(
        f"[3/4] Modeling complete (train={results.train_size}, test={results.test_size}):\n"
        f"      Baseline LE (D7) : Test Acc={b7['test_acc']:.2%}, "
        f"Recall(Not Safe)={b7['recall_not_safe']:.2%}, AUC={b7['roc_auc']:.4f}\n"
        f"      Enhanced TE (D5) : Test Acc={e5['test_acc']:.2%}, "
        f"Recall(Not Safe)={e5['recall_not_safe']:.2%}, AUC={e5['roc_auc']:.4f}\n"
        f"      Enhanced TE (D7) : Test Acc={e7['test_acc']:.2%}, "
        f"Recall(Not Safe)={e7['recall_not_safe']:.2%}, AUC={e7['roc_auc']:.4f}\n"
        f"      RF Regressor     : MAE={rf['mae']:.2f} dBA (benchmark <= {rf['target_mae_benchmark']:.1f}), "
        f"RMSE={rf['rmse']:.2f} dBA, R2={rf['r2']:.4f}"
    )

    chart_paths = generate_all_charts(data, chi_summary, results)
    exported = export_all_artifacts(data, chi_summary, results, chart_paths=chart_paths)
    print(f"[4/4] Generated {len(chart_paths)} 300-DPI charts and {len(exported)} metric/dashboard exports.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
