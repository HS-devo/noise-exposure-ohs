"""Export pipeline metrics, CSV tables, and the interactive dashboard JSON bundle."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noise_exposure.config import (
    DASHBOARD_DATA_PATH,
    DATASET_CITATION,
    DATASET_CITATION_URL,
    DATASET_TITLE,
    METRICS_DIR,
    NIOSH_REL_THRESHOLD,
    OSHA_PEL_THRESHOLD,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COL,
)
from noise_exposure.data_pipeline import ChiSquareSummary, PipelineData
from noise_exposure.models import ModelResults


def _build_histogram_bins(vals: np.ndarray, bin_width: float = 2.5) -> list[dict[str, float | int]]:
    edges = np.arange(50.0, 120.0 + bin_width, bin_width)
    counts, bin_edges = np.histogram(vals, bins=edges)
    return [
        {
            "bin_start": round(float(bin_edges[i]), 2),
            "bin_end": round(float(bin_edges[i + 1]), 2),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]


def _build_presets(df: pd.DataFrame) -> list[dict[str, str]]:
    """Construct 4 realistic workplace presets using exact cleaned vocabulary entries."""
    preset_specs = [
        ("Airport Baggage Screener", "screener", "488119"),
        ("Metal Foundry Worker", "foundry worker", "331511"),
        ("Construction Roofer", "roofer", "238160"),
        ("Firearms Range Shooter", "shooter", "713990"),
    ]
    presets: list[dict[str, str]] = []
    for label, job_kw, naics_pref in preset_specs:
        sub = df[(df["Job Title"] == job_kw) & (df["NAICS Code"] == naics_pref)]
        if sub.empty:
            sub = df[df["Job Title"].str.contains(job_kw, na=False)]
        if not sub.empty:
            row = sub.iloc[0]
            presets.append(
                {
                    "label": label,
                    "naics_code": str(row["NAICS Code"]),
                    "job_title": str(row["Job Title"]),
                    "activity": str(row["Noise-generating activities"]),
                    "noise_type": str(row["Noise type (C/IMP/I)"]),
                }
            )
    return presets


def _round_metrics_dict(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, 6)
        elif isinstance(v, dict):
            out[k] = _round_metrics_dict(v)
        elif isinstance(v, list):
            out[k] = [round(x, 6) if isinstance(x, float) else x for x in v]
        else:
            out[k] = v
    return out


def export_all_artifacts(
    data: PipelineData,
    chi_summary: ChiSquareSummary,
    results: ModelResults,
    chart_paths: list[Path] | None = None,
    metrics_dir: Path | None = None,
    dashboard_json_path: Path | None = None,
) -> dict[str, Path]:
    """Write pipeline_summary.json, depth_sweep.csv, chi_square_results.csv, and dashboard_data.json."""
    m_dir = metrics_dir if metrics_dir is not None else (PROJECT_ROOT / METRICS_DIR)
    m_dir.mkdir(parents=True, exist_ok=True)

    d_json = dashboard_json_path if dashboard_json_path is not None else (PROJECT_ROOT / DASHBOARD_DATA_PATH)
    d_json.parent.mkdir(parents=True, exist_ok=True)

    df = data.df
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    metadata = {
        "title": DATASET_TITLE,
        "citation": DATASET_CITATION,
        "citation_url": DATASET_CITATION_URL,
        "generated_at_utc": generated_at,
        "random_state": RANDOM_STATE,
        "niosh_rel_dba": NIOSH_REL_THRESHOLD,
        "osha_pel_dba": OSHA_PEL_THRESHOLD,
    }

    pipeline_funnel = {
        "raw_company": data.raw_counts["company"],
        "raw_area": data.raw_counts["area"],
        "raw_personal": data.raw_counts["personal"],
        "dedup_company": data.dedup_counts["company"],
        "dedup_area": data.dedup_counts["area"],
        "dedup_personal": data.dedup_counts["personal"],
        "merged_rows": data.merged_rows,
        "merged_cols": data.merged_cols,
        "cleaned_rows": int(len(df)),
    }

    summary_stats = {
        **_round_metrics_dict(data.target_stats),
        "tier_counts": data.tier_counts,
        "histogram_bins": _build_histogram_bins(df[TARGET_COL].to_numpy(dtype=np.float64)),
    }

    chi_square_payload = {
        "features": [
            {
                "feature": f.feature,
                "chi2": round(f.chi2, 4),
                "p_value": float(f.p_value),
                "dof": f.dof,
                "unique_count": f.unique_count,
            }
            for f in chi_summary.features
        ],
        "collinearity_nora_vs_naics": {
            "chi2": round(float(chi_summary.collinearity_nora_vs_naics["chi2"]), 4),
            "p_value": float(chi_summary.collinearity_nora_vs_naics["p_value"]),
            "dof": int(chi_summary.collinearity_nora_vs_naics["dof"]),
        },
    }

    models_payload = {
        "baseline_depth7": _round_metrics_dict(results.baseline_depth7_metrics),
        "depth_sweep": [_round_metrics_dict(row) for row in results.depth_sweep],
        "enhanced_depth5": _round_metrics_dict(results.enhanced_depth5_metrics),
        "enhanced_depth7": _round_metrics_dict(results.enhanced_depth7_metrics),
        "regression": {
            "target_mae_benchmark": results.random_forest_metrics["target_mae_benchmark"],
            "single_tree_depth6": _round_metrics_dict(results.regression_tree_depth6_metrics),
            "random_forest": {
                **_round_metrics_dict(results.random_forest_metrics),
                "sample_predictions": results.rf_sample_predictions,
            },
        },
    }

    records = [
        {
            "nora_sector": str(row["NORA Sector"]),
            "naics_code": str(row["NAICS Code"]),
            "job_title": str(row["Job Title"]),
            "activity": str(row["Noise-generating activities"]),
            "noise_type": str(row["Noise type (C/IMP/I)"]),
            "dba": round(float(row[TARGET_COL]), 2),
            "tier": str(row["tier"]),
        }
        for _, row in df.iterrows()
    ]

    vocabularies = {
        "nora_sectors": sorted(df["NORA Sector"].unique().tolist()),
        "naics_codes": sorted(df["NAICS Code"].unique().tolist()),
        "job_titles": sorted(df["Job Title"].unique().tolist()),
        "activities": sorted(df["Noise-generating activities"].unique().tolist()),
        "noise_types": sorted(df["Noise type (C/IMP/I)"].unique().tolist()),
        "presets": _build_presets(df),
    }

    inference_bundle = {
        "encoders": {
            "baseline_label": results.baseline_encoder.to_dict(),
            "target_label": results.target_encoder.to_dict(),
        },
        "trees": {
            "baseline_depth7": results.baseline_tree_depth7.export_tree(),
            "enhanced_depth5": results.enhanced_tree_depth5.export_tree(),
            "enhanced_depth7": results.enhanced_tree_depth7.export_tree(),
            "regression_tree_depth6": results.regression_tree_depth6.export_tree(),
            "regression_forest": results.random_forest_regressor.export_forest(),
        },
    }

    dashboard_payload = {
        "metadata": metadata,
        "pipeline_funnel": pipeline_funnel,
        "summary_stats": summary_stats,
        "chi_square": chi_square_payload,
        "records": records,
        "vocabularies": vocabularies,
        "models": models_payload,
        "inference_bundle": inference_bundle,
    }

    with d_json.open("w", encoding="utf-8") as fh:
        json.dump(dashboard_payload, fh, separators=(",", ":"), ensure_ascii=False)

    # Compact summary JSON for documentation & verification tests (no raw rows or tree trees)
    summary_models = {
        "train_size": results.train_size,
        "test_size": results.test_size,
        "baseline_depth7": {
            k: v for k, v in models_payload["baseline_depth7"].items() if k != "roc_curve"
        },
        "enhanced_depth5": {
            k: v for k, v in models_payload["enhanced_depth5"].items() if k != "roc_curve"
        },
        "enhanced_depth7": {
            k: v for k, v in models_payload["enhanced_depth7"].items() if k != "roc_curve"
        },
        "depth_sweep": models_payload["depth_sweep"],
        "regression": {
            "target_mae_benchmark": models_payload["regression"]["target_mae_benchmark"],
            "single_tree_depth6": models_payload["regression"]["single_tree_depth6"],
            "random_forest": {
                k: v
                for k, v in models_payload["regression"]["random_forest"].items()
                if k != "sample_predictions"
            },
        },
    }

    pipeline_summary = {
        "metadata": metadata,
        "pipeline_funnel": pipeline_funnel,
        "summary_stats": {k: v for k, v in summary_stats.items() if k != "histogram_bins"},
        "area_summary": _round_metrics_dict(data.area_summary),
        "chi_square": chi_square_payload,
        "models": summary_models,
        "feature_importances": results.feature_importances,
        "charts": [p.name for p in (chart_paths or [])],
    }

    summary_json_path = m_dir / "pipeline_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as fh:
        json.dump(pipeline_summary, fh, indent=2, ensure_ascii=False)

    depth_csv_path = m_dir / "depth_sweep.csv"
    pd.DataFrame(models_payload["depth_sweep"]).to_csv(depth_csv_path, index=False)

    chi_csv_path = m_dir / "chi_square_results.csv"
    pd.DataFrame(chi_square_payload["features"]).to_csv(chi_csv_path, index=False)

    return {
        "dashboard_data_json": d_json,
        "pipeline_summary_json": summary_json_path,
        "depth_sweep_csv": depth_csv_path,
        "chi_square_csv": chi_csv_path,
    }
