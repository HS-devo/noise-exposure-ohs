"""Acceptance & regression tests for the automated data pipeline and CLI workflow."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from noise_exposure.config import (
    CHARTS_DIR,
    DASHBOARD_DATA_PATH,
    METRICS_DIR,
    PROJECT_ROOT,
)
from noise_exposure.data_pipeline import (
    load_and_clean,
    run_chi_square_analysis,
    stratified_split,
)

EXPECTED_CHARTS = [
    "01_noise_distribution_compliance.png",
    "02_sector_and_noise_type_risk.png",
    "03_chi_square_feature_importance.png",
    "04_depth_sweep_bias_variance.png",
    "05_roc_and_confusion_comparison.png",
    "06_regression_predicted_vs_actual.png",
]


@pytest.fixture(scope="module")
def pipeline_data():
    return load_and_clean()


def test_load_and_clean_exact_counts(pipeline_data):
    """Verify exact MSc ingestion, deduplication, merge, cleaning, and target counts."""
    assert pipeline_data.raw_counts == {"company": 150, "area": 1117, "personal": 1584}
    assert pipeline_data.dedup_counts == {"company": 77, "area": 1111, "personal": 1572}
    assert pipeline_data.merged_rows == 1587
    assert pipeline_data.merged_cols == 31

    df = pipeline_data.df
    assert len(df) == 1479

    stats = pipeline_data.target_stats
    assert stats["count"] == 1479
    assert stats["safe_count"] == 543
    assert stats["not_safe_count"] == 936
    assert stats["outlier_count"] == 53
    assert stats["mean"] == pytest.approx(88.1244, abs=1e-3)
    assert stats["std"] == pytest.approx(10.0177, abs=1e-3)
    assert stats["min"] == pytest.approx(51.80, abs=1e-2)
    assert stats["q1"] == pytest.approx(82.4871, abs=1e-3)
    assert stats["median"] == pytest.approx(87.70, abs=1e-2)
    assert stats["q3"] == pytest.approx(94.70, abs=1e-2)
    assert stats["max"] == pytest.approx(116.70, abs=1e-2)
    assert stats["skew"] == pytest.approx(-0.2066, abs=1e-3)

    assert pipeline_data.tier_counts == {"safe": 543, "warning": 333, "danger": 603}
    assert sum(pipeline_data.tier_counts.values()) == 1479

    # NAICS normalized as clean string without trailing '.0'
    assert df["NAICS Code"].map(lambda v: isinstance(v, str) and not v.endswith(".0")).all()
    assert "488119" in set(df["NAICS Code"])

    # Job Title normalized lowercase alphabetic + spaces
    assert "screener" in set(df["Job Title"])
    assert df["Job Title"].str.match(r"^[a-z\s]+$").all()


def test_run_chi_square_analysis(pipeline_data):
    """Verify Chi-Square feature ranking and NORA vs NAICS collinearity evidence."""
    chi = run_chi_square_analysis(pipeline_data.df)
    by_feat = {item.feature: item for item in chi.features}

    expected = {
        "Job Title": (1053.3506, 198, 199),
        "Noise-generating activities": (952.0908, 96, 97),
        "NAICS Code": (835.1601, 36, 37),
        "NORA Sector": (479.4543, 7, 8),
        "Noise type (C/IMP/I)": (84.2768, 4, 5),
    }
    assert [f.feature for f in chi.features] == list(expected.keys())

    for feat, (exp_chi2, exp_dof, exp_unique) in expected.items():
        res = by_feat[feat]
        assert res.chi2 == pytest.approx(exp_chi2, abs=0.05)
        assert res.dof == exp_dof
        assert res.unique_count == exp_unique
        assert res.p_value < 1e-10

    col = chi.collinearity_nora_vs_naics
    assert col["chi2"] > 9900.0
    assert col["chi2"] == pytest.approx(9964.9547, abs=0.1)
    assert col["dof"] == 252
    assert col["p_value"] < 1e-100


def test_stratified_split_deterministic_and_balanced(pipeline_data):
    """Verify 70/30 stratified split sizes, stratification fidelity, and determinism."""
    df = pipeline_data.df
    train_idx_1, test_idx_1 = stratified_split(df, test_size=0.30, random_state=42)
    train_idx_2, test_idx_2 = stratified_split(df, test_size=0.30, random_state=42)

    assert len(train_idx_1) == 1035
    assert len(test_idx_1) == 444
    assert len(set(train_idx_1).intersection(set(test_idx_1))) == 0
    assert set(train_idx_1).union(set(test_idx_1)) == set(df.index)

    assert list(train_idx_1) == list(train_idx_2)
    assert list(test_idx_1) == list(test_idx_2)

    overall_ns_rate = float(np.mean(df["y_binary"] == "Not Safe"))
    train_ns_rate = float(np.mean(df.loc[train_idx_1, "y_binary"] == "Not Safe"))
    test_ns_rate = float(np.mean(df.loc[test_idx_1, "y_binary"] == "Not Safe"))
    assert train_ns_rate == pytest.approx(overall_ns_rate, abs=0.005)
    assert test_ns_rate == pytest.approx(overall_ns_rate, abs=0.005)


def test_run_pipeline_end_to_end_clean_subprocess():
    """Verify clean execution of scripts/run_pipeline.py regenerates all artifacts."""
    metrics_dir = PROJECT_ROOT / METRICS_DIR
    charts_dir = PROJECT_ROOT / CHARTS_DIR
    dashboard_json = PROJECT_ROOT / DASHBOARD_DATA_PATH

    expected_files = [
        metrics_dir / "pipeline_summary.json",
        metrics_dir / "depth_sweep.csv",
        metrics_dir / "chi_square_results.csv",
        dashboard_json,
        *[charts_dir / name for name in EXPECTED_CHARTS],
    ]

    for path in expected_files:
        if path.exists():
            path.unlink()

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"Pipeline failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    for path in expected_files:
        assert path.exists(), f"Missing regenerated artifact: {path}"
        assert path.stat().st_size > 0, f"Empty regenerated artifact: {path}"

    # Verify all 6 charts are valid non-trivial PNGs
    for name in EXPECTED_CHARTS:
        png_path = charts_dir / name
        header = png_path.read_bytes()[:8]
        assert header == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {png_path}"
        assert png_path.stat().st_size > 10_000, f"Suspiciously small PNG {png_path}"

    summary = json.loads((metrics_dir / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert summary["pipeline_funnel"]["cleaned_rows"] == 1479
    assert summary["models"]["train_size"] == 1035
    assert summary["models"]["test_size"] == 444
    assert summary["charts"] == EXPECTED_CHARTS
