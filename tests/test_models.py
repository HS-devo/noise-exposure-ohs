"""Unit & acceptance tests for models, encoders, evaluation semantics, and dashboard JSON schema."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from noise_exposure.config import DASHBOARD_DATA_PATH, DATASET_CITATION_URL, MODEL_FEATURES, PROJECT_ROOT
from noise_exposure.data_pipeline import load_and_clean
from noise_exposure.models import (
    BaselineLabelEncoder,
    CARTDecisionTreeClassifier,
    CARTDecisionTreeRegressor,
    RandomForestNoiseRegressor,
    TargetAndLabelEncoder,
    evaluate_classification,
    evaluate_regression,
    run_all_models,
)


@pytest.fixture(scope="module")
def model_bundle():
    data = load_and_clean()
    results = run_all_models(data)
    return data, results


def _traverse_exported_tree(node: dict, x_vec: list[float]) -> dict:
    cur = node
    while not cur["is_leaf"]:
        f_idx = cur["feature_index"]
        thresh = cur["threshold"]
        cur = cur["left"] if x_vec[f_idx] <= thresh else cur["right"]
    return cur


def test_cart_classifier_weighted_leaf_prediction_parity():
    """Verify balanced class_weight drives leaf probabilities and predictions."""
    # 90 Safe (class 0) vs 10 Not Safe (class 1) -> w0 = 100/180 = 0.5556, w1 = 100/20 = 5.0
    # In a mixed leaf with 3 Safe and 1 Not Safe:
    # wc0 = 3 * 0.5556 = 1.6667, wc1 = 1 * 5.0 = 5.0 -> prob_not_safe = 0.75 -> 'Not Safe'
    X = np.vstack(
        [
            np.zeros((87, 1)),
            np.ones((3, 1)),
            np.ones((1, 1)),
            np.full((9, 1), 2.0),
        ]
    )
    y = np.array(["Safe"] * 90 + ["Not Safe"] * 10)

    clf = CARTDecisionTreeClassifier(
        max_depth=2,
        class_weight="balanced",
        min_samples_leaf=1,
        random_state=42,
        feature_names=["f0"],
    ).fit(X, y)

    prob_mixed = clf.predict_proba(np.array([[1.0]]))[0, 1]
    pred_mixed = clf.predict(np.array([[1.0]]))[0]
    assert prob_mixed == pytest.approx(0.75, abs=1e-6)
    assert pred_mixed == "Not Safe"

    tree_json = clf.export_tree()
    leaf = _traverse_exported_tree(tree_json, [1.0])
    assert leaf["raw_counts"] == [3, 1]
    assert leaf["prediction"] == "Not Safe"
    assert leaf["prob_not_safe"] == pytest.approx(0.75, abs=1e-4)


def test_encoders_leakage_free_and_unseen_fallback():
    """Verify train-only fitting, NAICS normalization, and unseen category fallbacks."""
    X_train = pd.DataFrame(
        {
            "NAICS Code": [488119.0, "331511", "488119"],
            "Job Title": ["screener", "foundry worker", "screener"],
            "Noise-generating activities": ["baggage tug", "furnace", "baggage tug"],
            "Noise type (C/IMP/I)": ["C", "I", "C"],
        }
    )
    y_train_dba = np.array([82.0, 94.0, 86.0])

    X_test = pd.DataFrame(
        {
            "NAICS Code": ["488119.0", "999999"],
            "Job Title": ["screener", "unseen astronaut"],
            "Noise-generating activities": ["baggage tug", "rocket launch"],
            "Noise type (C/IMP/I)": ["C", "IMP/I"],
        }
    )

    te = TargetAndLabelEncoder().fit(X_train, y_train_dba)
    expected_global = float(np.mean(y_train_dba))
    assert te.global_mean_dba == pytest.approx(expected_global)
    assert "unseen astronaut" not in te.target_means["Job Title"]
    assert "999999" not in te.label_maps["NAICS Code"]

    Z_te = te.transform(X_test)
    # Row 0: known categories
    assert Z_te[0, 0] == te.label_maps["NAICS Code"]["488119"]
    assert Z_te[0, 1] == pytest.approx(84.0)
    assert Z_te[0, 2] == pytest.approx(84.0)
    assert Z_te[0, 3] == te.label_maps["Noise type (C/IMP/I)"]["C"]
    # Row 1: unseen categories -> -1 for label cols, global_mean_dba for target cols
    assert Z_te[1, 0] == -1.0
    assert Z_te[1, 1] == pytest.approx(expected_global)
    assert Z_te[1, 2] == pytest.approx(expected_global)
    assert Z_te[1, 3] == -1.0

    be = BaselineLabelEncoder().fit(X_train)
    assert "999999" not in be.label_maps["NAICS Code"]
    Z_be = be.transform(X_test)
    assert Z_be[0, 0] == be.label_maps["NAICS Code"]["488119"]
    assert list(Z_be[1]) == [-1.0, -1.0, -1.0, -1.0]


def test_evaluate_classification_explicit_label_ordering():
    """Verify explicit labels=['Safe', 'Not Safe'] ordering does not swap recall and specificity."""
    # TN=10, FP=2, FN=5, TP=20
    y_true = np.array(["Safe"] * 12 + ["Not Safe"] * 25)
    y_pred = np.array(["Safe"] * 10 + ["Not Safe"] * 2 + ["Safe"] * 5 + ["Not Safe"] * 20)
    y_prob = np.where(y_pred == "Not Safe", 0.85, 0.15)

    metrics = evaluate_classification(y_true, y_pred, y_prob)
    assert metrics["confusion_matrix"] == [[10, 2], [5, 20]]
    assert metrics["recall_not_safe"] == pytest.approx(20 / 25)
    assert metrics["specificity_safe"] == pytest.approx(10 / 12)
    assert metrics["precision_not_safe"] == pytest.approx(20 / 22)
    assert metrics["accuracy"] == pytest.approx(30 / 37)
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_msc_model_performance_thresholds_and_regressors(model_bundle):
    """Verify MSc classification thresholds, depth sweep, and continuous dBA regression metrics."""
    data, results = model_bundle
    assert results.train_size == 1035
    assert results.test_size == 444

    for name, m in [
        ("baseline_depth7", results.baseline_depth7_metrics),
        ("enhanced_depth5", results.enhanced_depth5_metrics),
        ("enhanced_depth7", results.enhanced_depth7_metrics),
    ]:
        assert m["test_acc"] >= 0.80, f"{name} test_acc below 0.80"
        assert m["recall_not_safe"] >= 0.85, f"{name} recall_not_safe below 0.85"
        assert m["roc_auc"] >= 0.75, f"{name} roc_auc below 0.75"
        cm = m["confusion_matrix"]
        assert sum(sum(row) for row in cm) == 444

    assert len(results.depth_sweep) == 15
    assert [row["depth"] for row in results.depth_sweep] == list(range(1, 16))
    for row in results.depth_sweep:
        for key in ("train_acc", "test_acc", "overall_acc", "recall_not_safe", "specificity_safe", "roc_auc"):
            assert 0.0 <= row[key] <= 1.0

    # Regression single tree & random forest checks
    st = results.regression_tree_depth6_metrics
    rf = results.random_forest_metrics
    for r_metrics in (st, rf):
        for k in ("mae", "rmse", "r2", "tier_accuracy", "binary_exceedance_recall"):
            assert math.isfinite(r_metrics[k])
        assert r_metrics["target_mae_benchmark"] == pytest.approx(4.0)
        assert r_metrics["meets_mae_benchmark"] is (r_metrics["mae"] <= 4.0)

    assert rf["n_estimators"] == 50
    assert rf["max_depth"] == 8
    assert rf["mae"] <= 4.0
    assert rf["meets_mae_benchmark"] is True

    # Verify uncertainty method and standalone CARTDecisionTreeRegressor / RandomForestNoiseRegressor
    X_sample = results.target_encoder.transform(data.df[MODEL_FEATURES].iloc[:10])
    mean, std, q25, q75 = results.random_forest_regressor.predict_with_uncertainty(X_sample)
    assert mean.shape == (10,)
    assert np.all(std >= 0.0)
    assert np.all(q25 <= q75)

    standalone_reg = CARTDecisionTreeRegressor(max_depth=4, min_samples_leaf=2).fit(
        X_sample, data.df["NIOSH REL (dBA)"].iloc[:10].to_numpy()
    )
    preds = standalone_reg.predict(X_sample)
    assert np.all(np.isfinite(preds))
    reg_eval = evaluate_regression(data.df["NIOSH REL (dBA)"].iloc[:10].to_numpy(), preds)
    assert reg_eval["target_mae_benchmark"] == 4.0


def test_dashboard_data_json_schema_contract_and_tree_parity(model_bundle):
    """Verify dashboard/data/dashboard_data.json matches SPEC 5.1.1 and exported trees match Python."""
    data, results = model_bundle
    payload = json.loads((PROJECT_ROOT / DASHBOARD_DATA_PATH).read_text(encoding="utf-8"))

    expected_top = {
        "metadata",
        "pipeline_funnel",
        "summary_stats",
        "chi_square",
        "records",
        "vocabularies",
        "models",
        "inference_bundle",
    }
    assert set(payload.keys()) == expected_top

    meta = payload["metadata"]
    assert meta["citation_url"] == DATASET_CITATION_URL
    assert meta["niosh_rel_dba"] == 85.0
    assert meta["osha_pel_dba"] == 90.0
    assert isinstance(meta["random_state"], int)

    assert payload["pipeline_funnel"] == {
        "raw_company": 150,
        "raw_area": 1117,
        "raw_personal": 1584,
        "dedup_company": 77,
        "dedup_area": 1111,
        "dedup_personal": 1572,
        "merged_rows": 1587,
        "merged_cols": 31,
        "cleaned_rows": 1479,
    }

    stats = payload["summary_stats"]
    assert stats["count"] == 1479
    assert stats["tier_counts"] == {"safe": 543, "warning": 333, "danger": 603}
    assert len(stats["histogram_bins"]) > 10
    assert sum(b["count"] for b in stats["histogram_bins"]) == 1479

    assert len(payload["chi_square"]["features"]) == 5
    assert payload["chi_square"]["collinearity_nora_vs_naics"]["chi2"] > 9900.0

    records = payload["records"]
    assert len(records) == 1479
    for rec in records[:25]:
        assert set(rec.keys()) == {
            "nora_sector",
            "naics_code",
            "job_title",
            "activity",
            "noise_type",
            "dba",
            "tier",
        }
        assert rec["tier"] in {"Safe", "Warning", "Danger"}
        assert isinstance(rec["naics_code"], str)

    vocab = payload["vocabularies"]
    assert len(vocab["presets"]) == 4
    for preset in vocab["presets"]:
        assert set(preset.keys()) == {"label", "naics_code", "job_title", "activity", "noise_type"}

    models = payload["models"]
    for key in ("baseline_depth7", "enhanced_depth5", "enhanced_depth7"):
        assert set(models[key].keys()) == {
            "train_acc",
            "test_acc",
            "overall_acc",
            "recall_not_safe",
            "specificity_safe",
            "precision_not_safe",
            "f1_not_safe",
            "roc_auc",
            "confusion_matrix",
            "roc_curve",
        }
    assert len(models["depth_sweep"]) == 15
    assert models["regression"]["target_mae_benchmark"] == 4.0
    assert len(models["regression"]["random_forest"]["sample_predictions"]) == 444

    bundle = payload["inference_bundle"]
    assert set(bundle["encoders"].keys()) == {"baseline_label", "target_label"}
    assert set(bundle["trees"].keys()) == {
        "baseline_depth7",
        "enhanced_depth5",
        "enhanced_depth7",
        "regression_tree_depth6",
        "regression_forest",
    }
    assert len(bundle["trees"]["regression_forest"]) == 50

    # Verify exported enhanced_depth5 JSON tree matches Python classifier predictions on sample rows
    X_sample_raw = data.df[MODEL_FEATURES].iloc[:15]
    X_te = results.target_encoder.transform(X_sample_raw)
    py_preds = results.enhanced_tree_depth5.predict(X_te)
    tree_d5 = bundle["trees"]["enhanced_depth5"]
    for i, row in enumerate(X_te):
        leaf = _traverse_exported_tree(tree_d5, row.tolist())
        assert leaf["prediction"] == py_preds[i]


def test_trailing_space_activity_python_prediction(model_bundle):
    """Regression test: trailing-space activity 'Production ' must match exact encoder key."""
    _, results = model_bundle
    row = pd.DataFrame(
        [
            {
                "NAICS Code": "221111",
                "Job Title": "laborer",
                "Noise-generating activities": "Production ",
                "Noise type (C/IMP/I)": "C",
            }
        ]
    )
    assert "Production " in results.target_encoder.target_means["Noise-generating activities"]
    x_te = results.target_encoder.transform(row)
    assert x_te[0, 2] == pytest.approx(
        results.target_encoder.target_means["Noise-generating activities"]["Production "]
    )
    assert results.enhanced_tree_depth5.predict(x_te)[0] == "Safe"
    assert results.enhanced_tree_depth5.predict_proba(x_te)[0, 1] == pytest.approx(0.0, abs=1e-9)
    assert results.random_forest_regressor.predict(x_te)[0] == pytest.approx(81.4837, abs=0.05)
