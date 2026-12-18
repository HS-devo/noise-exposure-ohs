"""Pure-NumPy CART classifiers, regressors, Random Forest, leak-free encoders, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from noise_exposure.config import (
    BINARY_LABELS,
    LE_COLS,
    MAE_BENCHMARK_DBA,
    MODEL_FEATURES,
    NIOSH_REL_THRESHOLD,
    RANDOM_STATE,
    TARGET_COL,
    TE_COLS,
)
from noise_exposure.data_pipeline import (
    PipelineData,
    assign_compliance_tier,
    normalize_naics_series,
    stratified_split,
)


def _normalize_feature_df(X: pd.DataFrame) -> pd.DataFrame:
    """Return a clean string-normalized copy of the 4 modeling features."""
    out = X[MODEL_FEATURES].copy()
    out["NAICS Code"] = normalize_naics_series(out["NAICS Code"])
    for col in ("Job Title", "Noise-generating activities", "Noise type (C/IMP/I)"):
        out[col] = out[col].astype(str)
    return out


class BaselineLabelEncoder:
    """Train-only label encoder for all 4 categorical features with -1 unseen fallback."""

    def __init__(self, unseen_value: int = -1) -> None:
        self.unseen_value = unseen_value
        self.label_maps: dict[str, dict[str, int]] = {}

    def fit(self, X_train: pd.DataFrame) -> "BaselineLabelEncoder":
        X_norm = _normalize_feature_df(X_train)
        self.label_maps = {}
        for col in MODEL_FEATURES:
            categories = sorted(X_norm[col].unique().tolist())
            self.label_maps[col] = {cat: idx for idx, cat in enumerate(categories)}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_norm = _normalize_feature_df(X)
        cols_encoded = [
            X_norm[col].map(self.label_maps[col]).fillna(self.unseen_value).to_numpy(dtype=np.float64)
            for col in MODEL_FEATURES
        ]
        return np.column_stack(cols_encoded)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {col: self.label_maps[col] for col in MODEL_FEATURES}
        payload["unseen_value"] = self.unseen_value
        return payload


class TargetAndLabelEncoder:
    """Train-only hybrid encoder: continuous dBA target encoding for high-cardinality
    pillars and integer label encoding for low-cardinality pillars."""

    def __init__(self, unseen_value: int = -1) -> None:
        self.unseen_value = unseen_value
        self.global_mean_dba: float = 0.0
        self.target_means: dict[str, dict[str, float]] = {}
        self.label_maps: dict[str, dict[str, int]] = {}

    def fit(self, X_train: pd.DataFrame, y_train_dba: pd.Series | np.ndarray) -> "TargetAndLabelEncoder":
        X_norm = _normalize_feature_df(X_train)
        y_series = pd.Series(np.asarray(y_train_dba, dtype=np.float64), index=X_norm.index)
        self.global_mean_dba = float(y_series.mean())

        self.target_means = {}
        for col in TE_COLS:
            means = y_series.groupby(X_norm[col]).mean()
            self.target_means[col] = {str(k): float(v) for k, v in means.items()}

        self.label_maps = {}
        for col in LE_COLS:
            categories = sorted(X_norm[col].unique().tolist())
            self.label_maps[col] = {cat: idx for idx, cat in enumerate(categories)}

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_norm = _normalize_feature_df(X)
        encoded_cols: list[np.ndarray] = []
        for col in MODEL_FEATURES:
            if col in TE_COLS:
                arr = (
                    X_norm[col]
                    .map(self.target_means[col])
                    .fillna(self.global_mean_dba)
                    .to_numpy(dtype=np.float64)
                )
            else:
                arr = (
                    X_norm[col]
                    .map(self.label_maps[col])
                    .fillna(self.unseen_value)
                    .to_numpy(dtype=np.float64)
                )
            encoded_cols.append(arr)
        return np.column_stack(encoded_cols)

    def fit_transform(self, X_train: pd.DataFrame, y_train_dba: pd.Series | np.ndarray) -> np.ndarray:
        return self.fit(X_train, y_train_dba).transform(X_train)

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_mean_dba": self.global_mean_dba,
            "target_means": self.target_means,
            "label_maps": self.label_maps,
            "unseen_value": self.unseen_value,
        }


@dataclass
class _ClassifierNode:
    node_id: int
    is_leaf: bool
    raw_counts: list[int]
    weighted_counts: list[float]
    prob_not_safe: float
    prediction: str
    feature_index: int | None = None
    feature_name: str | None = None
    threshold: float | None = None
    left: "_ClassifierNode | None" = None
    right: "_ClassifierNode | None" = None


class CARTDecisionTreeClassifier:
    """Pure-NumPy binary CART classifier supporting balanced class weights and JSON export."""

    def __init__(
        self,
        max_depth: int = 7,
        class_weight: str | None = "balanced",
        min_samples_leaf: int = 1,
        random_state: int = RANDOM_STATE,
        feature_names: list[str] | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.feature_names = feature_names or list(MODEL_FEATURES)
        self.classes_ = list(BINARY_LABELS)
        self.class_weights_: np.ndarray = np.array([1.0, 1.0], dtype=np.float64)
        self.feature_importances_: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float64)
        self.root_: _ClassifierNode | None = None

    @staticmethod
    def _encode_target(y: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(y)
        if arr.dtype.kind in {"i", "u", "f", "b"}:
            return (arr > 0).astype(np.int64)
        return (arr.astype(str) == "Not Safe").astype(np.int64)

    @staticmethod
    def _weighted_gini(w0: float, w1: float) -> float:
        total = w0 + w1
        if total <= 0.0:
            return 0.0
        p0 = w0 / total
        p1 = w1 / total
        return 1.0 - (p0 * p0 + p1 * p1)

    def fit(self, X: np.ndarray, y: np.ndarray | pd.Series) -> "CARTDecisionTreeClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_bin = self._encode_target(y)
        n_samples, n_features = X_arr.shape

        if len(self.feature_names) != n_features:
            self.feature_names = [f"f{i}" for i in range(n_features)]

        n0 = int(np.sum(y_bin == 0))
        n1 = int(np.sum(y_bin == 1))
        if self.class_weight == "balanced" and n0 > 0 and n1 > 0:
            w0 = n_samples / (2.0 * n0)
            w1 = n_samples / (2.0 * n1)
        else:
            w0 = 1.0
            w1 = 1.0
        self.class_weights_ = np.array([w0, w1], dtype=np.float64)

        sample_weights = np.where(y_bin == 0, w0, w1)
        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(n_features, dtype=np.float64)
        node_counter = [0]

        def build(idx: np.ndarray, depth: int) -> _ClassifierNode:
            nid = node_counter[0]
            node_counter[0] += 1

            y_sub = y_bin[idx]
            c0 = int(np.sum(y_sub == 0))
            c1 = int(np.sum(y_sub == 1))
            wc0 = float(c0 * w0)
            wc1 = float(c1 * w1)
            w_tot = wc0 + wc1
            prob_ns = float(wc1 / w_tot) if w_tot > 0.0 else 0.5
            pred = "Not Safe" if prob_ns >= 0.5 else "Safe"

            node_gini = self._weighted_gini(wc0, wc1)

            if depth >= self.max_depth or c0 == 0 or c1 == 0 or len(idx) < 2 * self.min_samples_leaf:
                return _ClassifierNode(
                    node_id=nid,
                    is_leaf=True,
                    raw_counts=[c0, c1],
                    weighted_counts=[wc0, wc1],
                    prob_not_safe=prob_ns,
                    prediction=pred,
                )

            best_gain = 0.0
            best_feat: int | None = None
            best_thresh: float | None = None
            best_left_mask: np.ndarray | None = None

            feat_order = rng.permutation(n_features)
            for f_idx in feat_order:
                x_f = X_arr[idx, f_idx]
                order = np.argsort(x_f, kind="mergesort")
                x_sorted = x_f[order]
                y_sorted = y_sub[order]
                w_sorted = sample_weights[idx[order]]

                # Cumulative weighted counts for class 0 and class 1
                w0_cum = np.cumsum(np.where(y_sorted == 0, w_sorted, 0.0))
                w1_cum = np.cumsum(np.where(y_sorted == 1, w_sorted, 0.0))

                # Valid split positions between distinct values respecting min_samples_leaf
                n_cur = len(x_sorted)
                valid_diff = (x_sorted[1:] - x_sorted[:-1]) > 1e-12
                left_counts = np.arange(1, n_cur)
                right_counts = n_cur - left_counts
                valid = (
                    valid_diff
                    & (left_counts >= self.min_samples_leaf)
                    & (right_counts >= self.min_samples_leaf)
                )
                if not np.any(valid):
                    continue

                w0_l = w0_cum[:-1][valid]
                w1_l = w1_cum[:-1][valid]
                w_l = w0_l + w1_l

                w0_r = wc0 - w0_l
                w1_r = wc1 - w1_l
                w_r = w0_r + w1_r

                gini_l = 1.0 - (w0_l / w_l) ** 2 - (w1_l / w_l) ** 2
                gini_r = 1.0 - (w0_r / w_r) ** 2 - (w1_r / w_r) ** 2
                gains = w_tot * node_gini - (w_l * gini_l + w_r * gini_r)

                max_pos = int(np.argmax(gains))
                gain = float(gains[max_pos])
                if gain > best_gain + 1e-12:
                    split_indices = np.flatnonzero(valid)
                    split_pos = int(split_indices[max_pos])
                    thresh = float(0.5 * (x_sorted[split_pos] + x_sorted[split_pos + 1]))
                    best_gain = gain
                    best_feat = int(f_idx)
                    best_thresh = thresh
                    best_left_mask = x_f <= thresh

            if best_feat is None or best_thresh is None or best_left_mask is None:
                return _ClassifierNode(
                    node_id=nid,
                    is_leaf=True,
                    raw_counts=[c0, c1],
                    weighted_counts=[wc0, wc1],
                    prob_not_safe=prob_ns,
                    prediction=pred,
                )

            importances[best_feat] += best_gain
            left_child = build(idx[best_left_mask], depth + 1)
            right_child = build(idx[~best_left_mask], depth + 1)

            return _ClassifierNode(
                node_id=nid,
                is_leaf=False,
                raw_counts=[c0, c1],
                weighted_counts=[wc0, wc1],
                prob_not_safe=prob_ns,
                prediction=pred,
                feature_index=best_feat,
                feature_name=self.feature_names[best_feat],
                threshold=best_thresh,
                left=left_child,
                right=right_child,
            )

        self.root_ = build(np.arange(n_samples, dtype=np.int64), 0)
        imp_sum = float(importances.sum())
        if imp_sum > 0.0:
            self.feature_importances_ = importances / imp_sum
        else:
            self.feature_importances_ = importances
        return self

    def _predict_row(self, row: np.ndarray) -> tuple[float, str]:
        node = self.root_
        assert node is not None, "Model must be fitted before prediction."
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            if row[node.feature_index] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.prob_not_safe, node.prediction

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        probs = np.empty((len(X_arr), 2), dtype=np.float64)
        for i, row in enumerate(X_arr):
            p_ns, _ = self._predict_row(row)
            probs[i, 0] = 1.0 - p_ns
            probs[i, 1] = p_ns
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        preds = np.empty(len(X_arr), dtype=object)
        for i, row in enumerate(X_arr):
            _, pred = self._predict_row(row)
            preds[i] = pred
        return preds

    def export_tree(self) -> dict[str, Any]:
        assert self.root_ is not None, "Model must be fitted before export."

        def serialize(node: _ClassifierNode | None) -> dict[str, Any] | None:
            if node is None:
                return None
            return {
                "id": node.node_id,
                "is_leaf": node.is_leaf,
                "feature_index": node.feature_index,
                "feature_name": node.feature_name,
                "threshold": round(node.threshold, 6) if node.threshold is not None else None,
                "left": serialize(node.left),
                "right": serialize(node.right),
                "raw_counts": node.raw_counts,
                "weighted_counts": [round(node.weighted_counts[0], 4), round(node.weighted_counts[1], 4)],
                "prob_not_safe": round(node.prob_not_safe, 6),
                "prediction": node.prediction,
            }

        serialized = serialize(self.root_)
        assert serialized is not None
        return serialized


@dataclass
class _RegressorNode:
    node_id: int
    is_leaf: bool
    samples: int
    value_dba: float
    feature_index: int | None = None
    feature_name: str | None = None
    threshold: float | None = None
    left: "_RegressorNode | None" = None
    right: "_RegressorNode | None" = None


class CARTDecisionTreeRegressor:
    """Pure-NumPy MSE CART Regressor for continuous NIOSH REL (dBA) prediction."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 3,
        max_features: int | None = None,
        random_state: int = RANDOM_STATE,
        feature_names: list[str] | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.feature_names = feature_names or list(MODEL_FEATURES)
        self.feature_importances_: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float64)
        self.root_: _RegressorNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | pd.Series) -> "CARTDecisionTreeRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        if len(self.feature_names) != n_features:
            self.feature_names = [f"f{i}" for i in range(n_features)]

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros(n_features, dtype=np.float64)
        node_counter = [0]

        n_cand = n_features if self.max_features is None else max(1, min(n_features, self.max_features))

        def build(idx: np.ndarray, depth: int) -> _RegressorNode:
            nid = node_counter[0]
            node_counter[0] += 1

            y_sub = y_arr[idx]
            n_cur = len(idx)
            mean_val = float(np.mean(y_sub))

            if depth >= self.max_depth or n_cur < 2 * self.min_samples_leaf or float(np.var(y_sub)) < 1e-12:
                return _RegressorNode(
                    node_id=nid,
                    is_leaf=True,
                    samples=n_cur,
                    value_dba=mean_val,
                )

            # Shift targets by node mean for numerical stability in SSE reduction
            y_shifted = y_sub - mean_val
            total_sse = float(np.sum(y_shifted * y_shifted))

            best_gain = 0.0
            best_feat: int | None = None
            best_thresh: float | None = None
            best_left_mask: np.ndarray | None = None

            if n_cand < n_features:
                cand_feats = rng.choice(n_features, size=n_cand, replace=False)
            else:
                cand_feats = rng.permutation(n_features)

            for f_idx in cand_feats:
                x_f = X_arr[idx, f_idx]
                order = np.argsort(x_f, kind="mergesort")
                x_sorted = x_f[order]
                ys = y_shifted[order]

                s_left = np.cumsum(ys[:-1])
                s_right = -s_left  # since sum(ys) == 0
                n_left = np.arange(1, n_cur, dtype=np.float64)
                n_right = float(n_cur) - n_left

                valid = (
                    ((x_sorted[1:] - x_sorted[:-1]) > 1e-12)
                    & (n_left >= self.min_samples_leaf)
                    & (n_right >= self.min_samples_leaf)
                )
                if not np.any(valid):
                    continue

                # Variance reduction score = (S_L^2 / n_L + S_R^2 / n_R)
                gains = (s_left[valid] ** 2) / n_left[valid] + (s_right[valid] ** 2) / n_right[valid]
                max_pos = int(np.argmax(gains))
                gain = float(gains[max_pos])
                if gain > best_gain + 1e-12:
                    split_pos = int(np.flatnonzero(valid)[max_pos])
                    thresh = float(0.5 * (x_sorted[split_pos] + x_sorted[split_pos + 1]))
                    best_gain = gain
                    best_feat = int(f_idx)
                    best_thresh = thresh
                    best_left_mask = x_f <= thresh

            if best_feat is None or best_thresh is None or best_left_mask is None:
                return _RegressorNode(
                    node_id=nid,
                    is_leaf=True,
                    samples=n_cur,
                    value_dba=mean_val,
                )

            importances[best_feat] += min(best_gain, total_sse)
            left_child = build(idx[best_left_mask], depth + 1)
            right_child = build(idx[~best_left_mask], depth + 1)

            return _RegressorNode(
                node_id=nid,
                is_leaf=False,
                samples=n_cur,
                value_dba=mean_val,
                feature_index=best_feat,
                feature_name=self.feature_names[best_feat],
                threshold=best_thresh,
                left=left_child,
                right=right_child,
            )

        self.root_ = build(np.arange(n_samples, dtype=np.int64), 0)
        imp_sum = float(importances.sum())
        if imp_sum > 0.0:
            self.feature_importances_ = importances / imp_sum
        else:
            self.feature_importances_ = importances
        return self

    def _predict_row(self, row: np.ndarray) -> float:
        node = self.root_
        assert node is not None, "Regressor must be fitted before prediction."
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            if row[node.feature_index] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.value_dba

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_row(row) for row in X_arr], dtype=np.float64)

    def export_tree(self) -> dict[str, Any]:
        assert self.root_ is not None, "Regressor must be fitted before export."

        def serialize(node: _RegressorNode | None) -> dict[str, Any] | None:
            if node is None:
                return None
            return {
                "id": node.node_id,
                "is_leaf": node.is_leaf,
                "feature_index": node.feature_index,
                "feature_name": node.feature_name,
                "threshold": round(node.threshold, 6) if node.threshold is not None else None,
                "left": serialize(node.left),
                "right": serialize(node.right),
                "samples": node.samples,
                "value_dba": round(node.value_dba, 4),
            }

        serialized = serialize(self.root_)
        assert serialized is not None
        return serialized


class RandomForestNoiseRegressor:
    """Pure-NumPy Random Forest Regressor using bootstrap aggregation & feature subsampling."""

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 8,
        min_samples_leaf: int = 3,
        max_features: int | str = "sqrt",
        random_state: int = RANDOM_STATE,
        feature_names: list[str] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.feature_names = feature_names or list(MODEL_FEATURES)
        self.estimators_: list[CARTDecisionTreeRegressor] = []
        self.feature_importances_: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float64)

    def _resolve_max_features(self, n_features: int) -> int:
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(self.max_features, int):
            return max(1, min(n_features, self.max_features))
        return n_features

    def fit(self, X: np.ndarray, y: np.ndarray | pd.Series) -> "RandomForestNoiseRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        if len(self.feature_names) != n_features:
            self.feature_names = [f"f{i}" for i in range(n_features)]

        k_feats = self._resolve_max_features(n_features)
        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        importances = np.zeros(n_features, dtype=np.float64)

        for i in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = CARTDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=k_feats,
                random_state=self.random_state + i + 1,
                feature_names=self.feature_names,
            )
            tree.fit(X_arr[boot_idx], y_arr[boot_idx])
            self.estimators_.append(tree)
            importances += tree.feature_importances_

        imp_sum = float(importances.sum())
        self.feature_importances_ = importances / imp_sum if imp_sum > 0 else importances
        return self

    def predict_all_trees(self, X: np.ndarray) -> np.ndarray:
        """Return matrix of shape (n_estimators, n_samples)."""
        X_arr = np.asarray(X, dtype=np.float64)
        return np.vstack([tree.predict(X_arr) for tree in self.estimators_])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean(self.predict_all_trees(X), axis=0)

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        preds = self.predict_all_trees(X)
        mean = np.mean(preds, axis=0)
        std = np.std(preds, axis=0)
        q25 = np.percentile(preds, 25, axis=0)
        q75 = np.percentile(preds, 75, axis=0)
        return mean, std, q25, q75

    def export_forest(self) -> list[dict[str, Any]]:
        return [tree.export_tree() for tree in self.estimators_]


def _compute_roc(y_true_bin: np.ndarray, y_score: np.ndarray) -> tuple[list[float], list[float], float]:
    """Compute exact stepped ROC curve and trapezoidal AUC without sklearn."""
    total_pos = int(np.sum(y_true_bin == 1))
    total_neg = int(np.sum(y_true_bin == 0))
    if total_pos == 0 or total_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true_bin[order]
    score_sorted = y_score[order]

    # Group tied scores to match standard ROC step thresholds
    distinct_idx = np.flatnonzero(np.diff(score_sorted))
    threshold_ends = np.r_[distinct_idx, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[threshold_ends]
    fps = (1 + threshold_ends) - tps

    fpr = np.r_[0.0, fps / float(total_neg)]
    tpr = np.r_[0.0, tps / float(total_pos)]

    auc = 0.0
    for i in range(1, len(fpr)):
        auc += 0.5 * float(tpr[i] + tpr[i - 1]) * float(fpr[i] - fpr[i - 1])

    return [round(float(x), 6) for x in fpr], [round(float(x), 6) for x in tpr], float(auc)


def evaluate_classification(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_prob_not_safe: np.ndarray,
) -> dict[str, Any]:
    """Evaluate binary classification with explicit labels=['Safe', 'Not Safe']."""
    yt = np.asarray(y_true, dtype=str)
    yp = np.asarray(y_pred, dtype=str)
    probs = np.asarray(y_prob_not_safe, dtype=np.float64)

    tn = int(np.sum((yt == "Safe") & (yp == "Safe")))
    fp = int(np.sum((yt == "Safe") & (yp == "Not Safe")))
    fn = int(np.sum((yt == "Not Safe") & (yp == "Safe")))
    tp = int(np.sum((yt == "Not Safe") & (yp == "Not Safe")))

    total = tn + fp + fn + tp
    acc = float((tp + tn) / total) if total > 0 else 0.0
    recall_ns = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec_safe = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec_ns = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1_ns = (
        float(2.0 * prec_ns * recall_ns / (prec_ns + recall_ns))
        if (prec_ns + recall_ns) > 0.0
        else 0.0
    )

    y_bin = (yt == "Not Safe").astype(np.int64)
    fpr, tpr, auc = _compute_roc(y_bin, probs)

    return {
        "accuracy": acc,
        "recall_not_safe": recall_ns,
        "specificity_safe": spec_safe,
        "precision_not_safe": prec_ns,
        "f1_not_safe": f1_ns,
        "roc_auc": auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": {"fpr": fpr, "tpr": tpr},
    }


def evaluate_regression(y_true_dba: np.ndarray | pd.Series, y_pred_dba: np.ndarray) -> dict[str, Any]:
    """Evaluate continuous NIOSH REL (dBA) predictions against MAE benchmark and OHS tiers."""
    yt = np.asarray(y_true_dba, dtype=np.float64)
    yp = np.asarray(y_pred_dba, dtype=np.float64)

    errors = yp - yt
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors * errors)))
    ss_res = float(np.sum(errors * errors))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0

    tiers_true = np.array([assign_compliance_tier(float(v)) for v in yt])
    tiers_pred = np.array([assign_compliance_tier(float(v)) for v in yp])
    tier_acc = float(np.mean(tiers_true == tiers_pred))

    actual_ns = yt >= NIOSH_REL_THRESHOLD
    pred_ns = yp >= NIOSH_REL_THRESHOLD
    tp = int(np.sum(actual_ns & pred_ns))
    fn = int(np.sum(actual_ns & (~pred_ns)))
    binary_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "target_mae_benchmark": MAE_BENCHMARK_DBA,
        "meets_mae_benchmark": bool(mae <= MAE_BENCHMARK_DBA),
        "tier_accuracy": tier_acc,
        "binary_exceedance_recall": binary_recall,
    }


@dataclass
class ModelResults:
    train_size: int
    test_size: int
    baseline_depth7_metrics: dict[str, Any]
    enhanced_depth5_metrics: dict[str, Any]
    enhanced_depth7_metrics: dict[str, Any]
    depth_sweep: list[dict[str, Any]]
    regression_tree_depth6_metrics: dict[str, Any]
    random_forest_metrics: dict[str, Any]
    rf_sample_predictions: list[dict[str, Any]]
    rf_test_actual: np.ndarray
    rf_test_pred: np.ndarray
    baseline_encoder: BaselineLabelEncoder
    target_encoder: TargetAndLabelEncoder
    baseline_tree_depth7: CARTDecisionTreeClassifier
    enhanced_tree_depth5: CARTDecisionTreeClassifier
    enhanced_tree_depth7: CARTDecisionTreeClassifier
    regression_tree_depth6: CARTDecisionTreeRegressor
    random_forest_regressor: RandomForestNoiseRegressor
    feature_importances: dict[str, dict[str, float]]


def _build_classifier_record(
    clf: CARTDecisionTreeClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    y_tr_pred = clf.predict(X_train)
    y_te_pred = clf.predict(X_test)
    y_te_prob = clf.predict_proba(X_test)[:, 1]

    train_acc = float(np.mean(y_tr_pred == y_train))
    eval_test = evaluate_classification(y_test, y_te_pred, y_te_prob)
    overall_acc = float(
        np.mean(np.concatenate([y_tr_pred, y_te_pred]) == np.concatenate([y_train, y_test]))
    )
    return {
        "train_acc": train_acc,
        "test_acc": eval_test["accuracy"],
        "overall_acc": overall_acc,
        "recall_not_safe": eval_test["recall_not_safe"],
        "specificity_safe": eval_test["specificity_safe"],
        "precision_not_safe": eval_test["precision_not_safe"],
        "f1_not_safe": eval_test["f1_not_safe"],
        "roc_auc": eval_test["roc_auc"],
        "confusion_matrix": eval_test["confusion_matrix"],
        "roc_curve": eval_test["roc_curve"],
    }


def run_all_models(data: PipelineData) -> ModelResults:
    """Execute baseline classifier, target-encoded depth sweep (1..15), and continuous dBA regressors."""
    df = data.df
    train_idx, test_idx = stratified_split(df)

    X_train_raw = df.loc[train_idx, MODEL_FEATURES]
    X_test_raw = df.loc[test_idx, MODEL_FEATURES]
    y_train_bin = df.loc[train_idx, "y_binary"].to_numpy(dtype=str)
    y_test_bin = df.loc[test_idx, "y_binary"].to_numpy(dtype=str)
    y_train_dba = df.loc[train_idx, TARGET_COL].to_numpy(dtype=np.float64)
    y_test_dba = df.loc[test_idx, TARGET_COL].to_numpy(dtype=np.float64)

    # 1. Baseline Label Encoding: fit strictly on X_train so no test categories leak into training.
    # Unseen categories at inference time map to -1 rather than raising a KeyError.
    baseline_enc = BaselineLabelEncoder().fit(X_train_raw)
    X_train_le = baseline_enc.transform(X_train_raw)
    X_test_le = baseline_enc.transform(X_test_raw)

    baseline_dt7 = CARTDecisionTreeClassifier(
        max_depth=7, class_weight="balanced", min_samples_leaf=1, random_state=RANDOM_STATE
    ).fit(X_train_le, y_train_bin)
    baseline_metrics = _build_classifier_record(
        baseline_dt7, X_train_le, y_train_bin, X_test_le, y_test_bin
    )

    # 2. Target + Label Encoding: map high-cardinality Job Title (199) and Noise-generating
    # activities (97) to their training-set mean NIOSH REL (dBA) so trees split on acoustic risk
    # instead of arbitrary alphabetical integer IDs.
    target_enc = TargetAndLabelEncoder().fit(X_train_raw, y_train_dba)
    X_train_te = target_enc.transform(X_train_raw)
    X_test_te = target_enc.transform(X_test_raw)

    depth_sweep: list[dict[str, Any]] = []
    enhanced_trees: dict[int, tuple[CARTDecisionTreeClassifier, dict[str, Any]]] = {}

    for depth in range(1, 16):
        dt = CARTDecisionTreeClassifier(
            max_depth=depth, class_weight="balanced", min_samples_leaf=1, random_state=RANDOM_STATE
        ).fit(X_train_te, y_train_bin)
        rec = _build_classifier_record(dt, X_train_te, y_train_bin, X_test_te, y_test_bin)
        depth_sweep.append(
            {
                "depth": depth,
                "train_acc": rec["train_acc"],
                "test_acc": rec["test_acc"],
                "overall_acc": rec["overall_acc"],
                "recall_not_safe": rec["recall_not_safe"],
                "specificity_safe": rec["specificity_safe"],
                "roc_auc": rec["roc_auc"],
            }
        )
        if depth in (5, 7):
            enhanced_trees[depth] = (dt, rec)

    enhanced_dt5, enhanced_d5_metrics = enhanced_trees[5]
    enhanced_dt7, enhanced_d7_metrics = enhanced_trees[7]

    # 3. Continuous dBA regression: train an interpretable Depth-6 tree alongside a 50-tree
    # Random Forest to benchmark against the MAE <= 4.0 dBA target.
    reg_tree6 = CARTDecisionTreeRegressor(
        max_depth=6, min_samples_leaf=3, max_features=None, random_state=RANDOM_STATE
    ).fit(X_train_te, y_train_dba)
    reg_tree6_pred = reg_tree6.predict(X_test_te)
    reg_tree6_metrics = evaluate_regression(y_test_dba, reg_tree6_pred)

    rf_reg = RandomForestNoiseRegressor(
        n_estimators=50,
        max_depth=8,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=RANDOM_STATE,
    ).fit(X_train_te, y_train_dba)
    rf_pred = rf_reg.predict(X_test_te)
    rf_eval = evaluate_regression(y_test_dba, rf_pred)
    rf_metrics = {
        "n_estimators": 50,
        "max_depth": 8,
        **rf_eval,
    }

    sample_predictions = [
        {
            "actual": round(float(a), 2),
            "predicted": round(float(p), 2),
            "tier": assign_compliance_tier(float(a)),
        }
        for a, p in zip(y_test_dba, rf_pred)
    ]

    feature_importances = {
        "baseline_depth7": {
            feat: round(float(val), 6)
            for feat, val in zip(MODEL_FEATURES, baseline_dt7.feature_importances_)
        },
        "enhanced_depth5": {
            feat: round(float(val), 6)
            for feat, val in zip(MODEL_FEATURES, enhanced_dt5.feature_importances_)
        },
        "enhanced_depth7": {
            feat: round(float(val), 6)
            for feat, val in zip(MODEL_FEATURES, enhanced_dt7.feature_importances_)
        },
        "random_forest_regressor": {
            feat: round(float(val), 6)
            for feat, val in zip(MODEL_FEATURES, rf_reg.feature_importances_)
        },
    }

    return ModelResults(
        train_size=len(train_idx),
        test_size=len(test_idx),
        baseline_depth7_metrics=baseline_metrics,
        enhanced_depth5_metrics=enhanced_d5_metrics,
        enhanced_depth7_metrics=enhanced_d7_metrics,
        depth_sweep=depth_sweep,
        regression_tree_depth6_metrics=reg_tree6_metrics,
        random_forest_metrics=rf_metrics,
        rf_sample_predictions=sample_predictions,
        rf_test_actual=y_test_dba,
        rf_test_pred=rf_pred,
        baseline_encoder=baseline_enc,
        target_encoder=target_enc,
        baseline_tree_depth7=baseline_dt7,
        enhanced_tree_depth5=enhanced_dt5,
        enhanced_tree_depth7=enhanced_dt7,
        regression_tree_depth6=reg_tree6,
        random_forest_regressor=rf_reg,
        feature_importances=feature_importances,
    )
