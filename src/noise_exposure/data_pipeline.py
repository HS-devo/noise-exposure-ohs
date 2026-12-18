"""Data ingestion, cleaning, statistical profiling, Chi-Square analysis, and stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from noise_exposure.config import (
    CATEGORICAL_PILLARS,
    DATASET_PATH,
    NIOSH_REL_THRESHOLD,
    OSHA_PEL_THRESHOLD,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


@dataclass
class ChiSquareFeatureResult:
    feature: str
    chi2: float
    p_value: float
    dof: int
    unique_count: int


@dataclass
class ChiSquareSummary:
    features: list[ChiSquareFeatureResult]
    collinearity_nora_vs_naics: dict[str, float | int]


@dataclass
class PipelineData:
    raw_counts: dict[str, int]
    dedup_counts: dict[str, int]
    merged_rows: int
    merged_cols: int
    df: pd.DataFrame
    target_stats: dict[str, float | int]
    tier_counts: dict[str, int]
    area_summary: dict[str, float | int]
    outliers_df: pd.DataFrame


def normalize_naics_series(series: pd.Series) -> pd.Series:
    """Coerce NAICS codes to clean string identifiers without trailing '.0'."""
    return (
        series.astype(str)
        .str.strip()
        .map(lambda s: re.sub(r"\.0$", "", s))
    )


def assign_compliance_tier(dba: float) -> str:
    """Map continuous NIOSH REL (dBA) to 3-tier OHS compliance classification."""
    if dba < NIOSH_REL_THRESHOLD:
        return "Safe"
    if dba < OSHA_PEL_THRESHOLD:
        return "Warning"
    return "Danger"


def _resolve_excel_path(excel_path: Path) -> Path:
    if excel_path.exists():
        return excel_path
    candidate = PROJECT_ROOT / excel_path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Dataset workbook not found at {excel_path} or {candidate}")


def load_and_clean(excel_path: Path = DATASET_PATH) -> PipelineData:
    """Load the 3-sheet NIOSH workbook, deduplicate, merge, clean, and profile."""
    resolved_path = _resolve_excel_path(Path(excel_path))

    company_raw = pd.read_excel(resolved_path, sheet_name="COMPANY_DETAILS")
    area_raw = pd.read_excel(resolved_path, sheet_name="AREA_NOISE")
    personal_raw = pd.read_excel(resolved_path, sheet_name="PERSONAL_NOISE")

    raw_counts = {
        "company": int(len(company_raw)),
        "area": int(len(area_raw)),
        "personal": int(len(personal_raw)),
    }

    # Deduplicate each workbook sheet before joining:
    # COMPANY_DETAILS has repeated HHE entries across departments, so deduplicate on HHE No.
    company_dedup = company_raw.drop_duplicates(subset="HHE No.")
    area_dedup = area_raw.drop_duplicates()
    personal_dedup = personal_raw.drop_duplicates()

    dedup_counts = {
        "company": int(len(company_dedup)),
        "area": int(len(area_dedup)),
        "personal": int(len(personal_dedup)),
    }

    # Left-join company metadata onto personal dosimetry records using HHE No.
    # Replaces manual Excel VLOOKUPs across sheets while preserving all 15 company-only HHEs
    # prior to dropping rows without a numeric NIOSH REL (dBA) measurement.
    merged = pd.merge(company_dedup, personal_dedup, on="HHE No.", how="left")
    merged_rows = int(len(merged))
    merged_cols = int(merged.shape[1])

    # NIOSH uses 'X' for missing/censored readings; coerce to NaN and keep complete modeling rows
    merged[TARGET_COL] = pd.to_numeric(merged[TARGET_COL], errors="coerce")
    cleaned = merged.dropna(subset=[TARGET_COL] + CATEGORICAL_PILLARS).copy()

    # Strip punctuation/numbers and lowercase Job Title so minor formatting differences merge cleanly
    cleaned["Job Title"] = (
        cleaned["Job Title"]
        .astype(str)
        .str.replace(r"[^a-zA-Z\s]", "", regex=True)
        .str.lower()
        .str.strip()
    )
    cleaned["NAICS Code"] = normalize_naics_series(cleaned["NAICS Code"])
    cleaned["NORA Sector"] = cleaned["NORA Sector"].astype(str)
    cleaned["Noise-generating activities"] = cleaned["Noise-generating activities"].astype(str)
    cleaned["Noise type (C/IMP/I)"] = cleaned["Noise type (C/IMP/I)"].astype(str)

    cleaned["y_binary"] = np.where(
        cleaned[TARGET_COL] < NIOSH_REL_THRESHOLD, "Safe", "Not Safe"
    )
    cleaned["tier"] = cleaned[TARGET_COL].map(assign_compliance_tier)

    target_series = cleaned[TARGET_COL]
    q1 = float(target_series.quantile(0.25))
    median = float(target_series.median())
    q3 = float(target_series.quantile(0.75))
    iqr = q3 - q1
    iqr_lower = float(q1 - 1.5 * iqr)
    iqr_upper = float(q3 + 1.5 * iqr)

    # Compute 1.5x IQR bounds for exploratory reporting, but intentionally retain all 53
    # statistical outliers: extreme roles (e.g. firearms instructors at 114+ dBA, flight
    # attendants at ~57 dBA) are genuine occupational exposures, not sensor errors.
    outliers_df = cleaned[
        (target_series < iqr_lower) | (target_series > iqr_upper)
    ].copy()

    safe_count = int((cleaned[TARGET_COL] < NIOSH_REL_THRESHOLD).sum())
    not_safe_count = int((cleaned[TARGET_COL] >= NIOSH_REL_THRESHOLD).sum())

    target_stats = {
        "count": int(len(cleaned)),
        "mean": float(target_series.mean()),
        "std": float(target_series.std(ddof=1)),
        "min": float(target_series.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": float(target_series.max()),
        "skew": float(target_series.skew()),
        "iqr_lower": iqr_lower,
        "iqr_upper": iqr_upper,
        "outlier_count": int(len(outliers_df)),
        "safe_count": safe_count,
        "not_safe_count": not_safe_count,
    }

    tier_counts = {
        "safe": int((cleaned["tier"] == "Safe").sum()),
        "warning": int((cleaned["tier"] == "Warning").sum()),
        "danger": int((cleaned["tier"] == "Danger").sum()),
    }

    area_sound = pd.to_numeric(area_dedup["Sound level (dBA)"], errors="coerce").dropna()
    area_rel = pd.to_numeric(area_dedup["NIOSH REL (dBA)"], errors="coerce").dropna()
    area_summary = {
        "dedup_rows": int(len(area_dedup)),
        "unique_hhe": int(area_dedup["HHE No."].nunique()),
        "sound_level_numeric_count": int(len(area_sound)),
        "sound_level_mean_dba": float(area_sound.mean()) if len(area_sound) else 0.0,
        "sound_level_max_dba": float(area_sound.max()) if len(area_sound) else 0.0,
        "niosh_rel_numeric_count": int(len(area_rel)),
        "niosh_rel_mean_dba": float(area_rel.mean()) if len(area_rel) else 0.0,
    }

    return PipelineData(
        raw_counts=raw_counts,
        dedup_counts=dedup_counts,
        merged_rows=merged_rows,
        merged_cols=merged_cols,
        df=cleaned,
        target_stats=target_stats,
        tier_counts=tier_counts,
        area_summary=area_summary,
        outliers_df=outliers_df,
    )


def run_chi_square_analysis(df: pd.DataFrame) -> ChiSquareSummary:
    """Compute Chi-Square independence tests against binary NIOSH REL (<85 vs >=85 dBA)
    and verify NORA Sector vs NAICS Code structural collinearity."""
    target_cat = pd.cut(
        df[TARGET_COL],
        bins=[0, NIOSH_REL_THRESHOLD, np.inf],
        labels=["Safe (<85)", "Exceeds (>=85)"],
        right=False,
    )

    results: list[ChiSquareFeatureResult] = []
    for feat in CATEGORICAL_PILLARS:
        contingency = pd.crosstab(df[feat], target_cat)
        chi2, p_val, dof, _ = chi2_contingency(contingency)
        results.append(
            ChiSquareFeatureResult(
                feature=feat,
                chi2=float(chi2),
                p_value=float(p_val),
                dof=int(dof),
                unique_count=int(df[feat].nunique()),
            )
        )

    results.sort(key=lambda r: r.chi2, reverse=True)

    nora_naics = pd.crosstab(df["NORA Sector"], df["NAICS Code"])
    chi2_nn, p_nn, dof_nn, _ = chi2_contingency(nora_naics)

    return ChiSquareSummary(
        features=results,
        collinearity_nora_vs_naics={
            "chi2": float(chi2_nn),
            "p_value": float(p_nn),
            "dof": int(dof_nn),
        },
    )


def stratified_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.Index, pd.Index]:
    """Deterministic per-class stratified train/test split matching StratifiedShuffleSplit."""
    rs = np.random.RandomState(random_state)
    y_binary = (
        df["y_binary"].to_numpy()
        if "y_binary" in df.columns
        else np.where(df[TARGET_COL] < NIOSH_REL_THRESHOLD, "Safe", "Not Safe")
    )

    n_total = len(df)
    n_test_total = int(np.ceil(test_size * n_total))
    train_pos: list[int] = []
    test_pos: list[int] = []

    # Sorted class order ('Not Safe', 'Safe') with proportional allocation
    classes = sorted(np.unique(y_binary).tolist())
    counts = [int(np.sum(y_binary == cls)) for cls in classes]
    raw_alloc = [n_test_total * (c / n_total) for c in counts]
    alloc = [int(np.floor(x)) for x in raw_alloc]
    remainder = n_test_total - sum(alloc)
    if remainder > 0:
        remainders = sorted(
            range(len(classes)),
            key=lambda i: raw_alloc[i] - alloc[i],
            reverse=True,
        )
        for i in remainders[:remainder]:
            alloc[i] += 1

    for cls, n_test_cls in zip(classes, alloc):
        stratum_pos = np.flatnonzero(y_binary == cls)
        perm = rs.permutation(stratum_pos)
        test_pos.extend(perm[:n_test_cls].tolist())
        train_pos.extend(perm[n_test_cls:].tolist())

    tr_arr = np.asarray(train_pos, dtype=np.int64)
    te_arr = np.asarray(test_pos, dtype=np.int64)
    tr_arr = tr_arr[rs.permutation(len(tr_arr))]
    te_arr = te_arr[rs.permutation(len(te_arr))]

    return df.index[tr_arr], df.index[te_arr]
