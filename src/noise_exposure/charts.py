"""Publication-quality 300-DPI Matplotlib chart suite for the NIOSH Noise Exposure project."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noise_exposure.config import (
    CHARTS_DIR,
    MAE_BENCHMARK_DBA,
    NIOSH_REL_THRESHOLD,
    OHS_PALETTE,
    OSHA_PEL_THRESHOLD,
    PROJECT_ROOT,
    TARGET_COL,
)
from noise_exposure.data_pipeline import ChiSquareSummary, PipelineData
from noise_exposure.models import ModelResults


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _resolve_charts_dir(output_dir: Path | None = None) -> Path:
    target = output_dir if output_dir is not None else (PROJECT_ROOT / CHARTS_DIR)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _plot_noise_distribution(data: PipelineData, out_dir: Path) -> Path:
    vals = data.df[TARGET_COL].to_numpy(dtype=np.float64)
    stats = data.target_stats

    fig = plt.figure(figsize=(12.5, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.35], hspace=0.14)
    ax_hist = fig.add_subplot(gs[0])
    ax_box = fig.add_subplot(gs[1], sharex=ax_hist)

    bins = np.arange(50.0, 120.0, 2.5)
    counts, edges = np.histogram(vals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges) * 0.92

    bar_colors = []
    for left_edge in edges[:-1]:
        if left_edge < NIOSH_REL_THRESHOLD - 1e-9:
            bar_colors.append(OHS_PALETTE["safe"])
        elif left_edge < OSHA_PEL_THRESHOLD - 1e-9:
            bar_colors.append(OHS_PALETTE["warning"])
        else:
            bar_colors.append(OHS_PALETTE["danger"])

    ax_hist.bar(centers, counts, width=widths, color=bar_colors, edgecolor="white", linewidth=0.7, alpha=0.92)
    ax_hist.axvline(NIOSH_REL_THRESHOLD, color=OHS_PALETTE["navy"], linestyle="--", linewidth=1.8)
    ax_hist.axvline(OSHA_PEL_THRESHOLD, color=OHS_PALETTE["crimson"], linestyle=":", linewidth=1.8)

    y_max = float(counts.max()) * 1.15
    ax_hist.set_ylim(0, y_max)
    ax_hist.text(
        NIOSH_REL_THRESHOLD - 0.8,
        y_max * 0.92,
        "NIOSH REL\n85.0 dBA",
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color=OHS_PALETTE["navy"],
    )
    ax_hist.text(
        OSHA_PEL_THRESHOLD + 0.8,
        y_max * 0.92,
        "OSHA PEL\n90.0 dBA",
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        color=OHS_PALETTE["crimson"],
    )

    exceed_pct = 100.0 * stats["not_safe_count"] / stats["count"]
    summary_text = (
        f"n = {stats['count']:,} workers\n"
        f"Mean = {stats['mean']:.2f} dBA (SD = {stats['std']:.2f})\n"
        f"Median = {stats['median']:.2f} dBA (IQR = {stats['q1']:.1f}–{stats['q3']:.1f})\n"
        f"Exceeding NIOSH REL: {stats['not_safe_count']:,} ({exceed_pct:.1f}%)\n"
        f"Skewness = {stats['skew']:.3f}"
    )
    ax_hist.text(
        0.02,
        0.95,
        summary_text,
        transform=ax_hist.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # Legend patches
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=OHS_PALETTE["safe"], label=f"Safe (<85 dBA): {data.tier_counts['safe']}"),
        Patch(facecolor=OHS_PALETTE["warning"], label=f"Warning (85–90 dBA): {data.tier_counts['warning']}"),
        Patch(facecolor=OHS_PALETTE["danger"], label=f"Danger (>=90 dBA): {data.tier_counts['danger']}"),
    ]
    ax_hist.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
    ax_hist.set_ylabel("Worker Measurements (Count)")
    ax_hist.set_title("Personal Noise Exposure Distribution & Regulatory Compliance Tiers (NIOSH HHE, n = 1,479)")
    ax_hist.grid(axis="y", color=OHS_PALETTE["grid"], linestyle="-", linewidth=0.6)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    plt.setp(ax_hist.get_xticklabels(), visible=False)

    # Bottom boxplot
    bp = ax_box.boxplot(
        vals,
        vert=False,
        widths=0.42,
        showfliers=True,
        patch_artist=True,
        boxprops=dict(facecolor="#DBEAFE", color=OHS_PALETTE["navy"], linewidth=1.3),
        medianprops=dict(color=OHS_PALETTE["crimson"], linewidth=2.2),
        whiskerprops=dict(color=OHS_PALETTE["slate"], linewidth=1.2),
        capprops=dict(color=OHS_PALETTE["slate"], linewidth=1.2),
        flierprops=dict(marker="o", markersize=4, markerfacecolor=OHS_PALETTE["amber"], markeredgecolor=OHS_PALETTE["navy"], alpha=0.75),
    )
    _ = bp
    ax_box.axvline(NIOSH_REL_THRESHOLD, color=OHS_PALETTE["navy"], linestyle="--", linewidth=1.4, alpha=0.7)
    ax_box.axvline(OSHA_PEL_THRESHOLD, color=OHS_PALETTE["crimson"], linestyle=":", linewidth=1.4, alpha=0.7)
    ax_box.set_ylim(0.35, 1.95)
    ax_box.set_yticks([])

    stat_annotations = [
        ("Min", stats["min"], OHS_PALETTE["slate"]),
        ("Q1", stats["q1"], OHS_PALETTE["navy"]),
        ("Median", stats["median"], OHS_PALETTE["crimson"]),
        ("Q3", stats["q3"], OHS_PALETTE["navy"]),
        ("Max", stats["max"], OHS_PALETTE["slate"]),
    ]
    for label, x_val, col in stat_annotations:
        ax_box.annotate(
            f"{label}\n{x_val:.1f}",
            xy=(x_val, 1.05),
            xytext=(x_val, 1.68),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold" if label == "Median" else "normal",
            color=col,
            arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.9),
        )

    ax_box.text(
        0.02,
        0.15,
        f"1.5× IQR Bounds: [{stats['iqr_lower']:.1f}, {stats['iqr_upper']:.1f}] dBA | {stats['outlier_count']} domain-valid outliers retained",
        transform=ax_box.transAxes,
        fontsize=8.5,
        color=OHS_PALETTE["slate"],
    )
    ax_box.set_xlabel("NIOSH REL Time-Weighted Average (dBA)")
    ax_box.set_xlim(48, 120)
    ax_box.grid(axis="x", color=OHS_PALETTE["grid"], linewidth=0.6)
    ax_box.spines["top"].set_visible(False)
    ax_box.spines["right"].set_visible(False)

    out_path = out_dir / "01_noise_distribution_compliance.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_sector_and_noise_type_risk(data: PipelineData, out_dir: Path) -> Path:
    df = data.df.copy()
    df["exceeds"] = (df[TARGET_COL] >= NIOSH_REL_THRESHOLD).astype(int)

    sector_grp = (
        df.groupby("NORA Sector", as_index=False)
        .agg(total=("exceeds", "size"), exceed=("exceeds", "sum"), mean_dba=(TARGET_COL, "mean"))
    )
    sector_grp["pct_exceed"] = 100.0 * sector_grp["exceed"] / sector_grp["total"]
    sector_grp = sector_grp.sort_values("pct_exceed", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.05]})

    colors = [
        OHS_PALETTE["danger"] if p >= 75.0 else OHS_PALETTE["warning"] if p >= 40.0 else OHS_PALETTE["safe"]
        for p in sector_grp["pct_exceed"]
    ]
    y_pos = np.arange(len(sector_grp))
    ax1.barh(y_pos, sector_grp["pct_exceed"], color=colors, height=0.62, alpha=0.92)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sector_grp["NORA Sector"], fontsize=9.5)
    ax1.set_xlim(0, 122)
    ax1.set_xlabel("Share Exceeding NIOSH REL >= 85 dBA (%)")
    ax1.set_title("A. Exceedance Rate & Sample Volume by NORA Sector")
    ax1.grid(axis="x", color=OHS_PALETTE["grid"], linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for idx, row in enumerate(sector_grp.itertuples(index=False)):
        ax1.text(
            row.pct_exceed + 1.5,
            idx,
            f"{row.pct_exceed:.1f}% ({row.exceed}/{row.total})",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )

    # Panel B: Noise Type exposure distributions
    noise_order = (
        df.groupby("Noise type (C/IMP/I)")[TARGET_COL]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )
    noise_labels_map = {
        "C": "C (Continuous)",
        "I": "I (Intermittent)",
        "C/I": "C/I (Cont. + Interm.)",
        "IMP": "IMP (Impulse)",
        "IMP/I": "IMP/I (Impulse + Interm.)",
    }
    rng = np.random.default_rng(42)
    box_data = [df.loc[df["Noise type (C/IMP/I)"] == nt, TARGET_COL].to_numpy() for nt in noise_order]

    bp = ax2.boxplot(
        box_data,
        vert=False,
        widths=0.45,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor="#E2E8F0", color=OHS_PALETTE["navy"], linewidth=1.2),
        medianprops=dict(color=OHS_PALETTE["crimson"], linewidth=2.0),
        whiskerprops=dict(color=OHS_PALETTE["slate"], linewidth=1.1),
        capprops=dict(color=OHS_PALETTE["slate"], linewidth=1.1),
    )
    _ = bp

    for idx, (nt, vals) in enumerate(zip(noise_order, box_data), start=1):
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        point_colors = np.where(
            vals >= OSHA_PEL_THRESHOLD,
            OHS_PALETTE["danger"],
            np.where(vals >= NIOSH_REL_THRESHOLD, OHS_PALETTE["warning"], OHS_PALETTE["safe"]),
        )
        ax2.scatter(vals, np.full(len(vals), idx) + jitter, c=point_colors, s=11, alpha=0.45, edgecolors="none")
        ax2.text(
            125.5,
            idx,
            f"n={len(vals)}",
            va="center",
            ha="right",
            fontsize=8.8,
            color=OHS_PALETTE["slate"],
            fontweight="bold",
        )

    ax2.axvline(NIOSH_REL_THRESHOLD, color=OHS_PALETTE["navy"], linestyle="--", linewidth=1.6, label="NIOSH REL (85 dBA)")
    ax2.axvline(OSHA_PEL_THRESHOLD, color=OHS_PALETTE["crimson"], linestyle=":", linewidth=1.6, label="OSHA PEL (90 dBA)")
    ax2.set_yticks(np.arange(1, len(noise_order) + 1))
    ax2.set_yticklabels([noise_labels_map.get(nt, nt) for nt in noise_order], fontsize=9.5)
    ax2.set_xlim(48, 127)
    ax2.set_xlabel("NIOSH REL (dBA)")
    ax2.set_title("B. Exposure Distribution by Noise Pattern")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    ax2.grid(axis="x", color=OHS_PALETTE["grid"], linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Occupational Noise Risk Landscape Across Sectors & Acoustic Regimes", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.48)
    out_path = out_dir / "02_sector_and_noise_type_risk.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_chi_square_importance(chi_summary: ChiSquareSummary, out_dir: Path) -> Path:
    feats = list(reversed(chi_summary.features))
    names = [
        f"{f.feature}\n({f.unique_count} categories)" + (" [Dropped: Collinear]" if f.feature == "NORA Sector" else "")
        for f in feats
    ]
    chi_vals = [f.chi2 for f in feats]
    colors = [OHS_PALETTE["amber"] if f.feature == "NORA Sector" else OHS_PALETTE["navy"] for f in feats]

    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    y_pos = np.arange(len(feats))
    ax.barh(y_pos, chi_vals, color=colors, height=0.56, alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0, max(chi_vals) * 1.28)
    ax.set_xlabel("Pearson Chi-Square Statistic (χ²) vs. Binary NIOSH REL (<85 vs >=85 dBA)")
    ax.set_title("Feature Selection by Chi-Square Independence & Multicollinearity Audit")
    ax.grid(axis="x", color=OHS_PALETTE["grid"], linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for idx, f in enumerate(feats):
        p_str = f"{f.p_value:.2e}" if f.p_value > 0 else "< 1e-300"
        ax.text(
            f.chi2 + 18,
            idx,
            f"χ² = {f.chi2:,.2f}  (df={f.dof}, p={p_str})",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )

    col_info = chi_summary.collinearity_nora_vs_naics
    callout = (
        "Collinearity Check (NORA Sector vs NAICS Code)\n"
        f"χ² = {col_info['chi2']:,.2f} | df = {col_info['dof']} | p ≈ 0.0\n"
        "Decision: Drop NORA Sector to prevent redundancy;\n"
        "retain granular 6-digit NAICS Code (37 sectors)."
    )
    ax.text(
        0.98,
        0.08,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFBEB", edgecolor=OHS_PALETTE["amber"], linewidth=1.1),
    )

    fig.tight_layout()
    out_path = out_dir / "03_chi_square_feature_importance.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_depth_sweep(results: ModelResults, out_dir: Path) -> Path:
    sweep_df = pd.DataFrame(results.depth_sweep)
    depths = sweep_df["depth"].to_numpy()
    train_acc = sweep_df["train_acc"].to_numpy() * 100.0
    test_acc = sweep_df["test_acc"].to_numpy() * 100.0
    recall_ns = sweep_df["recall_not_safe"].to_numpy() * 100.0
    auc_vals = sweep_df["roc_auc"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))

    ax1.axvspan(3, 7, color="#CCFBF1", alpha=0.45, label="Optimal Generalization Zone (Depth 3–7)")
    ax1.plot(depths, train_acc, marker="o", markersize=4.5, color=OHS_PALETTE["navy"], linewidth=2.0, label="Train Accuracy (%)")
    ax1.plot(depths, test_acc, marker="s", markersize=4.8, color=OHS_PALETTE["teal"], linewidth=2.2, label="Test Accuracy (%)")
    ax1.plot(depths, recall_ns, marker="^", markersize=5.0, color=OHS_PALETTE["crimson"], linewidth=2.0, linestyle="-.", label="Recall: Not Safe (%)")

    ax1.axhline(85.0, color=OHS_PALETTE["crimson"], linestyle=":", linewidth=1.3, alpha=0.8)
    ax1.axhline(80.0, color=OHS_PALETTE["slate"], linestyle="--", linewidth=1.2, alpha=0.7)
    ax1.text(14.8, 85.4, "MSc Target Recall >= 85%", ha="right", va="bottom", fontsize=8.2, color=OHS_PALETTE["crimson"])
    ax1.text(14.8, 80.4, "MSc Target Acc >= 80%", ha="right", va="bottom", fontsize=8.2, color=OHS_PALETTE["slate"])

    marker_offsets = {
        5: (4.35, 83.2),
        7: (7.45, 86.2),
    }
    for d_mark in (5, 7):
        row = sweep_df.loc[sweep_df["depth"] == d_mark].iloc[0]
        ax1.scatter([d_mark], [row["test_acc"] * 100.0], s=85, facecolors="none", edgecolors=OHS_PALETTE["navy"], linewidths=2.0, zorder=5)
        tx, ty = marker_offsets[d_mark]
        ax1.annotate(
            f"D{d_mark}: {row['test_acc']*100:.1f}%",
            xy=(d_mark, row["test_acc"] * 100.0),
            xytext=(tx, ty),
            fontsize=8.3,
            fontweight="bold",
            color=OHS_PALETTE["navy"],
            arrowprops=dict(arrowstyle="->", color=OHS_PALETTE["navy"], lw=0.9, shrinkA=0, shrinkB=4),
        )

    ax1.set_xticks(depths)
    ax1.set_ylim(75, 97)
    ax1.set_xlabel("Maximum Tree Depth")
    ax1.set_ylabel("Classification Score (%)")
    ax1.set_title("A. Bias–Variance & Safety Recall Across Tree Depths (1–15)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
    ax1.grid(True, color=OHS_PALETTE["grid"], linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.axvspan(3, 7, color="#CCFBF1", alpha=0.45, label="Optimal Zone (Depth 3–7)")
    ax2.plot(depths, auc_vals, marker="D", markersize=5.0, color=OHS_PALETTE["navy"], linewidth=2.2, label="Test ROC AUC")
    ax2.axhline(0.75, color=OHS_PALETTE["amber"], linestyle="--", linewidth=1.4, label="MSc Target AUC >= 0.75")

    best_idx = int(np.argmax(auc_vals))
    ax2.annotate(
        f"Peak AUC = {auc_vals[best_idx]:.4f}\n(Depth {depths[best_idx]})",
        xy=(depths[best_idx], auc_vals[best_idx]),
        xytext=(depths[best_idx] + 1.1, auc_vals[best_idx] - 0.035),
        fontsize=8.8,
        fontweight="bold",
        color=OHS_PALETTE["navy"],
        arrowprops=dict(arrowstyle="->", color=OHS_PALETTE["navy"], lw=1.0),
    )

    ax2.set_xticks(depths)
    ax2.set_ylim(0.72, 0.98)
    ax2.set_xlabel("Maximum Tree Depth")
    ax2.set_ylabel("ROC AUC")
    ax2.set_title("B. Discriminative Ranking Performance (ROC AUC)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    ax2.grid(True, color=OHS_PALETTE["grid"], linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Enhanced Target + Label Encoding Decision Tree Depth Sweep", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "04_depth_sweep_bias_variance.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _draw_confusion_matrix(ax: plt.Axes, cm: list[list[int]], title: str) -> None:
    arr = np.asarray(cm, dtype=np.int64)
    row_sums = arr.sum(axis=1, keepdims=True)
    pct = np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=float), where=row_sums > 0) * 100.0

    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    labels = ["Safe\n(<85)", "Not Safe\n(>=85)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(title, fontsize=10.8)

    cell_roles = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = arr[i, j]
            p_val = pct[i, j]
            txt_color = "white" if p_val > 55 else "#0F172A"
            ax.text(
                j,
                i,
                f"{cell_roles[i][j]}: {val}\n({p_val:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=10,
                fontweight="bold",
            )


def _plot_roc_and_confusion_comparison(results: ModelResults, out_dir: Path) -> Path:
    b7 = results.baseline_depth7_metrics
    e5 = results.enhanced_depth5_metrics
    e7 = results.enhanced_depth7_metrics

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

    _draw_confusion_matrix(
        ax1,
        b7["confusion_matrix"],
        f"A. Baseline Label Enc. (D7)\nAcc {b7['test_acc']*100:.1f}% | Recall {b7['recall_not_safe']*100:.1f}%",
    )
    _draw_confusion_matrix(
        ax2,
        e7["confusion_matrix"],
        f"B. Enhanced Target+Label (D7)\nAcc {e7['test_acc']*100:.1f}% | Recall {e7['recall_not_safe']*100:.1f}%",
    )

    ax3.plot(
        b7["roc_curve"]["fpr"],
        b7["roc_curve"]["tpr"],
        color=OHS_PALETTE["slate"],
        linewidth=2.0,
        linestyle="--",
        label=f"Baseline Label D7 (AUC = {b7['roc_auc']:.4f})",
    )
    ax3.plot(
        e5["roc_curve"]["fpr"],
        e5["roc_curve"]["tpr"],
        color=OHS_PALETTE["teal"],
        linewidth=2.2,
        label=f"Enhanced Target+Label D5 (AUC = {e5['roc_auc']:.4f})",
    )
    ax3.plot(
        e7["roc_curve"]["fpr"],
        e7["roc_curve"]["tpr"],
        color=OHS_PALETTE["navy"],
        linewidth=2.3,
        label=f"Enhanced Target+Label D7 (AUC = {e7['roc_auc']:.4f})",
    )
    ax3.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2, label="Random Baseline (AUC = 0.5000)")
    ax3.set_xlim(-0.02, 1.02)
    ax3.set_ylim(-0.02, 1.02)
    ax3.set_xlabel("False Positive Rate (1 − Specificity)")
    ax3.set_ylabel("True Positive Rate (Recall: Not Safe)")
    ax3.set_title("C. Test ROC Curves Comparison")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    ax3.grid(True, color=OHS_PALETTE["grid"], linewidth=0.6)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle("Baseline Label Encoding vs. Target-Encoded Decision Tree Validation (Test n = 444)", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_path = out_dir / "05_roc_and_confusion_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_regression_predicted_vs_actual(results: ModelResults, out_dir: Path) -> Path:
    y_actual = results.rf_test_actual
    y_pred = results.rf_test_pred
    residuals = y_pred - y_actual
    rf_m = results.random_forest_metrics

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    colors = np.where(
        y_actual >= OSHA_PEL_THRESHOLD,
        OHS_PALETTE["danger"],
        np.where(y_actual >= NIOSH_REL_THRESHOLD, OHS_PALETTE["warning"], OHS_PALETTE["safe"]),
    )

    ax1.scatter(y_actual, y_pred, c=colors, s=26, alpha=0.68, edgecolors="white", linewidth=0.35)
    grid_line = np.linspace(50, 118, 100)
    ax1.plot(grid_line, grid_line, color=OHS_PALETTE["navy"], linewidth=1.8, label="1:1 Ideal Fit")
    ax1.fill_between(
        grid_line,
        grid_line - MAE_BENCHMARK_DBA,
        grid_line + MAE_BENCHMARK_DBA,
        color="#DBEAFE",
        alpha=0.45,
        label=f"±{MAE_BENCHMARK_DBA:.1f} dBA Benchmark Band",
    )
    ax1.axvline(NIOSH_REL_THRESHOLD, color=OHS_PALETTE["slate"], linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.axhline(NIOSH_REL_THRESHOLD, color=OHS_PALETTE["slate"], linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.axvline(OSHA_PEL_THRESHOLD, color=OHS_PALETTE["crimson"], linestyle=":", linewidth=1.1, alpha=0.7)
    ax1.axhline(OSHA_PEL_THRESHOLD, color=OHS_PALETTE["crimson"], linestyle=":", linewidth=1.1, alpha=0.7)

    within_bench = 100.0 * float(np.mean(np.abs(residuals) <= MAE_BENCHMARK_DBA))
    metrics_box = (
        f"RF Ensemble (50 trees, depth=8)\n"
        f"MAE = {rf_m['mae']:.2f} dBA (Target <= {MAE_BENCHMARK_DBA:.1f})\n"
        f"RMSE = {rf_m['rmse']:.2f} dBA | R² = {rf_m['r2']:.3f}\n"
        f"3-Tier Acc = {rf_m['tier_accuracy']*100:.1f}%\n"
        f"REL Recall (>=85) = {rf_m['binary_exceedance_recall']*100:.1f}%"
    )
    ax1.text(
        0.03,
        0.97,
        metrics_box,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    from matplotlib.lines import Line2D

    tier_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OHS_PALETTE["safe"], markersize=7, label="Safe (<85 dBA)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OHS_PALETTE["warning"], markersize=7, label="Warning (85–90 dBA)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OHS_PALETTE["danger"], markersize=7, label="Danger (>=90 dBA)"),
    ]
    ax1.legend(handles=tier_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    ax1.set_xlim(50, 118)
    ax1.set_ylim(50, 118)
    ax1.set_xlabel("Actual NIOSH REL (dBA)")
    ax1.set_ylabel("Predicted NIOSH REL (dBA)")
    ax1.set_title("A. Continuous Noise Exposure Prediction vs. Actual")
    ax1.grid(True, color=OHS_PALETTE["grid"], linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Residual distribution
    ax2.axvspan(-MAE_BENCHMARK_DBA, MAE_BENCHMARK_DBA, color="#DBEAFE", alpha=0.5, label=f"Within ±{MAE_BENCHMARK_DBA:.1f} dBA ({within_bench:.1f}% of test)")
    hist_counts, _, _ = ax2.hist(residuals, bins=26, color=OHS_PALETTE["teal"], edgecolor="white", linewidth=0.7, alpha=0.9)
    ax2.set_ylim(0, float(np.max(hist_counts)) * 1.18)
    ax2.axvline(0.0, color=OHS_PALETTE["navy"], linestyle="--", linewidth=1.8, label="Zero Error")
    ax2.set_xlabel("Prediction Residual (Predicted − Actual dBA)")
    ax2.set_ylabel("Test Sample Count")
    ax2.set_title("B. Test Residual Error Distribution")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)
    ax2.grid(axis="y", color=OHS_PALETTE["grid"], linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Continuous NIOSH REL (dBA) Random Forest Regression Evaluation (Test n = 444)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "06_regression_predicted_vs_actual.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_charts(
    data: PipelineData,
    chi_summary: ChiSquareSummary,
    results: ModelResults,
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate all 6 300-DPI PNG charts and return their file paths."""
    _configure_style()
    out_dir = _resolve_charts_dir(output_dir)
    paths = [
        _plot_noise_distribution(data, out_dir),
        _plot_sector_and_noise_type_risk(data, out_dir),
        _plot_chi_square_importance(chi_summary, out_dir),
        _plot_depth_sweep(results, out_dir),
        _plot_roc_and_confusion_comparison(results, out_dir),
        _plot_regression_predicted_vs_actual(results, out_dir),
    ]
    return paths
