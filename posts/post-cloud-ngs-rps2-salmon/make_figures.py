"""Generate publication-ready QC and PCA figures following holtzy/dataviz-skills."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

qc = pd.read_csv(os.path.join(DATA_DIR, "qc_summary.csv"))
samples = pd.read_csv(os.path.join(DATA_DIR, "samplesheet.csv"))
tpm = pd.read_csv(os.path.join(DATA_DIR, "gene_tpm_matrix.csv"), index_col=0)

# Consistent editorial palette (colorblind-safe, high contrast on warm white)
BG = "#FCFBF9"
INK = "#1F2933"
MUTED = "#52606D"
GRID = "#E4E7EB"
COL_WT = "#2B5C8F"
COL_MUT = "#C8553D"
COL_Q30 = "#2A9D8F"

RCPARAMS = {
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": INK,
}

# =============================================================================
# FIGURE 1: Editorial 2-panel QC summary (Horizontal Bars + Cleveland Dot Plot)
# =============================================================================
qc_sorted = (
    qc.assign(geno_order=qc["genotype"].map({"WT": 0, "Rps2_A226Y": 1}))
    .sort_values(["geno_order", "total_reads"], ascending=[True, True])
    .reset_index(drop=True)
)

# Add a small visual gap between Rps2_A226Y (bottom) and WT (top)
y_positions = []
y = 0.0
prev_g = None
for g in qc_sorted["genotype"]:
    if prev_g is not None and g != prev_g:
        y += 0.9
    y_positions.append(y)
    y += 1.0
    prev_g = g
qc_sorted["y"] = y_positions

with plt.rc_context(RCPARAMS):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 6.8), sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.14},
    )
    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.12, right=0.96)

    bar_colors = [COL_WT if g == "WT" else COL_MUT for g in qc_sorted["genotype"]]
    reads_m = qc_sorted["total_reads"] / 1e6
    mean_reads = reads_m.mean()

    # Panel A: Sequencing Depth (zero baseline strictly preserved)
    ax1.barh(qc_sorted["y"], reads_m, height=0.68, color=bar_colors, alpha=0.92, zorder=3)
    ax1.axvline(mean_reads, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax1.text(
        mean_reads + 0.6, max(y_positions) + 0.72,
        f"Mean: {mean_reads:.1f}M", fontsize=8.5, color=MUTED, fontweight="bold", va="bottom",
    )
    for yi, val in zip(qc_sorted["y"], reads_m):
        ax1.text(
            val + 0.6, yi, f"{val:.1f}M", va="center", ha="left", fontsize=8.5, color=INK,
            bbox=dict(facecolor=BG, edgecolor="none", pad=0.8), zorder=5,
        )

    ax1.set_xlim(0, 50)
    ax1.set_yticks(qc_sorted["y"])
    ax1.set_yticklabels(qc_sorted["sample_id"], fontsize=9.5, fontweight="medium")
    ax1.set_xlabel("Total Sequencing Reads (Millions)", fontsize=9.5, labelpad=8)
    ax1.set_title("Sequencing Depth", loc="left", fontsize=11, fontweight="bold", pad=10, color=INK)

    # Panel B: Cleveland Dot Plot (position-encoded, zoomed 90-97% is honest & informative)
    for yi, mapped, q30, col in zip(
        qc_sorted["y"], qc_sorted["percent_mapped"], qc_sorted["q30_rate_pct"], bar_colors
    ):
        ax2.hlines(yi, mapped, q30, color="#CBD2D9", linewidth=1.8, zorder=2)
        ax2.scatter(mapped, yi, s=65, color=col, edgecolors="white", linewidth=0.8, zorder=4)
        ax2.scatter(q30, yi, s=55, color=COL_Q30, marker="D", edgecolors="white", linewidth=0.7, zorder=4)
        ax2.text(mapped - 0.16, yi, f"{mapped:.1f}%", va="center", ha="right", fontsize=8.0, color=col, fontweight="medium")
        ax2.text(q30 + 0.15, yi, f"{q30:.1f}%", va="center", ha="left", fontsize=8.0, color=COL_Q30)

    ax2.set_xlim(90.5, 96.9)
    ax2.set_xlabel("Percentage (%)", fontsize=9.5, labelpad=8)
    ax2.set_title("Salmon Mapping Rate (●) vs. Q30 Base Quality (◆)", loc="left", fontsize=11, fontweight="bold", pad=10, color=INK)

    # Shared clean styling (holtzy matplotlib rules)
    for ax in (ax1, ax2):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBD2D9")
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.7)

    # Group labels along left margin
    wt_mid = qc_sorted.loc[qc_sorted["genotype"] == "WT", "y"].mean()
    mut_mid = qc_sorted.loc[qc_sorted["genotype"] == "Rps2_A226Y", "y"].mean()
    ax1.text(-9.5, wt_mid, "WT\n(n = 8)", color=COL_WT, fontweight="bold", fontsize=9.5, va="center", ha="center")
    ax1.text(-9.5, mut_mid, "Rps2\nA226Y\n(n = 6)", color=COL_MUT, fontweight="bold", fontsize=9.5, va="center", ha="center")

    # Editorial Title, Subtitle, Caption
    fig.text(
        0.04, 0.945,
        "All 14 mouse liver libraries pass QC with 92–94% Salmon mapping and ≥94.9% Q30",
        fontsize=13.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.04, 0.898,
        "Bulk single-end RNA-seq (51 bp, unstranded) across WT (blue) and Rps2 A226Y (red) livers — 525.5M total reads processed in Google Colab",
        fontsize=9.8, color=MUTED,
    )
    fig.text(
        0.04, 0.025,
        "Pipeline: fastp 0.23.4 + salmon 1.10.2 (--validateMappings --seqBias) against Ensembl Mus musculus GRCm39 (release 115). Dot plot axis zoomed to 90.5–96.9% to show inter-sample spread.",
        fontsize=8.2, color=MUTED,
    )

    out1 = os.path.join(BASE_DIR, "fig1_salmon_qc_holtzy.png")
    fig.savefig(out1, dpi=220, facecolor=BG)
    plt.close(fig)
    print("Saved:", out1)

# =============================================================================
# FIGURE 2: Editorial PCA of Mouse Liver Transcriptomes (log2 TPM)
# =============================================================================
keep = (tpm >= 1.0).sum(axis=1) >= 4
log_tpm = np.log2(tpm.loc[keep] + 1.0)
top_genes = log_tpm.var(axis=1).nlargest(2000).index
X = log_tpm.loc[top_genes].T

pca = PCA(n_components=2)
coords = pca.fit_transform(X)
var1, var2 = pca.explained_variance_ratio_ * 100

pca_df = pd.DataFrame({
    "sample_id": X.index,
    "PC1": coords[:, 0],
    "PC2": coords[:, 1],
}).merge(samples[["sample_id", "genotype", "lane"]], on="sample_id")

def draw_cov_ellipse(ax, x_vals, y_vals, color, n_std=1.8):
    if len(x_vals) < 3:
        return
    cov = np.cov(x_vals, y_vals)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-6))
    ell = Ellipse(
        xy=(np.mean(x_vals), np.mean(y_vals)),
        width=w, height=h, angle=theta,
        facecolor=color, edgecolor=color, alpha=0.10, linewidth=1.2, zorder=1,
    )
    ax.add_patch(ell)

with plt.rc_context(RCPARAMS):
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.11, right=0.95)

    ax.axhline(0, color=GRID, linewidth=0.9, linestyle="--", zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.9, linestyle="--", zorder=0)

    for geno, col, label_txt in [
        ("WT", COL_WT, "Wild-type (WT, n = 8)"),
        ("Rps2_A226Y", COL_MUT, "Rps2 A226Y mutant (n = 6)"),
    ]:
        sub = pca_df[pca_df["genotype"] == geno]
        draw_cov_ellipse(ax, sub["PC1"].values, sub["PC2"].values, col)
        ax.scatter(
            sub["PC1"], sub["PC2"], s=110, color=col,
            edgecolors="white", linewidth=1.1, zorder=4, label=label_txt,
        )
        # Group centroid label
        cx, cy = sub["PC1"].mean(), sub["PC2"].mean()
        ax.scatter(cx, cy, s=160, color=col, marker="X", edgecolors="white", linewidth=1.0, zorder=5)

    # Explicit non-overlapping label offsets (verified visually)
    custom_offsets = {
        "mut_29": (8, 2),
        "mut_32": (8, 5),
        "mut_07": (8, 8),
        "mut_15": (-44, 2),
        "mut_11": (8, -10),
        "mut_05": (-42, -10),
        "wtcr_06": (8, 6),
        "wtcr_28": (-46, 6),
        "wtcr_04": (8, -10),
        "wtcr_24": (-14, -15),
        "wtcr_21": (-8, 9),
        "wtcr_13": (-10, -15),
        "wtcr_14": (8, 5),
        "wtcr_33": (-46, 5),
    }
    for _, r in pca_df.iterrows():
        dx, dy = custom_offsets.get(r["sample_id"], (6, 5))
        ax.annotate(
            r["sample_id"], (r["PC1"], r["PC2"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, color=INK, zorder=6,
        )

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD2D9")
    ax.spines[["left", "bottom"]].set_linewidth(0.8)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.7)

    ax.set_xlabel(f"PC1 ({var1:.1f}% variance explained)", fontsize=10, labelpad=8)
    ax.set_ylabel(f"PC2 ({var2:.1f}% variance explained)", fontsize=10, labelpad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)

    fig.text(
        0.05, 0.935,
        "Rps2 A226Y shifts liver transcriptomes along PC1, with biological spread on PC2",
        fontsize=12.4, fontweight="bold", color=INK,
    )
    fig.text(
        0.05, 0.882,
        f"PCA of log2(TPM + 1) on top 2,000 variable genes ({keep.sum():,} genes ≥ 1 TPM in ≥ 4 samples; × = group centroids)",
        fontsize=9.1, color=MUTED,
    )
    fig.text(
        0.05, 0.025,
        "Quantified via Salmon 1.10.2 against Ensembl GRCm39 (release 115) on Google Colab. Shaded ellipses show 1.8σ group spread.",
        fontsize=8.2, color=MUTED,
    )

    out2 = os.path.join(BASE_DIR, "fig2_liver_pca_holtzy.png")
    fig.savefig(out2, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Saved: {out2} | PC1={var1:.1f}%, PC2={var2:.1f}%, expressed_genes={keep.sum()}")
