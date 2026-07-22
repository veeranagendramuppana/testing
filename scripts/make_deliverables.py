#!/usr/bin/env python3
"""Builds the CLAUDE.md-required deliverables from a completed search_loop.py
run: figures 1-5 (Nature style), run_manifest.json. Reads outputs/results_grid.csv
and outputs/final_summary.json; does not re-run any model fitting except the
lightweight refits needed for the champion-diagnostics and parity panels.
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import (load_and_preprocess, make_champion_pipeline, metrics_dict,
                     bootstrap_metric_ci, HIGH_PCE_THRESHOLD, BIN_LABELS,
                     BEST_SO_FAR_HIGHPCE_CV_RMSE, RANDOM_STATE)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
THR = HIGH_PCE_THRESHOLD

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "black": "#000000", "grey": "#999999"}
PALETTE = [OI["blue"], OI["orange"], OI["green"], OI["red"], OI["purple"],
           OI["sky"], OI["yellow"], OI["grey"]]
MM = 1 / 25.4
SINGLE_COL, DOUBLE_COL = 89 * MM, 183 * MM

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})


def panel_label(ax, letter, dx=-0.12, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left")


def save_figure(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight")
    print(f"[fig] {name}.png / .pdf")
    plt.close(fig)


d = load_and_preprocess()
X_train, X_test = d["X_train"], d["X_test"]
y_train, y_test = d["y_train"], d["y_test"]
y, bin_edges = d["y"], d["bin_edges"]
hi_test_mask = (y_test >= THR).values
y_hi_test = np.asarray(y_test)[hi_test_mask]
n_hi_test = int(hi_test_mask.sum())

results_grid = pd.read_csv(os.path.join(OUTPUT_DIR, "results_grid.csv"))
with open(os.path.join(OUTPUT_DIR, "final_summary.json")) as fh:
    final_summary = json.load(fh)

# =============================================================================
# FIGURE 1 — dataset / imbalance overview
# =============================================================================
BIN_COLORS = {"<6": OI["grey"], "6-12": OI["sky"], ">12": OI["orange"]}
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.42))
ax = axes[0]
bins_hist = np.linspace(y.min(), y.max(), 30)
ax.hist([y[y < 6], y[(y >= 6) & (y < 12)], y[y >= 12]], bins=bins_hist, stacked=True,
        color=[BIN_COLORS[b] for b in BIN_LABELS], edgecolor="white", linewidth=0.3,
        label=[f"{b}%" for b in BIN_LABELS])
for t in (6, 12):
    ax.axvline(t, color=OI["black"], ls="--", lw=0.6)
ax.set_xlabel("PCE (%)"); ax.set_ylabel("Devices")
ax.legend(title="PCE bin", loc="upper right")
panel_label(ax, "a")

ax = axes[1]
ybin_tr = pd.cut(y_train, bins=bin_edges, labels=BIN_LABELS, include_lowest=True)
ybin_te = pd.cut(y_test, bins=bin_edges, labels=BIN_LABELS, include_lowest=True)
cnt_tr = ybin_tr.value_counts().reindex(BIN_LABELS)
cnt_te = ybin_te.value_counts().reindex(BIN_LABELS)
xpos = np.arange(len(BIN_LABELS)); w = 0.38
b1 = ax.bar(xpos - w / 2, cnt_tr.values, w, color=OI["blue"], label="Train")
b2 = ax.bar(xpos + w / 2, cnt_te.values, w, color=OI["orange"], label="Test")
for bars in (b1, b2):
    ax.bar_label(bars, fontsize=6, padding=1)
ax.set_xticks(xpos, BIN_LABELS); ax.set_xlabel("PCE bin (%)")
ax.set_ylabel("Devices"); ax.legend()
panel_label(ax, "b")
fig.tight_layout()
save_figure(fig, "figure1_dataset_and_imbalance")

# =============================================================================
# FIGURE 2 — model-selection funnel (prior rounds -> this loop's champion)
# =============================================================================
STEP2_HIGHPCE_CV_RMSE = {  # transcribed, Round 2 (see docs/prior_rounds_log.txt)
    "CatBoost": 1.2966, "GradientBoosting": 1.3168, "HistGradientBoosting": 1.3400,
    "KNN": 1.3629, "XGBoost": 1.3676, "LightGBM": 1.4422, "Bagging": 1.4564,
    "ExtraTrees": 1.4570, "RandomForest": 1.4886, "DecisionTree": 1.8557,
}
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.5))
ax = axes[0]
srt = pd.Series(STEP2_HIGHPCE_CV_RMSE).sort_values(ascending=False)
colors = [OI["orange"] if m == "CatBoost" else OI["blue"] for m in srt.index]
ax.barh(srt.index, srt.values, color=colors, height=0.6)
ax.set_xlabel("Round-2 CV out-of-fold high-PCE RMSE (%)")
ax.legend(handles=[Patch(color=OI["orange"], label="best_so_far (this loop)")], fontsize=5.5)
panel_label(ax, "a", dx=-0.34)

ax = axes[1]
grid = results_grid.dropna(subset=["cv_highpce_rmse"]).copy()
grid = grid[grid["family"] != "Uncertainty quantification (new)"]
grid = grid[grid["cv_highpce_rmse"].notna()]
srt2 = grid.sort_values("candidate")
colors2 = [OI["green"] if p else OI["grey"] for p in srt2["beats_best_so_far"]]
labels2 = [f"C{i}: {n[:22]}" for i, n in zip(srt2["candidate"], srt2["name"])]
ax.barh(labels2, srt2["cv_highpce_rmse"], color=colors2, height=0.6)
ax.axvline(BEST_SO_FAR_HIGHPCE_CV_RMSE, color=OI["red"], ls="--", lw=0.8,
          label=f"best_so_far ({BEST_SO_FAR_HIGHPCE_CV_RMSE:.3f}%)")
ax.set_xlabel("This loop's CV high-PCE RMSE (%)")
ax.tick_params(axis="y", labelsize=5)
ax.legend(handles=[Patch(color=OI["green"], label="Promoted"),
                   Patch(color=OI["grey"], label="Negative result"),
                   Patch(facecolor="none", edgecolor=OI["red"], label="best_so_far")],
          fontsize=5, loc="lower right")
panel_label(ax, "b", dx=-0.34)
fig.tight_layout()
save_figure(fig, "figure2_model_selection_funnel")

# =============================================================================
# FIGURE 3 — champion diagnostics (final champion, refit once on full train)
# =============================================================================
import joblib
champion_model = joblib.load(os.path.join(OUTPUT_DIR, "saved_models", "final_model.pkl"))
test_pred = champion_model.predict(X_test)
train_pred = champion_model.predict(X_train)

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.46))
ax = axes[0]
ax.scatter(y_train, train_pred, s=8, alpha=0.3, color=OI["grey"], linewidths=0,
          label=f"Train (R2={metrics_dict(y_train, train_pred)['R2']:.3f})")
bins_test = pd.cut(y_test, bins=bin_edges, labels=BIN_LABELS, include_lowest=True)
for b in BIN_LABELS:
    m = (bins_test == b).values
    ax.scatter(np.asarray(y_test)[m], test_pred[m], s=14, alpha=0.9, color=BIN_COLORS[b],
              edgecolor="k", linewidth=0.25, label=f"Test {b}%")
lims = [float(y.min()) - 0.5, float(y.max()) + 0.5]
ax.plot(lims, lims, "--", color=OI["black"], lw=0.7)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Measured PCE (%)"); ax.set_ylabel("Predicted PCE (%)")
ax.set_title(f"{final_summary['champion'][:28]}: test R2="
             f"{metrics_dict(y_test, test_pred)['R2']:.3f}", fontsize=6.5)
ax.legend(loc="upper left", fontsize=5)
panel_label(ax, "a")

ax = axes[1]
resid = np.asarray(y_test) - test_pred
for b in BIN_LABELS:
    m = (bins_test == b).values
    ax.scatter(np.asarray(y_test)[m], resid[m], s=12, alpha=0.85, color=BIN_COLORS[b],
              edgecolor="k", linewidth=0.25)
ax.axhline(0, color=OI["red"], ls="--", lw=0.8)
ax.set_xlabel("Measured PCE (%)"); ax.set_ylabel("Residual (%)")
panel_label(ax, "b")
fig.tight_layout()
save_figure(fig, "figure3_champion_diagnostics")

# =============================================================================
# FIGURE 4 — this-loop strategy grid (CV high-PCE RMSE, incl. Round-1/2/3 context)
# =============================================================================
fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.42))
plot_df = grid.sort_values("cv_highpce_rmse")
colors4 = [OI["green"] if p else OI["blue"] for p in plot_df["beats_best_so_far"]]
ax.bar(range(len(plot_df)), plot_df["cv_highpce_rmse"], color=colors4)
ax.axhline(BEST_SO_FAR_HIGHPCE_CV_RMSE, color=OI["red"], ls="--", lw=0.8,
          label=f"Established best_so_far ({BEST_SO_FAR_HIGHPCE_CV_RMSE:.3f}%, "
                f"Round 2 CatBoost)")
ax.set_xticks(range(len(plot_df)), [f"C{c}" for c in plot_df["candidate"]], fontsize=6)
ax.set_ylabel("CV out-of-fold high-PCE RMSE (%)")
ax.set_xlabel("Candidate (this loop, new-ideas table)")
ax.legend(fontsize=5.5)
panel_label(ax, "", dx=-0.06)
fig.tight_layout()
save_figure(fig, "figure4_strategy_grid")

# =============================================================================
# FIGURE 5 — final parity + bootstrap distribution vs Round-2 baseline
# =============================================================================
baseline_model = make_champion_pipeline(d["numerical_cols"], d["categorical_cols"])
baseline_model.fit(X_train, y_train)
baseline_test_pred = baseline_model.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.46))
ax = axes[0]
ax.scatter(y_hi_test, baseline_test_pred[hi_test_mask], s=12, color=OI["grey"],
          alpha=0.75, linewidths=0, zorder=2, label="Round-2 CatBoost baseline")
ax.scatter(y_hi_test, test_pred[hi_test_mask], s=18, color=OI["orange"], edgecolor="k",
          linewidth=0.3, zorder=3, label=final_summary["champion"][:28])
lims2 = [float(y_hi_test.min()) - 0.4, float(y_hi_test.max()) + 0.4]
ax.plot(lims2, lims2, "--", color=OI["black"], lw=0.7)
ax.set_xlim(lims2)
ax.set_xlabel("Measured PCE (%)"); ax.set_ylabel("Predicted PCE (%)")
ax.set_title(f"High-PCE test (n={n_hi_test}): R2={final_summary['test_highpce_r2']:.3f}"
            f" (95% CI {final_summary['test_highpce_r2_ci'][0]:.2f} to "
            f"{final_summary['test_highpce_r2_ci'][1]:.2f})", fontsize=6)
ax.legend(loc="upper left", fontsize=5.5)
panel_label(ax, "a")

ax = axes[1]
rng = np.random.default_rng(RANDOM_STATE + 1)
deltas = []
pc, pb = test_pred[hi_test_mask], baseline_test_pred[hi_test_mask]
for _ in range(2000):
    idx = rng.integers(0, n_hi_test, n_hi_test)
    if len(np.unique(y_hi_test[idx])) < 2:
        continue
    deltas.append(metrics_dict(y_hi_test[idx], pc[idx])["R2"] - metrics_dict(y_hi_test[idx], pb[idx])["R2"])
deltas = np.asarray(deltas)
ax.hist(deltas, bins=40, color=OI["blue"], alpha=0.75)
ax.axvline(0, color=OI["black"], lw=0.8)
ax.axvline(float(np.mean(deltas)), color=OI["orange"], ls="--", lw=1.0,
          label=f"mean Delta R2={float(np.mean(deltas)):.3f}")
ax.set_xlabel("Bootstrap Delta R2 (champion - baseline), high-PCE test")
ax.set_ylabel("Count")
ax.legend(fontsize=5.5)
panel_label(ax, "b")
fig.tight_layout()
save_figure(fig, "figure5_final_parity_and_bootstrap")

# =============================================================================
# run_manifest.json
# =============================================================================
import sklearn, xgboost, lightgbm, catboost
manifest = dict(
    random_state=RANDOM_STATE,
    co_targets_excluded=["VOC", "JSC", "FF"],
    test_size=0.20,
    high_pce_threshold=THR,
    bin_edges_labels=BIN_LABELS,
    n_cv_folds=5,
    selection_metric="CV out-of-fold high-PCE RMSE, training split only",
    improvement_margin_rmse=0.02,
    budget=20,
    n_candidates_used=int(final_summary["n_candidates_used"]),
    best_so_far_initial_rmse=BEST_SO_FAR_HIGHPCE_CV_RMSE,
    final_champion=final_summary["champion"],
    final_champion_cv_highpce_rmse=final_summary["champion_cv_highpce_rmse"],
    outcome=final_summary["outcome"],
    test_highpce_r2=final_summary["test_highpce_r2"],
    test_highpce_r2_ci=final_summary["test_highpce_r2_ci"],
    paired_bootstrap_p_improvement=final_summary["p_improvement"],
    n_highpce_test=final_summary["n_highpce_test"],
    versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                 pandas=pd.__version__, sklearn=sklearn.__version__,
                 xgboost=xgboost.__version__, lightgbm=lightgbm.__version__,
                 catboost=catboost.__version__),
)
with open(os.path.join(OUTPUT_DIR, "run_manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=2)
print("\n[manifest] outputs/run_manifest.json written")
print("DONE.")
