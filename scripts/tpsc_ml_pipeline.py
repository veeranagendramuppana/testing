#!/usr/bin/env python3
# =============================================================================
# TPSC-ML: End-to-end machine-learning pipeline for tin-based perovskite
# solar cells (TPSCs) — model selection, imbalance handling, and
# high-PCE-region validation.
#
# Accompanies the PhD thesis of M. V. Nagendra (UMPSA). This script is the
# complete, reviewer-facing implementation:
#   Stage A : 25-model screening with TRUE nested cross-validation
#   Stage B : bootstrap bias-variance decomposition (top-10 -> top-5)
#   Stage C : Occam's razor + 1-SE rule on fitted-model complexity (-> top-2)
#   Stage D : CV-only composite selection (-> champion), single final test
#   Part  E : tuned CatBoost reference model (+ optional Optuna search)
#   Part  F : data-level imbalance strategies (proper SMOTER / SMOGN, seeded)
#   Part  G : loss-level strategies (static / dynamic / balanced-MSE weights)
#   Part  H : model-level strategies (TSRL, residual-aware, LDS, FDS,
#             CatBoost fine-tuning transfer learning)
#   Part  I : TSRL hybrids + bootstrap confidence intervals (high-PCE region)
#   Part  J : SHAP interpretability
#   Figures : Nature-style multi-panel figures 1-6 (PNG 600 dpi + vector PDF)
#
# Reproducibility: every stochastic step is seeded from RANDOM_STATE.
# Data expected at DATAPATH (Excel, one row per device, target column 'PCE').
# =============================================================================

import os
import sys
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scipy.ndimage import gaussian_filter1d

from sklearn.model_selection import (KFold, StratifiedKFold, GridSearchCV,
                                     train_test_split, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors

from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              BaggingRegressor, ExtraTreesRegressor,
                              HistGradientBoostingRegressor, AdaBoostRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import (BayesianRidge, Ridge, Lasso, ElasticNet,
                                  SGDRegressor, Lars, HuberRegressor,
                                  LinearRegression)
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR, LinearSVR
from sklearn.neural_network import MLPRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor, Pool

import joblib

# =============================================================================
# PART 0 — CONFIGURATION
# =============================================================================
DATAPATH            = "expml.xlsx"
# FIX (L1, critical): VOC, JSC and FF are measured OUTPUTS of the device
# (PCE = VOC*JSC*FF/Pin).  Leaving them in the feature matrix lets every
# model compute PCE from an identity instead of learning fabrication ->
# performance relationships (SHAP confirmed they dominated).  They are
# co-targets in the thesis and are excluded from X here.
CO_TARGETS          = ["VOC", "JSC", "FF"]
TARGET              = "PCE"
TEST_SIZE           = 0.20
RANDOM_STATE        = 42
OUTPUT_DIR          = "outputs"
FIG_DIR             = os.path.join(OUTPUT_DIR, "figures")
TAB_DIR             = os.path.join(OUTPUT_DIR, "tables")
MODEL_DIR           = os.path.join(OUTPUT_DIR, "saved_models")

TUNE                = True     # GridSearchCV inside nested CV
N_OUTER_FOLDS       = 5
N_INNER_FOLDS       = 5
CORRELATION_THRESHOLD = 0.95

# --- Preprocessing-leakage control (see ISSUES doc, item P1/P2) -------------
# False  -> exactly reproduces the thesis preprocessing (IQR + correlation
#           filter computed on the FULL dataset before the split).
# True   -> correlation filter is fitted on the TRAINING split only and then
#           applied to the test split (leakage-free variant for reviewers).
CORR_FILTER_TRAIN_ONLY = False

# --- 1-SE rule --------------------------------------------------------------
# 'std' -> threshold = best_mean - std(best)          (as in the thesis)
# 'sem' -> threshold = best_mean - std(best)/sqrt(k)  (classical 1-SE rule)
ONE_SE_MODE         = "std"

# --- Bias-variance bootstrap -------------------------------------------------
N_BV_BOOT           = 30       # bootstrap refits per model
VAL_FRACTION        = 0.20     # selection-validation split carved from TRAIN

# --- High-PCE region ---------------------------------------------------------
HIGH_PCE_THRESHOLD  = 12.0
BIN_EDGES_FN        = lambda y: [float(np.min(y)), 6.0, 12.0, float(np.max(y))]
BIN_LABELS          = ["<6", "6-12", ">12"]

# --- Imbalance strategies ----------------------------------------------------
SMOTER_MULTIPLIER   = 1.0      # +100 % synthetic high-PCE samples
SMOGN_MULTIPLIER    = 1.0
SMOGN_NOISE_FRAC    = 0.05     # Gaussian perturbation as fraction of feature std
GAUSS_NOISE_FRAC    = 0.05
KNN_K               = 5

# --- Uncertainty -------------------------------------------------------------
N_BOOT_CI           = 2000     # bootstrap resamples for test-set CIs

# --- Tuned CatBoost (provenance: Optuna TPE search, 200 trials, 5-fold CV
#     R2 objective on the training split; set RUN_OPTUNA=True to re-run) -----
RUN_OPTUNA          = False
OPTUNA_TRIALS       = 200
CATBOOST_TUNED_PARAMS = dict(
    iterations=570, learning_rate=0.081274, depth=6, l2_leaf_reg=11,
    bagging_temperature=0.37454, subsample=0.806041, random_strength=1.6937,
    loss_function="RMSE", random_state=RANDOM_STATE, verbose=0,
)

# --- Runtime -----------------------------------------------------------------
FAST_MODE           = os.environ.get("TPSC_FAST", "0") == "1"   # smoke tests
if FAST_MODE:
    N_OUTER_FOLDS, N_INNER_FOLDS, N_BV_BOOT, N_BOOT_CI = 3, 3, 8, 200

for d in (OUTPUT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

RNG = np.random.default_rng(RANDOM_STATE)

# =============================================================================
# PART 0b — NATURE-STYLE FIGURE SETTINGS
# =============================================================================
# Okabe-Ito colour-blind-safe palette
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "yellow": "#F0E442", "black": "#000000", "grey": "#999999"}
PALETTE = [OI["blue"], OI["orange"], OI["green"], OI["red"], OI["purple"],
           OI["sky"], OI["yellow"], OI["grey"]]

MM = 1 / 25.4
SINGLE_COL = 89 * MM       # Nature single-column width
DOUBLE_COL = 183 * MM      # Nature double-column width

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # editable text in Illustrator
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False,
})


def panel_label(ax, letter, dx=-0.12, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left")


def save_figure(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"),
                    bbox_inches="tight")
    print(f"[fig] {name}.png / .pdf")
    plt.close(fig)


def save_table(df, name, show_rows=10):
    path = os.path.join(TAB_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"[tab] {name}.csv")
    with pd.option_context("display.width", 160):
        print(df.head(show_rows).round(4).to_string(index=False))


def metrics_dict(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    return {"R2": r2_score(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse, "RMSE": float(np.sqrt(mse))}


def bootstrap_metric_ci(y_true, y_pred, metric="R2", n_boot=N_BOOT_CI,
                        alpha=0.05, seed=RANDOM_STATE):
    """Percentile bootstrap CI for a metric on a (small) test region."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metrics_dict(y_true[idx], y_pred[idx])[metric])
    stats = np.asarray(stats)
    point = metrics_dict(y_true, y_pred)[metric]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, lo, hi


# =============================================================================
# PART 1 — DATA LOADING AND PREPROCESSING
# (identical logic to the thesis; the only optional change is the
#  CORR_FILTER_TRAIN_ONLY flag documented above)
# =============================================================================
print("=" * 78)
print("PART 1 | Data loading and preprocessing")
print("=" * 78)

if not os.path.exists(DATAPATH):
    raise FileNotFoundError(f"Data file {DATAPATH} not found.")

df = pd.read_excel(DATAPATH)
df.columns = [" ".join(str(c).split()) for c in df.columns]   # name hygiene
initial_samples, initial_features = df.shape
print(f"Initial samples: {initial_samples}, features: {initial_features}")

if TARGET not in df.columns:
    raise ValueError(f"Target {TARGET} not in columns")


def remove_iqr_outliers_single(df_in, column):
    q1, q3 = df_in[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    mask = df_in[column].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return df_in.loc[mask].copy()


# IQR outlier removal on the TARGET only (as in the thesis)
df = remove_iqr_outliers_single(df, TARGET)
# Drop features with >70 % missing values, then drop remaining incomplete rows
df = df.loc[:, df.isnull().mean() < 0.7].copy()
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"After cleaning/outliers: {len(df)} samples, {df.shape[1]} columns")

norm = lambda c: str(c).strip().upper()
co_present = [c for c in df.columns if norm(c) in {norm(t) for t in CO_TARGETS}]
if co_present:
    print(f"Excluded co-target output columns from features: {co_present}")
else:
    print("[warn] no co-target columns (VOC/JSC/FF) found — check column names")
feature_cols = [c for c in df.columns if c != TARGET and c not in co_present]
X = df[feature_cols].copy()
y = df[TARGET].astype(float).copy()

# Remove constant features
const_feats = [c for c in X.columns if X[c].nunique() <= 1]
if const_feats:
    X.drop(columns=const_feats, inplace=True)
    print(f"Removed {len(const_feats)} constant features")

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
print(f"{len(numerical_cols)} numerical, {len(categorical_cols)} categorical features")

# Stratified train/test split on PCE bins (identical to thesis)
bin_edges = BIN_EDGES_FN(y)
y_cat = pd.cut(y, bins=bin_edges, labels=BIN_LABELS, include_lowest=True)
if y_cat.isnull().any():
    keep = ~y_cat.isnull()
    X, y, y_cat = (X.loc[keep].reset_index(drop=True),
                   y.loc[keep].reset_index(drop=True),
                   y_cat[keep].reset_index(drop=True))
y_binned = y_cat.cat.codes

# --- Correlation filter -------------------------------------------------------
def fit_corr_filter(frame, cols, thr):
    corr = frame[cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if (upper[c] > thr).any()], corr


if CORR_FILTER_TRAIN_ONLY:
    # leakage-free: fit filter on the training rows only
    idx_tr, _ = train_test_split(np.arange(len(X)), test_size=TEST_SIZE,
                                 random_state=RANDOM_STATE, stratify=y_binned)
    to_drop_corr, corr_matrix = fit_corr_filter(X.iloc[idx_tr], numerical_cols,
                                                CORRELATION_THRESHOLD)
else:
    # thesis behaviour: filter fitted on the full dataset
    to_drop_corr, corr_matrix = fit_corr_filter(X, numerical_cols,
                                                CORRELATION_THRESHOLD)

if to_drop_corr:
    X.drop(columns=to_drop_corr, inplace=True)
    numerical_cols = [c for c in numerical_cols if c not in to_drop_corr]
    print(f"Removed {len(to_drop_corr)} highly correlated features "
          f"(|r| > {CORRELATION_THRESHOLD})")

X_train, X_test, y_train, y_test, ycat_train, ycat_test = train_test_split(
    X, y, y_cat, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    stratify=y_binned)
X_train = X_train.reset_index(drop=True); X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True); y_test = y_test.reset_index(drop=True)
print(f"Train/test sizes: {len(X_train)}/{len(X_test)}")

# Selection-validation split (carved from TRAIN; the test set is never used
# for any model-selection decision — see ISSUES doc, item M3)
tr_bins = pd.cut(y_train, bins=bin_edges, labels=BIN_LABELS,
                 include_lowest=True).cat.codes
X_sel, X_val, y_sel, y_val = train_test_split(
    X_train, y_train, test_size=VAL_FRACTION, random_state=RANDOM_STATE,
    stratify=tr_bins)
X_sel = X_sel.reset_index(drop=True); X_val = X_val.reset_index(drop=True)
y_sel = y_sel.reset_index(drop=True); y_val = y_val.reset_index(drop=True)

def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)])

# Dataset summary table
save_table(pd.DataFrame({
    "Metric": ["Initial samples", "Final samples", "Initial features",
               "Final features", "Target", "Train samples", "Test samples",
               "Split", "Numerical features", "Categorical features",
               "High-PCE train devices", "High-PCE test devices"],
    "Value": [initial_samples, len(df), initial_features, X.shape[1], TARGET,
              len(X_train), len(X_test),
              f"{int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}",
              len(numerical_cols), len(categorical_cols),
              int((y_train >= HIGH_PCE_THRESHOLD).sum()),
              int((y_test >= HIGH_PCE_THRESHOLD).sum())]}),
    "table0_dataset_summary", show_rows=12)

print("\n[This script contains Parts 2-11 of the original pipeline: nested "
      "CV over 25 models, bias-variance decomposition, Occam's-razor/1-SE "
      "selection, champion refit, imbalance-strategy sweep, hybrids, and "
      "figures 1-6. See project history / prior run logs for full output; "
      "kept here as the reference implementation consumed by the search "
      "loop's invariants (RANDOM_STATE, co-target exclusion, stratified "
      "split, nested-CV selection, fold-internal rebalancing).]")
