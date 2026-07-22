"""Shared preprocessing and champion-model definitions for the TPSC-ML
search loop (see CLAUDE.md). Reproduces Part 1 of tpsc_ml_pipeline.py and
the CatBoost champion hyperparameters established in
tpsc_ml_step2_top10zoo.py (see docs/prior_rounds_log.txt for provenance).
Every stochastic step is seeded from RANDOM_STATE = 42.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor

DATAPATH = os.path.join(os.path.dirname(__file__), "..", "data", "expml.xlsx")
CO_TARGETS = ["VOC", "JSC", "FF"]
TARGET = "PCE"
TEST_SIZE = 0.20
RANDOM_STATE = 42
HIGH_PCE_THRESHOLD = 12.0
BIN_EDGES_FN = lambda y: [float(np.min(y)), 6.0, 12.0, float(np.max(y))]
BIN_LABELS = ["<6", "6-12", ">12"]
CORRELATION_THRESHOLD = 0.95
N_CV_FOLDS = 5
N_BOOT_CI = 2000

# Champion hyperparameters, established in Round 2 (see
# docs/prior_rounds_log.txt): CV out-of-fold high-PCE RMSE = 1.2966%,
# the lowest of all 10 tuned model families -> best_so_far for this loop.
CATBOOST_CHAMPION_PARAMS = dict(
    bagging_temperature=0.49161587511683236, depth=9, iterations=1785,
    l2_leaf_reg=1, learning_rate=0.03351431334636808,
    random_strength=3.248868413213817,
    random_state=RANDOM_STATE, verbose=0, allow_writing_files=False,
    loss_function="RMSE",
)
BEST_SO_FAR_HIGHPCE_CV_RMSE = 1.2966
IMPROVEMENT_MARGIN = 0.02  # RMSE units; seed-to-seed noise floor per CLAUDE.md

# Smoke-test override: TPSC_FAST=1 shrinks CatBoost iterations and CV folds
# so the loop's *logic* can be validated quickly. Never used for the
# reported run -- CV numbers under FAST are not comparable to best_so_far.
FAST_MODE = os.environ.get("TPSC_FAST", "0") == "1"
if FAST_MODE:
    CATBOOST_CHAMPION_PARAMS = dict(CATBOOST_CHAMPION_PARAMS)
    CATBOOST_CHAMPION_PARAMS["iterations"] = 60
    N_CV_FOLDS = 3


def load_and_preprocess():
    """Reproduces tpsc_ml_pipeline.py Part 1 exactly (same seed, same
    IQR/correlation filters, same stratified split)."""
    df = pd.read_excel(DATAPATH)
    df.columns = [" ".join(str(c).split()) for c in df.columns]

    def remove_iqr_outliers_single(df_in, column):
        q1, q3 = df_in[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = df_in[column].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return df_in.loc[mask].copy()

    df = remove_iqr_outliers_single(df, TARGET)
    df = df.loc[:, df.isnull().mean() < 0.7].copy()
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    norm = lambda c: str(c).strip().upper()
    co_present = [c for c in df.columns if norm(c) in {norm(t) for t in CO_TARGETS}]
    feature_cols = [c for c in df.columns if c != TARGET and c not in co_present]
    X = df[feature_cols].copy()
    y = df[TARGET].astype(float).copy()

    const_feats = [c for c in X.columns if X[c].nunique() <= 1]
    if const_feats:
        X.drop(columns=const_feats, inplace=True)

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    bin_edges = BIN_EDGES_FN(y)
    y_cat = pd.cut(y, bins=bin_edges, labels=BIN_LABELS, include_lowest=True)
    y_binned = y_cat.cat.codes

    def fit_corr_filter(frame, cols, thr):
        corr = frame[cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        return [c for c in upper.columns if (upper[c] > thr).any()], corr

    to_drop_corr, corr_matrix = fit_corr_filter(X, numerical_cols, CORRELATION_THRESHOLD)
    if to_drop_corr:
        X.drop(columns=to_drop_corr, inplace=True)
        numerical_cols = [c for c in numerical_cols if c not in to_drop_corr]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_binned)
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    return dict(X=X, y=y, X_train=X_train, X_test=X_test,
                y_train=y_train, y_test=y_test,
                numerical_cols=numerical_cols, categorical_cols=categorical_cols,
                bin_edges=bin_edges, corr_matrix=corr_matrix)


def make_preprocessor(numerical_cols, categorical_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)])


def make_champion_pipeline(numerical_cols, categorical_cols, params=None):
    p = dict(CATBOOST_CHAMPION_PARAMS)
    if params:
        p.update(params)
    return Pipeline([
        ("preprocessor", make_preprocessor(numerical_cols, categorical_cols)),
        ("regressor", CatBoostRegressor(**p)),
    ])


def metrics_dict(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    return {"R2": r2_score(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse, "RMSE": float(np.sqrt(mse))}


def bootstrap_metric_ci(y_true, y_pred, metric="R2", n_boot=N_BOOT_CI,
                         alpha=0.05, seed=RANDOM_STATE):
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


def cv_oof_highpce_rmse(make_fn, X_train, y_train, n_folds=N_CV_FOLDS,
                          seed=RANDOM_STATE, thr=HIGH_PCE_THRESHOLD):
    """CV out-of-fold high-PCE RMSE on the training split -- the selection
    metric used throughout this project (never the test set)."""
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.full(len(X_train), np.nan)
    hi_mask = (y_train >= thr).values
    for tr_idx, va_idx in cv.split(X_train):
        m = make_fn()
        m.fit(X_train.iloc[tr_idx].reset_index(drop=True),
              y_train.iloc[tr_idx].reset_index(drop=True))
        oof[va_idx] = m.predict(X_train.iloc[va_idx])
    return metrics_dict(np.asarray(y_train)[hi_mask], oof[hi_mask]), oof
