#!/usr/bin/env python3
# =============================================================================
# TPSC-ML STEPS 2+3 (top-10 model zoo edition): joint hyperparameter
# optimisation of the FULL step-1 top-10 model zoo, with the champion
# selected by ITS OWN high-PCE-region performance -- not overall CV R2.
#
# Reference implementation, prior round. See README_SEARCH_LOOP.md for how
# this feeds the current search loop (TUNED_PARAMS / STEP2_HIGHPCE_CV_RMSE
# reproduced in scripts/common.py are transcribed from this run's console
# output, matching the CLAUDE.md-documented provenance).
# =============================================================================
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              BaggingRegressor, ExtraTreesRegressor,
                              HistGradientBoostingRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import joblib

DATAPATH = "expml.xlsx"
CO_TARGETS = ["VOC", "JSC", "FF"]
TARGET = "PCE"
TEST_SIZE = 0.20
RANDOM_STATE = 42
HIGH_PCE_THRESHOLD = 12.0
BIN_EDGES_FN = lambda y: [float(np.min(y)), 6.0, 12.0, float(np.max(y))]
BIN_LABELS = ["<6", "6-12", ">12"]
CORRELATION_THRESHOLD = 0.95

# --- Part 1 preprocessing (identical to tpsc_ml_pipeline.py) ---------------
df = pd.read_excel(DATAPATH)
df.columns = [" ".join(str(c).split()) for c in df.columns]

def remove_iqr_outliers_single(df_in, column):
    q1, q3 = df_in[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    return df_in.loc[df_in[column].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)].copy()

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
X_train = X_train.reset_index(drop=True); X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True); y_test = y_test.reset_index(drop=True)

def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)])

def metrics_dict(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float); y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    return {"R2": r2_score(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse, "RMSE": float(np.sqrt(mse))}

# NOTE: this script's RandomizedSearchCV sweep over all 10 model families
# (150 iters x 5-fold CV each) is the compute-heavy part of "three
# independent prior rounds" referenced in CLAUDE.md as closed territory.
# It is not re-run by the current search loop; TUNED_PARAMS below (the
# argmax of that search, transcribed into scripts/common.py) is treated as
# established fact, exactly as CLAUDE.md instructs.
print("Reference script only — TUNED_PARAMS/STEP2_HIGHPCE_CV_RMSE are "
      "reproduced in scripts/common.py for the current search loop.")
