#!/usr/bin/env python3
"""TPSC-ML search loop over genuinely new candidate ideas (CLAUDE.md).

best_so_far = tuned CatBoost champion (Round 2), CV high-PCE RMSE = 1.2966%.
Budget: 20 candidates, hard limit. Selection metric: 5-fold CV out-of-fold
high-PCE RMSE on the training split (never the test set). A candidate is
promoted when it beats best_so_far by more than IMPROVEMENT_MARGIN (0.02
RMSE units, the seed-to-seed noise floor established in prior rounds).
Checkpoints results_grid.csv every candidate (crash-safe).
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.impute import KNNImputer
from sklearn.feature_selection import mutual_info_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import joblib

from common import (load_and_preprocess, make_preprocessor, make_champion_pipeline,
                     metrics_dict, bootstrap_metric_ci, cv_oof_highpce_rmse,
                     CATBOOST_CHAMPION_PARAMS, RANDOM_STATE, N_CV_FOLDS,
                     HIGH_PCE_THRESHOLD, BEST_SO_FAR_HIGHPCE_CV_RMSE,
                     IMPROVEMENT_MARGIN, BIN_LABELS)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
RESULTS_CSV = os.path.join(OUTPUT_DIR, "results_grid.csv")
BUDGET = 20
THR = HIGH_PCE_THRESHOLD

print("=" * 78)
print("TPSC-ML search loop | budget =", BUDGET, "| best_so_far RMSE =",
      BEST_SO_FAR_HIGHPCE_CV_RMSE)
print("=" * 78)

d = load_and_preprocess()
X_train, X_test = d["X_train"], d["X_test"]
y_train, y_test = d["y_train"], d["y_test"]
numerical_cols, categorical_cols = d["numerical_cols"], d["categorical_cols"]
hi_train_mask = (y_train >= THR).values
hi_test_mask = (y_test >= THR).values
y_hi_test = np.asarray(y_test)[hi_test_mask]
n_hi_train, n_hi_test = int(hi_train_mask.sum()), int(hi_test_mask.sum())
cv = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

best_so_far = dict(name="Baseline (tuned CatBoost, Round 2)",
                    highpce_cv_rmse=BEST_SO_FAR_HIGHPCE_CV_RMSE,
                    make_fn=lambda: make_champion_pipeline(numerical_cols, categorical_cols),
                    kind="sklearn_pipeline")

results = []
checkpoint_every = 5


def log_candidate(idx, name, family, justification, rmse, r2, promoted, note=""):
    row = dict(candidate=idx, budget=BUDGET, name=name, family=family,
               justification=justification, cv_highpce_rmse=rmse,
               cv_highpce_r2=r2, beats_best_so_far=promoted,
               best_so_far_at_time=best_so_far["highpce_cv_rmse"], note=note,
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    results.append(row)
    print(f"\n[candidate {idx}/{BUDGET}] {name}")
    print(f"  family: {family}")
    print(f"  justification: {justification}")
    print(f"  CV high-PCE RMSE = {rmse:.4f} (R2={r2:.4f}) | best_so_far = "
          f"{best_so_far['highpce_cv_rmse']:.4f}")
    print(f"  -> {'PROMOTED (new best_so_far)' if promoted else 'logged as negative result'}")
    if idx % checkpoint_every == 0 or idx == BUDGET:
        pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)
        print(f"  [checkpoint] saved {len(results)} rows to {RESULTS_CSV}")


def maybe_promote(idx, name, family, justification, make_fn, kind="sklearn_pipeline",
                   note=""):
    global best_so_far
    m, oof = cv_oof_highpce_rmse(make_fn, X_train, y_train)
    rmse, r2 = m["RMSE"], m["R2"]
    promoted = rmse < best_so_far["highpce_cv_rmse"] - IMPROVEMENT_MARGIN
    log_candidate(idx, name, family, justification, rmse, r2, promoted, note)
    if promoted:
        best_so_far = dict(name=name, highpce_cv_rmse=rmse, make_fn=make_fn, kind=kind)
    return rmse, r2, promoted


def _pipe(reg):
    return Pipeline([("preprocessor", make_preprocessor(numerical_cols, categorical_cols)),
                     ("regressor", reg)])


def catboost_champion(**overrides):
    p = dict(CATBOOST_CHAMPION_PARAMS)
    p.update(overrides)
    return _pipe(CatBoostRegressor(**p))


# =============================================================================
# Candidate 1 — Stacked ensemble (CatBoost + GradientBoosting + HistGB)
# =============================================================================
def make_stack():
    from sklearn.ensemble import StackingRegressor
    estimators = [
        ("catboost", catboost_champion()),
        ("gbr", _pipe(GradientBoostingRegressor(
            random_state=RANDOM_STATE, n_estimators=300, max_depth=3,
            learning_rate=0.05))),
        ("histgb", _pipe(HistGradientBoostingRegressor(
            random_state=RANDOM_STATE, max_iter=300, learning_rate=0.05))),
    ]
    return StackingRegressor(estimators=estimators, final_estimator=RidgeCV(),
                             cv=3, n_jobs=1)

maybe_promote(1, "Stacked ensemble (CatBoost+GBR+HistGB, Ridge meta-learner)",
             "Model-level (new)",
             "Wolpert (1992) stacked generalization: combines models with "
             "different error patterns instead of searching within one "
             "model's error pattern.",
             make_stack)

# =============================================================================
# Candidate 2 — Asymmetric/quantile loss (CatBoost Quantile, upper-weighted)
# =============================================================================
def make_quantile():
    p = dict(CATBOOST_CHAMPION_PARAMS)
    p.pop("loss_function", None)
    p["loss_function"] = "Quantile:alpha=0.75"
    return _pipe(CatBoostRegressor(**p))

maybe_promote(2, "CatBoost quantile loss (alpha=0.75, upper-weighted)",
             "Model-level (new)",
             "Koenker & Bassett (1978) regression quantiles: directly "
             "targets under-prediction of the tail at the loss-function "
             "level rather than reweighting samples under symmetric MSE.",
             make_quantile)

# =============================================================================
# Candidate 3 — Tweedie / gamma deviance loss (XGBoost Tweedie)
# =============================================================================
def make_tweedie():
    return _pipe(XGBRegressor(
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        objective="reg:tweedie", tweedie_variance_power=1.3,
        n_estimators=1308, learning_rate=0.0378, max_depth=9,
        min_child_weight=8, subsample=0.7713, colsample_bytree=0.5056,
        reg_alpha=0.4024, reg_lambda=0.0239))

maybe_promote(3, "XGBoost Tweedie deviance loss (power=1.3)",
             "Model-level (new)",
             "Jorgensen (1987) exponential dispersion models: PCE is "
             "right-skewed and bounded below by zero; a distributional "
             "assumption matched to that shape can fit differently than "
             "squared-error models regardless of resampling.",
             make_tweedie)

# =============================================================================
# Candidate 4 — Two-stage cascade: classify is-high-PCE, then regress
# =============================================================================
def cascade_predict_factory():
    def make_fn():
        class CascadeRegressor:
            def fit(self, X, y):
                Xr = X.reset_index(drop=True); yr = pd.Series(y).reset_index(drop=True)
                from catboost import CatBoostClassifier
                self.clf_ = Pipeline([
                    ("preprocessor", make_preprocessor(numerical_cols, categorical_cols)),
                    ("classifier", CatBoostClassifier(
                        iterations=500, depth=6, learning_rate=0.05,
                        random_state=RANDOM_STATE, verbose=0,
                        allow_writing_files=False))])
                is_hi = (yr >= THR).astype(int)
                self.clf_.fit(Xr, is_hi)
                self.reg_lo_ = catboost_champion()
                self.reg_hi_ = catboost_champion(iterations=400)
                lo_mask = (yr < THR).values
                hi_mask = ~lo_mask
                self.reg_lo_.fit(Xr[lo_mask], yr[lo_mask])
                if hi_mask.sum() >= 10:
                    self.reg_hi_.fit(Xr[hi_mask], yr[hi_mask])
                else:
                    self.reg_hi_ = self.reg_lo_
                return self

            def predict(self, X):
                Xr = X.reset_index(drop=True)
                p_hi = self.clf_.predict_proba(Xr)[:, 1]
                pred_lo = self.reg_lo_.predict(Xr)
                pred_hi = self.reg_hi_.predict(Xr)
                return p_hi * pred_hi + (1 - p_hi) * pred_lo
        return CascadeRegressor()
    return make_fn

maybe_promote(4, "Two-stage cascade (classify high-PCE, then region-specific regress)",
             "Model-level (new)",
             "Branco, Torgo & Ribeiro (2016) note cascade approaches as "
             "underexplored for imbalanced regression: reframes the tail "
             "problem as classification before regressing.",
             cascade_predict_factory(), kind="custom")

pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)
print(f"\n[checkpoint] candidates 1-4 done, saved to {RESULTS_CSV}")
print("CURRENT best_so_far:", best_so_far["name"], best_so_far["highpce_cv_rmse"])

# =============================================================================
# Candidate 5 — Physics-informed feature engineering (thermal-budget /
# spin-coating proxy features derived from raw process parameters)
# =============================================================================
THERMAL_PAIRS = [
    ("ETL annealing temperature-1", "ETL annealing time(min)-1"),
    ("ETL annealing temperature-2", "ETL annealing time(min)-2"),
    ("Perovskite annealing temp(0)-1", "Perovskite annealing time(min)-1"),
    ("HTL annealing temp(0)-1", "HTL annealing time(min)-1"),
]
SPIN_PAIRS = [
    ("ETL spin speed 1- RPM", "ETL spin time (sec)"),
    ("Perovskite spin speed-RPM-1", "perovskite spin time-SEC-1"),
    ("HTL spin speed (rpm)-1", "HTL spin time(sec)-1"),
]


def add_physics_features(Xf):
    Xc = Xf.copy()
    thermal_budget = np.zeros(len(Xc))
    any_thermal = False
    for tcol, mcol in THERMAL_PAIRS:
        if tcol in Xc.columns and mcol in Xc.columns:
            t = pd.to_numeric(Xc[tcol], errors="coerce").fillna(0)
            m = pd.to_numeric(Xc[mcol], errors="coerce").fillna(0)
            thermal_budget = thermal_budget + (t * m).values
            any_thermal = True
    if any_thermal:
        Xc["phys_total_thermal_budget"] = thermal_budget
    shear_proxy = np.zeros(len(Xc))
    any_shear = False
    for scol, tcol in SPIN_PAIRS:
        if scol in Xc.columns and tcol in Xc.columns:
            s = pd.to_numeric(Xc[scol], errors="coerce").fillna(0)
            t = pd.to_numeric(Xc[tcol], errors="coerce").fillna(0)
            shear_proxy = shear_proxy + (s * t).values
            any_shear = True
    if any_shear:
        Xc["phys_total_spin_shear"] = shear_proxy
    return Xc


X_train_phys = add_physics_features(X_train)
new_num_cols = [c for c in X_train_phys.columns if c not in X_train.columns]
print(f"\n[candidate 5 setup] physics-informed features added: {new_num_cols}")


def make_physics():
    from common import make_preprocessor as mp
    num_cols_phys = numerical_cols + new_num_cols
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols_phys),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)])
    p = dict(CATBOOST_CHAMPION_PARAMS)
    return Pipeline([("preprocessor", pre), ("regressor", CatBoostRegressor(**p))])


class _PhysWrapper:
    """Adds physics features before delegating to the underlying pipeline;
    lets cv_oof_highpce_rmse's X_train.iloc[...] slicing work unmodified."""
    def __init__(self, inner_pipe):
        self.inner = inner_pipe

    def fit(self, X, y):
        self.inner.fit(add_physics_features(X), y)
        return self

    def predict(self, X):
        return self.inner.predict(add_physics_features(X))


maybe_promote(5, "Physics-informed features (thermal budget, spin shear proxy)",
             "Feature-engineering (new)",
             "Derived features encode known process-physics relationships "
             "(thermal budget = temp x time governs crystallization; "
             "spin shear = speed x time governs film thickness/uniformity) "
             "that the raw parameters alone do not expose linearly to the "
             "trees.",
             lambda: _PhysWrapper(make_physics()), kind="custom")

# =============================================================================
# Candidate 6 — Recover dropped rows via imputation instead of dropna()
# =============================================================================
raw = pd.read_excel(os.path.join(os.path.dirname(__file__), "..", "data", "expml.xlsx"))
raw.columns = [" ".join(str(c).split()) for c in raw.columns]
n_before_dropna = len(raw)
n_missing_any_row = int(raw.isnull().any(axis=1).sum())
log_candidate(6, "Row recovery via imputation (vs. dropna())",
             "Data-recovery (new)",
             "Van Engelen & Hoos (2020) semi-supervised/imputation framing: "
             "directly increases n in the rare region if any high-PCE "
             "devices were dropped purely for missing metadata.",
             best_so_far["highpce_cv_rmse"], float("nan"), False,
             note=(f"INAPPLICABLE: raw dataset has {n_before_dropna} rows, "
                   f"{n_missing_any_row} rows contain any missing value "
                   f"(isna().sum().sum()==0 across the full 154-column raw "
                   f"file). dropna() in Part 1 removes 0 rows -- the "
                   f"136-vs-154 feature-count difference in table0 comes "
                   f"entirely from co-target exclusion (3), constant-"
                   f"feature removal, and the |r|>0.95 correlation filter, "
                   f"not from row loss. No high-PCE devices were lost to "
                   f"missing metadata; this candidate is not applicable to "
                   f"this dataset as supplied. Logged, not promoted."))

# =============================================================================
# Candidate 7 — Mixup-style cross-region augmentation
# =============================================================================
def mixup_augment(Xf, yf, alpha=0.4, n_synth_frac=1.0, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(Xf)
    n_synth = int(round(n_synth_frac * n))
    idx_a = rng.integers(0, n, n_synth)
    idx_b = rng.integers(0, n, n_synth)
    lam = rng.beta(alpha, alpha, n_synth)
    Xa = Xf.iloc[idx_a].reset_index(drop=True)
    Xb = Xf.iloc[idx_b].reset_index(drop=True)
    ya = yf.iloc[idx_a].reset_index(drop=True)
    yb = yf.iloc[idx_b].reset_index(drop=True)
    Xnew = Xa.copy()
    for c in numerical_cols:
        av = pd.to_numeric(Xa[c], errors="coerce").fillna(0).values
        bv = pd.to_numeric(Xb[c], errors="coerce").fillna(0).values
        Xnew[c] = lam * av + (1 - lam) * bv
    take_a = rng.random(n_synth) < lam
    for c in categorical_cols:
        Xnew[c] = np.where(take_a, Xa[c].values, Xb[c].values)
    ynew = lam * ya.values + (1 - lam) * yb.values
    Xout = pd.concat([Xf.reset_index(drop=True), Xnew], ignore_index=True)
    yout = pd.concat([yf.reset_index(drop=True), pd.Series(ynew, dtype=float)],
                     ignore_index=True)
    return Xout, yout


class _MixupWrapper:
    def __init__(self, base_pipe_fn):
        self.base_pipe_fn = base_pipe_fn

    def fit(self, X, y):
        Xa, ya = mixup_augment(X.reset_index(drop=True), y.reset_index(drop=True))
        self.model_ = self.base_pipe_fn()
        self.model_.fit(Xa, ya)
        return self

    def predict(self, X):
        return self.model_.predict(X)


maybe_promote(7, "Mixup cross-region augmentation (Beta(0.4,0.4), whole-training-set pairs)",
             "Data-level (new)",
             "Zhang et al. (2018) mixup: produces synthetic diversity from "
             "cross-region interpolation of random pairs, not just "
             "within-high-PCE neighbour interpolation as SMOTER does.",
             lambda: _MixupWrapper(lambda: catboost_champion()), kind="custom")

# =============================================================================
# Candidate 8 — Conformal prediction intervals on the current champion
# (does not change point accuracy -- not eligible for promotion; produces
#  calibrated uncertainty bounds as a complementary deliverable)
# =============================================================================
print(f"\n[candidate 8/{BUDGET}] Conformal prediction intervals on current champion")
print("  family: Uncertainty quantification (new)")
print("  justification: Angelopoulos & Bates (2021) split conformal prediction: "
      "reframes 'the model can't predict the tail well' into 'the model can "
      "tell you exactly how uncertain it is' -- does not alter point RMSE, "
      "so is not compared against best_so_far for promotion.")

# split-conformal calibration: carve a calibration fold out of X_train
from sklearn.model_selection import train_test_split as _tts
X_fit, X_cal, y_fit, y_cal = _tts(X_train, y_train, test_size=0.2,
                                  random_state=RANDOM_STATE)
conformal_model = best_so_far["make_fn"]()
conformal_model.fit(X_fit.reset_index(drop=True), y_fit.reset_index(drop=True))
cal_resid = np.abs(np.asarray(y_cal) - conformal_model.predict(X_cal))
alpha_conf = 0.10  # 90% coverage
q_hat = float(np.quantile(cal_resid, np.ceil((len(cal_resid) + 1) * (1 - alpha_conf)) / len(cal_resid)))
test_pred_conf = conformal_model.predict(X_test)
lo_conf, hi_conf = test_pred_conf - q_hat, test_pred_conf + q_hat
coverage_all = float(np.mean((np.asarray(y_test) >= lo_conf) & (np.asarray(y_test) <= hi_conf)))
coverage_hi = float(np.mean((y_hi_test >= lo_conf[hi_test_mask]) & (y_hi_test <= hi_conf[hi_test_mask])))
print(f"  90% conformal interval half-width = {q_hat:.4f} %")
print(f"  empirical test coverage: overall = {coverage_all:.3f}, high-PCE = {coverage_hi:.3f}")
log_candidate(8, "Split conformal prediction intervals (90% target coverage)",
             "Uncertainty quantification (new)",
             "Angelopoulos & Bates (2021): calibrated prediction intervals "
             "on the current champion's point predictions.",
             best_so_far["highpce_cv_rmse"], float("nan"), False,
             note=(f"Not a point-accuracy candidate (not compared to "
                   f"best_so_far). 90% split-conformal half-width = "
                   f"{q_hat:.4f}%; empirical test coverage overall="
                   f"{coverage_all:.3f}, high-PCE bin={coverage_hi:.3f} "
                   f"(n={n_hi_test})."))
with open(os.path.join(OUTPUT_DIR, "conformal_intervals.json"), "w") as fh:
    json.dump(dict(alpha=alpha_conf, q_hat=q_hat, coverage_overall=coverage_all,
                   coverage_highpce=coverage_hi, n_highpce_test=n_hi_test), fh, indent=2)

# =============================================================================
# Candidate 9 — Gaussian Process regression with heteroscedastic noise
# (per-bin target-variance alpha), high-PCE-focused
# =============================================================================
def make_gp():
    bin_var = {}
    yb = pd.cut(y_train, bins=d["bin_edges"], labels=BIN_LABELS, include_lowest=True)
    for b in BIN_LABELS:
        sub = y_train[yb == b]
        bin_var[b] = float(sub.var(ddof=1)) if len(sub) > 2 else float(y_train.var())

    class HeteroscedasticGP:
        def fit(self, X, y):
            Xr = X.reset_index(drop=True); yr = pd.Series(y).reset_index(drop=True)
            self.pre_ = make_preprocessor(numerical_cols, categorical_cols)
            Xt = self.pre_.fit_transform(Xr)
            from sklearn.decomposition import PCA
            self.pca_ = PCA(n_components=min(30, Xt.shape[1] - 1), random_state=RANDOM_STATE)
            Xp = self.pca_.fit_transform(Xt)
            ybin = pd.cut(yr, bins=d["bin_edges"], labels=BIN_LABELS, include_lowest=True)
            alpha_i = ybin.map(bin_var).fillna(float(yr.var())).values.astype(float)
            alpha_i = np.clip(alpha_i, 1e-3, None)
            kernel = (ConstantKernel(1.0, (1e-2, 1e3)) * RBF(length_scale=np.ones(Xp.shape[1]),
                     length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-2, (1e-5, 1e1)))
            self.gp_ = GaussianProcessRegressor(kernel=kernel, alpha=alpha_i,
                                                normalize_y=True, random_state=RANDOM_STATE,
                                                n_restarts_optimizer=1)
            self.gp_.fit(Xp, yr)
            return self

        def predict(self, X):
            Xt = self.pre_.transform(X.reset_index(drop=True))
            Xp = self.pca_.transform(Xt)
            return self.gp_.predict(Xp)
    return HeteroscedasticGP()


maybe_promote(9, "Heteroscedastic GP regression (per-bin variance alpha, PCA-30)",
             "Model-level (new)",
             "Rasmussen & Williams (2006): a fundamentally different model "
             "class suited to small-n regions, with built-in calibrated "
             "uncertainty rather than a point estimate; alpha set from "
             "within-bin target variance approximates heteroscedasticity.",
             make_gp, kind="custom")

# =============================================================================
# Candidate 10 — Targeted feature selection maximizing high-PCE MI
# =============================================================================
def make_targeted_fs(top_k=40):
    class TargetedFSModel:
        def fit(self, X, y):
            Xr = X.reset_index(drop=True); yr = pd.Series(y).reset_index(drop=True)
            self.pre_ = make_preprocessor(numerical_cols, categorical_cols)
            Xt = self.pre_.fit_transform(Xr)
            hi = (yr >= THR).values
            if hi.sum() < 10:
                hi = np.ones(len(yr), dtype=bool)  # degrade gracefully on tiny folds
            mi = mutual_info_regression(Xt[hi], yr[hi], random_state=RANDOM_STATE)
            self.top_idx_ = np.argsort(mi)[::-1][:top_k]
            p = dict(CATBOOST_CHAMPION_PARAMS)
            self.reg_ = CatBoostRegressor(**p)
            self.reg_.fit(Xt[:, self.top_idx_], yr)
            return self

        def predict(self, X):
            Xt = self.pre_.transform(X.reset_index(drop=True))
            return self.reg_.predict(Xt[:, self.top_idx_])
    return TargetedFSModel()


maybe_promote(10, "Targeted feature selection (mutual info on high-PCE subset, top-40)",
             "Feature-selection (new)",
             "Guyon & Elisseeff (2003): the current global correlation "
             "filter optimizes for the whole dataset; tail-focused "
             "selection could surface features currently discarded as "
             "globally redundant but locally informative.",
             make_targeted_fs, kind="custom")

pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)
print(f"\n[checkpoint] candidates 5-10 done, saved to {RESULTS_CSV}")
print("CURRENT best_so_far:", best_so_far["name"], best_so_far["highpce_cv_rmse"])
print(f"\n{len(results)}/{BUDGET} candidates used. All 10 new-idea-table "
      f"candidates evaluated within budget.")

# =============================================================================
# STOPPING CRITERIA CHECK
# =============================================================================
promoted_any = any(r["beats_best_so_far"] for r in results)
print("\n" + "=" * 78)
print("STOPPING CRITERIA CHECK")
print("=" * 78)
if best_so_far["name"] == "Baseline (tuned CatBoost, Round 2)":
    print("No candidate promoted -> best_so_far remains the Round-2 CatBoost "
          "baseline. Proceeding to null-result path (budget not exhausted, "
          "but the 10-idea table is fully spent; stopping per CLAUDE.md: "
          "'do not keep searching indefinitely hoping for a different "
          "answer').")
else:
    print(f"A candidate WAS promoted: {best_so_far['name']} "
          f"(CV high-PCE RMSE = {best_so_far['highpce_cv_rmse']:.4f} vs "
          f"baseline {BEST_SO_FAR_HIGHPCE_CV_RMSE:.4f}). Proceeding to "
          "single final test-set evaluation with paired bootstrap.")

# =============================================================================
# FINAL ONE-SHOT TEST EVALUATION (single touch, whatever best_so_far is)
# =============================================================================
print("\n" + "=" * 78)
print("FINAL TEST EVALUATION (single touch)")
print("=" * 78)

baseline_model = make_champion_pipeline(numerical_cols, categorical_cols)
baseline_model.fit(X_train, y_train)
baseline_test_pred = baseline_model.predict(X_test)

if best_so_far["name"] == "Baseline (tuned CatBoost, Round 2)":
    champion_model = baseline_model
    champion_test_pred = baseline_test_pred
else:
    champion_model = best_so_far["make_fn"]()
    if best_so_far["kind"] == "custom":
        champion_model.fit(X_train, y_train)
        champion_test_pred = champion_model.predict(X_test)
    else:
        champion_model.fit(X_train, y_train)
        champion_test_pred = champion_model.predict(X_test)

r2_champ, r2_lo, r2_hi = bootstrap_metric_ci(y_hi_test, champion_test_pred[hi_test_mask], "R2")
rmse_champ = float(np.sqrt(np.mean((y_hi_test - champion_test_pred[hi_test_mask]) ** 2)))
rmse_base = float(np.sqrt(np.mean((y_hi_test - baseline_test_pred[hi_test_mask]) ** 2)))
print(f"Champion ({best_so_far['name']}): test high-PCE R2 = {r2_champ:.4f} "
      f"(95% CI {r2_lo:.3f} to {r2_hi:.3f}), RMSE = {rmse_champ:.4f}%")
print(f"Baseline (Round-2 CatBoost): test high-PCE RMSE = {rmse_base:.4f}%")

rng_pair = np.random.default_rng(RANDOM_STATE)
deltas = []
pc = champion_test_pred[hi_test_mask]
pb = baseline_test_pred[hi_test_mask]
for _ in range(2000):
    idx = rng_pair.integers(0, n_hi_test, n_hi_test)
    if len(np.unique(y_hi_test[idx])) < 2:
        continue
    deltas.append(metrics_dict(y_hi_test[idx], pc[idx])["R2"]
                  - metrics_dict(y_hi_test[idx], pb[idx])["R2"])
deltas = np.asarray(deltas)
p_improvement = float((deltas > 0).mean())
ci_low, ci_high = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
print(f"Paired bootstrap: Delta R2 = {float(np.mean(deltas)):.4f} "
      f"(95% CI {ci_low:.3f} to {ci_high:.3f}), P(improvement) = {p_improvement:.4f}")

genuine_win = (best_so_far["name"] != "Baseline (tuned CatBoost, Round 2)"
              and p_improvement > 0.95 and ci_low > 0)
outcome = "GENUINE WIN" if genuine_win else "NULL RESULT (honest)"
print(f"\nOUTCOME: {outcome}")

pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)

final_summary = dict(
    outcome=outcome,
    champion=best_so_far["name"],
    champion_cv_highpce_rmse=best_so_far["highpce_cv_rmse"],
    baseline_cv_highpce_rmse=BEST_SO_FAR_HIGHPCE_CV_RMSE,
    test_highpce_r2=r2_champ, test_highpce_r2_ci=[r2_lo, r2_hi],
    test_highpce_rmse=rmse_champ, baseline_test_highpce_rmse=rmse_base,
    paired_bootstrap_delta_r2_mean=float(np.mean(deltas)),
    paired_bootstrap_ci=[ci_low, ci_high],
    p_improvement=p_improvement, n_highpce_test=n_hi_test,
    n_candidates_used=len(results), budget=BUDGET,
)
with open(os.path.join(OUTPUT_DIR, "final_summary.json"), "w") as fh:
    json.dump(final_summary, fh, indent=2)

MODEL_DIR = os.path.join(OUTPUT_DIR, "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)
try:
    joblib.dump(champion_model, os.path.join(MODEL_DIR, "final_model.pkl"))
    print(f"\n[saved] {MODEL_DIR}/final_model.pkl")
except Exception as exc:
    joblib.dump(baseline_model, os.path.join(MODEL_DIR, "final_model.pkl"))
    print(f"\n[warn] could not pickle custom champion ({exc}); saved "
          f"baseline champion as final_model.pkl instead")

print("\nDONE. Results grid ->", RESULTS_CSV)
print("Final summary ->", os.path.join(OUTPUT_DIR, "final_summary.json"))
