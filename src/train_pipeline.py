import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import (
    ALL_FEATURES_12,
    CATEGORICAL_FEATURE_INDICES,
    CLINICAL_FEATURES_11,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_STATE,
    TARGET_COL,
    load_dataset,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_hyperparameters(X: pd.DataFrame, y: pd.Series, n_trials: int = 25):
    """Tinh chỉnh siêu tham số XGBoost & LightGBM bằng Optuna (Inner 5-Fold CV)."""
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def evaluate_inner(clf_builder):
        recalls, aucs = [], []
        for tr_idx, va_idx in inner_cv.split(X, y):
            pipe = ImbPipeline([
                ("smote", SMOTENC(categorical_features=CATEGORICAL_FEATURE_INDICES, random_state=RANDOM_STATE)),
                ("scaler", StandardScaler()),
                ("clf", clf_builder()),
            ])
            pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            recalls.append(recall_score(y.iloc[va_idx], preds, zero_division=0))
            aucs.append(roc_auc_score(y.iloc[va_idx], probs))
        # Hàm mục tiêu ưu tiên độ nhạy y khoa (60% Recall + 40% ROC-AUC)
        return 0.6 * np.mean(recalls) + 0.4 * np.mean(aucs)

    def xgb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 250),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "random_state": RANDOM_STATE,
            "eval_metric": "logloss",
        }
        return evaluate_inner(lambda: XGBClassifier(**params))

    def lgbm_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 250),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "num_leaves": trial.suggest_int("num_leaves", 7, 25),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample_for_bin": trial.suggest_int("subsample_for_bin", 50, 200),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 25),
            "random_state": RANDOM_STATE,
            "verbose": -1,
        }
        return evaluate_inner(lambda: LGBMClassifier(**params))

    study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_xgb.optimize(xgb_objective, n_trials=n_trials)

    study_lgbm = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_lgbm.optimize(lgbm_objective, n_trials=n_trials)

    best_xgb_params = {**study_xgb.best_params, "random_state": RANDOM_STATE, "eval_metric": "logloss"}
    best_lgbm_params = {**study_lgbm.best_params, "random_state": RANDOM_STATE, "verbose": -1}
    return best_xgb_params, best_lgbm_params


def find_optimal_medical_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> float:
    """Tìm ngưỡng quyết định tối ưu hóa F2-Score (ưu tiên Recall gấp 4 lần Precision)."""
    thresholds = np.arange(0.20, 0.65, 0.01)
    best_t, best_f2 = 0.50, -1.0
    for t in thresholds:
        preds = (oof_probs >= t).astype(int)
        f2 = fbeta_score(y_true, preds, beta=2, zero_division=0)
        if f2 > best_f2:
            best_f2 = f2
            best_t = float(round(t, 2))
    return best_t


def run_experiment(df: pd.DataFrame, features: list[str], scenario_title: str, output_filename: str):
    print("\n" + "=" * 88)
    print(f"KỊCH BẢN: {scenario_title}")
    print("=" * 88)

    X = df[features].copy()
    y = df[TARGET_COL].copy()

    print("-> Đang chạy Optuna tinh chỉnh siêu tham số XGBoost & LightGBM (với SMOTENC)...")
    best_xgb_params, best_lgbm_params = tune_hyperparameters(X, y, n_trials=25)

    models_config = [
        ("1. Logistic Regression (Baseline)", LogisticRegression(random_state=RANDOM_STATE), True),
        ("2. Random Forest (Baseline)", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE), True),
        ("3. XGBoost (Class Weight - No SMOTE)", XGBClassifier(scale_pos_weight=2.1, random_state=RANDOM_STATE, eval_metric="logloss"), False),
        ("4. XGBoost (Default + SMOTENC)", XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"), True),
        ("5. LightGBM (Default + SMOTENC)", LGBMClassifier(random_state=RANDOM_STATE, verbose=-1), True),
        ("6. CatBoost (Default + SMOTENC)", CatBoostClassifier(verbose=0, random_state=RANDOM_STATE), True),
        ("7. XGBoost (Optuna Tuned + SMOTENC)", XGBClassifier(**best_xgb_params), True),
        ("8. LightGBM (Optuna Tuned + SMOTENC)", LGBMClassifier(**best_lgbm_params), True),
        (
            "9. Soft Voting Ensemble (XGB+LGBM+Cat)",
            VotingClassifier(
                estimators=[
                    ("xgb", XGBClassifier(**best_xgb_params)),
                    ("lgbm", LGBMClassifier(**best_lgbm_params)),
                    ("cat", CatBoostClassifier(verbose=0, random_state=RANDOM_STATE)),
                ],
                voting="soft",
            ),
            True,
        ),
    ]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    header = f"{'Mô hình':<40} {'Recall':<16} {'Precision':<16} {'F1':<16} {'ROC-AUC':<16} {'PR-AUC':<16} {'Accuracy':<16}"
    print(header)

    all_oof_probs = {}
    fold_recalls_dict = {}
    fold_aucs_dict = {}

    for name, clf, use_smote in models_config:
        recalls, precisions, f1s, roc_aucs, pr_aucs, accs = [], [], [], [], [], []
        oof_probs = np.zeros(len(y))

        for tr_idx, va_idx in skf.split(X, y):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            steps = []
            if use_smote:
                steps.append(("smote", SMOTENC(categorical_features=CATEGORICAL_FEATURE_INDICES, random_state=RANDOM_STATE)))
            steps.append(("scaler", StandardScaler()))
            steps.append(("clf", clf))

            pipe = ImbPipeline(steps)
            pipe.fit(X_tr, y_tr)

            probs = pipe.predict_proba(X_va)[:, 1]
            preds = (probs >= 0.5).astype(int)
            oof_probs[va_idx] = probs

            recalls.append(recall_score(y_va, preds, zero_division=0))
            precisions.append(precision_score(y_va, preds, zero_division=0))
            f1s.append(f1_score(y_va, preds, zero_division=0))
            roc_aucs.append(roc_auc_score(y_va, probs))
            pr_aucs.append(average_precision_score(y_va, probs))
            accs.append(accuracy_score(y_va, preds))

        all_oof_probs[name] = oof_probs
        fold_recalls_dict[name] = recalls
        fold_aucs_dict[name] = float(np.mean(roc_aucs))

        row = (
            f"{name:<40} "
            f"{np.mean(recalls):.4f} ± {np.std(recalls):.4f}  "
            f"{np.mean(precisions):.4f} ± {np.std(precisions):.4f}  "
            f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}  "
            f"{np.mean(roc_aucs):.4f} ± {np.std(roc_aucs):.4f}  "
            f"{np.mean(pr_aucs):.4f} ± {np.std(pr_aucs):.4f}  "
            f"{np.mean(accs):.4f} ± {np.std(accs):.4f}"
        )
        print(row)

    # Kiểm định thống kê Wilcoxon giữa LightGBM (Optuna Tuned) và Logistic Regression (Baseline)
    best_model_name = "8. LightGBM (Optuna Tuned + SMOTENC)"
    baseline_name = "1. Logistic Regression (Baseline)"
    _, p_val = wilcoxon(fold_recalls_dict[best_model_name], fold_recalls_dict[baseline_name])
    print(f"-> Kiểm định Wilcoxon (Recall LightGBM Tuned vs Baseline): p-value = {p_val:.4f}")

    # Tìm ngưỡng quyết định tối ưu y khoa (F2-Score) trên OOF của mô hình tốt nhất
    best_oof = all_oof_probs[best_model_name]
    optimal_threshold = find_optimal_medical_threshold(y.values, best_oof)
    opt_recall = recall_score(y.values, (best_oof >= optimal_threshold).astype(int))
    opt_f2 = fbeta_score(y.values, (best_oof >= optimal_threshold).astype(int), beta=2)
    print(
        f"-> Ngưỡng quyết định tối ưu y khoa (F2-Score): tau* = {optimal_threshold:.2f} "
        f"(OOF Recall đạt {opt_recall:.4f}, F2 = {opt_f2:.4f})"
    )

    # Huấn luyện mô hình chiến thắng (LightGBM Optuna Tuned) trên toàn bộ tập dữ liệu để triển khai
    final_pipeline = ImbPipeline([
        ("smote", SMOTENC(categorical_features=CATEGORICAL_FEATURE_INDICES, random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
        ("clf", LGBMClassifier(**best_lgbm_params)),
    ])
    final_pipeline.fit(X, y)

    artifact = {
        "model_name": best_model_name,
        "pipeline": final_pipeline,
        "features": features,
        "optimal_threshold": optimal_threshold,
        "oof_true": y.values,
        "oof_probs_best": best_oof,
        "all_oof_probs": all_oof_probs,
        "fold_mean_aucs": fold_aucs_dict,
    }

    save_path = MODELS_DIR / output_filename
    joblib.dump(artifact, save_path)
    print(f"-> Đã đóng gói mô hình tối ưu & dữ liệu OOF tại: {save_path}")


if __name__ == "__main__":
    dataset = load_dataset()
    run_experiment(
        dataset,
        ALL_FEATURES_12,
        "ĐẦY ĐỦ 12 ĐẶC TRƯNG (BAO GỒM BIẾN TIME)",
        "heart_failure_model_full_features.joblib",
    )
    run_experiment(
        dataset,
        CLINICAL_FEATURES_11,
        "11 ĐẶC TRƯNG LÂM SÀNG (LOẠI BỎ BIẾN TIME)",
        "heart_failure_model_no_time.joblib",
    )