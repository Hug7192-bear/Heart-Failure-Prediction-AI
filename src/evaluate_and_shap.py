import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

from config import MODELS_DIR, OUTPUTS_DIR, TARGET_COL, load_dataset

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"


def generate_evaluation_plots():
    model_path = MODELS_DIR / "heart_failure_model_no_time.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {model_path}. Vui lòng chạy 'python src/train_pipeline.py' trước!"
        )

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    features = artifact["features"]
    optimal_threshold = artifact["optimal_threshold"]
    y_true = artifact["oof_true"]
    oof_probs_best = artifact["oof_probs_best"]
    all_oof_probs = artifact["all_oof_probs"]
    fold_mean_aucs = artifact["fold_mean_aucs"]

    df = load_dataset()
    X = df[features].copy()

    # ==========================================================================
    # 1. BIỂU ĐỒ ROC CURVE SO SÁNH (ĐỒNG BỘ CHỈ SỐ AUC VỚI BẢNG 10-FOLD CV)
    # ==========================================================================
    selected_models = [
        "1. Logistic Regression (Baseline)",
        "2. Random Forest (Baseline)",
        "7. XGBoost (Optuna Tuned + SMOTENC)",
        "8. LightGBM (Optuna Tuned + SMOTENC)",
    ]

    plt.figure(figsize=(8.5, 6))
    for name in selected_models:
        probs = all_oof_probs[name]
        mean_auc = fold_mean_aucs[name]
        fpr, tpr, _ = roc_curve(y_true, probs)
        clean_label = name.split(". ", 1)[1]
        plt.plot(fpr, tpr, lw=2, label=f"{clean_label} (Mean AUC = {mean_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Guess (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    plt.title("So sánh đường cong ROC-AUC (11 chỉ số lâm sàng - 10-Fold OOF)", fontsize=12.5, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9.5)
    plt.grid(alpha=0.3)
    plt.savefig(OUTPUTS_DIR / "1_ROC_Curve_Comparison.png")
    plt.close()
    print("-> Đã xuất: outputs/1_ROC_Curve_Comparison.png")

    # ==========================================================================
    # 2. MA TRẬN NHẦM LẪN: SO SÁNH NGƯỠNG MẶC ĐỊNH (0.50) VS TỐI ƯU Y KHOA (tau*)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    cm_default = confusion_matrix(y_true, (oof_probs_best >= 0.50).astype(int))
    ConfusionMatrixDisplay(cm_default, display_labels=["An toàn (0)", "Nguy cơ cao (1)"]).plot(
        cmap="Blues", ax=axes[0], values_format="d", colorbar=False
    )
    axes[0].set_title("Ngưỡng mặc định (τ = 0.50)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Nhãn dự đoán")
    axes[0].set_ylabel("Nhãn thực tế")

    cm_opt = confusion_matrix(y_true, (oof_probs_best >= optimal_threshold).astype(int))
    ConfusionMatrixDisplay(cm_opt, display_labels=["An toàn (0)", "Nguy cơ cao (1)"]).plot(
        cmap="Oranges", ax=axes[1], values_format="d", colorbar=False
    )
    axes[1].set_title(f"Ngưỡng tối ưu F2-Score (τ* = {optimal_threshold:.2f})", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Nhãn dự đoán")
    axes[1].set_ylabel("Nhãn thực tế")

    plt.suptitle("Ma trận nhầm lẫn LightGBM (Optuna Tuned + SMOTENC)", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(OUTPUTS_DIR / "2_Confusion_Matrix_LightGBM.png")
    plt.close()
    print("-> Đã xuất: outputs/2_Confusion_Matrix_LightGBM.png")

    # ==========================================================================
    # 3. FEATURE IMPORTANCE TỪ CHÍNH MÔ HÌNH ĐÃ TỐI ƯU TRONG PIPELINE
    # ==========================================================================
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    feat_imp = pd.DataFrame({
        "Feature": features,
        "Importance": clf.feature_importances_,
    }).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(8.5, 5))
    sns.barplot(x="Importance", y="Feature", data=feat_imp, palette="viridis")
    plt.title("Mức độ quan trọng đặc trưng - LightGBM (Optuna Tuned)", fontsize=12.5, fontweight="bold")
    plt.xlabel("Số lần phân nhánh (Split Importance)", fontsize=11)
    plt.ylabel("Chỉ số lâm sàng", fontsize=11)
    plt.grid(axis="x", alpha=0.3)
    plt.savefig(OUTPUTS_DIR / "3_Feature_Importance_LightGBM.png")
    plt.close()
    print("-> Đã xuất: outputs/3_Feature_Importance_LightGBM.png")

    # ==========================================================================
    # 4. SHAP SUMMARY PLOT (HIỂN THỊ GIÁ TRỊ LÂM SÀNG THỰC TẾ)
    # ==========================================================================
    X_scaled = pd.DataFrame(scaler.transform(X), columns=features)
    explainer = shap.TreeExplainer(clf)
    raw_exp = explainer(X_scaled)

    if len(raw_exp.shape) == 3:
        shap_vals = raw_exp.values[:, :, 1]
        base_vals = raw_exp.base_values[:, 1]
    else:
        shap_vals = raw_exp.values
        base_vals = raw_exp.base_values

    # Gắn dữ liệu gốc X.values để biểu đồ hiển thị đúng đơn vị y khoa (EF %, Creatinine mg/dL...)
    exp_clinical = shap.Explanation(
        values=shap_vals,
        base_values=base_vals,
        data=X.values,
        feature_names=features,
    )

    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(exp_clinical, max_display=11, show=False)
    plt.title("SHAP Summary Plot - Tác động của các chỉ số lâm sàng tới nguy cơ suy tim", fontsize=12, fontweight="bold")
    plt.savefig(OUTPUTS_DIR / "4_SHAP_Summary_Plot.png")
    plt.close()
    print("-> Đã xuất: outputs/4_SHAP_Summary_Plot.png")

    # ==========================================================================
    # 5. SHAP WATERFALL PLOT (CHỌN ĐÚNG CA BỆNH TRUE POSITIVE ĐIỂN HÌNH)
    # ==========================================================================
    tp_candidates = np.where((y_true == 1) & (oof_probs_best >= optimal_threshold))[0]
    case_idx = int(tp_candidates[np.argmax(oof_probs_best[tp_candidates])])

    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(exp_clinical[case_idx], max_display=11, show=False)
    plt.title(
        f"SHAP Waterfall Plot - Ca bệnh #{case_idx} (Xác suất OOF: {oof_probs_best[case_idx]*100:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.savefig(OUTPUTS_DIR / "5_SHAP_Waterfall_Case.png")
    plt.close()
    print("-> Đã xuất: outputs/5_SHAP_Waterfall_Case.png")


if __name__ == "__main__":
    generate_evaluation_plots()