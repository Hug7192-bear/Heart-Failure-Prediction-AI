import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Cấu hình font và độ phân giải ảnh sắc nét để chèn báo cáo
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
RANDOM_STATE = 42

# 1. Đọc dữ liệu (Tập trung phân tích sâu kịch bản 11 chỉ số lâm sàng - bỏ biến time)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)

# Anh có thể đổi drop_time = False nếu muốn vẽ thêm bộ biểu đồ cho đủ 12 đặc trưng
DROP_TIME = True
if DROP_TIME and "time" in df.columns:
    df = df.drop(columns=["time"])

X = df.drop(columns=["DEATH_EVENT"])
y = df["DEATH_EVENT"]

# Khởi tạo các mô hình tiêu biểu để so sánh trực quan
models = {
    "Logistic Regression (Baseline)": LogisticRegression(random_state=RANDOM_STATE),
    "Random Forest (Baseline)": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "XGBoost (Tuned)": XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE, eval_metric="logloss"
    ),
    "LightGBM (Best Model)": LGBMClassifier(
        n_estimators=150, max_depth=3, num_leaves=15, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1
    ),
}

# ==============================================================================
# 2. VẼ ROC CURVE SO SÁNH & TÍNH OUT-OF-FOLD PREDICTIONS CHO CONFUSION MATRIX
# ==============================================================================
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
plt.figure(figsize=(8, 6))

oof_preds_best = np.zeros(len(y))

for name, model in models.items():
    oof_probs = np.zeros(len(y))
    oof_preds = np.zeros(len(y))

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]

        pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", model),
        ])
        pipe.fit(X_train, y_train)
        oof_probs[val_idx] = pipe.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = pipe.predict(X_val)

    auc_score = roc_auc_score(y, oof_probs)
    fpr, tpr, _ = roc_curve(y, oof_probs)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_score:.4f})")

    if name == "LightGBM (Best Model)":
        oof_preds_best = oof_preds

plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.5000)")
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
plt.title("So sánh đường cong ROC-AUC giữa các mô hình (10-Fold OOF)", fontsize=13, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.savefig("1_ROC_Curve_Comparison.png")
plt.close()
print("-> Đã xuất: 1_ROC_Curve_Comparison.png")

# ==============================================================================
# 3. VẼ CONFUSION MATRIX CỦA MÔ HÌNH TỐT NHẤT (LIGHTGBM)
# ==============================================================================
cm = confusion_matrix(y, oof_preds_best)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["An toàn (0)", "Nguy cơ cao (1)"])
disp.plot(cmap="Blues", ax=ax, values_format="d")
plt.title("Ma trận nhầm lẫn - LightGBM (10-Fold OOF)", fontsize=13, fontweight="bold")
plt.xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11)
plt.ylabel("Nhãn thực tế (True Label)", fontsize=11)
plt.savefig("2_Confusion_Matrix_LightGBM.png")
plt.close()
print("-> Đã xuất: 2_Confusion_Matrix_LightGBM.png")

# ==============================================================================
# 4. HUẤN LUYỆN MÔ HÌNH TRÊN TOÀN BỘ DỮ LIỆU ĐỂ VẼ FEATURE IMPORTANCE & SHAP
# ==============================================================================
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

smote = SMOTE(random_state=RANDOM_STATE)
X_res, y_res = smote.fit_resample(X_scaled, y)

best_lgbm = LGBMClassifier(
    n_estimators=150, max_depth=3, num_leaves=15, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1
)
best_lgbm.fit(X_res, y_res)

# 4.1. Biểu đồ Feature Importance truyền thống của LightGBM
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_lgbm.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(x="Importance", y="Feature", data=feat_imp, palette="viridis")
plt.title("Mức độ quan trọng đặc trưng - LightGBM Feature Importance", fontsize=13, fontweight="bold")
plt.xlabel("Số lần phân nhánh (Split Importance)", fontsize=11)
plt.ylabel("Chỉ số lâm sàng", fontsize=11)
plt.grid(axis="x", alpha=0.3)
plt.savefig("3_Feature_Importance_LightGBM.png")
plt.close()
print("-> Đã xuất: 3_Feature_Importance_LightGBM.png")

# 4.2. Giải thích mô hình toàn cục (SHAP Summary Plot - Beeswarm)
explainer = shap.TreeExplainer(best_lgbm)
shap_values = explainer(X_scaled)

# Với phân loại nhị phân, lấy SHAP values của lớp 1 (Nguy cơ tử vong / suy tim nặng)
if len(shap_values.shape) == 3:
    shap_vals_class1 = shap_values[:, :, 1]
else:
    shap_vals_class1 = shap_values

plt.figure(figsize=(9, 6))
shap.plots.beeswarm(shap_vals_class1, max_display=12, show=False)
plt.title("SHAP Summary Plot - Tác động của các chỉ số lâm sàng tới nguy cơ suy tim", fontsize=12, fontweight="bold")
plt.savefig("4_SHAP_Summary_Plot.png")
plt.close()
print("-> Đã xuất: 4_SHAP_Summary_Plot.png")

# 4.3. Giải thích ca bệnh cá thể (SHAP Waterfall Plot cho 1 bệnh nhân nguy cơ cao)
high_risk_idx = int(np.where(y == 1)[0][0])  # Lấy bệnh nhân đầu tiên thuộc nhóm nguy cơ cao (DEATH_EVENT=1)
plt.figure(figsize=(9, 6))
shap.plots.waterfall(shap_vals_class1[high_risk_idx], max_display=10, show=False)
plt.title(f"SHAP Waterfall Plot - Giải thích ca bệnh # {high_risk_idx} (Nhãn thực tế: Nguy cơ cao)", fontsize=11, fontweight="bold")
plt.savefig("5_SHAP_Waterfall_Case.png")
plt.close()
print("-> Đã xuất: 5_SHAP_Waterfall_Case.png")