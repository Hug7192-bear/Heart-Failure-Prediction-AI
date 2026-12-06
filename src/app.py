import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# Cấu hình trang Web
st.set_page_config(
    page_title="Hệ thống AI Dự đoán Nguy cơ Suy tim",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 1. HÀM TẢI MÔ HÌNH ĐÃ HUẤN LUYỆN (CACHE ĐỂ CHẠY MƯỢT)
# ==============================================================================
@st.cache_resource
def load_models():
    models = {}
    path_no_time = os.path.join("models", "heart_failure_model_no_time.joblib")
    path_full = os.path.join("models", "heart_failure_model_full_features.joblib")

    if os.path.exists(path_no_time):
        models["no_time"] = joblib.load(path_no_time)
    if os.path.exists(path_full):
        models["full"] = joblib.load(path_full)
    return models


@st.cache_data
def load_background_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
    df = pd.read_csv(url)
    return df.drop(columns=["DEATH_EVENT"])


# ==============================================================================
# 2. THANH BÊN (SIDEBAR) - CẤU HÌNH & KỊCH BẢN DEMO NHANH
# ==============================================================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2966/2966486.png", width=80)
st.sidebar.title("Cấu hình Hệ thống")

mode = st.sidebar.radio(
    "Chọn kịch bản lâm sàng:",
    options=[
        "Sàng lọc tức thời khi nhập viện (11 chỉ số)",
        "Tiên lượng theo dõi điều trị (12 chỉ số - có biến time)",
    ],
    help="Kịch bản 11 chỉ số phù hợp khi bệnh nhân mới nhập viện chưa có thời gian theo dõi.",
)
use_time = "12 chỉ số" in mode

st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Nạp nhanh Ca bệnh mẫu (Demo)")
preset = st.sidebar.selectbox(
    "Chọn hồ sơ bệnh án giả lập:",
    ["Tùy chỉnh nhập tay", "Ca bệnh Nguy cơ cao (High Risk)", "Ca bệnh An toàn (Low Risk)"],
)

# Giá trị mặc định theo preset
if preset == "Ca bệnh Nguy cơ cao (High Risk)":
    defaults = {
        "age": 75.0, "ejection_fraction": 20, "serum_creatinine": 2.7,
        "serum_sodium": 130, "cpk": 582, "platelets": 265000.0,
        "anaemia": 1, "diabetes": 0, "hbp": 1, "sex": 1, "smoking": 0, "time": 10,
    }
elif preset == "Ca bệnh An toàn (Low Risk)":
    defaults = {
        "age": 50.0, "ejection_fraction": 50, "serum_creatinine": 0.9,
        "serum_sodium": 140, "cpk": 180, "platelets": 280000.0,
        "anaemia": 0, "diabetes": 0, "hbp": 0, "sex": 0, "smoking": 0, "time": 210,
    }
else:
    defaults = {
        "age": 60.0, "ejection_fraction": 38, "serum_creatinine": 1.1,
        "serum_sodium": 137, "cpk": 250, "platelets": 260000.0,
        "anaemia": 0, "diabetes": 0, "hbp": 0, "sex": 1, "smoking": 0, "time": 115,
    }

st.sidebar.markdown("---")
st.sidebar.info(
    "**Lưu ý y khoa:** Hệ thống đóng vai trò hỗ trợ quyết định lâm sàng (CDSS), "
    "không thay thế chẩn đoán trực tiếp của bác sĩ chuyên khoa."
)

# ==============================================================================
# 3. GIAO DIỆN CHÍNH - NHẬP CHỈ SỐ SINH HỌC & LÂM SÀNG
# ==============================================================================
st.title("🫀 Hệ thống AI Dự đoán Nguy cơ Suy tim dựa trên Chỉ số Lâm sàng")
st.markdown(
    "Nhập thông tin xét nghiệm sinh hóa và tiền sử bệnh lý bên dưới để đánh giá nguy cơ tiến triển nặng "
    "và xem biểu đồ giải thích nguyên lý (**Explainable AI - SHAP**)."
)

models = load_models()
if not models:
    st.error(
        "⚠️ Không tìm thấy file mô hình trong thư mục `models/`. "
        "Vui lòng chạy lệnh `python src/train_pipeline.py` trước khi khởi động web!"
    )
    st.stop()

with st.form("patient_form"):
    st.subheader("📋 1. Hồ sơ Chỉ số Lâm sàng & Xét nghiệm Sinh hóa")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Chỉ số Tim mạch & Thận**")
        ejection_fraction = st.slider(
            "Phân suất tống máu - Ejection Fraction (%)",
            min_value=10, max_value=80, value=defaults["ejection_fraction"],
            help="Bình thường: 50% - 70%. Dưới 40% là dấu hiệu suy giảm chức năng bơm máu.",
        )
        serum_creatinine = st.number_input(
            "Creatinine huyết thanh - Serum Creatinine (mg/dL)",
            min_value=0.1, max_value=10.0, value=float(defaults["serum_creatinine"]), step=0.1,
            help="Bình thường: 0.6 - 1.2 mg/dL. Chỉ số cao cảnh báo suy giảm chức năng thận.",
        )
        serum_sodium = st.slider(
            "Natri huyết thanh - Serum Sodium (mEq/L)",
            min_value=110, max_value=150, value=defaults["serum_sodium"],
            help="Bình thường: 135 - 145 mEq/L.",
        )

    with col2:
        st.markdown("**Xét nghiệm Huyết học & Enzyme**")
        cpk = st.number_input(
            "Enzyme CPK - Creatinine Phosphokinase (mcg/L)",
            min_value=20, max_value=8000, value=defaults["cpk"], step=10,
        )
        platelets = st.number_input(
            "Tiểu cầu - Platelets (kiloplatelets/mL)",
            min_value=25000.0, max_value=850000.0, value=float(defaults["platelets"]), step=5000.0,
        )
        age = st.number_input(
            "Tuổi bệnh nhân (Năm)",
            min_value=18.0, max_value=110.0, value=float(defaults["age"]), step=1.0,
        )

    with col3:
        st.markdown("**Bệnh nền & Yếu tố Nguy cơ**")
        anaemia = st.selectbox("Thiếu máu (Anaemia)", [0, 1], index=defaults["anaemia"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)")
        diabetes = st.selectbox("Tiểu đường (Diabetes)", [0, 1], index=defaults["diabetes"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)")
        hbp = st.selectbox("Cao huyết áp (High Blood Pressure)", [0, 1], index=defaults["hbp"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)")
        sex = st.selectbox("Giới tính (Sex)", [0, 1], index=defaults["sex"], format_func=lambda x: "Nam (1)" if x == 1 else "Nữ (0)")
        smoking = st.selectbox("Hút thuốc lá (Smoking)", [0, 1], index=defaults["smoking"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)")

    if use_time:
        st.markdown("---")
        time_days = st.slider(
            "Thời gian theo dõi điều trị - Follow-up Time (Ngày)",
            min_value=1, max_value=300, value=defaults["time"],
        )

    submitted = st.form_submit_button("🔍 Phân tích & Dự đoán Nguy cơ", use_container_width=True, type="primary")

# ==============================================================================
# 4. HIỂN THỊ KẾT QUẢ DỰ ĐOÁN & GIẢI THÍCH SHAP THỜI GIAN THỰC
# ==============================================================================
if submitted:
    # Tạo DataFrame đầu vào đúng thứ tự cột khi huấn luyện
    input_dict = {
        "age": age,
        "anaemia": anaemia,
        "creatinine_phosphokinase": cpk,
        "diabetes": diabetes,
        "ejection_fraction": ejection_fraction,
        "high_blood_pressure": hbp,
        "platelets": platelets,
        "serum_creatinine": serum_creatinine,
        "serum_sodium": serum_sodium,
        "sex": sex,
        "smoking": smoking,
    }
    if use_time:
        input_dict["time"] = time_days

    input_df = pd.DataFrame([input_dict])
    pipeline = models["full"] if use_time else models["no_time"]

    # Dự đoán xác suất
    prob_high_risk = float(pipeline.predict_proba(input_df)[0][1])
    pred_class = int(pipeline.predict(input_df)[0])

    st.markdown("---")
    st.subheader("📊 2. Kết quả Đánh giá Nguy cơ Lâm sàng")

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric(
            label="Xác suất Tiến triển Nặng / Tử vong",
            value=f"{prob_high_risk * 100:.1f}%",
            delta="Nguy cơ Cao" if prob_high_risk >= 0.5 else "Mức An toàn",
            delta_color="inverse",
        )
        if prob_high_risk >= 0.5:
            st.error(
                "🚨 **CẢNH BÁO NGUY CƠ CAO:** Bệnh nhân có dấu hiệu tiên lượng nặng. "
                "Khuyến nghị hội chẩn tim mạch và theo dõi sát các chỉ số sinh tồn."
            )
        else:
            st.success(
                "✅ **NGUY CƠ THẤP (AN TOÀN):** Các chỉ số hiện tại nằm trong ngưỡng kiểm soát ổn định. "
                "Tiếp tục duy trì phác đồ điều trị và tái khám định kỳ."
            )

    with res_col2:
        st.markdown("**🔍 Giải thích Quyết định của AI cho Ca bệnh này (SHAP Waterfall Plot)**")
        try:
            scaler = pipeline.named_steps["scaler"]
            clf = pipeline.named_steps["clf"]

            # Lấy mô hình LightGBM bên trong VotingClassifier (hoặc trực tiếp) để giải thích nhanh & chuẩn
            if hasattr(clf, "named_estimators_"):
                tree_model = clf.named_estimators_["lgbm"]
            else:
                tree_model = clf

            input_scaled = pd.DataFrame(scaler.transform(input_df), columns=input_df.columns)
            explainer = shap.TreeExplainer(tree_model)
            shap_vals = explainer(input_scaled)

            if len(shap_vals.shape) == 3:
                sv_case = shap_vals[0, :, 1]
            else:
                sv_case = shap_vals[0]

            fig, ax = plt.subplots(figsize=(8, 4.5))
            shap.plots.waterfall(sv_case, max_display=10, show=False)
            st.pyplot(fig, clear_figure=True)
            st.caption(
                "Màu đỏ biểu thị chỉ số làm TĂNG nguy cơ suy tim; màu xanh biểu thị chỉ số giúp GIẢM nguy cơ."
            )
        except Exception as e:
            st.warning(f"Không thể hiển thị biểu đồ SHAP chi tiết: {e}")