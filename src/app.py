from datetime import datetime
import io
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import shap
import streamlit as st

from config import DATA_DIR, MODELS_DIR, RANDOM_STATE, load_dataset

st.set_page_config(
    page_title="Hệ thống AI Dự đoán Nguy cơ Suy tim (CDSS)",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_artifacts():
    artifacts = {}
    path_no_time = MODELS_DIR / "heart_failure_model_no_time.joblib"
    path_full = MODELS_DIR / "heart_failure_model_full_features.joblib"

    if path_no_time.exists():
        artifacts["no_time"] = joblib.load(path_no_time)
    if path_full.exists():
        artifacts["full"] = joblib.load(path_full)
    return artifacts


def compute_shap_explanation(pipeline, input_df: pd.DataFrame, features: list[str]):
    """Tính toán SHAP Explanation gắn kèm giá trị lâm sàng thực tế."""
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    input_scaled = pd.DataFrame(scaler.transform(input_df), columns=features)
    explainer = shap.TreeExplainer(clf)
    raw_exp = explainer(input_scaled)

    if len(raw_exp.shape) == 3:
        vals = raw_exp.values[0, :, 1]
        base = float(raw_exp.base_values[0, 1])
    else:
        vals = raw_exp.values[0]
        base = float(raw_exp.base_values[0])

    return shap.Explanation(
        values=vals,
        base_values=base,
        data=input_df.values[0],
        feature_names=features,
    )


# ==============================================================================
# CÁC HÀM HỖ TRỢ TẠO FILE KIỂM THỬ & XUẤT EXCEL ĐỊNH DẠNG CHUẨN (TAB 2)
# ==============================================================================
EXCEL_COLUMN_LABELS = {
    "Ma_Benh_Nhan": "Mã Bệnh Nhân",
    "Ma_Nguoi_Sang_Loc": "Mã Người Sàng Lọc",
    "Phan_Tang_Nguy_Co": "Kết Luận Phân Tầng",
    "Xac_Suat_Rui_Ro": "Xác Suất Rủi Ro (%)",
    "age": "Tuổi (Năm)",
    "sex": "Giới Tính (1:Nam, 0:Nữ)",
    "ejection_fraction": "Phân Suất Tống Máu - EF (%)",
    "serum_creatinine": "Creatinine Huyết Thanh (mg/dL)",
    "serum_sodium": "Natri Huyết Thanh (mEq/L)",
    "creatinine_phosphokinase": "Enzyme CPK (mcg/L)",
    "platelets": "Tiểu Cầu (kiloplatelets/mL)",
    "anaemia": "Thiếu Máu (1:Có, 0:Không)",
    "diabetes": "Tiểu Đường (1:Có, 0:Không)",
    "high_blood_pressure": "Cao Huyết Áp (1:Có, 0:Không)",
    "smoking": "Hút Thuốc (1:Có, 0:Không)",
    "time": "Thời Gian Theo Dõi (Ngày)",
}


@st.cache_data
def generate_five_test_files(features: list[str]) -> dict[int, bytes]:
    """Tạo sẵn 5 bộ dữ liệu kiểm thử (10, 20, 30, 50, 100 bệnh nhân) và lưu vào data/test_batches/."""
    base_df = load_dataset()[features].copy()
    test_dir = DATA_DIR / "test_batches"
    test_dir.mkdir(parents=True, exist_ok=True)

    batch_sizes = [10, 20, 30, 50, 100]
    generated_files = {}

    for idx, size in enumerate(batch_sizes):
        sampled = base_df.sample(n=size, replace=(size > len(base_df)), random_state=RANDOM_STATE + idx).reset_index(drop=True)
        sampled.insert(0, "Ma_Benh_Nhan", [f"BN-{i+1:03d}" for i in range(size)])

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            sampled.to_excel(writer, index=False, sheet_name="Danh_Sach_Xet_Nghiem")
            ws = writer.sheets["Danh_Sach_Xet_Nghiem"]
            for col_idx, col_name in enumerate(sampled.columns, start=1):
                max_len = max(len(str(col_name)), sampled[col_name].astype(str).str.len().max())
                ws.column_dimensions[get_column_letter(col_idx)].width = max_len + 5

        excel_bytes = buffer.getvalue()
        generated_files[size] = excel_bytes

        # Lưu bản vật lý vào thư mục data/test_batches/ để tiện mở kiểm tra trực tiếp
        suffix = "12_chi_so" if "time" in features else "11_chi_so"
        file_path = test_dir / f"test_xet_nghiem_{size}_nguoi_{suffix}.xlsx"
        file_path.write_bytes(excel_bytes)

    return generated_files


def export_styled_excel(
    result_df: pd.DataFrame,
    screener_id: str,
    mode_label: str,
    threshold: float,
    total_pts: int,
    high_risk_pts: int,
    safe_pts: int,
) -> bytes:
    """Xuất file Excel (.xlsx) có tiêu đề báo cáo, tự giãn độ rộng cột và tô màu cảnh báo."""
    export_df = result_df.rename(columns=EXCEL_COLUMN_LABELS)
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        start_row = 7  # Dành 6 dòng đầu cho thông tin hành chính & thống kê tổng hợp
        export_df.to_excel(writer, index=False, startrow=start_row, sheet_name="Ket_Qua_Sang_Loc")
        ws = writer.sheets["Ket_Qua_Sang_Loc"]

        # 1. Khối tiêu đề & thông tin người sàng lọc
        ws["A1"] = "BÁO CÁO KẾT QUẢ SÀNG LỌC NGUY CƠ SUY TIM HÀNG LOẠT (AI CDSS)"
        ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="1B4F72")

        ws["A2"] = f"Mã người thực hiện sàng lọc: {screener_id}"
        ws["A2"].font = Font(name="Calibri", size=11, bold=True)

        ws["A3"] = f"Thời gian xuất báo cáo: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')} | Kịch bản: {mode_label}"
        ws["A4"] = (
            f"Thống kê tổng hợp (Ngưỡng τ = {threshold:.2f}): "
            f"Tổng bệnh nhân = {total_pts} ca | "
            f"Nguy cơ cao = {high_risk_pts} ca ({high_risk_pts / total_pts * 100:.1f}%) | "
            f"An toàn = {safe_pts} ca ({safe_pts / total_pts * 100:.1f}%)"
        )
        ws["A4"].font = Font(name="Calibri", size=11, bold=True, color="922B21")

        # 2. Định dạng dòng tiêu đề bảng (Header)
        header_row_idx = start_row + 1
        header_fill = PatternFill(start_color="1F618D", end_color="1F618D", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        thin_side = Side(border_style="thin", color="BDC3C7")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        ws.row_dimensions[header_row_idx].height = 30
        for col_idx in range(1, len(export_df.columns) + 1):
            cell = ws.cell(row=header_row_idx, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border

        # 3. Định dạng từng dòng dữ liệu & tô màu theo mức độ rủi ro
        high_risk_fill = PatternFill(start_color="FADBD8", end_color="FADBD8", fill_type="solid")
        safe_fill = PatternFill(start_color="E8F8F5", end_color="E8F8F5", fill_type="solid")
        status_col_idx = list(export_df.columns).index("Kết Luận Phân Tầng") + 1

        for row_idx in range(header_row_idx + 1, header_row_idx + 1 + len(export_df)):
            ws.row_dimensions[row_idx].height = 22
            status_val = str(ws.cell(row=row_idx, column=status_col_idx).value)
            row_fill = high_risk_fill if "Nguy cơ Cao" in status_val else safe_fill

            for col_idx in range(1, len(export_df.columns) + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.fill = row_fill
                cell.border = cell_border
                cell.alignment = Alignment(horizontal="center", vertical="center")

        # 4. Tự động căn chỉnh độ rộng tất cả các cột để không bao giờ bị khuất chữ
        for col_idx, col_name in enumerate(export_df.columns, start=1):
            col_letter = get_column_letter(col_idx)
            max_data_len = export_df[col_name].astype(str).str.len().max()
            col_width = max(len(str(col_name)), int(max_data_len)) + 6
            ws.column_dimensions[col_letter].width = max(col_width, 16)

        # Cố định dòng tiêu đề bảng khi cuộn trong Excel
        ws.freeze_panes = f"A{header_row_idx + 1}"

    return buffer.getvalue()


# ==============================================================================
# 1. THANH BÊN (SIDEBAR) - CẤU HÌNH KỊCH BẢN & NGƯỠNG CẢNH BÁO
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

artifacts = load_artifacts()
if not artifacts:
    st.error(
        "⚠️ Không tìm thấy file mô hình trong thư mục `models/`. "
        "Vui lòng chạy lệnh `python src/train_pipeline.py` trước khi khởi động web!"
    )
    st.stop()

active_artifact = artifacts["full"] if use_time else artifacts["no_time"]
opt_tau = float(active_artifact["optimal_threshold"])
active_features = active_artifact["features"]
active_pipeline = active_artifact["pipeline"]

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Ngưỡng Cảnh báo Y khoa (Threshold)")
thresh_mode = st.sidebar.radio(
    "Chế độ ngưỡng phân loại:",
    options=[
        f"Ngưỡng tối ưu F2-Score (τ* = {opt_tau:.2f}) - Khuyến nghị",
        "Tùy chỉnh ngưỡng thủ công",
    ],
    help="Ngưỡng tối ưu F2 giúp tăng độ nhạy (Recall), giảm nguy cơ bỏ sót bệnh nhân nặng.",
)

if "Tùy chỉnh" in thresh_mode:
    decision_threshold = st.sidebar.slider("Chọn ngưỡng xác suất:", 0.10, 0.90, opt_tau, 0.01)
else:
    decision_threshold = opt_tau

st.sidebar.markdown("---")
st.sidebar.info(
    "**Mô hình lõi:** LightGBM (Optuna Tuned + SMOTENC)\n\n"
    "**Lưu ý y khoa:** Hệ thống hỗ trợ quyết định lâm sàng (CDSS), "
    "không thay thế chẩn đoán trực tiếp của bác sĩ chuyên khoa."
)

# ==============================================================================
# 2. TIÊU ĐỀ CHÍNH & HỆ THỐNG 3 TAB CHỨC NĂNG
# ==============================================================================
st.title("🫀 Hệ thống AI Hỗ trợ Tiên lượng & Sàng lọc Nguy cơ Suy tim")
st.markdown(
    "Nền tảng phân tích chỉ số sinh hóa lâm sàng tích hợp **Explainable AI (SHAP)**, "
    "sàng lọc danh sách bệnh nhân theo lô và giả lập hiệu quả can thiệp điều trị."
)

tab1, tab2, tab3 = st.tabs([
    "🩺 1. Chẩn đoán Cá thể & Giải thích SHAP",
    "📂 2. Sàng lọc Hàng loạt (Batch Screening)",
    "🎛️ 3. Giả lập Can thiệp (What-If Analysis)",
])

# ==============================================================================
# TAB 1: CHẨN ĐOÁN CÁ THỂ & GIẢI THÍCH SHAP THỜI GIAN THỰC (GIỮ NGUYÊN)
# ==============================================================================
with tab1:
    col_preset, _ = st.columns([1, 2])
    with col_preset:
        preset = st.selectbox(
            "⚡ Nạp nhanh hồ sơ bệnh án mẫu:",
            ["Tùy chỉnh nhập tay", "Ca bệnh Nguy cơ cao (High Risk)", "Ca bệnh An toàn (Low Risk)"],
            key="t1_preset",
        )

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

    with st.form("t1_patient_form"):
        st.subheader("📋 Hồ sơ Chỉ số Lâm sàng & Xét nghiệm Sinh hóa")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Chỉ số Tim mạch & Thận**")
            ef = st.slider("Phân suất tống máu - Ejection Fraction (%)", 10, 80, defaults["ejection_fraction"], key="t1_ef")
            scr = st.number_input("Creatinine huyết thanh (mg/dL)", 0.1, 10.0, float(defaults["serum_creatinine"]), 0.1, key="t1_scr")
            sna = st.slider("Natri huyết thanh (mEq/L)", 110, 150, defaults["serum_sodium"], key="t1_sna")

        with c2:
            st.markdown("**Xét nghiệm Huyết học & Enzyme**")
            cpk = st.number_input("Enzyme CPK (mcg/L)", 20, 8000, defaults["cpk"], 10, key="t1_cpk")
            plt_val = st.number_input("Tiểu cầu - Platelets (kiloplatelets/mL)", 25000.0, 850000.0, float(defaults["platelets"]), 5000.0, key="t1_plt")
            age = st.number_input("Tuổi bệnh nhân (Năm)", 18.0, 110.0, float(defaults["age"]), 1.0, key="t1_age")

        with c3:
            st.markdown("**Bệnh nền & Yếu tố Nguy cơ**")
            anaemia = st.selectbox("Thiếu máu (Anaemia)", [0, 1], index=defaults["anaemia"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key="t1_ana")
            diabetes = st.selectbox("Tiểu đường (Diabetes)", [0, 1], index=defaults["diabetes"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key="t1_dia")
            hbp = st.selectbox("Cao huyết áp (High Blood Pressure)", [0, 1], index=defaults["hbp"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key="t1_hbp")
            sex = st.selectbox("Giới tính (Sex)", [0, 1], index=defaults["sex"], format_func=lambda x: "Nam (1)" if x == 1 else "Nữ (0)", key="t1_sex")
            smoking = st.selectbox("Hút thuốc lá (Smoking)", [0, 1], index=defaults["smoking"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key="t1_smo")

        if use_time:
            st.markdown("---")
            time_days = st.slider("Thời gian theo dõi điều trị - Follow-up Time (Ngày)", 1, 300, defaults["time"], key="t1_time")

        submitted = st.form_submit_button("🔍 Phân tích & Dự đoán Nguy cơ", use_container_width=True, type="primary")

    if submitted:
        input_dict = {
            "age": age, "anaemia": anaemia, "creatinine_phosphokinase": cpk,
            "diabetes": diabetes, "ejection_fraction": ef, "high_blood_pressure": hbp,
            "platelets": plt_val, "serum_creatinine": scr, "serum_sodium": sna,
            "sex": sex, "smoking": smoking,
        }
        if use_time:
            input_dict["time"] = time_days

        input_df = pd.DataFrame([input_dict])[active_features]
        prob_risk = float(active_pipeline.predict_proba(input_df)[0][1])
        is_high = prob_risk >= decision_threshold

        st.markdown("---")
        st.subheader("📊 Kết quả Đánh giá Lâm sàng")
        r1, r2 = st.columns([1, 2])

        with r1:
            st.metric(
                label=f"Xác suất Tiến triển Nặng (Ngưỡng τ = {decision_threshold:.2f})",
                value=f"{prob_risk * 100:.1f}%",
                delta="Nguy cơ Cao" if is_high else "Mức An toàn",
                delta_color="inverse",
            )
            if is_high:
                st.error(
                    "🚨 **CẢNH BÁO NGUY CƠ CAO:** Xác suất vượt ngưỡng cảnh báo y khoa. "
                    "Khuyến nghị hội chẩn tim mạch và theo dõi sát các chỉ số sinh tồn."
                )
            else:
                st.success(
                    "✅ **NGUY CƠ THẤP (AN TOÀN):** Xác suất nằm dưới ngưỡng cảnh báo. "
                    "Tiếp tục duy trì phác đồ điều trị và tái khám định kỳ."
                )

            report_text = (
                f"PHIẾU ĐÁNH GIÁ NGUY CƠ SUY TIM BẰNG AI (CDSS)\n"
                f"{'=' * 50}\n"
                f"Kịch bản: {mode}\n"
                f"Ngưỡng cảnh báo áp dụng: {decision_threshold:.2f}\n"
                f"Xác suất dự đoán nguy cơ: {prob_risk * 100:.2f}%\n"
                f"Kết luận phân tầng: {'NGUY CƠ CAO (CẦN CAN THIỆP)' if is_high else 'NGUY CƠ THẤP (AN TOÀN)'}\n\n"
                f"CHỈ SỐ LÂM SÀNG ĐẦU VÀO:\n"
                + "\n".join([f"- {k}: {v}" for k, v in input_dict.items()])
            )
            st.download_button(
                label="📄 Tải Phiếu Kết quả Lâm sàng (.txt)",
                data=report_text.encode("utf-8"),
                file_name="phieu_danh_gia_suy_tim.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with r2:
            st.markdown("**🔍 Giải thích Quyết định của AI (SHAP Waterfall Plot)**")
            try:
                sv_case = compute_shap_explanation(active_pipeline, input_df, active_features)
                fig, ax = plt.subplots(figsize=(8, 4.5))
                shap.plots.waterfall(sv_case, max_display=11, show=False)
                st.pyplot(fig, clear_figure=True)
                plt.close(fig)
                st.caption("Màu đỏ: chỉ số làm TĂNG nguy cơ suy tim | Màu xanh: chỉ số giúp GIẢM nguy cơ.")
            except Exception as e:
                st.warning(f"Không thể hiển thị biểu đồ SHAP: {e}")

# ==============================================================================
# TAB 2: SÀNG LỌC HÀNG LOẠT THEO LÔ (NÂNG CẤP MÃ ĐỊNH DANH, 5 FILE TEST & EXCEL)
# ==============================================================================
with tab2:
    st.subheader("📂 Sàng lọc Danh sách Bệnh nhân Hàng loạt (Batch Screening)")

    # 1. Nhập thông tin cán bộ/người thực hiện sàng lọc
    sc_col1, sc_col2 = st.columns([1, 2])
    with sc_col1:
        screener_id = st.text_input(
            "🆔 Mã người thực hiện sàng lọc / Bác sĩ:",
            value="BS_TIMMACH_01",
            help="Mã này sẽ được gắn vào từng dòng kết quả và xuất trên đầu báo cáo Excel.",
        )
    with sc_col2:
        st.info(
            f"Hệ thống tự động nhận diện cột `Ma_Benh_Nhan` (hoặc tự cấp mã `BN-001`, `BN-002`...) "
            f"và kiểm tra đầy đủ **{len(active_features)} chỉ số lâm sàng** theo kịch bản đang chọn."
        )

    # 2. Tạo và cung cấp sẵn 5 file kiểm thử (10, 20, 30, 50, 100 bệnh nhân)
    st.markdown("**📥 Tải bộ 5 tệp dữ liệu kiểm thử chuẩn (Đã lưu sẵn trong `data/test_batches/`):**")
    test_batches = generate_five_test_files(active_features)
    b_cols = st.columns(5)
    for col_widget, (batch_size, file_bytes) in zip(b_cols, test_batches.items()):
        with col_widget:
            st.download_button(
                label=f"📄 Mẫu {batch_size} người (.xlsx)",
                data=file_bytes,
                file_name=f"test_xet_nghiem_{batch_size}_nguoi.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"dl_test_{batch_size}",
            )

    st.markdown("---")
    uploaded_file = st.file_uploader(
        "📤 Tải lên tệp danh sách bệnh nhân xét nghiệm (.xlsx hoặc .csv):",
        type=["xlsx", "csv"],
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".xlsx"):
                batch_df = pd.read_excel(uploaded_file)
            else:
                batch_df = pd.read_csv(uploaded_file)

            missing_cols = [col for col in active_features if col not in batch_df.columns]

            if missing_cols:
                st.error(f"❌ Tệp tải lên bị thiếu các cột chỉ số bắt buộc sau: `{', '.join(missing_cols)}`")
            else:
                # Xử lý mã bệnh nhân (giữ nguyên nếu file có sẵn, tự sinh nếu file chưa có)
                id_candidates = ["Ma_Benh_Nhan", "ma_benh_nhan", "Patient_ID", "patient_id", "ID", "id"]
                existing_id_col = next((c for c in id_candidates if c in batch_df.columns), None)

                if existing_id_col:
                    patient_ids = batch_df[existing_id_col].astype(str).tolist()
                else:
                    patient_ids = [f"BN-{i+1:03d}" for i in range(len(batch_df))]

                X_batch = batch_df[active_features].copy()
                probs = active_pipeline.predict_proba(X_batch)[:, 1]
                preds = (probs >= decision_threshold).astype(int)

                result_df = X_batch.copy()
                result_df.insert(0, "Ma_Benh_Nhan", patient_ids)
                result_df.insert(1, "Ma_Nguoi_Sang_Loc", screener_id.strip() or "CHUA_NHAP_MA")
                result_df.insert(2, "Phan_Tang_Nguy_Co", np.where(preds == 1, "🚨 Nguy cơ Cao", "✅ An toàn"))
                result_df.insert(3, "Xac_Suat_Rui_Ro", np.round(probs * 100, 2))

                # Sắp xếp ưu tiên các ca nguy cơ cao nhất lên đầu danh sách
                result_df = result_df.sort_values(by="Xac_Suat_Rui_Ro", ascending=False).reset_index(drop=True)

                total_pts = len(result_df)
                high_risk_pts = int(preds.sum())
                safe_pts = total_pts - high_risk_pts
                mean_risk_pct = float(np.mean(probs) * 100)

                st.markdown("---")
                st.subheader(f"📊 Thống kê Kết quả Sàng lọc ({total_pts} bệnh nhân)")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Tổng số bệnh nhân", f"{total_pts} ca")
                m2.metric(
                    "Ca Nguy cơ Cao",
                    f"{high_risk_pts} ca",
                    delta=f"{high_risk_pts / total_pts * 100:.1f}% tổng lô",
                    delta_color="inverse",
                )
                m3.metric(
                    "Ca An toàn",
                    f"{safe_pts} ca",
                    delta=f"{safe_pts / total_pts * 100:.1f}% tổng lô",
                )
                m4.metric("Rủi ro trung bình lô", f"{mean_risk_pct:.1f}%")
                m5.metric("Ngưỡng cảnh báo", f"τ = {decision_threshold:.2f}")

                # Đổi tên cột hiển thị rõ ràng tiếng Việt trên giao diện web
                display_df = result_df.rename(columns=EXCEL_COLUMN_LABELS)

                def highlight_risk(row):
                    if "Nguy cơ Cao" in str(row["Kết Luận Phân Tầng"]):
                        return ["background-color: rgba(255, 75, 75, 0.18)"] * len(row)
                    return ["background-color: rgba(46, 204, 113, 0.10)"] * len(row)

                st.markdown("**📋 Bảng Chi tiết Kết quả Sàng lọc (Xếp hạng ưu tiên từ cao xuống thấp):**")
                st.dataframe(display_df.style.apply(highlight_risk, axis=1), use_container_width=True, height=420)

                # Xuất file Excel định dạng đẹp, giãn đủ cột, dễ đọc
                excel_report_bytes = export_styled_excel(
                    result_df=result_df,
                    screener_id=screener_id.strip() or "CHUA_NHAP_MA",
                    mode_label=mode,
                    threshold=decision_threshold,
                    total_pts=total_pts,
                    high_risk_pts=high_risk_pts,
                    safe_pts=safe_pts,
                )

                st.download_button(
                    label=f"📊 Tải Báo cáo Kết quả Excel Chuẩn Định Dạng ({total_pts} ca - .xlsx)",
                    data=excel_report_bytes,
                    file_name=f"bao_cao_sang_loc_{total_pts}_benh_nhan.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"Lỗi khi xử lý tệp dữ liệu: {e}")

# ==============================================================================
# TAB 3: GIẢ LẬP CAN THIỆP ĐIỀU TRỊ (HỒ SƠ HIỆN TẠI TÙY CHỈNH TỰ DO + MỤC TIÊU)
# ==============================================================================
with tab3:
    st.subheader("🎛️ Giả lập Can thiệp Điều trị (What-If Sensitivity Analysis)")
    st.markdown(
        "Anh có thể **tự do thay đổi toàn bộ chỉ số của Hồ sơ Hiện tại** ở cột bên trái (hoặc chọn nhanh ca bệnh khởi điểm), "
        "sau đó **thiết lập mục tiêu điều trị** ở cột bên phải để so sánh mức giảm rủi ro trước và sau can thiệp."
    )

    preset_t3 = st.selectbox(
        "⚡ Chọn nhanh hồ sơ khởi điểm (có thể sửa tiếp mọi chỉ số bên dưới):",
        [
            "Tùy chỉnh hồ sơ bệnh nhân",
            "Ca mẫu 1: Nam 72 tuổi - Suy tim nặng (EF 20%, Creatinine 2.6)",
            "Ca mẫu 2: Nữ 66 tuổi - Tổn thương thận & Tiểu đường (EF 30%, Creatinine 2.1)",
            "Ca mẫu 3: Nam 58 tuổi - Cao huyết áp & Thiếu máu (EF 35%, Natri 131)",
        ],
        key="t3_preset_selector",
    )

    if "Ca mẫu 1" in preset_t3:
        cur_defaults = {
            "age": 72.0, "anaemia": 1, "cpk": 582, "diabetes": 0,
            "ef": 20, "hbp": 1, "plt": 265000.0, "scr": 2.6,
            "sna": 130, "sex": 1, "smo": 1, "time": 15,
        }
    elif "Ca mẫu 2" in preset_t3:
        cur_defaults = {
            "age": 66.0, "anaemia": 0, "cpk": 320, "diabetes": 1,
            "ef": 30, "hbp": 1, "plt": 240000.0, "scr": 2.1,
            "sna": 133, "sex": 0, "smo": 0, "time": 30,
        }
    elif "Ca mẫu 3" in preset_t3:
        cur_defaults = {
            "age": 58.0, "anaemia": 1, "cpk": 450, "diabetes": 0,
            "ef": 35, "hbp": 1, "plt": 290000.0, "scr": 1.5,
            "sna": 131, "sex": 1, "smo": 1, "time": 45,
        }
    else:
        cur_defaults = {
            "age": 65.0, "anaemia": 1, "cpk": 400, "diabetes": 0,
            "ef": 25, "hbp": 1, "plt": 260000.0, "scr": 2.0,
            "sna": 132, "sex": 1, "smo": 1, "time": 25,
        }

    col_before, col_after = st.columns(2)

    # CỘT TRÁI: HỒ SƠ HIỆN TẠI (CHO PHÉP SỬA MỌI CHỈ SỐ)
    with col_before:
        st.markdown("### 🏥 1. Hồ sơ Hiện tại (Trước can thiệp)")
        b1, b2 = st.columns(2)
        with b1:
            cur_age = st.number_input("Tuổi (Năm):", 18.0, 110.0, float(cur_defaults["age"]), 1.0, key=f"t3_cur_age_{preset_t3}")
            cur_ef = st.slider("Phân suất tống máu EF (%):", 10, 80, cur_defaults["ef"], key=f"t3_cur_ef_{preset_t3}")
            cur_scr = st.number_input("Creatinine huyết thanh (mg/dL):", 0.1, 10.0, float(cur_defaults["scr"]), 0.1, key=f"t3_cur_scr_{preset_t3}")
            cur_sna = st.slider("Natri huyết thanh (mEq/L):", 110, 150, cur_defaults["sna"], key=f"t3_cur_sna_{preset_t3}")
            cur_cpk = st.number_input("Enzyme CPK (mcg/L):", 20, 8000, cur_defaults["cpk"], 10, key=f"t3_cur_cpk_{preset_t3}")
            cur_plt = st.number_input("Tiểu cầu (kiloplatelets/mL):", 25000.0, 850000.0, float(cur_defaults["plt"]), 5000.0, key=f"t3_cur_plt_{preset_t3}")

        with b2:
            cur_sex = st.selectbox("Giới tính:", [0, 1], index=cur_defaults["sex"], format_func=lambda x: "Nam (1)" if x == 1 else "Nữ (0)", key=f"t3_cur_sex_{preset_t3}")
            cur_hbp = st.selectbox("Cao huyết áp:", [0, 1], index=cur_defaults["hbp"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key=f"t3_cur_hbp_{preset_t3}")
            cur_ana = st.selectbox("Thiếu máu:", [0, 1], index=cur_defaults["anaemia"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key=f"t3_cur_ana_{preset_t3}")
            cur_dia = st.selectbox("Tiểu đường:", [0, 1], index=cur_defaults["diabetes"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key=f"t3_cur_dia_{preset_t3}")
            cur_smo = st.selectbox("Hút thuốc lá:", [0, 1], index=cur_defaults["smo"], format_func=lambda x: "Có (1)" if x == 1 else "Không (0)", key=f"t3_cur_smo_{preset_t3}")
            if use_time:
                cur_time = st.slider("Thời gian theo dõi (Ngày):", 1, 300, cur_defaults["time"], key=f"t3_cur_time_{preset_t3}")

    # CỘT PHẢI: THIẾT LẬP MỤC TIÊU CAN THIỆP (SAU ĐIỀU TRỊ)
    with col_after:
        st.markdown("### 💊 2. Thiết lập Mục tiêu Can thiệp (Sau điều trị)")
        a1, a2 = st.columns(2)
        with a1:
            st.text_input("Tuổi & Giới tính (Cố định):", value=f"{int(cur_age)} tuổi - {'Nam' if cur_sex == 1 else 'Nữ'}", disabled=True)
            sim_ef = st.slider("Mục tiêu EF (%):", 10, 80, min(80, cur_ef + 15), key=f"t3_sim_ef_{preset_t3}")
            sim_scr = st.number_input("Mục tiêu Creatinine (mg/dL):", 0.1, 10.0, max(0.6, round(cur_scr - 0.8, 1)), 0.1, key=f"t3_sim_scr_{preset_t3}")
            sim_sna = st.slider("Mục tiêu Natri (mEq/L):", 110, 150, min(145, max(135, cur_sna + 6)), key=f"t3_sim_sna_{preset_t3}")
            sim_cpk = st.number_input("Mục tiêu CPK (mcg/L):", 20, 8000, max(100, int(cur_cpk * 0.6)), 10, key=f"t3_sim_cpk_{preset_t3}")
            sim_plt = st.number_input("Mục tiêu Tiểu cầu:", 25000.0, 850000.0, float(cur_plt), 5000.0, key=f"t3_sim_plt_{preset_t3}")

        with a2:
            st.text_input("Trạng thái giả lập:", value="Điều chỉnh phác đồ lâm sàng", disabled=True)
            sim_hbp = st.selectbox("Kiểm soát Huyết áp:", [0, 1], index=0, format_func=lambda x: "Đã ổn định (0)" if x == 0 else "Còn cao (1)", key=f"t3_sim_hbp_{preset_t3}")
            sim_ana = st.selectbox("Điều trị Thiếu máu:", [0, 1], index=0, format_func=lambda x: "Đã cải thiện (0)" if x == 0 else "Còn thiếu máu (1)", key=f"t3_sim_ana_{preset_t3}")
            sim_dia = st.selectbox("Kiểm soát Tiểu đường:", [0, 1], index=cur_dia, format_func=lambda x: "Ổn định / Không (0)" if x == 0 else "Còn tiểu đường (1)", key=f"t3_sim_dia_{preset_t3}")
            sim_smo = st.selectbox("Cai thuốc lá:", [0, 1], index=0, format_func=lambda x: "Đã bỏ thuốc (0)" if x == 0 else "Vẫn hút (1)", key=f"t3_sim_smo_{preset_t3}")
            if use_time:
                sim_time = st.slider("Thời gian duy trì phác đồ (Ngày):", 1, 300, min(300, cur_time + 90), key=f"t3_sim_time_{preset_t3}")

    # Đóng gói dữ liệu Trước vs Sau can thiệp
    base_patient = {
        "age": cur_age, "anaemia": cur_ana, "creatinine_phosphokinase": cur_cpk,
        "diabetes": cur_dia, "ejection_fraction": cur_ef, "high_blood_pressure": cur_hbp,
        "platelets": cur_plt, "serum_creatinine": cur_scr, "serum_sodium": cur_sna,
        "sex": cur_sex, "smoking": cur_smo,
    }
    sim_patient = {
        "age": cur_age, "anaemia": sim_ana, "creatinine_phosphokinase": sim_cpk,
        "diabetes": sim_dia, "ejection_fraction": sim_ef, "high_blood_pressure": sim_hbp,
        "platelets": sim_plt, "serum_creatinine": sim_scr, "serum_sodium": sim_sna,
        "sex": cur_sex, "smoking": sim_smo,
    }
    if use_time:
        base_patient["time"] = cur_time
        sim_patient["time"] = sim_time

    df_before = pd.DataFrame([base_patient])[active_features]
    df_after = pd.DataFrame([sim_patient])[active_features]

    prob_before = float(active_pipeline.predict_proba(df_before)[0][1])
    prob_after = float(active_pipeline.predict_proba(df_after)[0][1])
    delta_prob = (prob_after - prob_before) * 100

    st.markdown("---")
    st.subheader("📈 Hiệu quả Dự báo Trước & Sau Can thiệp")
    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Nguy cơ Hiện tại (Trước can thiệp)",
        f"{prob_before * 100:.1f}%",
        "Vượt ngưỡng cảnh báo" if prob_before >= decision_threshold else "Dưới ngưỡng cảnh báo",
        delta_color="inverse",
    )
    k2.metric(
        "Nguy cơ Mục tiêu (Sau can thiệp)",
        f"{prob_after * 100:.1f}%",
        f"{delta_prob:+.1f}% thay đổi",
        delta_color="inverse",
    )
    with k3:
        if prob_after < decision_threshold:
            st.success(f"🎉 **ĐẠT NGƯỠNG AN TOÀN (< {decision_threshold * 100:.0f}%):** Phác đồ mục tiêu giúp đưa bệnh nhân về vùng kiểm soát an toàn.")
        else:
            st.warning(f"⚠️ **VẪN TRÊN NGƯỠNG CẢNH BÁO (≥ {decision_threshold * 100:.0f}%):** Cần tiếp tục tối ưu thêm chỉ số EF hoặc chức năng thận.")

    # Bảng đối chiếu các chỉ số thay đổi
    diff_rows = []
    for feat in active_features:
        if base_patient[feat] != sim_patient[feat]:
            diff_rows.append({
                "Chỉ số điều chỉnh": EXCEL_COLUMN_LABELS.get(feat, feat),
                "Trước can thiệp": base_patient[feat],
                "Mục tiêu sau can thiệp": sim_patient[feat],
            })
    if diff_rows:
        st.markdown("**📋 Tóm tắt Các chỉ số đã thay đổi trong Kịch bản Giả lập:**")
        st.dataframe(pd.DataFrame(diff_rows), use_container_width=True, hide_index=True)

    # Biểu đồ cột so sánh mức đóng góp SHAP trước và sau can thiệp
    sv_before = compute_shap_explanation(active_pipeline, df_before, active_features)
    sv_after = compute_shap_explanation(active_pipeline, df_after, active_features)

    comp_df = pd.DataFrame({
        "Chỉ số lâm sàng": active_features,
        "Trước can thiệp (SHAP)": sv_before.values,
        "Sau can thiệp (SHAP)": sv_after.values,
    }).set_index("Chỉ số lâm sàng")

    st.markdown("**So sánh Mức độ Tác động của từng Chỉ số lên Rủi ro (SHAP Value: Dương = Tăng rủi ro, Âm = Giảm rủi ro):**")
    st.bar_chart(comp_df)