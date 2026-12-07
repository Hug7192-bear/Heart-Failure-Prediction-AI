# 🫀 Hệ thống AI Hỗ trợ Tiên lượng & Sàng lọc Nguy cơ Suy tim (CDSS)
> **Bài tập lớn học phần: Trí tuệ nhân tạo (UET.CS2046 – Nhóm 19)**  
> **Đề tài:** Nghiên cứu và Xây dựng Hệ thống AI Dự đoán Nguy cơ Suy tim dựa trên Chỉ số Lâm sàng tích hợp Explainable AI (SHAP)

---

## 📌 1. Giới thiệu & Mục tiêu đề tài
Suy tim là một trong những nguyên nhân hàng đầu gây tử vong và tái nhập viện trên toàn cầu. Việc sàng lọc sớm bệnh nhân có nguy cơ cao giúp bác sĩ đưa ra phác đồ can thiệp kịp thời, giảm thiểu tỷ lệ tử vong.

Dự án này giải quyết các thách thức cốt lõi của bài toán học máy trong y tế (**Medical AI**):
1. **Xử lý mất cân bằng dữ liệu hỗn hợp (Mixed-Type Class Imbalance):** Tỷ lệ bệnh nhân tử vong/nguy cơ cao chiếm thiểu số (~32%) so với nhóm an toàn (~68%), đồng thời dữ liệu bao gồm cả biến liên tục lẫn biến phân loại nhị phân. Hệ thống thiết kế quy trình chống rò rỉ dữ liệu (*Zero Data Leakage*) và ưu tiên tối đa hóa độ nhạy (**Recall**) để hạn chế bỏ sót ca bệnh nặng (*False Negative*).
2. **Tính giải thích của mô hình (Explainable AI - XAI):** Ứng dụng **SHAP** (*SHapley Additive exPlanations*) để minh bạch hóa mức độ đóng góp của từng chỉ số sinh hóa theo đơn vị y khoa thực tế đối với quyết định dự đoán của AI.
3. **Ứng dụng hỗ trợ quyết định lâm sàng (CDSS):** Xây dựng phần mềm web tương tác đa chức năng phục vụ chẩn đoán cá thể, sàng lọc hàng loạt theo lô và giả lập hiệu quả can thiệp điều trị.

---

## ✨ 2. Những Nâng cấp & Cải tiến Kiến trúc Nổi bật
So với phiên bản thử nghiệm ban đầu, hệ thống đã được tái cấu trúc toàn diện theo nguyên tắc **Single Source of Truth** (đồng bộ 100% giữa huấn luyện, trực quan hóa và ứng dụng web):

* **Kiến trúc cấu hình tập trung & Offline-First (`src/config.py`):** Tự động quản lý đường dẫn tuyệt đối (không gặp lỗi sai thư mục khi chạy lệnh từ bất kỳ vị trí nào) và tự động lưu trữ bản sao dữ liệu cục bộ vào `data/` để hoạt động ổn định ngay cả khi mất kết nối mạng.
* **Nâng cấp thuật toán cân bằng dữ liệu lên `SMOTENC`:** Thay thế `SMOTE` tuyến tính truyền thống bằng **SMOTENC** (*Synthetic Minority Over-sampling Technique for Nominal and Continuous*) nhằm bảo toàn nguyên vẹn giá trị nhị phân `0/1` cho 5 đặc trưng bệnh nền và nhân trắc (`anaemia`, `diabetes`, `high_blood_pressure`, `sex`, `smoking`).
* **Tối ưu ngưỡng quyết định y khoa ($\tau^*$) & Kiểm định thống kê:**
  * Tự động dò tìm ngưỡng phân loại tối ưu hóa chỉ số **$F_2$-Score** (đặt trọng số ưu tiên `Recall` gấp 4 lần `Precision`) thay cho ngưỡng mặc định `0.50`, giúp giảm đáng kể tỷ lệ bỏ sót bệnh nhân nguy kịch.
  * Tích hợp kiểm định **Wilcoxon Signed-Rank Test** ($p\text{-value}$) để chứng minh ý nghĩa thống kê của mô hình tối ưu so với mô hình cơ sở (Baseline).
* **Đóng gói mô hình đồng bộ (`Bundle Artifact .joblib`):** Lưu trọn vẹn bộ tiền xử lý (`StandardScaler`), mô hình tối ưu (**LightGBM Optuna Tuned**), ngưỡng cảnh báo $\tau^*$ và dữ liệu kiểm thử chéo *Out-of-Fold (OOF)* vào một tệp duy nhất, đảm bảo biểu đồ đánh giá và kết quả dự đoán trên Web khớp nhau tuyệt đối.
* **Nâng cấp Giao diện Web Demo (`src/app.py`) với 3 Tab chuyên biệt:**
  1. **Tab 1 – Chẩn đoán Cá thể & Giải thích SHAP:** Nạp nhanh hồ sơ mẫu, dự đoán xác suất theo ngưỡng $\tau^*$, vẽ biểu đồ **SHAP Waterfall** theo giá trị xét nghiệm thực tế và cho phép tải **Phiếu Kết quả Lâm sàng (`.txt`)**.
  2. **Tab 2 – Sàng lọc Hàng loạt (Batch Screening):** Hỗ trợ gắn **Mã người thực hiện sàng lọc**, tự động nhận diện hoặc cấp **Mã bệnh nhân** (`BN-001`, `BN-002`...), tích hợp sẵn **5 tệp dữ liệu kiểm thử chuẩn** (`10`, `20`, `30`, `50`, `100` bệnh nhân) và xuất báo cáo **Excel (`.xlsx`)** định dạng chuyên nghiệp (tiêu đề hành chính, thống kê tổng hợp, tự giãn độ rộng cột, tô màu phân tầng rủi ro).
  3. **Tab 3 – Giả lập Can thiệp Điều trị (*What-If Analysis*):** Cho phép tùy chỉnh tự do toàn bộ chỉ số của **Hồ sơ Hiện tại** song song với **Thiết lập Mục tiêu Điều trị**, hiển thị bảng đối chiếu các chỉ số thay đổi và biểu đồ cột so sánh tác động SHAP trước – sau can thiệp.

---

## 📊 3. Tập dữ liệu (Dataset)
Dự án sử dụng bộ dữ liệu chuẩn mực **Heart Failure Clinical Records** từ kho dữ liệu UCI / Kaggle gồm **299 hồ sơ bệnh nhân** với **12 đặc trưng lâm sàng** và **1 biến mục tiêu** (`DEATH_EVENT`):

| Nhóm đặc trưng | Tên cột | Loại biến | Mô tả chỉ số y khoa & Đơn vị |
| :--- | :--- | :---: | :--- |
| **Sinh hóa & Xét nghiệm** | `ejection_fraction` | Liên tục | Phân suất tống máu (% lượng máu bơm ra khỏi tim mỗi nhịp) |
| | `serum_creatinine` | Liên tục | Nồng độ Creatinine huyết thanh (mg/dL) |
| | `serum_sodium` | Liên tục | Nồng độ Natri huyết thanh (mEq/L) |
| | `creatinine_phosphokinase` | Liên tục | Mức độ enzyme CPK trong máu (mcg/L) |
| | `platelets` | Liên tục | Số lượng tiểu cầu trong máu (kiloplatelets/mL) |
| **Bệnh nền & Nhân trắc** | `age` | Liên tục | Tuổi bệnh nhân (năm) |
| | `anaemia` | Nhị phân | Tình trạng thiếu máu (`0`: Không, `1`: Có) |
| | `diabetes` | Nhị phân | Bệnh tiểu đường (`0`: Không, `1`: Có) |
| | `high_blood_pressure` | Nhị phân | Cao huyết áp (`0`: Không, `1`: Có) |
| | `sex` | Nhị phân | Giới tính (`0`: Nữ, `1`: Nam) |
| | `smoking` | Nhị phân | Tiền sử hút thuốc (`0`: Không, `1`: Có) |
| **Theo dõi điều trị** | `time` | Liên tục | Thời gian theo dõi bệnh nhân (ngày) |
| **Biến mục tiêu** | `DEATH_EVENT` | Nhị phân | `0`: Sống sót / Nguy cơ thấp — `1`: Tử vong / Nguy cơ cao |

---

## ⚙️ 4. Phương pháp & Quy trình Thực nghiệm

### 4.1. Kiến trúc chống rò rỉ dữ liệu (Zero Data Leakage Pipeline)
Toàn bộ quá trình cân bằng dữ liệu và chuẩn hóa được đóng gói bên trong `imblearn.pipeline.Pipeline` kết hợp kiểm định chéo **Stratified 10-Fold Cross-Validation**:
* Chỉ thực hiện sinh mẫu tổng hợp (`SMOTENC`) và tính tham số chuẩn hóa (`StandardScaler`) trên **9 folds huấn luyện**.
* Giữ nguyên **1 fold kiểm thử** độc lập hoàn toàn để đánh giá khách quan.

### 4.2. Mô hình hóa, Tối ưu hóa & Chọn ngưỡng Y khoa
* **Mô hình cơ sở (Baseline):** Logistic Regression, Random Forest.
* **Mô hình nâng cao (Gradient Boosting):** XGBoost, LightGBM, CatBoost.
* **Tinh chỉnh siêu tham số (Hyperparameter Tuning):** Sử dụng **Optuna** (Inner 5-Fold CV) tối ưu hóa hàm mục tiêu ưu tiên độ nhạy y khoa:
  $$\text{Score} = 0.6 \times \text{Recall} + 0.4 \times \text{ROC-AUC}$$
* **Kết hợp mô hình (Ensemble Learning):** Soft Voting kết hợp xác suất dự đoán từ XGBoost, LightGBM và CatBoost.
* **Tối ưu ngưỡng quyết định ($\tau^*$):** Tối đa hóa chỉ số $F_2$-Score trên tập dự đoán *Out-of-Fold*:
  $$F_2 = (1 + 2^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{(2^2 \cdot \text{Precision}) + \text{Recall}}$$

---

## 📈 5. Kết quả Thực nghiệm Tham chiếu (Stratified 10-Fold CV)

Hệ thống được thực nghiệm trên **2 kịch bản lâm sàng** (ghi nhận kết quả dạng `Mean ± Std` qua 10 folds ở ngưỡng chuẩn `0.50` trước khi áp dụng tối ưu ngưỡng $\tau^*$):

### Kịch bản 1: Đầy đủ 12 đặc trưng (Bao gồm thời gian theo dõi `time`)
| Mô hình | Recall (Ưu tiên) | Precision | F1-Score | ROC-AUC | PR-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.7700 ± 0.1204 | 0.6756 ± 0.0994 | 0.7121 ± 0.0782 | 0.8694 ± 0.0584 | 0.7878 ± 0.0857 | 0.7994 ± 0.0593 |
| Random Forest (Baseline) | 0.7389 ± 0.1728 | 0.7583 ± 0.0975 | 0.7429 ± 0.1285 | 0.9068 ± 0.0461 | 0.8158 ± 0.0876 | 0.8429 ± 0.0699 |
| XGBoost (Optuna Tuned) | 0.8211 ± 0.1312 | 0.7126 ± 0.0808 | 0.7570 ± 0.0800 | 0.8913 ± 0.0404 | 0.8023 ± 0.0658 | 0.8329 ± 0.0514 |
| **LightGBM (Optuna Tuned)** | **0.8422 ± 0.1250** | 0.7146 ± 0.0922 | 0.7667 ± 0.0821 | 0.8994 ± 0.0452 | **0.8288 ± 0.0821** | 0.8362 ± 0.0564 |
| **Soft Voting Ensemble** | 0.8011 ± 0.1169 | **0.7637 ± 0.0804** | **0.7791 ± 0.0877** | **0.9000 ± 0.0408** | 0.8241 ± 0.0772 | **0.8562 ± 0.0538** |

### Kịch bản 2: 11 đặc trưng lâm sàng (Loại bỏ biến `time` — Sàng lọc tức thời khi nhập viện)
| Mô hình | Recall (Ưu tiên) | Precision | F1-Score | ROC-AUC | PR-AUC | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.7011 ± 0.1684 | 0.5372 ± 0.1048 | 0.6011 ± 0.1135 | 0.7660 ± 0.0689 | 0.6583 ± 0.1135 | 0.7061 ± 0.0777 |
| Random Forest (Baseline) | 0.5778 ± 0.1447 | 0.5826 ± 0.1039 | 0.5751 ± 0.1125 | 0.7753 ± 0.0834 | 0.6354 ± 0.1216 | 0.7293 ± 0.0731 |
| XGBoost (Optuna Tuned) | 0.7000 ± 0.1200 | **0.6037 ± 0.0744** | 0.6441 ± 0.0791 | **0.7981 ± 0.0883** | **0.6967 ± 0.1274** | **0.7528 ± 0.0573** |
| **LightGBM (Optuna Tuned)** | **0.7422 ± 0.0980** | 0.5877 ± 0.1065 | **0.6512 ± 0.0855** | 0.7893 ± 0.0787 | 0.6802 ± 0.1266 | 0.7395 ± 0.0793 |

---

## 📁 6. Cấu trúc Thư mục Dự án

```text
Heart-Failure-Prediction/
├── data/                                          # Lưu trữ dữ liệu gốc & bộ tệp kiểm thử hàng loạt
│   ├── heart_failure_clinical_records_dataset.csv # Dữ liệu gốc 299 bệnh nhân (tự động tải & lưu cục bộ)
│   └── test_batches/                              # Chứa 5 tệp Excel mẫu (10, 20, 30, 50, 100 bệnh nhân)
├── models/                                        # Lưu trữ gói mô hình đã huấn luyện & tối ưu (.joblib)
│   ├── heart_failure_model_full_features.joblib   # Gói mô hình tối ưu (đầy đủ 12 đặc trưng)
│   └── heart_failure_model_no_time.joblib         # Gói mô hình tối ưu (11 đặc trưng lâm sàng)
├── notebooks/                                     # Jupyter Notebooks khám phá dữ liệu (EDA) & thử nghiệm
├── outputs/                                       # Các biểu đồ đánh giá (300 DPI) & giải thích SHAP
│   ├── 1_ROC_Curve_Comparison.png                 # So sánh đường cong ROC-AUC giữa các mô hình
│   ├── 2_Confusion_Matrix_LightGBM.png            # So sánh Ma trận nhầm lẫn: Ngưỡng 0.50 vs Ngưỡng τ*
│   ├── 3_Feature_Importance_LightGBM.png          # Mức độ quan trọng đặc trưng của LightGBM
│   ├── 4_SHAP_Summary_Plot.png                    # Phân tích tác động toàn cục của từng chỉ số lâm sàng
│   └── 5_SHAP_Waterfall_Case.png                  # Giải thích chi tiết trên ca bệnh nguy cơ cao điển hình
├── src/                                           # Mã nguồn chính của hệ thống
│   ├── config.py                                  # Cấu hình đường dẫn, danh sách đặc trưng & nạp dữ liệu
│   ├── train_pipeline.py                          # Pipeline huấn luyện SMOTENC, Optuna, Wilcoxon & đóng gói mô hình
│   ├── evaluate_and_shap.py                       # Script trích xuất biểu đồ đánh giá & giải thích SHAP
│   └── app.py                                     # Ứng dụng Web Demo 3 Tab xây dựng bằng Streamlit
├── requirements.txt                               # Danh sách thư viện môi trường Python
└── README.md                                      # Tài liệu hướng dẫn cài đặt, huấn luyện mô hình & chạy Web
```

---

## 🚀 7. Hướng dẫn Cài đặt Môi trường

### Bước 1: Yêu cầu hệ thống
* **Python:** Phiên bản `3.9` trở lên (khuyến nghị `3.10` – `3.13`).
* **Git:** Đã cài đặt trên máy để tải mã nguồn.

### Bước 2: Tải mã nguồn về máy
Mở Terminal (hoặc PowerShell / CMD) và chạy lệnh:
```bash
git clone [https://github.com/Hug7192-bear/Heart-Failure-Prediction.git](https://github.com/Hug7192-bear/Heart-Failure-Prediction.git)
cd Heart-Failure-Prediction
```

### Bước 3: Tạo môi trường ảo (`venv`) và cài đặt các thư viện cần thiết
* **Trên Windows (PowerShell / CMD):**
  ```bash
  python -m venv venv
  .\venv\Scripts\activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```
  *(Lưu ý: Nếu PowerShell báo lỗi chặn chạy script, hãy chạy lệnh `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` rồi kích hoạt lại môi trường ảo).*

* **Trên macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```

---

## 🧠 8. Hướng dẫn Cài đặt Mô hình, Huấn luyện & Tái lập Kết quả

Để khởi tạo các tệp trọng số mô hình (`.joblib`) phục vụ cho ứng dụng Web và tái lập toàn bộ kết quả thực nghiệm (với `RANDOM_STATE = 42`), anh/bạn thực hiện 2 bước sau trong môi trường `(venv)`:

### Bước 1: Huấn luyện, tối ưu siêu tham số và đóng gói mô hình
Chạy lệnh sau để thực hiện quy trình `SMOTENC` + `Stratified 10-Fold CV` + `Optuna` + kiểm định thống kê `Wilcoxon` và tối ưu ngưỡng $F_2$-Score:
```bash
python src/train_pipeline.py
```
* **Kết quả thu được:**
  * Dữ liệu gốc được tự động lưu tại `data/heart_failure_clinical_records_dataset.csv`.
  * Hai gói mô hình hoàn chỉnh được cài đặt và lưu vào thư mục `models/`:
    * `models/heart_failure_model_full_features.joblib` (12 đặc trưng).
    * `models/heart_failure_model_no_time.joblib` (11 đặc trưng lâm sàng).

### Bước 2: Xuất bộ 5 biểu đồ đánh giá & giải thích mô hình (SHAP)
Sau khi có tệp mô hình ở Bước 1, chạy lệnh sau để xuất toàn bộ biểu đồ phân tích độ phân giải cao vào thư mục `outputs/`:
```bash
python src/evaluate_and_shap.py
```

---

## 🌐 9. Hướng dẫn Khởi động & Sử dụng Web Demo (Streamlit)

### Bước 1: Khởi chạy máy chủ Web
Đảm bảo đã hoàn thành Bước 1 ở Mục 8 (đã có các file `.joblib` trong thư mục `models/`), chạy lệnh:
```bash
streamlit run src/app.py
```
Trình duyệt sẽ tự động mở giao diện ứng dụng tại địa chỉ: **`http://localhost:8501`**. *(Để tắt server, quay lại Terminal và nhấn `Ctrl + C`)*.

### Bước 2: Hướng dẫn sử dụng các chức năng chính trên Web
1. **Thanh cấu hình bên trái (Sidebar):**
   * Chuyển đổi linh hoạt giữa **Kịch bản 11 chỉ số** (Sàng lọc tức thời khi nhập viện) và **Kịch bản 12 chỉ số** (Tiên lượng theo dõi điều trị).
   * Lựa chọn **Ngưỡng tối ưu $F_2$-Score ($\tau^*$)** (khuyến nghị) hoặc tự điều chỉnh ngưỡng cảnh báo thủ công.
2. **Tab 1 – Chẩn đoán Cá thể & Giải thích SHAP:**
   * Chọn nhanh hồ sơ mẫu hoặc nhập chỉ số sinh hóa của bệnh nhân $\rightarrow$ bấm **🔍 Phân tích & Dự đoán Nguy cơ** để xem xác suất rủi ro, biểu đồ **SHAP Waterfall** và tải **Phiếu Kết quả Lâm sàng (`.txt`)**.
3. **Tab 2 – Sàng lọc Hàng loạt (Batch Screening):**
   * Nhập **Mã người thực hiện sàng lọc / Bác sĩ**.
   * Tải nhanh một trong **5 tệp Excel kiểm thử chuẩn** (`10`, `20`, `30`, `50` hoặc `100` bệnh nhân) hoặc tải lên tệp `.xlsx`/`.csv` của riêng bạn.
   * Xem bảng thống kê tổng hợp (Tổng bệnh nhân, Ca Nguy cơ cao, Ca An toàn, Rủi ro trung bình) và tải về **Báo cáo Excel chuẩn định dạng (`.xlsx`)** đã tô màu cảnh báo và giãn đủ độ rộng cột.
4. **Tab 3 – Giả lập Can thiệp Điều trị (*What-If Analysis*):**
   * Tùy chỉnh trực tiếp toàn bộ chỉ số của **Hồ sơ Hiện tại** ở cột bên trái và thiết lập **Mục tiêu Can thiệp** ở cột bên phải để theo dõi mức độ giảm rủi ro và sự thay đổi giá trị SHAP trước – sau điều trị.

---

## 👥 10. Thành viên Nhóm thực hiện (Nhóm 19 – UET.CS2046)
* **Bùi Mạnh Hùng** – Thiết kế kiến trúc hệ thống, Phát triển Pipeline AI (`SMOTENC`, Optuna, $F_2$ Threshold), Giải thích mô hình SHAP & Xây dựng Web Demo Streamlit.
* **Trần Xuân Triều** – Khảo sát dữ liệu, Xây dựng mô hình đối chứng (Baseline) & Đánh giá kết quả thực nghiệm.