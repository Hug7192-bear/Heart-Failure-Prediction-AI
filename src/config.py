from pathlib import Path
import pandas as pd

# Tự động xác định thư mục gốc của dự án bất kể chạy lệnh từ đâu
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# Đảm bảo các thư mục luôn tồn tại
for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/"
    "heart_failure_clinical_records_dataset.csv"
)
LOCAL_DATA_PATH = DATA_DIR / "heart_failure_clinical_records_dataset.csv"

RANDOM_STATE = 42
N_SPLITS = 10

# Danh sách đặc trưng chuẩn hóa thứ tự cột
CLINICAL_FEATURES_11 = [
    "age",
    "anaemia",
    "creatinine_phosphokinase",
    "diabetes",
    "ejection_fraction",
    "high_blood_pressure",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "sex",
    "smoking",
]
ALL_FEATURES_12 = CLINICAL_FEATURES_11 + ["time"]
TARGET_COL = "DEATH_EVENT"

# Vị trí các cột phân loại nhị phân (0/1) phục vụ thuật toán SMOTENC
CATEGORICAL_FEATURE_INDICES = [1, 3, 5, 9, 10]


def load_dataset() -> pd.DataFrame:
    """Ưu tiên đọc dữ liệu nội bộ trong data/; nếu chưa có sẽ tải từ UCI và lưu lại."""
    if LOCAL_DATA_PATH.exists():
        return pd.read_csv(LOCAL_DATA_PATH)

    df = pd.read_csv(DATA_URL)
    df.to_csv(LOCAL_DATA_PATH, index=False)
    return df