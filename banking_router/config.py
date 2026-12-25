"""Đường dẫn và hằng số dùng chung cho toàn dự án."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
ROUTING_MAP_PATH = ROOT / "data" / "routing_map.csv"
MODEL_PATH = ROOT / "models" / "router.joblib"
DEMO_PATH = ROOT / "models" / "demo.joblib"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

DATA_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/{split}.csv"
)

SEED = 42
VAL_SIZE = 0.15  # phần tập train tách ra để chọn mô hình và ngưỡng
CALIBRATION_FOLDS = 5
TARGET_MISROUTE_RATE = 0.02  # tỷ lệ chuyển sai tối đa chấp nhận khi chọn ngưỡng
TOP_K = 3
