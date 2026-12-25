"""Đọc BANKING77, chia tập và đọc bảng ánh xạ ý định → trợ lý."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from banking_router.config import RAW_DIR, ROUTING_MAP_PATH, SEED, VAL_SIZE

ROUTING_COLUMNS = ["intent", "intent_vi", "agent", "agent_vi"]


@dataclass(frozen=True)
class Splits:
    """Ba tập dữ liệu, mỗi tập có hai cột `text` và `intent`."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def full_train(self) -> pd.DataFrame:
        """Toàn bộ tập train gốc (train + val), dùng để huấn luyện mô hình cuối."""
        return pd.concat([self.train, self.val], ignore_index=True)


def load_raw(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc `train` hoặc `test` của BANKING77, đổi tên cột `category` thành `intent`."""
    path = raw_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Chạy `python -m banking_router.download` trước."
        )
    return pd.read_csv(path).rename(columns={"category": "intent"})[["text", "intent"]]


def make_splits(raw_dir: Path = RAW_DIR, val_size: float = VAL_SIZE, seed: int = SEED) -> Splits:
    """Giữ nguyên tập test gốc; tách `val_size` tập train theo tỷ lệ nhãn để làm validation."""
    full_train = load_raw("train", raw_dir)
    train, val = train_test_split(
        full_train, test_size=val_size, stratify=full_train["intent"], random_state=seed
    )
    return Splits(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=load_raw("test", raw_dir),
    )


def load_routing_map(path: Path = ROUTING_MAP_PATH) -> pd.DataFrame:
    """Đọc bảng ánh xạ và kiểm tra mỗi ý định xuất hiện đúng một lần."""
    routing_map = pd.read_csv(path)
    missing = set(ROUTING_COLUMNS) - set(routing_map.columns)
    if missing:
        raise ValueError(f"Bảng ánh xạ thiếu cột: {sorted(missing)}")
    duplicated = routing_map["intent"][routing_map["intent"].duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Ý định bị lặp trong bảng ánh xạ: {duplicated}")
    return routing_map[ROUTING_COLUMNS]


def check_coverage(routing_map: pd.DataFrame, intents: set[str]) -> None:
    """Báo lỗi nếu có ý định trong dữ liệu chưa được gán trợ lý hoặc ngược lại."""
    mapped = set(routing_map["intent"])
    if intents - mapped or mapped - intents:
        raise ValueError(
            f"Bảng ánh xạ không khớp dữ liệu. Thiếu: {sorted(intents - mapped)}; "
            f"thừa: {sorted(mapped - intents)}"
        )
