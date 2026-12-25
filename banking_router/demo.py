"""Gói triển khai của demo và quy trình nạp hoặc huấn luyện khi khởi động."""

import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from banking_router.config import DEMO_PATH
from banking_router.routing import IntentRouter

MODEL_NAMES = {
    "naive_bayes": "Multinomial Naive Bayes (MNB)",
    "linear_svm": "SVM tuyến tính",
    "random_forest": "Random Forest",
}


@dataclass
class DemoBundle:
    routers: dict[str, IntentRouter]
    default_model: str
    comparison: pd.DataFrame
    grid: pd.DataFrame
    default_curve: pd.DataFrame

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Tạo tệp ngay trong models/ để kế thừa quyền của thư mục khi đổi tên trên Windows.
        staged = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        stream = staged.open("xb")
        try:
            with stream:
                joblib.dump(self, stream, compress=3)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _load(path: Path) -> DemoBundle | None:
    try:
        with path.open("rb") as stream:
            bundle = joblib.load(stream)
    except FileNotFoundError:
        return None
    except PermissionError as error:
        raise PermissionError(
            f"Không thể đọc {path}. Kiểm tra quyền đọc của tài khoản chạy demo "
            "và xem tệp có đang bị khóa, rồi bấm Thử lại."
        ) from error
    except Exception:
        logging.getLogger(__name__).exception("Không nạp được gói demo tại %s", path)
        return None
    if (
        isinstance(bundle, DemoBundle)
        and bundle.routers.keys() == MODEL_NAMES.keys()
        and bundle.default_model in bundle.routers
        and not bundle.comparison.empty
        and not bundle.grid.empty
    ):
        return bundle
    return None


def load_or_train(
    progress: Callable[[str], None], path: Path = DEMO_PATH, *, refresh_reports: bool = False
) -> DemoBundle:
    from banking_router.experiments import train_demo

    if not refresh_reports and (bundle := _load(path)) is not None:
        return bundle
    path.parent.mkdir(parents=True, exist_ok=True)
    progress("Đang chuẩn bị huấn luyện")
    # Khóa được hệ điều hành giải phóng nếu tiến trình dừng giữa chừng.
    with closing(sqlite3.connect(path.with_suffix(".lock.db"), timeout=3600)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        if not refresh_reports and (bundle := _load(path)) is not None:
            return bundle
        bundle = train_demo(progress, refresh_reports=refresh_reports)
        progress("Đang lưu kết quả huấn luyện")
        bundle.save(path)
        return bundle
