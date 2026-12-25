"""Tải BANKING77 (PolyAI, giấy phép CC BY 4.0) về data/raw.

Chạy: python -m banking_router.download
"""

import logging
import urllib.request
from pathlib import Path

from banking_router.config import DATA_URL, RAW_DIR

log = logging.getLogger(__name__)


def download(raw_dir: Path = RAW_DIR, url_template: str = DATA_URL, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        target = raw_dir / f"{split}.csv"
        if target.exists() and not force:
            log.info("Đã có %s, bỏ qua.", target)
            continue
        url = url_template.format(split=split)
        log.info("Tải %s", url)
        urllib.request.urlretrieve(url, target)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download()
