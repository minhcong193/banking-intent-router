import pandas as pd
import pytest

from banking_router.data import check_coverage, load_raw, load_routing_map, make_splits
from banking_router.download import download


@pytest.fixture
def raw_dir(tmp_path):
    intents = [f"intent_{i}" for i in range(4)]
    train = pd.DataFrame(
        {"text": [f"train {i}" for i in range(80)], "category": [intents[i % 4] for i in range(80)]}
    )
    test = pd.DataFrame({"text": ["a", "b", "c", "d"], "category": intents})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_splits_keep_test_and_stratify_validation(raw_dir):
    splits = make_splits(raw_dir, val_size=0.25, seed=0)
    assert splits.test.equals(load_raw("test", raw_dir))
    assert len(splits.val) == 20 and len(splits.train) == 60
    assert splits.val["intent"].value_counts().nunique() == 1  # 5 câu mỗi nhãn
    assert not set(splits.train["text"]) & set(splits.val["text"])
    assert len(splits.full_train) == 80


def test_missing_raw_file_has_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"banking_router\.download"):
        load_raw("train", tmp_path)


def test_routing_map_covers_every_banking77_intent():
    routing_map = load_routing_map()
    check_coverage(routing_map, set(load_raw("train")["intent"]))
    assert routing_map["intent"].nunique() == 77


def test_coverage_check_reports_unmapped_intent():
    routing_map = pd.DataFrame(
        {"intent": ["a"], "intent_vi": ["A"], "agent": ["card"], "agent_vi": ["Thẻ"]}
    )
    with pytest.raises(ValueError, match="Thiếu: \\['b'\\]"):
        check_coverage(routing_map, {"a", "b"})


def test_download_copies_both_splits(raw_dir, tmp_path_factory):
    target = tmp_path_factory.mktemp("downloaded")
    download(target, url_template=raw_dir.as_uri() + "/{split}.csv")
    assert (target / "train.csv").read_text() == (raw_dir / "train.csv").read_text()
    assert (target / "test.csv").exists()
