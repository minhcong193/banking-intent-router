"""Chạy thử giao diện demo (cần mô hình đã huấn luyện trong models/)."""

import pytest

from banking_router.config import MODEL_PATH, REPORT_DIR, ROOT

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not (REPORT_DIR / "threshold_curve_test.csv").exists(),
    reason="Cần chạy `python -m banking_router.experiments` trước",
)


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()


def test_app_starts_without_query(app):
    assert not app.exception
    assert app.title[0].value.startswith("Điều phối")


def test_clear_question_is_routed_to_card_agent(app):
    app.text_input(key="query").input("I lost my card").run()
    assert not app.exception
    assert "Thẻ" in app.success[0].value


def test_ambiguous_example_asks_for_clarification(app):
    app.button[2].click().run()  # nút "Câu mơ hồ"
    assert app.text_input(key="query").value == "It was declined"
    assert "hỏi lại" in app.warning[0].value


def test_raising_threshold_turns_routing_into_clarification(app):
    app.text_input(key="query").input("It's missing").run()
    assert app.success  # ngưỡng mặc định: vẫn chuyển cho trợ lý Thẻ
    app.slider[0].set_value(0.7).run()
    assert not app.success and app.warning
