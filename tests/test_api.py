from pathlib import Path
from threading import Event
from time import monotonic, sleep

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.service import DemoService
from banking_router.demo import MODEL_NAMES, DemoBundle, load_or_train
from banking_router.routing import IntentRouter

ROUTING_MAP = pd.DataFrame(
    {
        "intent": ["lost_or_stolen_card", "card_arrival", "pending_transfer"],
        "intent_vi": ["Báo mất thẻ", "Chưa nhận được thẻ", "Chuyển tiền đang chờ"],
        "agent": ["card", "card", "transfer"],
        "agent_vi": ["Thẻ", "Thẻ", "Chuyển tiền"],
    }
)
CURVE = pd.DataFrame(
    {
        "threshold": [0.0, 0.5],
        "n_total": [10, 10],
        "n_routed": [10, 8],
        "n_misrouted": [2, 1],
        "n_clarify": [0, 2],
        "misroute_rate": [0.2, 0.125],
        "clarify_rate": [0.0, 0.2],
    }
)


class KeywordModel:
    """Mô hình giả: chắc chắn với câu có “card”, phân vân với câu khác."""

    classes_ = np.array(ROUTING_MAP["intent"])

    def predict_proba(self, texts):
        confident, unsure = [0.8, 0.15, 0.05], [0.4, 0.25, 0.35]
        return np.array([confident if "card" in t else unsure for t in texts])


@pytest.fixture
def bundle():
    routers = {
        key: IntentRouter(KeywordModel(), ROUTING_MAP, threshold, {"config": "fake"})
        for key, threshold in zip(MODEL_NAMES, [0.9, 0.5, 0.3], strict=True)
    }
    scores = pd.DataFrame([{"experiment": "E1", "config": "fake"}])
    return DemoBundle(routers, "linear_svm", scores, scores, CURVE)


def wait_for_state(client, state):
    deadline = monotonic() + 5
    while client.get("/api/training").json()["state"] != state:
        assert monotonic() < deadline
        sleep(0.01)


@pytest.fixture
def client(bundle):
    with TestClient(create_app(lambda progress: DemoService(bundle))) as test_client:
        wait_for_state(test_client, "ready")
        yield test_client


def test_selection_uses_requested_model_and_its_threshold(client):
    experiments = client.get("/api/experiments").json()
    assert {m["id"] for m in experiments["models"]} == MODEL_NAMES.keys()
    assert experiments["comparison"] and experiments["grid"]
    for model, threshold in [("naive_bayes", 0.9), ("linear_svm", 0.5), ("random_forest", 0.3)]:
        body = client.post("/api/route", json={"text": "card", "model": model}).json()
        assert body["threshold"] == threshold
    assert client.post("/api/route", json={"text": "card", "model": "unknown"}).status_code == 422


def test_training_error_and_retry(bundle):
    release = Event()
    calls = []

    def load(progress):
        calls.append(1)
        if len(calls) == 1:
            progress("Đang huấn luyện")
            assert release.wait(timeout=5)
            raise ValueError("Thiếu dữ liệu")
        return DemoService(bundle)

    with TestClient(create_app(load)) as client:
        wait_for_state(client, "training")
        assert client.post("/api/training").json()["state"] == "training"
        assert client.get("/api/experiments").status_code == 503
        release.set()
        wait_for_state(client, "error")
        client.post("/api/training")
        wait_for_state(client, "ready")
        assert len(calls) == 2


def test_partial_or_missing_bundle_is_trained_once(tmp_path, bundle, monkeypatch):
    calls = []

    def train(progress, *, refresh_reports):
        calls.append(1)
        return bundle

    monkeypatch.setattr("banking_router.experiments.train_demo", train)
    path = tmp_path / "demo.joblib"
    for attempt in range(2):
        if attempt:
            path.write_bytes(b"incomplete")
        assert load_or_train(lambda _: None, path).default_model == "linear_svm"
        assert load_or_train(lambda _: None, path).routers.keys() == MODEL_NAMES.keys()
        assert len(calls) == attempt + 1


def test_unreadable_bundle_reports_permission_error_before_training(tmp_path, monkeypatch):
    path = tmp_path / "demo.joblib"
    path.touch()
    original_open = Path.open

    def open_file(self, *args, **kwargs):
        if self == path:
            raise PermissionError("Access denied")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(PermissionError, match="quyền đọc"):
        load_or_train(lambda _: pytest.fail("Đã chuyển sang huấn luyện"), path)


def test_health_reports_model_and_default_threshold(client):
    body = client.get("/api/health").json()
    assert body == {
        "status": "ok",
        "model": "fake",
        "default_threshold": 0.5,
        "n_intents": 3,
        "n_agents": 2,
    }


def test_confident_question_is_routed_with_agent_message(client):
    body = client.post("/api/route", json={"text": "I lost my card"}).json()
    assert body["action"] == "route"
    assert body["best"]["agent_vi"] == "Thẻ"
    assert body["candidates"][0]["intent"] == "lost_or_stolen_card"
    assert "Trợ lý Thẻ" in body["message"]


def test_unsure_question_asks_for_clarification(client):
    body = client.post("/api/route", json={"text": "It was declined"}).json()
    assert body["action"] == "clarify"
    assert len(body["candidates"]) == 3
    assert "nói rõ hơn" in body["message"]


def test_threshold_in_request_overrides_default(client):
    body = client.post("/api/route", json={"text": "I lost my card", "threshold": 0.9}).json()
    assert body["action"] == "clarify"
    assert body["threshold"] == 0.9


@pytest.mark.parametrize(
    "payload",
    [{"text": "   "}, {"text": "card", "threshold": 1.5}, {"text": "x" * 501}, {}],
)
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/api/route", json=payload).status_code == 422


def test_curve_and_agents_endpoints(client):
    curve = client.get("/api/curve").json()
    assert curve["n_total"] == 10
    assert curve["points"][1]["clarify_rate"] == 0.2
    agents = client.get("/api/agents").json()
    assert agents[0] == {
        "agent": "card",
        "agent_vi": "Thẻ",
        "intents": ["Báo mất thẻ", "Chưa nhận được thẻ"],
    }


def test_examples_and_frontend_are_served(client):
    assert len(client.get("/api/examples").json()) == 4
    page = client.get("/")
    assert page.status_code == 200
    assert "Điều phối yêu cầu khách hàng" in page.text


@pytest.mark.parametrize("path", ["/", "/app.js", "/styles.css"])
def test_browser_revalidates_frontend_files(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    cached = client.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert cached.status_code == 304
    assert cached.headers["cache-control"] == "no-cache"
