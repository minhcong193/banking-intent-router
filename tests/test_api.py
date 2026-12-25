import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.service import DemoService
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
def client():
    router = IntentRouter(KeywordModel(), ROUTING_MAP, threshold=0.5, metadata={"config": "fake"})
    service = DemoService(router=router, routing_map=router.routing_map, curve=CURVE)
    with TestClient(create_app(lambda: service)) as test_client:
        yield test_client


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
