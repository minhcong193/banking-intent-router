import numpy as np
import pandas as pd
import pytest

from banking_router.routing import Action, IntentRouter

ROUTING_MAP = pd.DataFrame(
    {
        "intent": ["lost_or_stolen_card", "pending_transfer", "request_refund"],
        "intent_vi": ["Báo mất thẻ", "Chuyển tiền đang chờ", "Yêu cầu hoàn tiền"],
        "agent": ["card", "transfer", "refund"],
        "agent_vi": ["Thẻ", "Chuyển tiền", "Hoàn tiền"],
    }
)


class FixedModel:
    """Mô hình giả trả về cùng một phân phối xác suất cho mọi câu."""

    classes_ = np.array(["lost_or_stolen_card", "pending_transfer", "request_refund"])

    def __init__(self, proba):
        self.proba = np.array(proba)

    def predict_proba(self, texts):
        return np.tile(self.proba, (len(texts), 1))


def make_router(proba, threshold=0.5):
    return IntentRouter(FixedModel(proba), ROUTING_MAP, threshold, metadata={"config": "test"})


def test_confident_prediction_is_routed_to_mapped_agent():
    decision = make_router([0.8, 0.15, 0.05]).decide("I lost my card")
    assert decision.action is Action.ROUTE
    assert (decision.best.intent, decision.best.agent_vi) == ("lost_or_stolen_card", "Thẻ")
    assert [c.score for c in decision.candidates] == pytest.approx([0.8, 0.15, 0.05])


def test_low_confidence_asks_for_clarification():
    decision = make_router([0.4, 0.35, 0.25]).decide("It's missing")
    assert decision.action is Action.CLARIFY


def test_threshold_override():
    router = make_router([0.4, 0.35, 0.25])
    assert router.decide("x", threshold=0.3).action is Action.ROUTE


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "router.joblib"
    make_router([0.1, 0.2, 0.7], threshold=0.6).save(path)
    loaded = IntentRouter.load(path)
    assert loaded.threshold == 0.6
    assert loaded.decide("refund?").best.agent == "refund"


def test_load_missing_model_explains_how_to_train(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"banking_router\.experiments"):
        IntentRouter.load(tmp_path / "none.joblib")
