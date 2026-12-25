import numpy as np
import pandas as pd
import pytest

from banking_router.metrics import (
    choose_threshold,
    routing_outcome,
    threshold_curve,
    top_confused_pairs,
)

TRUE_AGENTS = np.array(["card", "card", "transfer", "transfer"])
PRED_AGENTS = np.array(["card", "transfer", "transfer", "card"])
CONFIDENCE = np.array([0.9, 0.4, 0.8, 0.7])


def test_routing_outcome_counts_only_routed_requests_as_misrouted():
    outcome = routing_outcome(TRUE_AGENTS, PRED_AGENTS, CONFIDENCE, threshold=0.5)
    assert (outcome.n_routed, outcome.n_misrouted, outcome.n_clarify) == (3, 1, 1)
    assert outcome.misroute_rate == pytest.approx(1 / 3)
    assert outcome.clarify_rate == pytest.approx(1 / 4)


def test_always_route_means_no_clarification():
    outcome = routing_outcome(TRUE_AGENTS, PRED_AGENTS, CONFIDENCE, threshold=0.0)
    assert outcome.clarify_rate == 0 and outcome.misroute_rate == pytest.approx(0.5)


def test_choose_threshold_prefers_fewest_clarifications_within_target():
    curve = threshold_curve(TRUE_AGENTS, PRED_AGENTS, CONFIDENCE, np.array([0.0, 0.5, 0.75, 0.85]))
    # 0.75: chỉ còn hai yêu cầu đúng được chuyển → chuyển sai 0%.
    assert choose_threshold(curve, target_misroute_rate=0.0) == 0.75
    assert choose_threshold(curve, target_misroute_rate=0.5) == 0.0


def test_top_confused_pairs_ignore_correct_predictions():
    y_true = pd.Series(["a", "a", "a", "b", "b"])
    y_pred = np.array(["a", "b", "b", "a", "b"])
    pairs = top_confused_pairs(y_true, y_pred, k=5)
    assert pairs.to_dict("records") == [
        {"true_intent": "a", "pred_intent": "b", "count": 2},
        {"true_intent": "b", "pred_intent": "a", "count": 1},
    ]
