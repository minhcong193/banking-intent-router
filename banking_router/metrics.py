"""Chỉ số nhận diện ý định và chỉ số điều phối."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def intent_scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


@dataclass(frozen=True)
class RoutingOutcome:
    """Kết quả điều phối tại một ngưỡng tin cậy.

    - Tỷ lệ chuyển sai = số yêu cầu chuyển sai trợ lý / số yêu cầu được tự động chuyển.
    - Tỷ lệ hỏi lại = số yêu cầu cần làm rõ / tổng số yêu cầu.
    """

    threshold: float
    n_total: int
    n_routed: int
    n_misrouted: int
    n_clarify: int

    @property
    def misroute_rate(self) -> float:
        return self.n_misrouted / self.n_routed if self.n_routed else 0.0

    @property
    def clarify_rate(self) -> float:
        return self.n_clarify / self.n_total

    def to_dict(self) -> dict[str, float]:
        return {
            **asdict(self),
            "misroute_rate": self.misroute_rate,
            "clarify_rate": self.clarify_rate,
        }


def routing_outcome(
    true_agents: np.ndarray, pred_agents: np.ndarray, confidence: np.ndarray, threshold: float
) -> RoutingOutcome:
    """Tự động chuyển khi `confidence >= threshold`, ngược lại hỏi lại khách hàng."""
    routed = confidence >= threshold
    return RoutingOutcome(
        threshold=float(threshold),
        n_total=len(confidence),
        n_routed=int(routed.sum()),
        n_misrouted=int((routed & (true_agents != pred_agents)).sum()),
        n_clarify=int((~routed).sum()),
    )


def threshold_curve(
    true_agents: np.ndarray,
    pred_agents: np.ndarray,
    confidence: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    rows = [routing_outcome(true_agents, pred_agents, confidence, t).to_dict() for t in thresholds]
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame, target_misroute_rate: float) -> float:
    """Ngưỡng nhỏ nhất (ít phải hỏi lại nhất) mà tỷ lệ chuyển sai không vượt mục tiêu."""
    feasible = curve[(curve["misroute_rate"] <= target_misroute_rate) & (curve["n_routed"] > 0)]
    if feasible.empty:
        return float(curve.loc[curve["misroute_rate"].idxmin(), "threshold"])
    return float(feasible["threshold"].min())


def top_confused_pairs(y_true: pd.Series, y_pred: np.ndarray, k: int = 10) -> pd.DataFrame:
    """Các cặp (ý định thật → ý định dự đoán sai) xuất hiện nhiều nhất."""
    labels = np.unique(np.concatenate([y_true.to_numpy(), y_pred]))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    np.fill_diagonal(matrix, 0)
    true_idx, pred_idx = np.nonzero(matrix)
    pairs = pd.DataFrame(
        {
            "true_intent": labels[true_idx],
            "pred_intent": labels[pred_idx],
            "count": matrix[true_idx, pred_idx],
        }
    )
    return pairs.sort_values("count", ascending=False, kind="stable").head(k).reset_index(drop=True)


def agent_confusion(
    true_agents: np.ndarray, pred_agents: np.ndarray, agents: list[str]
) -> pd.DataFrame:
    """Ma trận nhầm lẫn ở mức trợ lý, chuẩn hoá theo hàng (tỷ lệ của từng trợ lý thật)."""
    matrix = confusion_matrix(true_agents, pred_agents, labels=agents, normalize="true")
    return pd.DataFrame(matrix, index=agents, columns=agents)
