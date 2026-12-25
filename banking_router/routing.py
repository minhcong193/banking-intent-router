"""Bộ điều phối: dự đoán ý định, rồi chuyển đến trợ lý hoặc đề nghị khách làm rõ."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from banking_router.config import MODEL_PATH, TOP_K


class Action(StrEnum):
    ROUTE = "route"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class IntentScore:
    intent: str
    intent_vi: str
    agent: str
    agent_vi: str
    score: float


@dataclass(frozen=True)
class Decision:
    action: Action
    threshold: float
    candidates: list[IntentScore]  # các ý định có điểm cao nhất, giảm dần

    @property
    def best(self) -> IntentScore:
        return self.candidates[0]


class IntentRouter:
    """Gói mô hình đã hiệu chỉnh xác suất, bảng ánh xạ và ngưỡng tin cậy."""

    def __init__(self, model: Any, routing_map: pd.DataFrame, threshold: float, metadata: dict):
        self.model = model
        self.threshold = threshold
        self.metadata = metadata
        self._routes = routing_map.set_index("intent")

    @property
    def intents(self) -> np.ndarray:
        return self.model.classes_

    @property
    def routing_map(self) -> pd.DataFrame:
        return self._routes.reset_index()

    def agent_of(self, intents: np.ndarray) -> np.ndarray:
        return self._routes.loc[intents, "agent"].to_numpy()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(texts)

    def decide(self, text: str, threshold: float | None = None, top_k: int = TOP_K) -> Decision:
        threshold = self.threshold if threshold is None else threshold
        proba = self.predict_proba([text])[0]
        order = np.argsort(proba)[::-1][:top_k]
        candidates = [self._score(self.intents[i], proba[i]) for i in order]
        action = Action.ROUTE if candidates[0].score >= threshold else Action.CLARIFY
        return Decision(action=action, threshold=threshold, candidates=candidates)

    def _score(self, intent: str, score: float) -> IntentScore:
        route = self._routes.loc[intent]
        return IntentScore(
            intent=intent,
            intent_vi=route["intent_vi"],
            agent=route["agent"],
            agent_vi=route["agent_vi"],
            score=float(score),
        )

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": self.model,
            "routing_map": self.routing_map,
            "threshold": self.threshold,
            "metadata": self.metadata,
        }
        joblib.dump(bundle, path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "IntentRouter":
        if not path.exists():
            raise FileNotFoundError(
                f"Chưa có mô hình tại {path}. Chạy `python -m banking_router.experiments` trước."
            )
        return cls(**joblib.load(path))
