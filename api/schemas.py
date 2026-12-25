"""Hợp đồng dữ liệu giữa backend và frontend."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_TEXT_LENGTH = 500
ModelId = Literal["naive_bayes", "linear_svm", "random_forest"]


class RouteRequest(BaseModel):
    text: str = Field(description="Câu hỏi tiếng Anh của khách hàng", max_length=MAX_TEXT_LENGTH)
    model: ModelId | None = None
    threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Bỏ trống để dùng ngưỡng của mô hình"
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Câu hỏi không được để trống")
        return value


class Candidate(BaseModel):
    intent: str
    intent_vi: str
    agent: str
    agent_vi: str
    score: float


class RouteResponse(BaseModel):
    action: Literal["route", "clarify"]
    threshold: float
    best: Candidate
    candidates: list[Candidate]
    message: str = Field(description="Lời của trợ lý (mô phỏng) hoặc câu hỏi lại khách hàng")


class Health(BaseModel):
    status: Literal["ok"]
    model: str
    default_threshold: float
    n_intents: int
    n_agents: int


class TrainingStatus(BaseModel):
    state: Literal["loading", "training", "ready", "error"]
    message: str


class ModelOption(BaseModel):
    id: ModelId
    name: str
    threshold: float
    config: str


class CurvePoint(BaseModel):
    threshold: float
    misroute_rate: float
    clarify_rate: float
    n_routed: int
    n_misrouted: int
    n_clarify: int


class Curve(BaseModel):
    dataset: str
    n_total: int
    default_threshold: float
    points: list[CurvePoint]


class Agent(BaseModel):
    agent: str
    agent_vi: str
    intents: list[str]


class Example(BaseModel):
    label: str
    text: str
