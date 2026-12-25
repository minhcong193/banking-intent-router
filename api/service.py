"""Nghiệp vụ của demo, tách khỏi tầng HTTP để kiểm thử với mô hình giả."""

import logging
from collections.abc import Callable
from threading import Lock, Thread

from api.schemas import (
    Agent,
    Candidate,
    Curve,
    CurvePoint,
    Example,
    Health,
    ModelOption,
    RouteResponse,
    TrainingStatus,
)
from banking_router.demo import MODEL_NAMES, DemoBundle, load_or_train
from banking_router.routing import Action, Decision

EXAMPLES = [
    Example(label="Câu rõ nghĩa", text="I lost my card"),
    Example(label="Câu có lỗi chính tả", text="i lost my crad yesturday"),
    Example(label="Câu mơ hồ", text="It was declined"),
    Example(label="Mơ hồ, có từ khoá mạnh", text="It's missing"),
]

CURVE_COLUMNS = [
    "threshold",
    "misroute_rate",
    "clarify_rate",
    "n_routed",
    "n_misrouted",
    "n_clarify",
]


def intake_message(decision: Decision) -> str:
    """Lời tiếp nhận của trợ lý, hoặc câu hỏi lại kèm các lựa chọn. Chỉ mô phỏng."""
    best = decision.best
    if decision.action is Action.ROUTE:
        return (
            f"Trợ lý {best.agent_vi}: Tôi đã tiếp nhận yêu cầu “{best.intent_vi}” "
            "và sẽ hỗ trợ bạn ngay."
        )
    options = "; ".join(f"{i}. {c.intent_vi}" for i, c in enumerate(decision.candidates, 1))
    return f"Bạn có thể nói rõ hơn không? Có phải bạn muốn: {options}"


class DemoService:
    def __init__(self, bundle: DemoBundle):
        self.bundle = bundle
        self.router = bundle.routers[bundle.default_model]
        self.routing_map = self.router.routing_map
        self.curve = bundle.default_curve

    @classmethod
    def load(cls, progress: Callable[[str], None]) -> "DemoService":
        return cls(load_or_train(progress))

    def experiments(self) -> dict:
        return {
            "default_model": self.bundle.default_model,
            "models": [
                ModelOption(
                    id=key,
                    name=MODEL_NAMES[key],
                    threshold=router.threshold,
                    config=router.metadata["config"],
                )
                for key, router in self.bundle.routers.items()
            ],
            "comparison": self.bundle.comparison.to_dict("records"),
            "grid": self.bundle.grid.to_dict("records"),
        }

    def health(self) -> Health:
        return Health(
            status="ok",
            model=self.router.metadata.get("config", "không rõ"),
            default_threshold=self.router.threshold,
            n_intents=len(self.routing_map),
            n_agents=self.routing_map["agent"].nunique(),
        )

    def route(
        self, text: str, threshold: float | None = None, model: str | None = None
    ) -> RouteResponse:
        router = self.bundle.routers[model or self.bundle.default_model]
        decision = router.decide(text, threshold)
        candidates = [Candidate(**vars(c)) for c in decision.candidates]
        return RouteResponse(
            action=decision.action.value,
            threshold=decision.threshold,
            best=candidates[0],
            candidates=candidates,
            message=intake_message(decision),
        )

    def threshold_curve(self) -> Curve:
        points = [CurvePoint(**row) for row in self.curve[CURVE_COLUMNS].to_dict("records")]
        return Curve(
            dataset="BANKING77 test",
            n_total=int(self.curve["n_total"].iloc[0]),
            default_threshold=self.router.threshold,
            points=points,
        )

    def agents(self) -> list[Agent]:
        return [
            Agent(agent=agent, agent_vi=group["agent_vi"].iloc[0], intents=list(group["intent_vi"]))
            for agent, group in self.routing_map.groupby("agent", sort=False)
        ]

    @staticmethod
    def examples() -> list[Example]:
        return EXAMPLES


class DemoStartup:
    """Dùng chung một tác vụ chuẩn bị mô hình cho các yêu cầu trong cùng tiến trình."""

    def __init__(self, loader: Callable[[Callable[[str], None]], DemoService]):
        self.loader = loader
        self.service: DemoService | None = None
        self.status = TrainingStatus(state="loading", message="Đang kiểm tra kết quả huấn luyện")
        self._lock = Lock()
        self._worker: Thread | None = None

    def start(self, *, retrain: bool = False) -> TrainingStatus:
        with self._lock:
            if self._worker is not None:
                return self.status
            retrain = retrain or (self.status.state == "error" and self.service is not None)
            if self.service is not None and not retrain:
                return self.status
            self.status = TrainingStatus(
                state="training" if retrain else "loading",
                message="Đang huấn luyện lại" if retrain else "Đang kiểm tra kết quả huấn luyện",
            )
            self._worker = Thread(target=self._load, args=(retrain,), daemon=True)
            self._worker.start()
            return self.status

    def _progress(self, message: str) -> None:
        self.status = TrainingStatus(state="training", message=message)

    def _load(self, retrain: bool) -> None:
        try:
            if retrain:
                service = DemoService(load_or_train(self._progress, refresh_reports=True))
            else:
                service = self.loader(self._progress)
            status = TrainingStatus(
                state="ready",
                message="Đã huấn luyện lại và lưu kết quả" if retrain else "Đã có kết quả huấn luyện",
            )
        except Exception as error:
            logging.getLogger(__name__).exception("Không chuẩn bị được demo")
            service = self.service
            status = TrainingStatus(
                state="error", message=f"Không chuẩn bị được demo: {error}"
            )
        with self._lock:
            self.service = service
            self.status = status
            self._worker = None
