"""Nghiệp vụ của demo, tách khỏi tầng HTTP để kiểm thử với mô hình giả."""

from dataclasses import dataclass

import pandas as pd

from api.schemas import Agent, Candidate, Curve, CurvePoint, Example, Health, RouteResponse
from banking_router.config import REPORT_DIR
from banking_router.routing import Action, Decision, IntentRouter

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


@dataclass
class DemoService:
    router: IntentRouter
    routing_map: pd.DataFrame
    curve: pd.DataFrame  # đường đánh đổi trên tập test, mỗi dòng một ngưỡng

    @classmethod
    def load(cls) -> "DemoService":
        router = IntentRouter.load()
        curve = pd.read_csv(REPORT_DIR / "threshold_curve_test.csv")
        return cls(router=router, routing_map=router.routing_map, curve=curve)

    def health(self) -> Health:
        return Health(
            status="ok",
            model=self.router.metadata.get("config", "không rõ"),
            default_threshold=self.router.threshold,
            n_intents=len(self.routing_map),
            n_agents=self.routing_map["agent"].nunique(),
        )

    def route(self, text: str, threshold: float | None = None) -> RouteResponse:
        decision = self.router.decide(text, threshold)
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
