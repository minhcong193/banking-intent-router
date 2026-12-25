"""Dự đoán và điều phối từ dòng lệnh.

Chạy: python -m banking_router.predict "I lost my card" [--threshold 0.5]
"""

import argparse

from banking_router.routing import Action, IntentRouter


def format_decision(text: str, router: IntentRouter, threshold: float | None) -> str:
    decision = router.decide(text, threshold)
    lines = [f'Câu hỏi: "{text}"', "Ba ý định có điểm cao nhất:"]
    lines += [
        f"  {c.score:6.1%}  {c.intent} ({c.intent_vi}) → trợ lý {c.agent_vi}"
        for c in decision.candidates
    ]
    if decision.action is Action.ROUTE:
        verdict = f"CHUYỂN đến trợ lý {decision.best.agent_vi}"
    else:
        verdict = "HỎI LẠI khách hàng để làm rõ"
    lines.append(f"Quyết định (ngưỡng {decision.threshold:.2f}): {verdict}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("texts", nargs="+", help="một hoặc nhiều câu hỏi tiếng Anh")
    parser.add_argument("--threshold", type=float, help="ghi đè ngưỡng đã chọn khi huấn luyện")
    args = parser.parse_args()
    router = IntentRouter.load()
    print("\n\n".join(format_decision(text, router, args.threshold) for text in args.texts))


if __name__ == "__main__":
    main()
