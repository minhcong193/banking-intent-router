"""Demo điều phối yêu cầu khách hàng đến các trợ lý ngân hàng.

Chạy: streamlit run app/streamlit_app.py
Bản demo chỉ mô phỏng bước tiếp nhận của trợ lý, không thực hiện giao dịch ngân hàng.
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # chạy được mà không cần cài gói

from banking_router.config import REPORT_DIR
from banking_router.routing import Action, Decision, IntentRouter

EXAMPLES = {
    "Câu rõ nghĩa": "I lost my card",
    "Câu có lỗi chính tả": "i lost my crad yesturday",
    "Câu mơ hồ": "It was declined",
    "Câu mơ hồ nhưng có từ khoá mạnh": "It's missing",
}


@st.cache_resource
def load_router() -> IntentRouter:
    return IntentRouter.load()


@st.cache_data
def load_test_curve() -> pd.DataFrame:
    return pd.read_csv(REPORT_DIR / "threshold_curve_test.csv")


def candidates_chart(decision: Decision) -> alt.LayerChart:
    data = pd.DataFrame(
        {
            "ý định": [f"{c.intent_vi} ({c.agent_vi})" for c in decision.candidates],
            "điểm": [c.score for c in decision.candidates],
        }
    )
    bars = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X(
                "điểm:Q",
                title="Điểm tin cậy",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y("ý định:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=["ý định", alt.Tooltip("điểm:Q", format=".1%")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"ngưỡng": [decision.threshold]}))
        .mark_rule(color="red", strokeDash=[4, 3])
        .encode(x=alt.X("ngưỡng:Q", title="Điểm tin cậy"))
    )
    return (bars + rule).properties(height=150)


def rate_chart(curve: pd.DataFrame, column: str, title: str, threshold: float) -> alt.LayerChart:
    line = (
        alt.Chart(curve)
        .mark_line()
        .encode(
            x=alt.X("threshold:Q", title="Ngưỡng tin cậy"),
            y=alt.Y(f"{column}:Q", title=title, axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("threshold:Q"), alt.Tooltip(f"{column}:Q", format=".1%")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="red", strokeDash=[4, 3])
        .encode(x="threshold:Q")
    )
    return (line + rule).properties(height=220)


def set_query(text: str) -> None:
    st.session_state["query"] = text


def render_decision(decision: Decision) -> None:
    best = decision.best
    if decision.action is Action.ROUTE:
        st.success(f"Chuyển đến trợ lý **{best.agent_vi}** (độ tin cậy {best.score:.1%})")
        st.info(
            f"**Trợ lý {best.agent_vi}:** Tôi đã tiếp nhận yêu cầu “{best.intent_vi}” "
            "và sẽ hỗ trợ bạn ngay. _(Mô phỏng, không thực hiện giao dịch.)_"
        )
        return
    st.warning(
        f"Độ tin cậy cao nhất {best.score:.1%} thấp hơn ngưỡng {decision.threshold:.2f}: "
        "hệ thống hỏi lại khách hàng."
    )
    options = "\n".join(f"{i}. {c.intent_vi}" for i, c in enumerate(decision.candidates, 1))
    st.info(f"**Hệ thống:** Bạn có thể nói rõ hơn không? Có phải bạn muốn:\n\n{options}")


def render_threshold_section(threshold: float) -> None:
    curve = load_test_curve()
    row = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
    always = curve.iloc[0]
    st.subheader("Ảnh hưởng của ngưỡng trên tập test (3.080 câu)")
    col_mis, col_ask = st.columns(2)
    col_mis.metric(
        "Tỷ lệ chuyển sai",
        f"{row.misroute_rate:.2%}",
        delta=f"{(row.misroute_rate - always.misroute_rate) * 100:+.2f} điểm % so với luôn chuyển",
        delta_color="inverse",
    )
    col_ask.metric(
        "Tỷ lệ hỏi lại",
        f"{row.clarify_rate:.1%}",
        delta=f"{int(row.n_clarify)} khách cần làm rõ",
        delta_color="off",
    )
    col_mis.altair_chart(
        rate_chart(curve, "misroute_rate", "Chuyển sai", threshold), width="stretch"
    )
    col_ask.altair_chart(rate_chart(curve, "clarify_rate", "Hỏi lại", threshold), width="stretch")


def main() -> None:
    st.set_page_config(page_title="Điều phối yêu cầu ngân hàng", layout="wide")
    router = load_router()

    st.title("Điều phối yêu cầu khách hàng đến trợ lý ngân hàng")
    st.caption(f"Mô hình: {router.metadata['config']} · dữ liệu BANKING77 (77 ý định, 8 trợ lý)")

    with st.sidebar:
        threshold = st.slider("Ngưỡng tin cậy", 0.0, 0.99, float(router.threshold), 0.01)
        st.caption(f"Ngưỡng chọn trên validation: {router.threshold:.2f}")
        st.markdown("**Câu mẫu**")
        for label, text in EXAMPLES.items():
            st.button(label, on_click=set_query, args=(text,), width="stretch")

    query = st.text_input("Câu hỏi của khách hàng (tiếng Anh)", key="query")
    if query.strip():
        decision = router.decide(query, threshold)
        col_scores, col_decision = st.columns(2)
        col_scores.markdown("**Ba ý định có điểm cao nhất**")
        col_scores.altair_chart(candidates_chart(decision), width="stretch")
        with col_decision:
            st.markdown("**Quyết định điều phối**")
            render_decision(decision)

    render_threshold_section(threshold)


main()
