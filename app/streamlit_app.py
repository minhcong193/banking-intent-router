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

from banking_router.demo import MODEL_NAMES, DemoBundle, load_or_train
from banking_router.routing import Action, Decision

EXAMPLES = {
    "Câu rõ nghĩa": "I lost my card",
    "Câu có lỗi chính tả": "i lost my crad yesturday",
    "Câu mơ hồ": "It was declined",
    "Câu mơ hồ nhưng có từ khoá mạnh": "It's missing",
}


@st.cache_resource(show_spinner="Đang kiểm tra kết quả huấn luyện…")
def load_bundle() -> DemoBundle:
    status = st.empty()
    try:
        return load_or_train(status.info)
    finally:
        status.empty()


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


def main() -> None:
    st.set_page_config(page_title="Điều phối yêu cầu ngân hàng", layout="wide")

    st.title("Điều phối yêu cầu khách hàng đến trợ lý ngân hàng")
    try:
        bundle = load_bundle()
    except Exception as error:
        st.error(f"Không chuẩn bị được demo: {error}")
        if st.button("Thử lại"):
            st.rerun()
        return

    st.subheader("Kết quả thực nghiệm")
    columns = {
        "experiment": "Phép thử",
        "config": "Cấu hình",
        "val_accuracy": "Accuracy (val)",
        "val_macro_f1": "Macro-F1 (val)",
        "test_accuracy": "Accuracy (test)",
        "test_macro_f1": "Macro-F1 (test)",
        "latency_ms": "ms/câu",
        "accuracy": "Accuracy (val)",
        "macro_f1": "Macro-F1 (val)",
    }
    st.caption("Cấu hình tốt nhất của từng phép thử trước khi hiệu chỉnh xác suất")
    st.dataframe(bundle.comparison.rename(columns=columns), hide_index=True)
    with st.expander("Tất cả cấu hình trên validation"):
        st.dataframe(bundle.grid.rename(columns=columns), hide_index=True)

    keys = list(bundle.routers)
    selected = st.sidebar.selectbox(
        "Mô hình", keys, index=keys.index(bundle.default_model), format_func=MODEL_NAMES.get
    )
    router = bundle.routers[selected]
    st.caption(f"Mô hình: {router.metadata['config']} · dữ liệu BANKING77 (77 ý định, 8 trợ lý)")

    with st.sidebar:
        threshold = st.slider(
            "Ngưỡng tin cậy", 0.0, 0.99, float(router.threshold), 0.01, key=f"threshold_{selected}"
        )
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


main()
