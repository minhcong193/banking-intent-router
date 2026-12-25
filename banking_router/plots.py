"""Vẽ các hình dùng trong báo cáo."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY = "#1f5fa8", "#d9822b", "#8a8a8a"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold_curve(curve: pd.DataFrame, chosen: float, title: str, path: Path) -> None:
    """Hai thang đo khác nhau nên vẽ hai biểu đồ chung trục ngưỡng; đường dọc là ngưỡng đã chọn."""
    row = curve.iloc[(curve["threshold"] - chosen).abs().argmin()]
    always = curve.iloc[0]
    fig, (ax_mis, ax_ask) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)
    # Nhãn đặt về phía trống: trên-phải với đường đi xuống, trên-trái với đường đi lên.
    panels = [
        (ax_mis, "misroute_rate", BLUE, "Tỷ lệ chuyển sai (%)", row.misroute_rate, (8, 6)),
        (ax_ask, "clarify_rate", ORANGE, "Tỷ lệ hỏi lại (%)", row.clarify_rate, (-46, 8)),
    ]
    for ax, column, color, label, value, offset in panels:
        ax.plot(curve["threshold"], curve[column] * 100, color=color)
        ax.axvline(chosen, color=GREY, linestyle="--", linewidth=1)
        ax.plot(chosen, value * 100, "o", color=color)
        ax.annotate(
            f"{value:.1%}", (chosen, value * 100), xytext=offset, textcoords="offset points"
        )
        ax.set(ylabel=label, ylim=(0, min(curve[column].max() * 130, 105)))
        ax.grid(alpha=0.3)
    ax_mis.annotate(
        f"luôn chuyển tiếp: {always.misroute_rate:.1%}",
        (0, always.misroute_rate * 100),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=9,
        color=GREY,
    )
    ax_mis.set_title(f"{title} (ngưỡng {chosen:.2f})")
    ax_ask.set(xlabel="Ngưỡng tin cậy", xlim=(0, 1))
    _save(fig, path)


def plot_confused_pairs(pairs: pd.DataFrame, path: Path) -> None:
    labels = pairs["true_intent"] + " → " + pairs["pred_intent"]
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(pairs) + 1.4))
    ax.barh(labels[::-1], pairs["count"][::-1], color=BLUE)
    ax.set(xlabel="Số câu (ý định thật → ý định dự đoán)")
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Các cặp ý định bị nhầm nhiều nhất trên tập test")
    _save(fig, path)


def plot_agent_confusion(matrix: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            value = matrix.iat[i, j]
            if value > 0:
                color = "white" if value > 0.6 else "black"
                label = f"{value:.0%}" if value >= 0.1 else f"{value:.1%}"
                ax.text(j, i, label, ha="center", va="center", fontsize=7, color=color)
    ax.set(title="Ma trận nhầm lẫn theo trợ lý (tập test)", xlabel="Dự đoán", ylabel="Thực tế")
    fig.colorbar(image, ax=ax, fraction=0.046)
    _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, path: Path) -> None:
    """Macro-F1 trên validation và thời gian dự đoán một câu của từng mô hình."""
    fig, (ax_f1, ax_time) = plt.subplots(1, 2, figsize=(10, 3.8))
    names = table["experiment"]
    ax_f1.barh(names, table["val_macro_f1"], color=BLUE)
    ax_f1.set(title="Macro-F1 trên validation", xlim=(0.5, 1))
    ax_time.barh(names, table["latency_ms"], color=ORANGE)
    ax_time.set(title="Thời gian dự đoán một câu (ms)")
    ax_time.set_yticks([])
    for ax in (ax_f1, ax_time):
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    _save(fig, path)
