"""Chạy toàn bộ thực nghiệm, đánh giá trên tập test và lưu mô hình điều phối cuối cùng.

E1  Multinomial Naive Bayes làm mốc so sánh.
E2  SVM tuyến tính: từ đơn so với từ đơn + cụm 2 từ.
E3  Random Forest dùng n-gram của SVM tốt nhất, thử giữ/bỏ từ dừng, số cây và kích thước lá.
E4  Hiệu chỉnh xác suất bằng kiểm định chéo, chọn ngưỡng tin cậy trên validation,
    so sánh với phương án luôn chuyển tiếp.

Mọi lựa chọn (siêu tham số, mô hình, ngưỡng) chỉ dựa trên tập validation.
Tập test chỉ dùng để báo cáo kết quả.

Chạy: python -m banking_router.experiments
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from banking_router import plots
from banking_router.config import (
    FIGURE_DIR,
    MODEL_PATH,
    REPORT_DIR,
    SEED,
    TARGET_MISROUTE_RATE,
    VAL_SIZE,
)
from banking_router.data import Splits, check_coverage, load_routing_map, make_splits
from banking_router.demo import MODEL_NAMES, DemoBundle, load_or_train
from banking_router.metrics import (
    agent_confusion,
    choose_threshold,
    intent_scores,
    routing_outcome,
    threshold_curve,
    top_confused_pairs,
)
from banking_router.models import ModelSpec, build_calibrated, build_pipeline
from banking_router.routing import IntentRouter

log = logging.getLogger(__name__)

THRESHOLDS = np.round(np.arange(0.0, 1.0, 0.01), 2)
LATENCY_SAMPLES = 200
UNIGRAM, UNI_BIGRAM = (1, 1), (1, 2)


@dataclass
class Candidate:
    """Một cấu hình đã huấn luyện trên tập train (85%) và chấm trên validation."""

    experiment: str
    spec: ModelSpec
    model: Pipeline
    val: dict[str, float]


# ---------------------------------------------------------------- huấn luyện & chọn cấu hình


def fit_and_score(experiment: str, spec: ModelSpec, splits: Splits) -> Candidate:
    model = build_pipeline(spec).fit(splits.train["text"], splits.train["intent"])
    val = intent_scores(splits.val["intent"], model.predict(splits.val["text"]))
    log.info("  %-28s val macro-F1 %.4f  %s", experiment, val["macro_f1"], spec)
    return Candidate(experiment, spec, model, val)


def grid_search(
    experiment: str, specs: list[ModelSpec], splits: Splits, grid_rows: list[dict]
) -> Candidate:
    log.info("%s: thử %d cấu hình", experiment, len(specs))
    def scored():
        for spec in specs:
            candidate = fit_and_score(experiment, spec, splits)
            grid_rows.append({"experiment": experiment, "config": str(spec), **candidate.val})
            yield candidate

    # Ghi điểm của mọi cấu hình, chỉ giữ mô hình có Macro-F1 validation cao nhất.
    return max(scored(), key=lambda c: c.val["macro_f1"])


def naive_bayes_specs() -> list[ModelSpec]:
    return [
        ModelSpec("naive_bayes", ngram, params={"alpha": alpha})
        for ngram, alpha in product([UNIGRAM, UNI_BIGRAM], [0.03, 0.1, 0.3, 1.0])
    ]


def svm_specs(ngram_range: tuple[int, int]) -> list[ModelSpec]:
    return [
        ModelSpec("linear_svm", ngram_range, remove_stop, params={"C": c})
        for remove_stop, c in product([True, False], [0.3, 1.0, 3.0])
    ]


def random_forest_specs(ngram_range: tuple[int, int]) -> list[ModelSpec]:
    return [
        ModelSpec(
            "random_forest", ngram_range, remove_stop,
            params={"n_estimators": trees, "min_samples_leaf": leaf_size},
        )
        for remove_stop, trees, leaf_size in product([False, True], [100, 300], [1, 2])
    ]


def latency_ms(model: Pipeline, texts: pd.Series, n: int = LATENCY_SAMPLES) -> float:
    """Trung vị thời gian dự đoán một câu (gọi từng câu như khi khách nhắn tin).

    Đo trên một luồng cho mọi mô hình: chia luồng chỉ tốn thêm thời gian khi dự đoán một câu.
    """
    if "n_jobs" in model.named_steps["clf"].get_params():
        model.set_params(clf__n_jobs=1)
    timings = []
    for text in texts.iloc[:n]:
        start = time.perf_counter()
        model.predict([text])
        timings.append(time.perf_counter() - start)
    return float(np.median(timings) * 1000)


def compare_models(splits: Splits) -> tuple[pd.DataFrame, pd.DataFrame, list[ModelSpec]]:
    """E1–E3. Chọn cấu hình trong từng họ theo Macro-F1 validation."""
    grid_rows = []
    nb = grid_search("E1 Naive Bayes", naive_bayes_specs(), splits, grid_rows)
    svm_uni = grid_search("E2 SVM từ đơn", svm_specs(UNIGRAM), splits, grid_rows)
    svm_bi = grid_search("E2 SVM từ đơn + cụm 2 từ", svm_specs(UNI_BIGRAM), splits, grid_rows)

    best_svm = max((svm_uni, svm_bi), key=lambda c: c.val["macro_f1"]).spec
    rf = grid_search(
        "E3 Random Forest", random_forest_specs(best_svm.ngram_range), splits, grid_rows
    )

    finalists = [nb, svm_uni, svm_bi, rf]
    rows = []
    for c in finalists:
        test = intent_scores(splits.test["intent"], c.model.predict(splits.test["text"]))
        rows.append(
            {
                "experiment": c.experiment,
                "config": str(c.spec),
                "val_accuracy": c.val["accuracy"],
                "val_macro_f1": c.val["macro_f1"],
                "test_accuracy": test["accuracy"],
                "test_macro_f1": test["macro_f1"],
                "latency_ms": latency_ms(c.model, splits.test["text"]),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(grid_rows), [nb.spec, best_svm, rf.spec]


# ---------------------------------------------------------------- ngưỡng tin cậy


def predictions(model, texts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Ý định có xác suất cao nhất và độ tin cậy (xác suất đó)."""
    proba = model.predict_proba(texts)
    return model.classes_[proba.argmax(axis=1)], proba.max(axis=1)


def routing_inputs(router: IntentRouter, frame: pd.DataFrame):
    pred, confidence = predictions(router.model, frame["text"])
    return router.agent_of(frame["intent"].to_numpy()), router.agent_of(pred), confidence, pred


def probability_model(spec: ModelSpec):
    # Rừng lấy trung bình xác suất của các cây. Dùng trực tiếp để chỉ lưu một rừng.
    if spec.classifier == "random_forest":
        return build_pipeline(spec)
    return build_calibrated(spec)


def select_threshold(spec: ModelSpec, splits: Splits, routing_map: pd.DataFrame):
    """E4. Hiệu chỉnh trên tập train, quét ngưỡng trên validation."""
    calibrated = probability_model(spec).fit(splits.train["text"], splits.train["intent"])
    router = IntentRouter(calibrated, routing_map, threshold=0.0, metadata={})
    true_agents, pred_agents, confidence, pred = routing_inputs(router, splits.val)
    curve = threshold_curve(true_agents, pred_agents, confidence, THRESHOLDS)
    threshold = choose_threshold(curve, TARGET_MISROUTE_RATE)
    log.info("E4 ngưỡng chọn trên validation: %.2f", threshold)
    summary = {
        "calibrated_val": intent_scores(splits.val["intent"], pred),
        "always_route_val": routing_outcome(true_agents, pred_agents, confidence, 0.0).to_dict(),
        "chosen_val": routing_outcome(true_agents, pred_agents, confidence, threshold).to_dict(),
    }
    return threshold, curve, summary


# ---------------------------------------------------------------- mô hình cuối & báo cáo


def train_final(spec: ModelSpec, splits: Splits, routing_map: pd.DataFrame, threshold: float):
    """Huấn luyện lại trên toàn bộ tập train gốc với cấu hình và ngưỡng đã chọn."""
    data = splits.full_train
    model = probability_model(spec).fit(data["text"], data["intent"])
    if spec.classifier == "random_forest":
        model.set_params(clf__n_jobs=1)
    metadata = {
        "config": str(spec),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": len(data),
        "target_misroute_rate": TARGET_MISROUTE_RATE,
    }
    return IntentRouter(model, routing_map, threshold, metadata)


def evaluate_on_test(router: IntentRouter, splits: Splits, routing_map: pd.DataFrame) -> dict:
    true_agents, pred_agents, confidence, pred = routing_inputs(router, splits.test)
    curve = threshold_curve(true_agents, pred_agents, confidence, THRESHOLDS)
    names = routing_map.set_index("intent")["intent_vi"]
    pairs = top_confused_pairs(splits.test["intent"], pred)
    pairs.insert(1, "true_intent_vi", names.loc[pairs["true_intent"]].to_numpy())
    pairs.insert(3, "pred_intent_vi", names.loc[pairs["pred_intent"]].to_numpy())
    agents = routing_map.drop_duplicates("agent")
    confusion = agent_confusion(true_agents, pred_agents, agents["agent"].tolist())
    confusion.index = confusion.columns = agents["agent_vi"].tolist()
    return {
        "intent": intent_scores(splits.test["intent"], pred),
        "always_route": routing_outcome(true_agents, pred_agents, confidence, 0.0).to_dict(),
        "chosen": routing_outcome(true_agents, pred_agents, confidence, router.threshold).to_dict(),
        "curve": curve,
        "confused_pairs": pairs,
        "agent_confusion": confusion,
    }


def save_reports(comparison, grid, val_curve, test_report, threshold, summary, splits) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    grid.to_csv(REPORT_DIR / "grid_search.csv", index=False)
    val_curve.to_csv(REPORT_DIR / "threshold_curve_val.csv", index=False)
    test_report["curve"].to_csv(REPORT_DIR / "threshold_curve_test.csv", index=False)
    test_report["confused_pairs"].to_csv(REPORT_DIR / "confused_pairs.csv", index=False)
    test_report["agent_confusion"].to_csv(REPORT_DIR / "agent_confusion.csv")

    results = {
        "data": {"train": len(splits.train), "val": len(splits.val), "test": len(splits.test)},
        "settings": {"seed": SEED, "val_size": VAL_SIZE, "target_misroute": TARGET_MISROUTE_RATE},
        "threshold": threshold,
        "validation": summary,
        "test": {k: test_report[k] for k in ("intent", "always_route", "chosen")},
    }
    (REPORT_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    plots.plot_model_comparison(comparison, FIGURE_DIR / "model_comparison.png")
    plots.plot_threshold_curve(
        val_curve, threshold, "Chọn ngưỡng trên validation", FIGURE_DIR / "threshold_val.png"
    )
    plots.plot_threshold_curve(
        test_report["curve"],
        threshold,
        "Ngưỡng đã chọn trên tập test",
        FIGURE_DIR / "threshold_test.png",
    )
    plots.plot_confused_pairs(test_report["confused_pairs"], FIGURE_DIR / "confused_pairs.png")
    plots.plot_agent_confusion(test_report["agent_confusion"], FIGURE_DIR / "agent_confusion.png")


def log_summary(comparison: pd.DataFrame, test_report: dict) -> None:
    log.info("\n%s", comparison.drop(columns="config").round(4).to_string(index=False))
    intent, always, chosen = (test_report[k] for k in ("intent", "always_route", "chosen"))
    log.info("Test: accuracy %.4f, macro-F1 %.4f", intent["accuracy"], intent["macro_f1"])
    log.info(
        "Luôn chuyển tiếp: chuyển sai %.2f%% (%d yêu cầu)",
        always["misroute_rate"] * 100,
        always["n_misrouted"],
    )
    log.info(
        "Ngưỡng %.2f: chuyển sai %.2f%% (%d yêu cầu), hỏi lại %.2f%% (%d yêu cầu)",
        chosen["threshold"],
        chosen["misroute_rate"] * 100,
        chosen["n_misrouted"],
        chosen["clarify_rate"] * 100,
        chosen["n_clarify"],
    )


def train_demo(progress: Callable[[str], None], *, refresh_reports: bool) -> DemoBundle:
    splits = make_splits()
    routing_map = load_routing_map()
    check_coverage(routing_map, set(splits.full_train["intent"]))
    log.info(
        "Dữ liệu: train %d, val %d, test %d", len(splits.train), len(splits.val), len(splits.test)
    )

    progress("Đang so sánh các cấu hình MNB, SVM và Random Forest")
    comparison, grid, specs = compare_models(splits)
    best_config = comparison.loc[comparison["val_macro_f1"].idxmax(), "config"]
    default = next(spec.classifier for spec in specs if str(spec) == best_config)
    routers = {}
    for spec in specs:
        progress(f"Đang chọn ngưỡng và huấn luyện {MODEL_NAMES[spec.classifier]}")
        threshold, val_curve, summary = select_threshold(spec, splits, routing_map)
        router = train_final(spec, splits, routing_map, threshold)
        routers[spec.classifier] = router
        if spec.classifier == default:
            test_report = evaluate_on_test(router, splits, routing_map)
            default_curve = test_report["curve"]
            if refresh_reports:
                router.save(MODEL_PATH)
                save_reports(comparison, grid, val_curve, test_report, threshold, summary, splits)
                log_summary(comparison, test_report)
    return DemoBundle(routers, default, comparison, grid, default_curve)


def main() -> None:
    load_or_train(log.info, refresh_reports=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
