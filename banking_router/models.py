"""Tạo pipeline TF-IDF + bộ phân loại cho từng thực nghiệm."""

from dataclasses import dataclass, field
from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from banking_router.config import CALIBRATION_FOLDS, SEED
from banking_router.text import STOP_WORDS, normalize

CLASSIFIERS: dict[str, type[ClassifierMixin]] = {
    "naive_bayes": MultinomialNB,
    "linear_svm": LinearSVC,
    "random_forest": RandomForestClassifier,
    "mlp": MLPClassifier,
}
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "naive_bayes": {},
    "linear_svm": {"random_state": SEED},
    "random_forest": {"n_estimators": 300, "n_jobs": -1, "random_state": SEED},
    "mlp": {
        "hidden_layer_sizes": (256,),
        "early_stopping": True,
        "max_iter": 100,
        "random_state": SEED,
    },
}


@dataclass(frozen=True)
class ModelSpec:
    """Mô tả đầy đủ một cấu hình: loại đặc trưng và bộ phân loại kèm siêu tham số."""

    classifier: str
    ngram_range: tuple[int, int] = (1, 2)
    remove_stop_words: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def features(self) -> str:
        words = "từ đơn" if self.ngram_range == (1, 1) else "từ đơn + cụm 2 từ"
        stop = "bỏ từ dừng" if self.remove_stop_words else "giữ từ dừng"
        return f"{words}, {stop}"

    def __str__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.classifier}({params}) | {self.features}"


def build_vectorizer(spec: ModelSpec) -> TfidfVectorizer:
    """TF-IDF chỉ học từ vựng và trọng số trên dữ liệu được truyền vào `fit`."""
    return TfidfVectorizer(
        preprocessor=normalize,
        stop_words=STOP_WORDS if spec.remove_stop_words else None,
        ngram_range=spec.ngram_range,
        sublinear_tf=True,
    )


def build_pipeline(spec: ModelSpec) -> Pipeline:
    classifier = CLASSIFIERS[spec.classifier](**{**DEFAULT_PARAMS[spec.classifier], **spec.params})
    return Pipeline([("tfidf", build_vectorizer(spec)), ("clf", classifier)])


def build_calibrated(spec: ModelSpec) -> CalibratedClassifierCV:
    """Bọc cả pipeline để mỗi fold kiểm định chéo học lại TF-IDF trên phần train của fold."""
    return CalibratedClassifierCV(build_pipeline(spec), method="sigmoid", cv=CALIBRATION_FOLDS)
