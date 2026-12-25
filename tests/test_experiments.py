from itertools import product

import pytest

from banking_router.experiments import random_forest_specs
from banking_router.models import build_pipeline
from banking_router.text import STOP_WORDS


@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2)])
def test_random_forest_pairs_stop_word_settings(ngram_range):
    specs = random_forest_specs(ngram_range)
    cases = []
    for spec in specs:
        pipeline = build_pipeline(spec)
        vectorizer, forest = pipeline["tfidf"], pipeline["clf"]
        assert vectorizer.ngram_range == ngram_range
        assert vectorizer.stop_words == (STOP_WORDS if spec.remove_stop_words else None)
        cases.append((spec.remove_stop_words, forest.n_estimators, forest.min_samples_leaf))
    assert len(cases) == 8
    assert set(cases) == set(product([False, True], [100, 300], [1, 2]))
