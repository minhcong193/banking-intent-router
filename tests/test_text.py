from banking_router.models import ModelSpec, build_vectorizer
from banking_router.text import NEGATIONS, QUESTION_WORDS, STOP_WORDS, normalize


def test_contractions_keep_negation():
    assert normalize("My card doesn't work") == "my card does not work"
    assert normalize("I can't and I won't") == "i can not and i will not"
    assert normalize("It’s ok, I'm fine") == "it's ok, i am fine"


def test_numbers_and_currency_are_grouped():
    assert normalize("Top up £20 or $1,000.50") == "top up currency number or currency number"


def test_stop_words_keep_negations_and_question_words():
    assert not (NEGATIONS | QUESTION_WORDS) & set(STOP_WORDS)


def test_vectorizer_keeps_not_even_when_removing_stop_words():
    vectorizer = build_vectorizer(ModelSpec("linear_svm", remove_stop_words=True))
    vectorizer.fit(["my card is not working", "my card is working"])
    assert "not" in vectorizer.vocabulary_
    assert "is" not in vectorizer.vocabulary_
