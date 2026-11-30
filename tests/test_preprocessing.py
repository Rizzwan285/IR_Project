from dataclasses import replace
import pytest
from config import PreprocessingConfig
from src.preprocessing import TextPreprocessor


def test_defaults_and_options():
    cfg = PreprocessingConfig()
    assert TextPreprocessor()("Bonds, STOCKS 2026!") == ["bonds", "stocks", "2026"]
    assert TextPreprocessor(replace(cfg, lowercase=False))("Bonds") == ["Bonds"]
    assert TextPreprocessor(replace(cfg, remove_stopwords=True))("the bonds and stocks") == ["bonds", "stocks"]
    assert TextPreprocessor(replace(cfg, stemming=True))("investing investments") == ["invest", "invest"]
    assert TextPreprocessor(replace(cfg, token_pattern=r"[A-Za-z]+"))("bond123") == ["bond"]
    with pytest.raises(ValueError):
        TextPreprocessor(replace(cfg, stemming=True, lemmatization=True))
    with pytest.raises(ValueError, match="capturing"):
        TextPreprocessor(replace(cfg, token_pattern="(a)"))


def test_lemmatization_without_download(monkeypatch):
    from nltk.stem import WordNetLemmatizer
    monkeypatch.setattr(WordNetLemmatizer, "lemmatize", lambda self, word: {"stocks": "stock"}.get(word, word))
    assert TextPreprocessor(PreprocessingConfig(lemmatization=True))("stocks") == ["stock"]
