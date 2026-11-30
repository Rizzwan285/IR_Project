"""Lexical preprocessing only; dense inputs retain their natural language."""
import re
from config import PreprocessingConfig


class TextPreprocessor:
    def __init__(self, config: PreprocessingConfig | None = None):
        self.config = config or PreprocessingConfig()
        if self.config.stemming and self.config.lemmatization:
            raise ValueError("Choose stemming or lemmatization, not both")
        self.pattern = re.compile(self.config.token_pattern)
        if self.pattern.groups:
            raise ValueError("token_pattern must not contain capturing groups")
        self.stopwords = set()
        if self.config.remove_stopwords:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            self.stopwords = ENGLISH_STOP_WORDS
        self.stemmer = self.lemmatizer = None
        if self.config.stemming:
            from nltk.stem import PorterStemmer
            self.stemmer = PorterStemmer()
        if self.config.lemmatization:
            from nltk.stem import WordNetLemmatizer
            self.lemmatizer = WordNetLemmatizer()
            try:
                self.lemmatizer.lemmatize("documents")
            except LookupError as exc:
                raise ValueError("Lemmatization requires: python -m nltk.downloader wordnet") from exc

    def __call__(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokens = self.pattern.findall(text.lower() if self.config.lowercase else text)
        tokens = [t for t in tokens if t and t not in self.stopwords]
        if self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        if self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens
