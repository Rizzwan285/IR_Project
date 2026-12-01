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

        # Word-level memo: stemming/lemmatizing 8M corpus tokens one by one is slow, but there are
        # only ~80k distinct words. The output is identical; only repeated work is skipped.
        self._normalized = {}

    def _normalize(self, token):
        value = self._normalized.get(token)
        if value is None:
            value = token
            if self.stemmer:
                value = self.stemmer.stem(value)
            if self.lemmatizer:
                value = self.lemmatizer.lemmatize(value)
            self._normalized[token] = value
        return value

    def normalize_word(self, word: str):
        """The index form of one word, or None if it is removed as a stopword."""
        token = word.lower() if self.config.lowercase else word
        if token in self.stopwords:
            return None
        return self._normalize(token) if (self.stemmer or self.lemmatizer) else token

    def steps(self, text: str) -> dict:
        """Each stage of the pipeline on one text, for the presentation example."""
        raw = self.pattern.findall(text)
        lowered = self.pattern.findall(text.lower() if self.config.lowercase else text)
        kept = [t for t in lowered if t and t not in self.stopwords]
        return {"tokens": raw, "lowercased": lowered, "stopwords_removed": kept,
                "final": [self._normalize(t) for t in kept] if (self.stemmer or self.lemmatizer) else kept}

    def __call__(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokens = self.pattern.findall(text.lower() if self.config.lowercase else text)
        tokens = [t for t in tokens if t and t not in self.stopwords]
        if self.stemmer or self.lemmatizer:
            tokens = [self._normalize(t) for t in tokens]
        return tokens
