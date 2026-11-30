"""All retrievers accept corpus text only, never relevance judgments."""
from abc import ABC, abstractmethod


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Descending score, then ascending original string ID; unique IDs."""
