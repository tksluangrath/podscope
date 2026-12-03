"""Interface shared by the NLP processors."""

from abc import ABC, abstractmethod


class NLPProcessor(ABC):
    name: str

    @abstractmethod
    def process(self, segments: list[dict]) -> list[dict]:
        """Take segment dicts (segment_id, text) and return new dicts keyed by segment_id.
        Don't mutate the input."""
