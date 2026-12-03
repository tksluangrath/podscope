"""Runs every NLP processor over a batch of segments."""

from src.processors.base import NLPProcessor
from src.processors.extractive import ExtractiveSummarizer
from src.processors.entities import EntityExtractor
from src.processors.topics import TopicSegmenter
from src.processors.abstractive import AbstractiveSummarizer

PROCESSORS: list[NLPProcessor] = [
    ExtractiveSummarizer(),
    EntityExtractor(),
    TopicSegmenter(),
    AbstractiveSummarizer(),
]


def run_all(
    segments: list[dict],
    processors: list[NLPProcessor] | None = None,
) -> dict[str, list[dict]]:
    """Run each processor over the segments, keyed by processor name.
    `processors` is for tests. The abstractive step also gets each segment's
    topic_label so it can summarize a whole topic at once."""
    procs = processors if processors is not None else PROCESSORS
    results: dict[str, list[dict]] = {}
    topics_by_id: dict[int, str] | None = None
    for p in procs:
        input_segments = segments
        if p.name == "abstractive_summary" and topics_by_id is not None:
            input_segments = [
                {**s, "topic_label": topics_by_id.get(s["segment_id"])} for s in segments
            ]
        results[p.name] = p.process(input_segments)
        if p.name == "topic_segmenter":
            topics_by_id = {r["segment_id"]: r["topic_label"] for r in results[p.name]}
    return results
