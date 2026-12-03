"""Topic segmentation via sentence-embedding cosine distance between adjacent segments."""
import statistics

from src.processors.base import NLPProcessor
from sentence_transformers import SentenceTransformer, util


class TopicSegmenter(NLPProcessor):
    name = "topic_segmenter"

    def __init__(self, std_multiplier: float = 1.0):
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        # New topic when distance > mean + k*stdev of this video's own distances.
        # A fixed 0.35 cutoff split a 70-min video into 1726 topics; this gives ~136.
        self.std_multiplier = std_multiplier

    def process(self, segments: list[dict]) -> list[dict]:
        if not segments:
            return []
        embeddings = self._model.encode([s["text"] for s in segments])
        distances = [
            1.0 - float(util.cos_sim(embeddings[i], embeddings[i - 1])[0][0])
            for i in range(1, len(embeddings))
        ]
        # Too few segments to have a meaningful spread -- never split.
        threshold = (
            statistics.mean(distances) + self.std_multiplier * statistics.stdev(distances)
            if len(distances) >= 2
            else float("inf")
        )

        results = [{"segment_id": segments[0]["segment_id"], "topic_label": "topic_0"}]
        topic_idx = 0
        for i, distance in enumerate(distances, start=1):
            if distance > threshold:
                topic_idx += 1
            results.append(
                {"segment_id": segments[i]["segment_id"], "topic_label": f"topic_{topic_idx}"}
            )
        return results
