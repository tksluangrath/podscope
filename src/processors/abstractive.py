"""Abstractive summaries from a local Ollama model, one call per topic."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from src.processors.base import NLPProcessor

_SYSTEM_PROMPT = (
    "Summarize this transcript excerpt in 1-2 concise sentences. "
    "It's a contiguous chunk of a single topic from a raw speech-to-text "
    "transcript and may start or end mid-sentence -- summarize the actual "
    "content, not the transcript's format. Output only the summary itself, "
    "with no preamble, disclaimers, or commentary about the transcript's "
    "length or completeness."
)

# Measured: the 1b model is ~33% faster per call than llama3.2:latest, with weaker summaries.
DEFAULT_MODEL = "llama3.2:1b"


class AbstractiveSummarizer(NLPProcessor):
    name = "abstractive_summary"

    def __init__(self, llm: BaseChatModel | None = None, model: str = DEFAULT_MODEL):
        self.model = model
        # keep_alive=2m keeps the model loaded within one video but unloads it
        # between videos (avoids out-of-memory kills on 16GB). num_gpu=16 was the
        # fastest setting measured on an M-series Mac; re-measure on other hardware.
        self.llm = llm or ChatOllama(
            model=model, timeout=120, keep_alive="2m", num_ctx=512, num_predict=128, num_gpu=16,
        )

    def process(self, segments: list[dict]) -> list[dict]:
        # One LLM call per topic. Single ASR fragments ("Why?") gave junk summaries.
        # Segments with no topic_label get their own group.
        groups: dict[object, list[dict]] = {}
        for i, s in enumerate(segments):
            groups.setdefault(s.get("topic_label") or f"__no_topic_{i}__", []).append(s)

        summary_by_id: dict[int, str] = {}
        for group in groups.values():
            text = "\n".join(s["text"] for s in group if s["text"])
            summary = self.llm.invoke(f"{_SYSTEM_PROMPT}\n\n{text}").content
            for s in group:
                summary_by_id[s["segment_id"]] = summary

        return [{"segment_id": s["segment_id"], "summary": summary_by_id[s["segment_id"]]} for s in segments]
