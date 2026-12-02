"""Pipeline CLI: download -> transcribe -> NLP -> metrics -> Iceberg."""

from __future__ import annotations

import argparse
import os
import urllib.request
from datetime import datetime, timezone

import spacy

from src import db, ingest, metrics, transcribe
from src.processors import registry
from src.processors.abstractive import AbstractiveSummarizer
from src.processors.topics import TopicSegmenter

# docker-compose.yml sets OLLAMA_HOST to reach Ollama on the host.
OLLAMA_URL = f"{os.environ.get('OLLAMA_HOST', 'http://localhost:11434')}/api/tags"


def _remap_segment_ids(segments: list[dict], offset: int) -> list[dict]:
    """New dicts with segment_id += offset. Does not mutate input."""
    return [{**s, "segment_id": s["segment_id"] + offset} for s in segments]


def _assign_entity_ids(entities: list[dict], offset: int) -> list[dict]:
    """New dicts with entity_id = index + offset."""
    return [{**e, "entity_id": i + offset} for i, e in enumerate(entities)]


def _merge_nlp(segments: list[dict], nlp_results: dict[str, list[dict]]) -> list[dict]:
    """Join each processor's output onto its segment and add metrics.
    Entities stay a separate list."""
    extractive_by_id = {r["segment_id"]: r for r in nlp_results["extractive_summary"]}
    topics_by_id = {r["segment_id"]: r for r in nlp_results["topic_segmenter"]}
    abstractive_by_id = {r["segment_id"]: r for r in nlp_results["abstractive_summary"]}

    # Score each topic summary against the whole topic's text, the same text
    # the LLM saw. Scoring against one short segment gave ratios above 1.0.
    topic_texts: dict[str | None, list[str]] = {}
    for seg in segments:
        label = topics_by_id.get(seg["segment_id"], {}).get("topic_label")
        if seg["text"]:
            topic_texts.setdefault(label, []).append(seg["text"])
    topic_original_text = {label: "\n".join(texts) for label, texts in topic_texts.items()}

    enriched = []
    for seg in segments:
        sid = seg["segment_id"]
        ext = extractive_by_id.get(sid, {})
        topic = topics_by_id.get(sid, {})
        abstr = abstractive_by_id.get(sid, {})

        ext_summary = ext.get("summary", "")
        abs_summary = abstr.get("summary", "")
        sentence_scores = ext.get("sentence_scores", [])

        topic_label = topic.get("topic_label")
        original_text = topic_original_text.get(topic_label, seg["text"])

        computed = metrics.compute_all(original_text, ext_summary, abs_summary, sentence_scores)

        enriched.append({
            **seg,
            "topic_label": topic_label,
            "ext_summary": ext_summary,
            "abs_summary": abs_summary,
            **computed,
        })
    return enriched


def _preflight_check() -> None:
    """Fail fast if Ollama or the spaCy model is missing."""
    try:
        urllib.request.urlopen(OLLAMA_URL, timeout=5)
    except Exception as e:
        raise RuntimeError(
            f"Ollama not reachable at {OLLAMA_URL} -- run `ollama serve`"
        ) from e

    if not spacy.util.is_package("en_core_web_sm"):
        raise RuntimeError(
            "en_core_web_sm not installed -- run `python -m spacy download en_core_web_sm`"
        )


def process_video(url: str, spark, model_size: str) -> None:
    """Process one video. Segment ids are made global before the NLP step,
    so entity rows get the global id too."""
    # Skip done videos before downloading (matters when a batch restarts).
    peeked_id = ingest.peek_video_id(url)
    if peeked_id is not None and db.video_exists(spark, peeked_id):
        print(f"Video {peeked_id} already processed, skipping.")
        return

    audio_path, title, video_id = ingest.download_audio(url)

    if db.video_exists(spark, video_id):
        print(f"Video {video_id} already processed, skipping.")
        return

    segments = transcribe.transcribe(audio_path, model_size)

    offset = db.read_max_id(spark, "segments", "segment_id") + 1
    segments = _remap_segment_ids(segments, offset)

    nlp_results = registry.run_all(segments)

    enriched_segments = _merge_nlp(segments, nlp_results)
    enriched_segments = [{**s, "video_id": video_id} for s in enriched_segments]

    entity_offset = db.read_max_id(spark, "entities", "entity_id") + 1
    entities = _assign_entity_ids(nlp_results["entities"], entity_offset)
    entities = [{**e, "video_id": video_id} for e in entities]

    db.write_segments(spark, enriched_segments)
    db.write_entities(spark, entities)

    db.write_video(spark, video_id, url, title, datetime.now(timezone.utc))


def process_urls(urls: list[str], spark, model_size: str) -> list[tuple[str, str | None]]:
    """Process each URL, continuing past failures. Returns (url, error or None).
    Prints a PODSCOPE_EPISODE_DONE line per URL for the TUI's progress view."""
    results: list[tuple[str, str | None]] = []
    for i, url in enumerate(urls, start=1):
        video_id = ingest.peek_video_id(url) or "unknown"
        try:
            process_video(url, spark, model_size)
            results.append((url, None))
            status = "ok"
        except Exception as e:
            print(f"Failed to process {url}: {e}")
            results.append((url, str(e)))
            status = "failed"
        print(f"PODSCOPE_EPISODE_DONE {i}/{len(urls)} {video_id} {status}")
    return results


def process_playlist(url: str, spark, model_size: str) -> list[tuple[str, str | None]]:
    return process_urls(ingest.expand_playlist(url), spark, model_size)


def _print_batch_summary(results: list[tuple[str, str | None]]) -> None:
    failures = [(u, e) for u, e in results if e is not None]
    print(f"Processed {len(results)} URLs: {len(results) - len(failures)} succeeded, {len(failures)} failed.")
    for url, error in failures:
        print(f"  FAILED {url}: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Podscope ingestion pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", type=str, help="Single video URL")
    group.add_argument("--urls-file", type=str, help="Newline-separated file of URLs")
    parser.add_argument("--warehouse", type=str, default="data/iceberg")
    # "tiny" is less accurate than "base" but keeps one video under 5 minutes (docs/BENCHMARKS.md).
    parser.add_argument("--model-size", type=str, default="tiny")
    parser.add_argument("--topic-std-multiplier", type=float, default=1.0)
    parser.add_argument("--llm-model", type=str, default=None)
    args = parser.parse_args()

    _preflight_check()

    spark = db.build_spark(args.warehouse)
    try:
        for p in registry.PROCESSORS:
            if isinstance(p, TopicSegmenter):
                p.std_multiplier = args.topic_std_multiplier

        if args.llm_model:
            registry.PROCESSORS = [
                AbstractiveSummarizer(model=args.llm_model) if isinstance(p, AbstractiveSummarizer) else p
                for p in registry.PROCESSORS
            ]

        if args.url:
            if ingest.is_playlist_url(args.url):
                _print_batch_summary(process_playlist(args.url, spark, args.model_size))
            else:
                process_video(args.url, spark, args.model_size)
        else:
            with open(args.urls_file) as f:
                urls = [line.strip() for line in f if line.strip()]
            _print_batch_summary(process_urls(urls, spark, args.model_size))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
