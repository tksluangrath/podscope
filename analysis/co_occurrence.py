"""Cross-video entity co-occurrence. Run by hand after several videos are processed;
not part of src/run.py. Rewrites the co_occurrences table. No automated tests."""
from __future__ import annotations

import argparse

import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from src.db import build_spark, read_entities, write_co_occurrences


def compute_co_occurrences(entities_df: DataFrame) -> DataFrame:
    """(entity_a < entity_b) pairs that share a segment, with video_count and
    segment_count. Unfiltered. Dedups on (segment_id, entity_text) first, dropping
    entity_type, so "Pixar" tagged as ORG and PERSON doesn't pair with itself.
    segment_id is globally unique, so no video_id join condition is needed."""
    dedup = entities_df.select("segment_id", "video_id", "entity_text").distinct()

    left, right = dedup.alias("a"), dedup.alias("b")
    pairs = left.join(
        right,
        (F.col("a.segment_id") == F.col("b.segment_id"))
        & (F.col("a.entity_text") < F.col("b.entity_text")),
    ).select(
        F.col("a.entity_text").alias("entity_a"),
        F.col("b.entity_text").alias("entity_b"),
        F.col("a.video_id").alias("video_id"),
        F.col("a.segment_id").alias("segment_id"),
    )

    return pairs.groupBy("entity_a", "entity_b").agg(
        F.countDistinct("video_id").alias("video_count"),
        F.count("segment_id").alias("segment_count"),
    )


def main() -> None:
    """--min-videos filters what is written; --top-n only limits what is printed."""
    parser = argparse.ArgumentParser(description="Cross-video entity co-occurrence analysis")
    parser.add_argument("--min-videos", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--warehouse", type=str, default="data/iceberg")
    args = parser.parse_args()

    spark = build_spark(args.warehouse)
    try:
        result_df = compute_co_occurrences(read_entities(spark))
        filtered_df = result_df.filter(F.col("video_count") >= args.min_videos)

        pairs = [row.asDict() for row in filtered_df.collect()]
        write_co_occurrences(spark, pairs)

        top = filtered_df.orderBy(F.col("segment_count").desc()).limit(args.top_n).collect()
        for row in top:
            print(f"{row['entity_a']} <-> {row['entity_b']}: "
                  f"{row['video_count']} videos, {row['segment_count']} segments")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
