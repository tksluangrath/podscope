"""All Spark/Iceberg reads and writes. Tables live in catalog `local`, namespace `db`."""
from __future__ import annotations

from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

VIDEOS_SCHEMA = StructType([
    StructField("video_id", StringType(), nullable=False),
    StructField("url", StringType(), nullable=False),
    StructField("title", StringType(), nullable=True),
    StructField("processed_at", TimestampType(), nullable=False),
])

SEGMENTS_SCHEMA = StructType([
    StructField("segment_id", IntegerType(), nullable=False),
    StructField("video_id", StringType(), nullable=False),
    StructField("start_time", FloatType(), nullable=False),
    StructField("end_time", FloatType(), nullable=False),
    StructField("text", StringType(), nullable=True),
    StructField("topic_label", StringType(), nullable=True),
    StructField("ext_summary", StringType(), nullable=True),
    StructField("abs_summary", StringType(), nullable=True),
    StructField("textrank_score", FloatType(), nullable=True),
    StructField("compression_ratio", FloatType(), nullable=True),
    StructField("semantic_similarity", FloatType(), nullable=True),
])

ENTITIES_SCHEMA = StructType([
    StructField("entity_id", IntegerType(), nullable=False),
    StructField("segment_id", IntegerType(), nullable=False),
    StructField("video_id", StringType(), nullable=False),
    StructField("entity_text", StringType(), nullable=False),
    StructField("entity_type", StringType(), nullable=False),
])

CO_OCCURRENCES_SCHEMA = StructType([
    StructField("entity_a", StringType(), nullable=False),
    StructField("entity_b", StringType(), nullable=False),
    StructField("video_count", IntegerType(), nullable=False),
    StructField("segment_count", IntegerType(), nullable=False),
])


TABLES = {
    "videos": VIDEOS_SCHEMA,
    "segments": SEGMENTS_SCHEMA,
    "entities": ENTITIES_SCHEMA,
    "co_occurrences": CO_OCCURRENCES_SCHEMA,
}


def build_spark(warehouse_path: str) -> SparkSession:
    """Start Spark with a local Iceberg catalog and create any missing tables.
    The caller must call spark.stop()."""
    spark = (
        SparkSession.builder.appName("podscope")
        .config("spark.jars.packages", "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.7.1")
        .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.catalog.local", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.local.type", "hadoop")
        .config("spark.sql.catalog.local.warehouse", warehouse_path)
        .config("spark.sql.parquet.compression.codec", "zstd")
        # Long batch runs starve Spark's heartbeat while Ollama/Whisper use the CPU.
        # The default 120s timeout killed the job, so raise it.
        .config("spark.network.timeout", "800s")
        .getOrCreate()
    )
    spark.sql("CREATE NAMESPACE IF NOT EXISTS local.db")
    for name, schema in TABLES.items():
        cols = ", ".join(f"{f.name} {f.dataType.simpleString()}" for f in schema)
        spark.sql(f"CREATE TABLE IF NOT EXISTS local.db.{name} ({cols}) USING iceberg")
    return spark


def video_exists(spark: SparkSession, video_id: str) -> bool:
    videos = spark.table("local.db.videos")
    return videos.filter(videos.video_id == video_id).limit(1).count() > 0


def write_video(
    spark: SparkSession, video_id: str, url: str, title: str, processed_at: datetime
) -> None:
    spark.createDataFrame([(video_id, url, title, processed_at)], schema=VIDEOS_SCHEMA).writeTo(
        "local.db.videos"
    ).append()


def read_max_id(spark: SparkSession, table: str, id_column: str) -> int:
    """Max id_column in local.db.<table>, or -1 if the table is empty."""
    row = spark.sql(f"SELECT MAX({id_column}) AS m FROM local.db.{table}").collect()[0]
    return -1 if row["m"] is None else int(row["m"])


def write_segments(spark: SparkSession, segments: list[dict]) -> None:
    spark.createDataFrame(segments, schema=SEGMENTS_SCHEMA).writeTo("local.db.segments").append()


def write_entities(spark: SparkSession, entities: list[dict]) -> None:
    spark.createDataFrame(entities, schema=ENTITIES_SCHEMA).writeTo("local.db.entities").append()


def write_co_occurrences(spark: SparkSession, pairs: list[dict]) -> None:
    """Replace the whole table. Counts are recomputed from scratch each run.
    createOrReplace (not overwritePartitions) so an empty list really empties it."""
    spark.createDataFrame(pairs, schema=CO_OCCURRENCES_SCHEMA).writeTo("local.db.co_occurrences").createOrReplace()


def _read(spark: SparkSession, table: str, video_id: str | None) -> DataFrame:
    df = spark.table(f"local.db.{table}")
    return df if video_id is None else df.filter(df.video_id == video_id)


def read_segments(spark: SparkSession, video_id: str | None = None) -> DataFrame:
    return _read(spark, "segments", video_id)


def read_entities(spark: SparkSession, video_id: str | None = None) -> DataFrame:
    return _read(spark, "entities", video_id)


def read_co_occurrences(spark: SparkSession) -> DataFrame:
    return spark.table("local.db.co_occurrences")
