"""Mirror the co-occurrence tables into Neo4j as (:Entity)-[:CO_OCCURS_WITH]->(:Entity)
for viewing in Neo4j Browser. Run by hand after co_occurrence.py. No automated tests."""
from __future__ import annotations

import argparse

from neo4j import Driver, GraphDatabase
from pyspark.sql import DataFrame

from src.db import build_spark, read_co_occurrences, read_entities


def load_entities(driver: Driver, entities_df: DataFrame) -> int:
    """MERGE one :Entity per distinct entity_text. If a text has several types,
    an arbitrary one is kept (it's only a display label)."""
    rows = entities_df.select("entity_text", "entity_type").dropDuplicates(["entity_text"]).collect()
    rows = [{"text": r["entity_text"], "type": r["entity_type"]} for r in rows]
    with driver.session() as session:
        session.run(
            "UNWIND $rows AS row "
            "MERGE (e:Entity {text: row.text}) "
            "SET e.type = row.type",
            rows=rows,
        )
    return len(rows)


def load_co_occurrences(driver: Driver, pairs_df: DataFrame) -> int:
    """MERGE one CO_OCCURS_WITH edge per pair. Run load_entities first."""
    rows = [row.asDict() for row in pairs_df.collect()]
    with driver.session() as session:
        session.run(
            "UNWIND $rows AS row "
            "MATCH (a:Entity {text: row.entity_a}), (b:Entity {text: row.entity_b}) "
            "MERGE (a)-[r:CO_OCCURS_WITH]->(b) "
            "SET r.video_count = row.video_count, r.segment_count = row.segment_count",
            rows=rows,
        )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the entity co-occurrence graph into Neo4j")
    parser.add_argument("--warehouse", type=str, default="data/iceberg")
    parser.add_argument("--neo4j-uri", type=str, default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", type=str, default="neo4j")
    parser.add_argument("--neo4j-password", type=str, default="podscope-local")
    args = parser.parse_args()

    spark = build_spark(args.warehouse)
    driver = GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password))
    try:
        entity_count = load_entities(driver, read_entities(spark))
        pair_count = load_co_occurrences(driver, read_co_occurrences(spark))
        print(f"Loaded {entity_count} entities and {pair_count} co-occurrence relationships into Neo4j.")
    finally:
        driver.close()
        spark.stop()


if __name__ == "__main__":
    main()
