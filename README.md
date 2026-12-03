# Podscope

Podscope turns YouTube videos into searchable notes. It downloads the audio, transcribes it, splits the transcript into topics, and summarizes each topic. It also pulls out names of people, places, and companies, and tracks which ones show up together across videos.

Everything runs on your own computer. There are no paid APIs.

![Podscope terminal app](docs/podscope_tui.gif)

## What it does

1. **Download** the audio with yt-dlp.
2. **Transcribe** it with faster-whisper.
3. **Split into topics** by comparing sentence embeddings. A new topic starts when the text changes a lot compared to that video's normal pace.
4. **Summarize** in two ways:
   - Extractive: picks the best sentence with spaCy and PyTextRank.
   - Abstractive: writes a short summary of each topic with a local Ollama model.
5. **Find entities** (people, organizations, places, dates, products) with spaCy.
6. **Score the summaries**:
   - Compression ratio: summary length divided by topic length. Lower means shorter.
   - Semantic similarity: how close the two summaries are in meaning.
   - TextRank score: how strongly PyTextRank ranked the chosen sentence.
7. **Save everything** to Apache Iceberg tables with PySpark.
8. **Compare videos**: count which entities appear together across videos, and view them as a graph in Neo4j.

## Project layout

```
src/
  run.py          Command-line pipeline
  tui.py          Terminal app
  ingest.py       YouTube download
  transcribe.py   Speech to text
  metrics.py      Summary scores
  db.py           Iceberg reads and writes
  processors/     Topic, summary, and entity steps
analysis/
  co_occurrence.py  Entities that appear together across videos
  graph_load.py     Loads those pairs into Neo4j
scripts/          Benchmark and batch retry script
tests/            pytest tests
docs/             Benchmarks and demo gif
```

## Requirements

- Python 3.11
- Java 17 (needed by PySpark)
- ffmpeg
- [Ollama](https://ollama.com) running locally

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
ollama pull llama3.2:1b
```

## Usage

Process one video, a playlist, or a file of URLs:

```bash
python -m src.run --url "https://www.youtube.com/watch?v=<id>"
python -m src.run --urls-file urls.txt
```

Options: `--model-size` (Whisper model, default `tiny`), `--llm-model` (Ollama model, default `llama3.2:1b`), and `--topic-std-multiplier` (higher means fewer, longer topics).

After you have processed a few videos, find entities that show up together:

```bash
python -m analysis.co_occurrence --min-videos 2 --top-n 30
```

### Terminal app

```bash
pip install -e .
podscope
```

Paste a URL, watch the progress, and open History to see past videos. Press Enter on a video to see its topics, summaries, and top entities.

### Graph view

```bash
docker compose up -d neo4j
python -m analysis.co_occurrence
python -m analysis.graph_load
```

Open http://localhost:7474 and log in with `neo4j` / `podscope-local`. Then run:

```cypher
MATCH (a)-[r:CO_OCCURS_WITH]->(b) RETURN a, r, b
```

### Docker

This runs the pipeline in a container and uses Ollama on your host machine:

```bash
YOUTUBE_URL="https://www.youtube.com/watch?v=<id>" docker compose up
```

## Tests

```bash
pytest tests/
```

GitHub Actions runs the tests and a Docker build on every push and pull request to `main`.

## Performance

On a 16GB M-series MacBook, an 18-minute video takes about 4 minutes. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for details.

## License

MIT
