"""Terminal UI for the `podscope` command.

Heavy imports (Spark, spaCy, Ollama) stay out of module level so it starts fast.
The pipeline runs `src.run` in a subprocess so the UI never blocks.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Input, ProgressBar, Static

from src import ingest  # light import (yt_dlp only)

Path("data/logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename="data/logs/tui.log",
    level=logging.ERROR,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

YOUTUBE_PATTERNS = [
    r"^https://(www\.)?youtube\.com/watch\?.*v=[\w-]+",
    r"^https://youtu\.be/[\w-]+",
    r"^https://(www\.)?youtube\.com/playlist\?.*list=[\w-]+",
]


def validate_url(url: str) -> tuple[bool, str]:
    """Returns (is_valid, kind_or_error). kind is 'video' or 'playlist'."""
    url = url.strip()
    if not url:
        return False, "Please enter a YouTube URL"
    if any(re.match(p, url) for p in YOUTUBE_PATTERNS):
        return True, "playlist" if ingest.is_playlist_url(url) else "video"
    return False, "Must be a youtube.com or youtu.be URL"


class PipelineProgress(Message):
    def __init__(self, line: str) -> None:
        self.line = line
        super().__init__()


class PipelineFailed(Message):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__()


class EpisodeDone(Message):
    """One PODSCOPE_EPISODE_DONE line from run.py's output."""

    def __init__(self, index: int, total: int, video_id: str, ok: bool) -> None:
        self.index = index
        self.total = total
        self.video_id = video_id
        self.ok = ok
        super().__init__()


class PipelineComplete(Message):
    def __init__(self, headline: str, video_ids: list[str]) -> None:
        self.headline = headline
        self.video_ids = video_ids
        super().__init__()


EPISODE_DONE_RE = re.compile(r"PODSCOPE_EPISODE_DONE (\d+)/(\d+) (\S+) (ok|failed)")


class HistoryScreen(Screen):
    """Lists processed videos."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "back"),
        Binding("q", "app.pop_screen", "back"),
    ]

    def compose(self) -> ComposeResult:
        yield Static("Loading history...", id="history-status", classes="muted")
        yield DataTable(id="history-table")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#history-table", DataTable)
        table.cursor_type = "row"
        self.load_history()

    @work(thread=True)
    def load_history(self) -> None:
        # Imported here, not at module level -- avoids JVM init on TUI launch.
        from src import db

        table = self.query_one("#history-table", DataTable)
        status = self.query_one("#history-status", Static)
        try:
            spark = db.build_spark("data/iceberg")
            try:
                rows = (
                    spark.table("local.db.videos")
                    .orderBy("processed_at", ascending=False)
                    .collect()
                )
            finally:
                spark.stop()
        except Exception:
            log.exception("Failed to load history")
            self.app.call_from_thread(status.update, "Could not load history -- see data/logs/tui.log")
            return

        def render() -> None:
            table.add_columns("Title", "Processed At", "Video ID")
            for r in rows:
                table.add_row(
                    r["title"] or "(untitled)", str(r["processed_at"]), r["video_id"], key=r["video_id"]
                )
            status.update(
                f"{len(rows)} video(s) processed -- press enter for detail" if rows else "No videos processed yet"
            )

        self.app.call_from_thread(render)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        video_id = str(event.row_key.value)
        row = self.query_one("#history-table", DataTable).get_row(event.row_key)
        title = row[0]
        self.app.push_screen(VideoDetailScreen(video_id, title))


class VideoDetailScreen(Screen):
    """Stats, top entities and topic summaries for one video."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "back"),
        Binding("q", "app.pop_screen", "back"),
    ]

    def __init__(self, video_id: str, title: str) -> None:
        super().__init__()
        self.video_id = video_id
        self.title = title

    def compose(self) -> ComposeResult:
        yield Static(self.title, classes="accent")
        with VerticalScroll(id="detail-body"):
            yield Static("Loading...", id="detail-status", classes="muted")
        yield Footer()

    def on_mount(self) -> None:
        self.load_detail()

    MAX_TOPICS_SHOWN = 30

    @work(thread=True)
    def load_detail(self) -> None:
        # Imported here, not at module level -- avoids JVM init on TUI launch.
        from pyspark.sql import functions as F

        from src import db

        status = self.query_one("#detail-status", Static)
        try:
            spark = db.build_spark("data/iceberg")
            try:
                segs = db.read_segments(spark, self.video_id)
                agg = segs.selectExpr(
                    "count(*) as n",
                    "count(distinct topic_label) as topics",
                    "avg(compression_ratio) as avg_cr",
                    "avg(semantic_similarity) as avg_sim",
                ).collect()[0]
                topic_rows = (
                    segs.groupBy("topic_label")
                    .agg(
                        F.min("start_time").alias("start"),
                        F.max("end_time").alias("end"),
                        F.count("*").alias("n"),
                        # every segment in a topic has the same summary
                        F.first("abs_summary").alias("summary"),
                    )
                    .orderBy("start")
                    .collect()
                )
                ents = db.read_entities(spark, self.video_id)
                top_entities = (
                    ents.groupBy("entity_text", "entity_type")
                    .count()
                    .orderBy("count", ascending=False)
                    .limit(10)
                    .collect()
                )
            finally:
                spark.stop()
        except Exception:
            log.exception("Failed to load video detail")
            self.app.call_from_thread(status.update, "Could not load detail -- see data/logs/tui.log")
            return

        lines = [
            f"Segments: {agg['n']} · Topics: {agg['topics']}",
            f"Avg compression ratio: {agg['avg_cr']:.2f} · Avg semantic similarity: {agg['avg_sim']:.2f}"
            if agg["avg_cr"] is not None and agg["avg_sim"] is not None
            else "",
            "",
            "Top entities:",
        ]
        lines += [f"  {e['entity_text']} ({e['entity_type']}): {e['count']}" for e in top_entities] or ["  none"]

        lines += ["", f"Topics ({len(topic_rows)} total):"]
        for row in topic_rows[: self.MAX_TOPICS_SHOWN]:
            summary = (row["summary"] or "")[:160]
            lines.append(
                f"  [{_fmt_time(row['start'])}-{_fmt_time(row['end'])}] ({row['n']} segs) {summary}"
            )
        if len(topic_rows) > self.MAX_TOPICS_SHOWN:
            lines.append(f"  ... {len(topic_rows) - self.MAX_TOPICS_SHOWN} more topics not shown")

        self.app.call_from_thread(status.update, "\n".join(lines))


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


class PodscoreApp(App):
    """Main screen: URL input, progress, and results."""

    TITLE = "podscope"
    BINDINGS = [
        Binding("h", "show_history", "history"),
        Binding("q", "quit", "quit", show=True),
        Binding("ctrl+c", "quit", "quit", show=False),
        Binding("escape", "cancel", "cancel", show=False),
    ]

    # Catppuccin Mocha colors
    DEFAULT_CSS = """
    Screen {
        align: center middle;
        background: #1e1e2e;
    }
    #shell {
        width: auto;
        max-width: 80;
        height: auto;
        padding: 1 2;
    }
    #header-bar {
        width: 100%;
        height: auto;
        background: #313244;
        color: #cdd6f4;
        padding: 0 2;
    }
    #header-bar .title { color: #cba6f7; text-style: bold; width: 1fr; }
    #header-bar .subtitle { color: #a6adc8; width: auto; text-align: right; }
    #input-row, #progress-panel, #result-panel, #error-panel {
        background: #313244;
        padding: 1 2;
        margin-top: 1;
    }
    #episode-rows {
        height: auto;
        max-height: 8;
        margin-top: 1;
    }
    .accent { color: #cba6f7; }
    .muted { color: #a6adc8; }
    .error { color: #f38ba8; }
    .success { color: #a6e3a1; }
    #buttons Button { margin-right: 1; }
    .hidden { display: none; }
    """

    def __init__(self) -> None:
        super().__init__()
        self._url_kind: str | None = None
        self._current_url: str | None = None
        self._start_time: float = 0.0
        self._phase: str = ""
        self._timer = None

    def compose(self) -> ComposeResult:
        with Vertical(id="shell"):
            with Horizontal(id="header-bar"):
                yield Static("PODSCOPE", classes="title")
                yield Static("multi-video nlp pipeline · v0.1.0", classes="subtitle")
            yield _idle_panel()
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#url-input", Input).focus()

    def action_show_history(self) -> None:
        self.push_screen(HistoryScreen())

    async def action_cancel(self) -> None:
        if self.query("#progress-panel"):
            self.workers.cancel_all()
            await self._reset_to_idle()

    # -- IDLE -> VALIDATING ---------------------------------------------

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        await self._try_submit(event.value)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-analyze":
            await self._try_submit(self.query_one("#url-input", Input).value)
        elif event.button.id == "btn-history":
            self.action_show_history()
        elif event.button.id == "btn-quit":
            self.exit()
        elif event.button.id == "btn-cancel":
            self.workers.cancel_all()
            await self._reset_to_idle()
        elif event.button.id in ("btn-retry", "btn-analyze-another"):
            await self._reset_to_idle()

    async def _try_submit(self, url: str) -> None:
        error = self.query_one("#input-error", Static)
        is_valid, kind = validate_url(url)
        if not is_valid:
            error.update(kind)
            return
        error.update("")
        self._url_kind = kind
        self._current_url = url
        await self._start_running(url)

    # -- RUNNING ----------------------------------------------------------

    async def _start_running(self, url: str) -> None:
        shell = self.query_one("#shell", Vertical)
        await self.query_one("#idle-panel", Vertical).remove()

        self._start_time = time.monotonic()
        self._phase = "Starting up"
        self._last_download_ts = 0.0

        is_playlist = self._url_kind == "playlist"
        await shell.mount(
            Vertical(
                Static(f'{"Playlist" if is_playlist else "Processing"}: "{url}"'),
                Static("", id="step-line", classes="accent"),
                VerticalScroll(id="episode-rows", classes="" if is_playlist else "hidden"),
                ProgressBar(id="progress-bar", show_eta=False),
                Horizontal(Button("Cancel", id="btn-cancel")),
                id="progress-panel",
            )
        )
        self.query_one("#progress-bar", ProgressBar).update(total=None)
        self._render_step_line()
        self._timer = self.set_interval(1.0, self._render_step_line)
        self.run_pipeline(url, self._url_kind)

    def _render_step_line(self) -> None:
        try:
            line = self.query_one("#step-line", Static)
        except Exception:
            return
        now = time.monotonic()
        if self._phase == "Downloading audio" and now - self._last_download_ts > 3:
            self._phase = "Transcribing & analyzing (this can take several minutes)"
        elapsed = int(now - self._start_time)
        line.update(f"⠋ {self._phase}  ({elapsed // 60}:{elapsed % 60:02d} elapsed)")

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    @work(exclusive=True, thread=True)
    def run_pipeline(self, url: str, kind: str) -> None:
        import subprocess
        import sys

        succeeded: list[str] = []
        episode_total = 0
        episode_failed = 0
        tail: list[str] = []
        try:
            process = subprocess.Popen(
                [sys.executable, "-m", "src.run", "--url", url],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in process.stdout:
                line = line.rstrip()
                tail.append(line)
                tail[:] = tail[-20:]
                m = EPISODE_DONE_RE.search(line)
                if m:
                    index, total, video_id, status = m.groups()
                    episode_total = int(total)
                    ok = status == "ok"
                    if ok:
                        succeeded.append(video_id)
                    else:
                        episode_failed += 1
                    self.post_message(EpisodeDone(int(index), episode_total, video_id, ok))
                else:
                    self.post_message(PipelineProgress(line))
            process.wait()
            if process.returncode == 0:
                if kind == "playlist":
                    headline = (
                        f"✓ Complete — {len(succeeded)}/{episode_total} episodes succeeded "
                        f"({episode_failed} failed)"
                    )
                    self.post_message(PipelineComplete(headline, succeeded))
                else:
                    video_id = ingest.peek_video_id(url)
                    self.post_message(PipelineComplete(f'✓ Complete — "{url}"', [video_id] if video_id else []))
            else:
                log.error(
                    "run.py exited with code %s. Last output:\n%s",
                    process.returncode,
                    "\n".join(tail),
                )
                self.post_message(PipelineFailed(f"Pipeline exited with code {process.returncode}"))
        except Exception as e:
            log.exception("Pipeline error")
            self.post_message(PipelineFailed(str(e)))

    def on_pipeline_progress(self, message: PipelineProgress) -> None:
        # Most output is Spark/yt-dlp noise; only these lines change the status.
        text = message.line
        if "[download]" in text:
            self._phase = "Downloading audio"
            self._last_download_ts = time.monotonic()
        elif "already processed" in text:
            self._phase = "Already processed -- finishing up"
        self._render_step_line()

    async def on_episode_done(self, message: EpisodeDone) -> None:
        # Episodes run in order, so the next row is the one now running.
        rows = self.query_one("#episode-rows", VerticalScroll)
        if not rows.children:
            await rows.mount_all(
                Static(f"○ Episode {i}/{message.total} -- waiting", id=f"episode-row-{i}", classes="muted")
                for i in range(1, message.total + 1)
            )

        row = self.query_one(f"#episode-row-{message.index}", Static)
        glyph, cls, label = ("✓", "success", "done") if message.ok else ("✗", "error", "failed")
        row.set_classes(cls)
        row.update(f"{glyph} Episode {message.index}/{message.total} ({message.video_id}) -- {label}")

        next_index = message.index + 1
        if next_index <= message.total:
            try:
                next_row = self.query_one(f"#episode-row-{next_index}", Static)
                next_row.set_classes("accent")
                next_row.update(f"⠋ Episode {next_index}/{message.total} -- running")
            except Exception:
                pass

        self.query_one("#progress-bar", ProgressBar).update(total=message.total, progress=message.index)
        self._phase = f"{message.index}/{message.total} episodes processed"
        self._render_step_line()

    # -- COMPLETE / ERROR ---------------------------------------------------

    async def on_pipeline_complete(self, message: PipelineComplete) -> None:
        self._stop_timer()
        await self.query_one("#progress-panel").remove()
        await self.query_one("#shell", Vertical).mount(
            Vertical(
                Static(message.headline, classes="success"),
                Static("", id="result-body", classes="muted"),
                Horizontal(
                    Button("Analyze Another", id="btn-analyze-another"),
                    Button("View in History", id="btn-history"),
                    Button("Quit", id="btn-quit"),
                ),
                id="result-panel",
            )
        )
        if message.video_ids:
            self.load_result_stats(message.video_ids)
        else:
            self.query_one("#result-body", Static).update("No video stats available -- see data/logs/tui.log.")

    @work(thread=True)
    def load_result_stats(self, ids: list[str]) -> None:
        from src import db

        try:
            spark = db.build_spark("data/iceberg")
            try:
                all_segs = db.read_segments(spark)
                segs = all_segs.filter(all_segs.video_id.isin(ids))
                agg = segs.selectExpr(
                    "count(*) as n",
                    "count(distinct topic_label) as topics",
                    "avg(compression_ratio) as avg_cr",
                    "avg(semantic_similarity) as avg_sim",
                ).collect()[0]
                divergent = (
                    segs.filter("semantic_similarity is not null")
                    .orderBy("semantic_similarity")
                    .limit(1)
                    .collect()
                )
                all_ents = db.read_entities(spark)
                n_entities = (
                    all_ents.filter(all_ents.video_id.isin(ids))
                    .select("entity_text")
                    .distinct()
                    .count()
                )
            finally:
                spark.stop()
        except Exception:
            log.exception("Failed to load result stats")
            self.call_from_thread(
                self.query_one("#result-body", Static).update,
                "Processed, but stats couldn't be loaded -- see data/logs/tui.log",
            )
            return

        lines = [
            f"Segments: {agg['n']} · Topics: {agg['topics']} · Entities: {n_entities} unique",
            f"Avg compression ratio: {agg['avg_cr']:.2f} · Avg semantic similarity: {agg['avg_sim']:.2f}"
            if agg["avg_cr"] is not None and agg["avg_sim"] is not None
            else "",
        ]
        if divergent:
            d = divergent[0]
            lines.append(f"\nMost divergent segment (similarity: {d['semantic_similarity']:.2f})")
            lines.append(f"Extractive:  {(d['ext_summary'] or '')[:70]}")
            lines.append(f"Abstractive: {(d['abs_summary'] or '')[:70]}")

        self.call_from_thread(self.query_one("#result-body", Static).update, "\n".join(lines))

    async def on_pipeline_failed(self, message: PipelineFailed) -> None:
        self._stop_timer()
        try:
            await self.query_one("#progress-panel").remove()
        except Exception:
            pass
        shell = self.query_one("#shell", Vertical)
        await shell.mount(
            Vertical(
                Static("✗ Something went wrong", classes="error"),
                Static("Check data/logs/tui.log for details.", classes="muted"),
                Horizontal(
                    Button("Retry", id="btn-retry"),
                    Button("Quit", id="btn-quit"),
                ),
                id="error-panel",
            )
        )
        log.error("Pipeline failed: %s", message.reason)

    async def _reset_to_idle(self) -> None:
        self._stop_timer()
        for panel_id in ("#progress-panel", "#result-panel", "#error-panel"):
            try:
                await self.query_one(panel_id).remove()
            except Exception:
                pass
        if not self.query("#idle-panel"):
            await self.query_one("#shell", Vertical).mount(_idle_panel())
        self.query_one("#url-input", Input).focus()


def _idle_panel() -> Vertical:
    return Vertical(
        Static("Paste a YouTube URL below, then press Enter", classes="muted"),
        Vertical(
            Input(placeholder="https://www.youtube.com/watch?v=...", id="url-input"),
            Static("", id="input-error", classes="error"),
            id="input-row",
        ),
        Horizontal(
            Button("Analyze", id="btn-analyze", variant="primary"),
            Button("History", id="btn-history"),
            Button("Quit", id="btn-quit"),
            id="buttons",
        ),
        id="idle-panel",
    )


def main() -> None:
    PodscoreApp().run()


if __name__ == "__main__":
    main()
