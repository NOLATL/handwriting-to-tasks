#!/usr/bin/env python3
"""boox_pipeline_watcher.py — event-driven note pipeline for Boox syncs.

A long-running background service (systemd Type=simple)
that watches Syncthing's local Event API and, whenever a NEW .pdf/.png finishes
syncing into the Work folder, runs the full OCR -> cleanup -> directives ->
Notion pipeline for it (push_to_notion.run_pipeline) and pushes an ntfy alert.

Design (see the request that specified it):
  * Trigger: long-poll GET /rest/events?events=ItemFinished with `since`, NOT
    filesystem polling. The last-seen event id is persisted so a restart resumes
    where it left off instead of missing (or replaying) events.
  * Filter: act only on ItemFinished events with error==null, folder==the Work
    folder id, and an item path ending .pdf/.png. The Personal folder is ignored
    entirely (it only feeds Obsidian).
  * Dedup: a SQLite state DB keyed by (path, content_hash), so the same
    unchanged file is never reprocessed but a re-exported file with new content
    is caught. Hard failures are recorded (not marked processed) and capped so a
    permanently-failing file is surfaced once, not retried forever silently.
  * Resilience: a dropped long-poll (Syncthing restart / network blip) reconnects
    with capped backoff rather than crashing the service.

Credentials/config come ONLY from the environment (a systemd EnvironmentFile);
this script never embeds them. See boox-ops/boox_pipeline.env.example.

The pure filter and dedup helpers (should_process, sha256_file, the DB layer)
are import-safe and unit-testable WITHOUT any real credentials — importing this
module does not read config or open a network connection; only main() does.
"""

import hashlib
import os
import pathlib
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone

import requests

# Reuse the real pipeline — no OCR/cleanup/parsing logic is duplicated here.
from push_to_notion import run_pipeline, NotionError

# ----------------------------------------------------------------------------
# Config (env only). Names match boox_pipeline.env.example. Read lazily in
# load_config() so importing this module for tests needs no credentials.
# ----------------------------------------------------------------------------
DEFAULT_SYNCTHING_URL = "http://localhost:8384"
DEFAULT_NTFY_BASE = "https://ntfy.sh"
DEFAULT_NTFY_TOPIC = "boox-pipeline"
DEFAULT_STATE_DB = os.path.expanduser("~/boox-ops/boox_pipeline_state.db")

# Only these five are strictly required; the rest have safe defaults. The Notion
# trio is validated here too (fail fast) even though push_to_notion re-reads them.
REQUIRED_ENV = [
    "SYNCTHING_API_KEY",
    "SYNCTHING_WORK_FOLDER_ID",
    "NOTION_API_KEY",
    "NOTION_MEETINGS_DB_ID",
    "NOTION_FOLLOWUPS_DB_ID",
    "NOTION_TODOS_DB_ID",
]

IMAGE_EXTS = (".pdf", ".png")
LONGPOLL_TIMEOUT = 60          # seconds Syncthing holds the request open
MAX_FAILURE_ATTEMPTS = 3       # give up (surface, don't loop) after this many
BACKOFF_START = 2.0
BACKOFF_MAX = 60.0


def log(msg):
    """Timestamped line to stdout (captured by journald under systemd)."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{ts} {msg}", flush=True)


def load_config():
    """Return a config dict from the environment, or exit if a required var is
    missing (fail fast at startup — never run partially configured)."""
    missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
    if missing:
        log("FATAL: missing required environment variable(s): " + ", ".join(missing))
        log("Set them in the EnvironmentFile and restart; refusing to run.")
        sys.exit(1)
    return {
        "syncthing_url": os.environ.get("SYNCTHING_URL", DEFAULT_SYNCTHING_URL).rstrip("/"),
        "syncthing_api_key": os.environ["SYNCTHING_API_KEY"],
        "work_folder_id": os.environ["SYNCTHING_WORK_FOLDER_ID"],
        "work_folder_path": os.environ.get("SYNCTHING_WORK_FOLDER_PATH", ""),  # optional override
        "notion_api_key": os.environ["NOTION_API_KEY"],
        "meetings_db": os.environ["NOTION_MEETINGS_DB_ID"],
        "followups_db": os.environ["NOTION_FOLLOWUPS_DB_ID"],
        "todos_db": os.environ["NOTION_TODOS_DB_ID"],
        "ntfy_base": os.environ.get("NTFY_BASE", DEFAULT_NTFY_BASE).rstrip("/"),
        "ntfy_topic": os.environ.get("NTFY_BOOX_TOPIC", DEFAULT_NTFY_TOPIC),
        "state_db": os.environ.get("BOOX_STATE_DB", DEFAULT_STATE_DB),
    }


# ----------------------------------------------------------------------------
# Event filtering — pure function, unit-tested with synthetic payloads.
# ----------------------------------------------------------------------------
def should_process(event, work_folder_id):
    """Decide whether a Syncthing event should trigger the pipeline.

    Returns (bool, reason). Acts ONLY on an ItemFinished event that:
      * has data.error is null (successful sync),
      * has data.folder == work_folder_id (ignores the Personal folder etc.),
      * has data.item ending in .pdf or .png (case-insensitive).
    Any other event returns (False, <why>) so the caller can log/skip it.
    """
    if event.get("type") != "ItemFinished":
        return False, f"not ItemFinished (type={event.get('type')!r})"
    data = event.get("data") or {}
    if data.get("error") is not None:
        return False, f"sync error: {data.get('error')!r}"
    folder = data.get("folder")
    if folder != work_folder_id:
        return False, f"other folder {folder!r} (not Work {work_folder_id!r})"
    item = data.get("item") or ""
    if not item.lower().endswith(IMAGE_EXTS):
        return False, f"not a .pdf/.png item: {item!r}"
    return True, "match"


def sha256_file(path):
    """Return the hex sha256 of a file's bytes (content hash for dedup)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# SQLite state — same "keyed table + poor-man's schema" pattern as pdm/db.py.
# ----------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS processed (
  path TEXT,
  content_hash TEXT,
  meeting_title TEXT,
  meeting_url TEXT,
  processed_at TEXT,
  PRIMARY KEY (path, content_hash)
);

CREATE TABLE IF NOT EXISTS failures (
  path TEXT,
  content_hash TEXT,
  error TEXT,
  attempts INTEGER DEFAULT 0,
  last_attempt_at TEXT,
  PRIMARY KEY (path, content_hash)
);

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT
);
"""


def connect(db_path):
    db_path = pathlib.Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_processed(conn, path, content_hash):
    row = conn.execute(
        "SELECT 1 FROM processed WHERE path=? AND content_hash=?", (path, content_hash)
    ).fetchone()
    return row is not None


def mark_processed(conn, path, content_hash, title, url):
    conn.execute(
        "INSERT OR REPLACE INTO processed"
        " (path, content_hash, meeting_title, meeting_url, processed_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (path, content_hash, title, url, _now()),
    )
    # A file that previously failed and now succeeded is no longer a failure.
    conn.execute(
        "DELETE FROM failures WHERE path=? AND content_hash=?", (path, content_hash)
    )
    conn.commit()


def failure_attempts(conn, path, content_hash):
    row = conn.execute(
        "SELECT attempts FROM failures WHERE path=? AND content_hash=?",
        (path, content_hash),
    ).fetchone()
    return row["attempts"] if row else 0


def record_failure(conn, path, content_hash, error):
    attempts = failure_attempts(conn, path, content_hash) + 1
    conn.execute(
        "INSERT OR REPLACE INTO failures"
        " (path, content_hash, error, attempts, last_attempt_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (path, content_hash, error, attempts, _now()),
    )
    conn.commit()
    return attempts


def get_last_event_id(conn):
    row = conn.execute("SELECT value FROM meta WHERE key='last_event_id'").fetchone()
    return int(row["value"]) if row else None


def set_last_event_id(conn, event_id):
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_event_id', ?)",
        (str(event_id),),
    )
    conn.commit()


def get_syncthing_start(conn):
    row = conn.execute("SELECT value FROM meta WHERE key='syncthing_start'").fetchone()
    return row["value"] if row else None


def set_syncthing_start(conn, start):
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('syncthing_start', ?)",
        (start,),
    )
    conn.commit()


# ----------------------------------------------------------------------------
# Syncthing REST API
# ----------------------------------------------------------------------------
def _st_headers(cfg):
    return {"X-API-Key": cfg["syncthing_api_key"]}


def syncthing_folder_path(cfg):
    """Resolve the Work folder's filesystem path.

    Uses the explicit override if set, otherwise asks Syncthing's config API for
    the folder with the configured id. Syncthing event `item` paths are relative
    to this, so we need it to build the absolute path to OCR.
    """
    if cfg["work_folder_path"]:
        return cfg["work_folder_path"].rstrip("/")
    url = f"{cfg['syncthing_url']}/rest/config/folders/{cfg['work_folder_id']}"
    resp = requests.get(url, headers=_st_headers(cfg), timeout=15)
    resp.raise_for_status()
    path = resp.json().get("path", "")
    if not path:
        raise RuntimeError(
            f"Syncthing returned no path for folder id {cfg['work_folder_id']!r}"
        )
    return path.rstrip("/")


def syncthing_latest_event_id(cfg):
    """Return the id of the most recent *ItemFinished* event, or None if none.

    IMPORTANT (learned the hard way): Syncthing's `events=<type>` filter returns
    a SEPARATE id sequence that starts at 1, independent of the global event id.
    We must seed the cursor from this SAME filtered stream and poll it with the
    same filter — seeding from the unfiltered global id (much larger) makes
    `since` skip every ItemFinished forever. Used to start 'from now' on first
    run (so we don't replay the whole backlog)."""
    url = f"{cfg['syncthing_url']}/rest/events"
    resp = requests.get(
        url,
        headers=_st_headers(cfg),
        params={"events": "ItemFinished", "limit": 1},
        timeout=15,
    )
    resp.raise_for_status()
    events = resp.json()
    return events[-1]["id"] if events else None


def syncthing_start_time(cfg):
    """Return Syncthing's process start time (a string from /rest/system/status).

    This is the reliable restart signal. Event ids restart at 1 whenever
    Syncthing restarts, and the new stream can climb back to (or past) our
    saved cursor before we look, so comparing ids alone misses restarts: on
    2026-11-21 a new note arrived as event 2 with the saved cursor also at 2,
    and was skipped as already seen."""
    url = f"{cfg['syncthing_url']}/rest/system/status"
    resp = requests.get(url, headers=_st_headers(cfg), timeout=15)
    resp.raise_for_status()
    return resp.json()["startTime"]


def syncthing_poll(cfg, since):
    """Long-poll for ItemFinished events after `since`. Blocks up to
    LONGPOLL_TIMEOUT seconds server-side; returns the (possibly empty) list."""
    url = f"{cfg['syncthing_url']}/rest/events"
    params = {"events": "ItemFinished", "timeout": LONGPOLL_TIMEOUT}
    if since is not None:
        params["since"] = since
    # Client read timeout must exceed the server hold so a quiet window isn't a
    # spurious error every LONGPOLL_TIMEOUT seconds.
    resp = requests.get(
        url, headers=_st_headers(cfg), params=params, timeout=LONGPOLL_TIMEOUT + 30
    )
    resp.raise_for_status()
    return resp.json()


# ----------------------------------------------------------------------------
# ntfy — mirrors Agents_TradingDesk/ops/alerts.py (metadata in query params, not
# headers, since HTTP headers must be ASCII and a title with an em dash crashed
# a prior run). The alert path must never raise.
# ----------------------------------------------------------------------------
def notify(cfg, title, message, priority="default", tags="", click=""):
    params = {"title": title, "priority": priority}
    if tags:
        params["tags"] = tags
    if click:
        params["click"] = click
    try:
        requests.post(
            f"{cfg['ntfy_base']}/{cfg['ntfy_topic']}",
            data=message.encode("utf-8"),
            params=params,
            timeout=15,
        ).raise_for_status()
        return True
    except Exception as exc:  # never let the alert channel crash the service
        log(f"[ntfy send-failed {exc}] {title}: {message}")
        return False


# ----------------------------------------------------------------------------
# Per-file processing
# ----------------------------------------------------------------------------
def process_file(cfg, conn, abs_path, rel_item):
    """Run the pipeline for one matched file, updating state and pushing ntfy.

    Success  -> mark processed, success ntfy. Hard failure -> record failure
    (NOT processed) + failure ntfy; after MAX_FAILURE_ATTEMPTS it is left in the
    failures table and skipped (surfaced once, never a silent retry loop).
    """
    if not os.path.exists(abs_path):
        log(f"SKIP: file vanished before processing: {abs_path}")
        return

    content_hash = sha256_file(abs_path)

    if is_processed(conn, abs_path, content_hash):
        log(f"SKIP: already processed (same content): {rel_item}")
        return

    attempts = failure_attempts(conn, abs_path, content_hash)
    if attempts >= MAX_FAILURE_ATTEMPTS:
        log(
            f"SKIP: {rel_item} has failed {attempts}x (>= cap {MAX_FAILURE_ATTEMPTS}); "
            "left in failures table for manual reprocessing, not retrying."
        )
        return

    log(f"PROCESS: {rel_item} (hash {content_hash[:12]}…, attempt {attempts + 1})")
    try:
        # --save-raw always ON for the unattended path: keep an audit trail even
        # though no human is watching this run.
        result = run_pipeline(
            abs_path,
            cfg["notion_api_key"],
            cfg["meetings_db"],
            cfg["followups_db"],
            cfg["todos_db"],
            save_raw=True,
        )
    except (FileNotFoundError, RuntimeError, NotionError) as exc:
        n = record_failure(conn, abs_path, content_hash, f"{type(exc).__name__}: {exc}")
        log(f"FAILED ({n}x): {rel_item}: {type(exc).__name__}: {exc}")
        notify(
            cfg,
            f"Boox pipeline FAILED: {os.path.basename(rel_item)}",
            f"{type(exc).__name__}: {exc}\n(attempt {n}/{MAX_FAILURE_ATTEMPTS}; "
            "not marked processed)",
            priority="high",
            tags="rotating_light",
        )
        return

    mark_processed(conn, abs_path, content_hash, result["meeting_title"], result["meeting_url"])
    n_created = len(result["created"])
    soft = ""
    if result["failed"] or result["missing"]:
        soft = (
            f"\n(note: {len(result['failed'])} task error(s), "
            f"{len(result['missing'])} relation(s) still unset — see logs)"
        )
    log(
        f"OK: {rel_item} -> {result['meeting_title']} "
        f"({n_created} task(s)) {result['meeting_url']}"
    )
    notify(
        cfg,
        f"Boox note synced: {result['meeting_title']}",
        f"{n_created} follow-up(s) created.{soft}",
        priority="default",
        tags="page_facing_up",
        click=result["meeting_url"],
    )


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def _maybe_reset_cursor(cfg, conn, since):
    """Resume from 0 if Syncthing restarted since we saved our cursor.

    A Syncthing restart resets its ItemFinished event ids to 1, which strands
    our saved cursor. Detected by Syncthing's start time changing (catches
    every restart), with the old "latest id < cursor" check kept as a backstop.
    Replaying from 0 is safe: processed files are deduplicated by content hash.
    Called at startup, on quiet polls and on reconnect. Returns the (possibly
    reset) cursor."""
    try:
        start = syncthing_start_time(cfg)
        latest = syncthing_latest_event_id(cfg)
    except Exception:
        return since  # transient; the reconnect/backoff path will handle it
    saved_start = get_syncthing_start(conn)
    if saved_start is not None and start != saved_start and since != 0:
        log(f"Syncthing restarted (start {saved_start} -> {start}); resuming from 0")
        since = 0
        set_last_event_id(conn, since)
    elif latest is not None and since is not None and latest < since:
        log(f"event id reset detected (latest {latest} < cursor {since}); resuming from 0")
        since = 0
        set_last_event_id(conn, since)
    if start != saved_start:
        set_syncthing_start(conn, start)
    return since


def main():
    cfg = load_config()
    conn = connect(cfg["state_db"])
    log(f"boox_pipeline_watcher starting; state DB {cfg['state_db']}")

    # Resolve the Work folder path and the starting event id, retrying on a cold
    # Syncthing (service may start before Syncthing is up).
    folder_path = None
    since = get_last_event_id(conn)
    backoff = BACKOFF_START
    while folder_path is None:
        try:
            folder_path = syncthing_folder_path(cfg)
            latest = syncthing_latest_event_id(cfg)  # filtered ItemFinished latest
            if since is None:
                # First run: start from the latest ItemFinished so we don't
                # replay the whole backlog (dedup would catch dups anyway).
                since = latest if latest is not None else 0
                set_last_event_id(conn, since)
                set_syncthing_start(conn, syncthing_start_time(cfg))
            else:
                # Syncthing may have restarted while we were down.
                since = _maybe_reset_cursor(cfg, conn, since)
        except Exception as exc:
            log(f"startup: Syncthing not ready ({exc}); retrying in {backoff:.0f}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX)
    log(f"Work folder id {cfg['work_folder_id']!r} -> {folder_path}")
    log(f"resuming from event id {since}")

    backoff = BACKOFF_START
    while True:
        try:
            events = syncthing_poll(cfg, since)
            backoff = BACKOFF_START  # healthy poll resets backoff
            if not events:
                # Quiet cycle — verify our cursor wasn't stranded above a reset
                # event stream (Syncthing restarted mid-run). Self-heals ~60s.
                since = _maybe_reset_cursor(cfg, conn, since)
                continue
            for event in events:
                since = event["id"]
                ok, reason = should_process(event, cfg["work_folder_id"])
                data = event.get("data") or {}
                if not ok:
                    log(f"skip event {event['id']}: {reason}")
                    set_last_event_id(conn, since)
                    continue
                rel_item = data["item"]
                abs_path = os.path.join(folder_path, rel_item)
                process_file(cfg, conn, abs_path, rel_item)
                # Advance the cursor only after the file is handled, so a crash
                # mid-processing re-delivers this event on restart.
                set_last_event_id(conn, since)
        except requests.exceptions.RequestException as exc:
            # Long-poll dropped (Syncthing restart / network blip) — reconnect,
            # and re-check for an event-id reset (a restart resets the stream).
            log(f"poll connection issue ({exc}); reconnecting in {backoff:.0f}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX)
            since = _maybe_reset_cursor(cfg, conn, since)
        except Exception as exc:  # never crash the service on an unexpected error
            log(f"unexpected error: {exc}\n{traceback.format_exc()}")
            time.sleep(backoff)
            backoff = min(backoff * 2, BACKOFF_MAX)


if __name__ == "__main__":
    main()
