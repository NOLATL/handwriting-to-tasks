#!/usr/bin/env python3
"""push_to_notion.py — end-to-end: image -> OCR -> directives -> Notion.

Ties the two existing modules together without reimplementing either:
  - ocr_pipeline.transcribe / cleanup  (Stage 1 + Stage 2)
  - directive_parser.extract_directives (structured directive extraction)

Given one image path, it:
  1. OCRs the image and cleans up the transcription.
  2. Extracts directives from the cleaned text.
  3. Creates ONE Meetings page (title + date + cleaned_text body).
  4. Creates one page per directive, related back to the Meeting page:
     #FU   -> Work Follow-ups database
     #TODO -> To-Dos database
  5. Prints a summary and a direct URL to the Meeting page.

Config comes from environment variables only (never hardcoded):
    NOTION_API_KEY
    NOTION_MEETINGS_DB_ID
    NOTION_FOLLOWUPS_DB_ID
    NOTION_TODOS_DB_ID

Both the Follow-ups and To-Dos databases are assumed to share the same
property schema (Task / Status / Priority / Due Date / Source Meeting) — see
the FOLLOWUP_*_PROP constants below. Adjust those if either database's
property names differ.

Scope note: #PREP calendar-matching is intentionally NOT implemented here —
future work.
"""

import argparse
import datetime
import os
import re
import subprocess
import sys
import tempfile
import time

import requests

# Import the real logic — do not duplicate OCR or directive parsing here.
from ocr_pipeline import transcribe, cleanup
from directive_parser import extract_directives

NOTION_API_URL = "https://api.notion.com/v1/pages"
NOTION_VERSION = "2022-06-28"

# Notion property names — adjust here if the databases use different labels.
MEETING_TITLE_PROP = "Meeting"
MEETING_DATE_PROP = "Date"

FOLLOWUP_TASK_PROP = "Task"
FOLLOWUP_DUE_PROP = "Due Date"
FOLLOWUP_STATUS_PROP = "Status"
FOLLOWUP_PRIORITY_PROP = "Priority"
FOLLOWUP_SOURCE_PROP = "Source Meeting"


class NotionError(Exception):
    """Raised when the Notion API returns a non-success response.

    Carries the FULL response body text so the caller can print exactly what
    Notion complained about (bad db id, missing property, type mismatch, etc.).
    """


def _load_config():
    """Return (api_key, meetings_db, followups_db, todos_db) from the environment.

    Exits the program with a clear message naming the missing variable(s) if
    any are absent — no partial runs.
    """
    required = [
        "NOTION_API_KEY",
        "NOTION_MEETINGS_DB_ID",
        "NOTION_FOLLOWUPS_DB_ID",
        "NOTION_TODOS_DB_ID",
    ]
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        print(
            "ERROR: missing required environment variable(s): "
            + ", ".join(missing)
            + "\nSet them and re-run; refusing to proceed with a partial run.",
            file=sys.stderr,
        )
        sys.exit(1)
    return (
        os.environ["NOTION_API_KEY"],
        os.environ["NOTION_MEETINGS_DB_ID"],
        os.environ["NOTION_FOLLOWUPS_DB_ID"],
        os.environ["NOTION_TODOS_DB_ID"],
    )


def _notion_headers(api_key):
    return {
        "Authorization": f"Bearer {api_key}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def _create_page(api_key, payload):
    """POST a page to Notion, returning the parsed JSON on success.

    Raises NotionError with the full response body on any non-2xx result or a
    transport failure, so the real Notion error message is surfaced verbatim.
    """
    try:
        resp = requests.post(
            NOTION_API_URL, json=payload, headers=_notion_headers(api_key), timeout=60
        )
    except requests.exceptions.RequestException as exc:
        raise NotionError(f"could not reach Notion API: {exc}")

    if not (200 <= resp.status_code < 300):
        raise NotionError(
            f"Notion returned HTTP {resp.status_code}:\n{resp.text}"
        )

    try:
        return resp.json()
    except ValueError:
        raise NotionError(f"Notion returned non-JSON body:\n{resp.text}")


def _update_page(api_key, page_id, properties):
    """PATCH an existing page's properties, returning the parsed JSON.

    Used to re-assert a relation that Notion silently dropped on the initial
    create (a 200 that came back with the relation array empty). Raises
    NotionError with the full body on any non-2xx result or transport failure.
    """
    url = f"https://api.notion.com/v1/pages/{page_id}"
    try:
        resp = requests.patch(
            url,
            json={"properties": properties},
            headers=_notion_headers(api_key),
            timeout=60,
        )
    except requests.exceptions.RequestException as exc:
        raise NotionError(f"could not reach Notion API: {exc}")

    if not (200 <= resp.status_code < 300):
        raise NotionError(
            f"Notion returned HTTP {resp.status_code}:\n{resp.text}"
        )

    try:
        return resp.json()
    except ValueError:
        raise NotionError(f"Notion returned non-JSON body:\n{resp.text}")


def _get_page(api_key, page_id):
    """GET a page and return the parsed JSON (ground truth for its properties).

    Used by the delayed relation reconciliation: the create/patch *responses*
    can optimistically show a relation that Notion then drops asynchronously, so
    we re-fetch after a delay to see what actually persisted.
    """
    url = f"https://api.notion.com/v1/pages/{page_id}"
    try:
        resp = requests.get(url, headers=_notion_headers(api_key), timeout=60)
    except requests.exceptions.RequestException as exc:
        raise NotionError(f"could not reach Notion API: {exc}")

    if not (200 <= resp.status_code < 300):
        raise NotionError(f"Notion returned HTTP {resp.status_code}:\n{resp.text}")

    try:
        return resp.json()
    except ValueError:
        raise NotionError(f"Notion returned non-JSON body:\n{resp.text}")


# A brand-new Meeting page isn't indexed for a while, and Notion keeps dropping
# relations that point at it — even ones we just PATCHed back — until indexing
# catches up. So reconciliation must LOOP, re-asserting on each round, and stop
# only once a full pass finds every relation already present (i.e. stable). Up
# to ROUNDS*DELAY seconds of settling (early-exit as soon as it's stable).
RECONCILE_DELAY = 4
RECONCILE_ROUNDS = 2


def _reconcile_relations(api_key, records, meeting_id):
    """Ensure every follow-up's Source Meeting relation is set AND stays set.

    *records* is [(task_title, page_id)]. Loops: fetch each follow-up (ground
    truth), PATCH any that lost the relation, and stop as soon as a whole pass
    needs no repairs — meaning the relations are now stable because the Meeting
    page has indexed. Returns {page_id: "set" | "set (repaired)" | "MISSING"}.
    """
    repaired = set()
    for _ in range(RECONCILE_ROUNDS):
        time.sleep(RECONCILE_DELAY)
        missing = []
        for _task, pid in records:
            page = _get_page(api_key, pid)
            stored = {_norm_id(x) for x in _relation_target_ids(page, FOLLOWUP_SOURCE_PROP)}
            if _norm_id(meeting_id) not in stored:
                missing.append(pid)
                _update_page(
                    api_key, pid,
                    {FOLLOWUP_SOURCE_PROP: {"relation": [{"id": meeting_id}]}},
                )
                repaired.add(pid)
        if not missing:
            break  # a clean pass: every relation present -> stable, done

    # Final ground-truth pass to report what actually persisted.
    states = {}
    for _task, pid in records:
        page = _get_page(api_key, pid)
        stored = {_norm_id(x) for x in _relation_target_ids(page, FOLLOWUP_SOURCE_PROP)}
        if _norm_id(meeting_id) in stored:
            states[pid] = "set (repaired)" if pid in repaired else "set"
        else:
            states[pid] = "MISSING"
    return states


def _norm_id(page_id):
    """Normalize a Notion page id for comparison (dashless, lowercase)."""
    return (page_id or "").replace("-", "").lower()


def _relation_target_ids(page_json, prop_name):
    """Return the list of related page ids stored on *prop_name* in a page.

    Reads the relation back from what Notion actually persisted (the create or
    patch response echoes stored properties), so we can tell whether a relation
    stuck or was silently dropped. Returns [] if the property is absent/empty.
    """
    prop = page_json.get("properties", {}).get(prop_name, {})
    return [rel.get("id") for rel in prop.get("relation", []) if rel.get("id")]


def _iso_date(mmddyy):
    """Convert a directive date ('MM/DD/YY' or 'MM/DD/YYYY') to ISO YYYY-MM-DD.

    Returns None if the value is falsy or cannot be parsed — the caller then
    leaves the Notion date property empty rather than erroring.
    """
    if not mmddyy:
        return None
    parts = mmddyy.split("/")
    if len(parts) != 3:
        return None
    mm, dd, yy = parts
    try:
        month = int(mm)
        day = int(dd)
        year = int(yy)
    except ValueError:
        return None
    if len(yy) == 2:
        year += 2000  # two-digit years are this century
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None  # e.g. month 13 / day 32 — treat as no date


CALLOUT_ICON = "⚠️"  # warning/orange-style icon for urgent callouts

# A bullet line: a leading RUN of one or more dashes, then EITHER a space or a
# non-space, non-dash char. The dash count is the nesting depth: "-" level 0,
# "--" level 1, "---" level 2, "----" level 3, and so on. A bare "--"/"---"
# with nothing after it does NOT match (the trailing char requirement), so a
# dash used as a divider/symbol doesn't misfire into a bullet.
BULLET_LINE_RE = re.compile(r"^(-+)(?: |[^\s-])")

# Heading lines: "##"/"###" followed by EITHER a space or immediately by a
# non-space, non-"#" char (same tolerance as BULLET_LINE_RE). So both
# "## Title" and "##Title" match, but "####"/"## " with nothing after do not
# misfire into the wrong level. Check ### before ## (longer marker first).
HEADING3_RE = re.compile(r"^###(?: |[^\s#])")
HEADING2_RE = re.compile(r"^##(?: |[^\s#])")

# A single-"#" title line: exactly one "#" followed by a space or a non-"#",
# non-space char. The second-char rule means "## ..."/"### ..." never match
# (their second char is "#", which is neither a space nor [^\s#]). Used only to
# promote the note's title to the Meeting title property, not for body blocks.
HEADING1_RE = re.compile(r"^#(?: |[^\s#])")

# Directive tags to strip from a standalone #URGENT's original source line when
# deriving text to match against the (already tag-stripped) cleaned_text bullet.
_TAG_STRIP_RE = re.compile(r"#\s?FU\b\s*\S*|#\s?(?:TODO|PREP|REF|URGENT)\b", re.IGNORECASE)


def _rich_text(content):
    """Return a Notion rich_text array for *content*.

    Long strings are split into multiple text segments (each under Notion's
    2000-char-per-rich-text-object cap) so the whole line stays in ONE block
    rather than being fragmented across several blocks.
    """
    return [
        {"type": "text", "text": {"content": content[i : i + 1900]}}
        for i in range(0, max(len(content), 1), 1900)
    ]


def _block(block_type, content, **extra):
    """Build one Notion block of *block_type* holding *content* as rich_text."""
    payload = {"rich_text": _rich_text(content)}
    payload.update(extra)
    return {"object": "block", "type": block_type, block_type: payload}


def _norm(s):
    """Lowercase + whitespace-collapse, for tolerant substring matching."""
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _bullet_parse(stripped_line):
    """Return (level, content) for a bullet line, or None if not a bullet.

    The leading run of N dashes maps to level N-1 ("-"=0, "--"=1, "---"=2,
    "----"=3, ...). content is the text after the dash run, left-stripped.
    """
    m = BULLET_LINE_RE.match(stripped_line)
    if not m:
        return None
    dashes = m.group(1)
    return len(dashes) - 1, stripped_line[len(dashes):].lstrip()


def _bullet_content(stripped_line):
    """Return a bullet line's text (after the dash run), or None if not a bullet.

    Depth-agnostic helper used for urgent-directive matching, where only the
    text matters. See _bullet_parse for the level.
    """
    parsed = _bullet_parse(stripped_line)
    return parsed[1] if parsed is not None else None


def _heading_level(stripped_line):
    """Return the heading level (1/2/3) for a "#"/"##"/"###" line, else None.

    Markdown semantics: "#" -> heading_1, "##" -> heading_2, "###" -> heading_3
    (space optional, matching the loosened bullet tolerance). Check longest
    marker first. The title comes from the filename now, so "#" is a real
    top-level heading in the body rather than the title.
    """
    if HEADING3_RE.match(stripped_line):
        return 3
    if HEADING2_RE.match(stripped_line):
        return 2
    if HEADING1_RE.match(stripped_line):
        return 1
    return None


def _heading_text(stripped_line):
    """Strip the leading hashes (and one following space) from a heading line."""
    return stripped_line.lstrip("#").lstrip()


def _extract_title(cleaned_text):
    """Promote the first single-"#" heading line to a title.

    Returns (title, new_cleaned_text):
      - title: the stripped text of the first single-"#" line with non-empty
        text, or None if there is no such line.
      - new_cleaned_text: cleaned_text with that title line removed (so it is
        not also rendered as a body block); unchanged if no title was found.

    ## / ### lines are deliberately NOT matched (HEADING1_RE excludes them), so
    they continue to render as heading_2/heading_3 body blocks.
    """
    lines = cleaned_text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if HEADING1_RE.match(stripped):
            title = _heading_text(stripped)
            if title:  # ignore a bare "# " with no text; keep scanning
                del lines[i]
                return title, "\n".join(lines)
    return None, cleaned_text


def _urgent_needle(directive):
    """Return (needle, label) to match an urgent directive against a bullet.

    - Inline-flagged directive (#FU/#TODO/#PREP with "urgent": True): match on
      its captured "text".
    - Standalone #URGENT (type == "urgent"): match on its "source_line" — the
      ORIGINAL bullet text (tags included). We strip the leading bullet marker
      and every directive tag (#URGENT, and any others on that line) to recover
      the narrative, since cleaned_text has those removed. cleanup may have
      reflowed spacing slightly, which the whitespace-tolerant _norm absorbs.

    needle is "" when there is nothing usable to match on. label is a human
    string for the "no confident match" note.
    """
    if directive.get("urgent") is True:
        text = directive.get("text") or ""
        return _norm(text), (text or "<inline #URGENT>")

    # Standalone #URGENT.
    source = directive.get("source_line") or ""
    residual = _bullet_content(source.strip())
    if residual is None:
        residual = source.strip()  # not a recognizable bullet; use as-is
    residual = _TAG_STRIP_RE.sub(" ", residual)
    return _norm(residual), (residual.strip() or "<standalone #URGENT>")


def build_meeting_blocks(cleaned_text, directives):
    """Parse *cleaned_text* into typed Notion blocks (see module rules).

    Returns (blocks, unmatched_urgent) where unmatched_urgent is the list of
    human labels for urgent directives that could NOT be confidently matched to
    a bullet (those stay normal bullets rather than being forced into callouts).
    """
    lines = cleaned_text.splitlines()

    # 1. Pre-scan bullet lines (loosened detection) so urgent directives can be
    #    matched to them. bullet_content[line_index] = text after the marker.
    bullet_content = {}
    for idx, line in enumerate(lines):
        content = _bullet_content(line.strip())
        if content is not None:
            bullet_content[idx] = content

    # 2. Decide which bullet line indices become callouts (urgent match). Covers
    #    both inline-flagged directives and standalone #URGENT (via source_line).
    urgent_line_idx = set()
    unmatched_urgent = []
    for d in directives:
        if not (d.get("urgent") is True or d.get("type") == "urgent"):
            continue
        needle, label = _urgent_needle(d)
        hit = None
        if needle:
            for idx, content in bullet_content.items():
                if needle in _norm(content):
                    hit = idx
                    break
        if hit is None:
            unmatched_urgent.append(label)
        else:
            urgent_line_idx.add(hit)

    # 3. Emit blocks, nesting bullets by dash-depth. `stack[L]` holds the most
    #    recent bullet at level L on the current path; a heading or paragraph
    #    breaks the bullet context (resets the stack) so a following bullet
    #    starts a fresh top-level list.
    roots = []
    stack = []
    for idx, line in enumerate(lines):
        c = line.strip()
        if not c:
            continue  # skip blank lines

        hlevel = _heading_level(c)
        if hlevel in (1, 2, 3):
            roots.append(_block(f"heading_{hlevel}", _heading_text(c)))
            stack = []
            continue

        parsed = _bullet_parse(c)
        if parsed is None:
            roots.append(_block("paragraph", c))
            stack = []
            continue

        level, text = parsed
        if idx in urgent_line_idx:
            blk = _block(
                "callout", text,
                icon={"type": "emoji", "emoji": CALLOUT_ICON}, color="default",
            )
        else:
            blk = _block("bulleted_list_item", text)

        # Clamp the level if the writer skipped a depth (e.g. "-" then "---"),
        # so a child never dangles above its available parent.
        eff = min(level, len(stack))
        if eff == 0:
            roots.append(blk)
        else:
            parent = stack[eff - 1]
            parent[parent["type"]].setdefault("children", []).append(blk)
        stack = stack[:eff] + [blk]

    return roots, unmatched_urgent


# Free-plan Notion caps a single-part upload at 5 MiB and does not allow
# multipart. Boox notes with an embedded audio recording exceed this.
NOTION_UPLOAD_LIMIT = 5 * 1024 * 1024


def _slim_pdf(pdf_path):
    """Return a path to an audio-stripped, downsampled copy of the PDF via
    Ghostscript, or None if gs is missing/fails. Boox notes embed the audio
    recording in the PDF; /ebook re-distilling drops it and shrinks the file
    (e.g. 8 MiB -> 0.4 MiB) while keeping the handwriting pages, so an
    audio-heavy note still fits Notion's 5 MiB free-plan cap. Caller unlinks it.
    """
    try:
        fd, out = tempfile.mkstemp(prefix="boox_slim_", suffix=".pdf")
        os.close(fd)
        subprocess.run(
            ["gs", "-q", "-o", out, "-sDEVICE=pdfwrite",
             "-dPDFSETTINGS=/ebook", "-dPrinted=false", pdf_path],
            check=True, capture_output=True, timeout=180,
        )
        if os.path.getsize(out) > 0:
            return out
        os.unlink(out)
    except Exception:
        pass
    return None


def _upload_pdf(api_key, pdf_path):
    """Upload a PDF to Notion; return its file_upload id, or None on any problem.

    Create a file_upload object, then POST the bytes to its send URL. If the PDF
    exceeds Notion's 5 MiB free-plan cap, first try to slim it (strip embedded
    audio) and upload that. Best-effort: returns None (with a printed NOTE)
    rather than raising, so a missing attachment never fails the note. The
    Notion filename is always the ORIGINAL name, even when a slimmed copy is
    sent.
    """
    try:
        size = os.path.getsize(pdf_path)
    except OSError:
        return None

    name = os.path.basename(pdf_path)
    upload_path, tmp = pdf_path, None
    if size > NOTION_UPLOAD_LIMIT:
        tmp = _slim_pdf(pdf_path)
        if tmp and os.path.getsize(tmp) <= NOTION_UPLOAD_LIMIT:
            print(
                f"NOTE: {name} was {size / 1024 / 1024:.1f} MiB; attaching a "
                f"slimmed {os.path.getsize(tmp) / 1024 / 1024:.1f} MiB copy "
                "(embedded audio removed)."
            )
            upload_path = tmp
        else:
            print(
                f"NOTE: {name} is {size / 1024 / 1024:.1f} MiB and could not be "
                "slimmed under the 5 MiB free-plan cap; skipping PDF attachment."
            )
            if tmp:
                os.unlink(tmp)
            return None

    try:
        r = requests.post(
            "https://api.notion.com/v1/file_uploads",
            headers=_notion_headers(api_key),
            json={"mode": "single_part", "filename": name,
                  "content_type": "application/pdf"},
            timeout=60,
        )
        r.raise_for_status()
        up = r.json()
        # The send request is multipart/form-data — let requests set that header
        # (and its boundary); do NOT send the json Content-Type here.
        send_headers = {
            k: v for k, v in _notion_headers(api_key).items()
            if k.lower() != "content-type"
        }
        with open(upload_path, "rb") as fh:
            r2 = requests.post(
                up["upload_url"], headers=send_headers,
                files={"file": (name, fh, "application/pdf")}, timeout=120,
            )
        r2.raise_for_status()
        return up["id"]
    except Exception as exc:  # never fail the note over an attachment
        print(f"NOTE: PDF attachment failed for {name}: {exc}")
        return None
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def _pdf_file_block(file_upload_id, name):
    """A Notion 'file' block referencing an uploaded PDF, for the page body."""
    return {
        "object": "block",
        "type": "file",
        "file": {
            "type": "file_upload",
            "file_upload": {"id": file_upload_id},
            "caption": [{"type": "text", "text": {"content": f"📎 Original note — {name}"}}],
        },
    }


def _append_children(api_key, parent_id, children):
    """PATCH children onto a page/block; return the created blocks (with ids)."""
    url = f"https://api.notion.com/v1/blocks/{parent_id}/children"
    try:
        resp = requests.patch(
            url, json={"children": children},
            headers=_notion_headers(api_key), timeout=60,
        )
    except requests.exceptions.RequestException as exc:
        raise NotionError(f"could not reach Notion API: {exc}")
    if not (200 <= resp.status_code < 300):
        raise NotionError(f"Notion returned HTTP {resp.status_code}:\n{resp.text}")
    try:
        return resp.json().get("results", [])
    except ValueError:
        raise NotionError(f"Notion returned non-JSON body:\n{resp.text}")


def _append_tree(api_key, parent_id, blocks):
    """Append a (possibly deeply-nested) block tree under parent_id.

    Notion caps a single create/append at 3 block levels, so we write ONE level
    per call: append the blocks stripped of their children (chunked at 100),
    then recurse into each returned block id for its children. Handles any depth
    (---- and beyond) uniformly, using the append response's ids as parents.
    """
    if not blocks:
        return
    shallow, kids = [], []
    for b in blocks:
        bt = b["type"]
        shallow.append(
            {"object": "block", "type": bt,
             bt: {k: v for k, v in b[bt].items() if k != "children"}}
        )
        kids.append(b[bt].get("children"))
    created = []
    for i in range(0, len(shallow), 100):
        created.extend(_append_children(api_key, parent_id, shallow[i:i + 100]))
    for cr, child in zip(created, kids):
        if child:
            _append_tree(api_key, cr["id"], child)


def _create_meeting_page(api_key, db_id, title, today_iso, children):
    """Create the Meeting page, then append its body tree.

    The body is appended (not passed inline to create) so nested bullets of any
    depth work — a single create is limited to 3 block levels.
    """
    payload = {
        "parent": {"database_id": db_id},
        "properties": {
            MEETING_TITLE_PROP: {
                "title": [{"type": "text", "text": {"content": title}}]
            },
            MEETING_DATE_PROP: {"date": {"start": today_iso}},
        },
    }
    page = _create_page(api_key, payload)
    _append_tree(api_key, page["id"], children)
    return page


def _create_task_page(api_key, db_id, directive, meeting_page_id):
    """Build and create one task page (Work Follow-up or To-Do) from a
    directive dict, in whichever database *db_id* names.

    Returns the created page JSON (raises NotionError on failure).
    """
    task = directive.get("text") or ""
    needs_date = directive.get("needs_date", False)
    urgent = directive.get("urgent", False)
    iso_due = _iso_date(directive.get("date"))

    properties = {
        FOLLOWUP_TASK_PROP: {
            "title": [{"type": "text", "text": {"content": task}}]
        },
        FOLLOWUP_STATUS_PROP: {
            "select": {"name": "Needs Date" if needs_date else "Open"}
        },
        FOLLOWUP_PRIORITY_PROP: {
            "select": {"name": "Urgent" if urgent else "Normal"}
        },
        FOLLOWUP_SOURCE_PROP: {"relation": [{"id": meeting_page_id}]},
    }
    # Only set Due Date when we actually have a parseable date; otherwise leave
    # the property empty (do not error on a missing/unparseable date).
    if iso_due:
        properties[FOLLOWUP_DUE_PROP] = {"date": {"start": iso_due}}

    payload = {"parent": {"database_id": db_id}, "properties": properties}
    return _create_page(api_key, payload)


def _meeting_url(page_id):
    """Notion page URL using the www host, which is a verified Android App Link
    (app.notion.com / www.notion.so) so tapping the ntfy notification opens the
    Notion app rather than a browser."""
    return "https://www.notion.so/" + page_id.replace("-", "")


def run_pipeline(image_path, api_key, meetings_db, followups_db, todos_db, save_raw=False):
    """Run the full note pipeline for one file and create its Notion pages.

    OCR -> cleanup -> directive parse -> single Meeting page -> one task page
    per #FU (Work Follow-ups db) / #TODO (To-Dos db), reusing ocr_pipeline /
    directive_parser exactly (no duplicated logic). This is the shared entry
    point for BOTH the CLI (main) and the background watcher, so the flow
    lives in one place.

    Returns a result dict:
        {meeting_title, meeting_id, meeting_url, created, failed, missing}
    where created is [(task, kind, relation_state)] (kind is "followup" or
    "todo"), failed is [(task, error)] for a task page that could not be
    created at all (the Meeting still succeeded), and missing is [task] whose
    Source Meeting relation is still unset.

    Raises on HARD failure (Meeting not created) so callers can each decide how
    to surface it:
      - FileNotFoundError / RuntimeError from OCR or cleanup,
      - NotionError if the Meeting page itself cannot be created.
    """
    # Stage 1 + 2 — propagate FileNotFoundError / RuntimeError to the caller.
    raw_ocr = transcribe(image_path, save_raw=save_raw)
    cleaned = cleanup(raw_ocr)

    parsed = extract_directives(cleaned)
    cleaned_text = parsed["cleaned_text"]
    directives = parsed["directives"]

    today_iso = datetime.date.today().isoformat()
    # Title = the Boox note's filename (typed on the device, so it's accurate and
    # avoids a duplicate handwritten #title). A "#" line in the body is no longer
    # the title — it renders as a heading_1 (markdown semantics).
    title = os.path.splitext(os.path.basename(image_path))[0].strip() or f"Meeting — {today_iso}"

    body_blocks, unmatched_urgent = build_meeting_blocks(cleaned_text, directives)
    for label in unmatched_urgent:
        print(
            f"NOTE: no confident callout match for urgent item {label!r} — "
            "left as a normal bullet/narrative, not a callout."
        )

    # Attach the original PDF as a file block at the top of the body (best-effort
    # — a failed/oversized upload just omits the attachment, never fails the note).
    children = body_blocks
    if image_path.lower().endswith(".pdf"):
        file_upload_id = _upload_pdf(api_key, image_path)
        if file_upload_id:
            children = [_pdf_file_block(file_upload_id, os.path.basename(image_path))] + body_blocks

    # Meeting page — propagate NotionError (hard failure) to the caller.
    meeting = _create_meeting_page(api_key, meetings_db, title, today_iso, children)
    meeting_id = meeting["id"]

    # Route each task directive to its own database: #FU -> Follow-ups,
    # #TODO -> To-Dos.
    task_directives = [
        (d, followups_db if d.get("type") == "followup" else todos_db)
        for d in directives
        if d.get("type") in ("followup", "todo")
    ]

    # Create every task page first, remembering its page id and kind.
    records = []   # (task_title, kind, page_id)
    failed = []    # (task_title, error) — a task page that failed to create at all
    for d, db_id in task_directives:
        task_title = d.get("text") or "(no text)"
        kind = d.get("type")  # "followup" or "todo"
        try:
            page = _create_task_page(api_key, db_id, d, meeting_id)
            records.append((task_title, kind, page["id"]))
        except NotionError as exc:
            failed.append((task_title, str(exc)))

    # Loop-until-stable reconciliation of the Source Meeting relation. Verifying
    # against the create RESPONSE isn't enough: Notion optimistically echoes the
    # relation, then repeatedly drops it (even after a repair PATCH) until the
    # just-created Meeting page finishes indexing. _reconcile_relations keeps
    # re-asserting until a full pass finds them all present.
    states = {}
    if records:
        try:
            states = _reconcile_relations(
                api_key, [(t, pid) for t, _k, pid in records], meeting_id
            )
        except NotionError as exc:
            failed.append(("relation reconcile", str(exc)))

    created = []   # (task_title, kind, relation_state): set | set (repaired) | MISSING
    for task_title, kind, page_id in records:
        created.append((task_title, kind, states.get(page_id, "MISSING")))

    missing = [t for t, _k, state in created if state == "MISSING"]
    return {
        "meeting_title": title,
        "meeting_id": meeting_id,
        "meeting_url": _meeting_url(meeting_id),
        "created": created,
        "failed": failed,
        "missing": missing,
    }


def main():
    parser = argparse.ArgumentParser(
        description="OCR a note image/PDF and push it to Notion."
    )
    parser.add_argument("image", help="path to a PNG (or other image) or PDF file")
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="also write the full raw OCR string to <input-name>.raw.txt "
        "alongside the input (audit trail; off by default)",
    )
    args = parser.parse_args()
    image_path = args.image

    api_key, meetings_db, followups_db, todos_db = _load_config()

    # The full flow lives in run_pipeline (shared with the background watcher).
    try:
        result = run_pipeline(
            image_path, api_key, meetings_db, followups_db, todos_db,
            save_raw=args.save_raw,
        )
    except FileNotFoundError:
        print(f"ERROR: image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"ERROR during OCR/cleanup:\n{exc}", file=sys.stderr)
        sys.exit(1)
    except NotionError as exc:
        print(
            "ERROR: failed to create the Meeting page — aborting before "
            "creating any follow-ups.\n"
            f"{exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    created = result["created"]
    failed = result["failed"]
    missing = result["missing"]

    # --- summary -------------------------------------------------------------
    print("=" * 60)
    print("PUSH TO NOTION — SUMMARY")
    print("=" * 60)
    print(f"Meeting page created: {result['meeting_title']}")
    print(f"Meeting URL: {result['meeting_url']}")
    print()
    followup_created = [(t, s) for t, k, s in created if k == "followup"]
    todo_created = [(t, s) for t, k, s in created if k == "todo"]
    print(f"Follow-up entries created: {len(followup_created)}")
    for t, state in followup_created:
        print(f"  - {t}")
        print(f"      Source Meeting relation: {state}")
    print(f"To-Do entries created: {len(todo_created)}")
    for t, state in todo_created:
        print(f"  - {t}")
        print(f"      Source Meeting relation: {state}")

    if missing:
        print()
        print(
            f"WARNING: {len(missing)} follow-up(s) were created but the "
            "Source Meeting relation could NOT be set (Notion dropped it even "
            "after a repair PATCH):"
        )
        for t in missing:
            print(f"  - {t}")

    if failed:
        print()
        print(f"Follow-up operations FAILED: {len(failed)}")
        for t, err in failed:
            print(f"  - {t}")
            # Show the full Notion error so the mismatch is diagnosable.
            for line in err.splitlines():
                print(f"      {line}")

    # Non-zero exit if anything failed to create OR any relation is still
    # missing, so a partial run is detectable by callers/scripts.
    if failed or missing:
        sys.exit(2)


if __name__ == "__main__":
    main()
