#!/usr/bin/env python3
"""ocr_pipeline.py — test harness for the Boox handwriting-to-text pipeline.

Stage 0: if the input is a PDF, convert it to PNG first (via pdftoppm from
         poppler-utils). Single-page PDFs convert transparently; multi-page
         PDFs convert one PNG per page, OCR each separately, and concatenate
         the results (one newline between pages) into one raw_ocr string.
Stage 1: send a PNG to a local Ollama vision model (qwen3-vl) for a literal
         transcription.
Stage 2: send that transcription to a local Ollama text model (qwen3) to
         reflow line-wrapped OCR output into clean prose.

Usage:
    python ocr_pipeline.py path/to/file.png    # PNG (or other image) as before
    python ocr_pipeline.py path/to/file.pdf    # single-page PDF, auto-converted
    python ocr_pipeline.py path/to/file --raw  # also dump the untouched
                                               # vision-model response
"""

import argparse
import base64
import os
import re
import subprocess
import sys

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "qwen3-vl"
TEXT_MODEL = "qwen3:30b-a3b"

# User-maintained list of recurring people/companies/terms. The cleanup stage
# injects it so it can snap clear OCR misspellings to the exact spelling
# (e.g. "Akme" -> "Acme"). Override the path with $BOOX_LEXICON.
LEXICON_PATH = os.environ.get("BOOX_LEXICON", os.path.expanduser("~/boox-ops/names_lexicon.txt"))


def _load_lexicon_raw():
    """Raw lexicon entries (skipping blanks and # comments), or []."""
    try:
        with open(LEXICON_PATH, encoding="utf-8") as fh:
            return [
                s for s in (line.strip() for line in fh)
                if s and not s.startswith("#")
            ]
    except OSError:
        return []


def _parse_entry(entry):
    """Parse one lexicon line into (canonical, is_priority, [aliases]).

    Format: "[*]Correct [| misread1, misread2]".
      - A leading "*" flags the name as PRIORITY (primed into the OCR model).
      - "| ..." lists deterministic misread aliases (must be non-words).
    """
    is_priority = entry.startswith("*")
    body = entry[1:].strip() if is_priority else entry
    if "|" in body:
        correct, variants = body.split("|", 1)
        aliases = [v.strip() for v in variants.split(",") if v.strip()]
    else:
        correct, aliases = body, []
    return correct.strip(), is_priority, aliases


def _load_lexicon():
    """All canonical known names (for the cleanup prompt)."""
    return [_parse_entry(e)[0] for e in _load_lexicon_raw()]


def _load_aliases():
    """{misread_lower: correct} across all entries with '| aliases'."""
    out = {}
    for e in _load_lexicon_raw():
        correct, _, aliases = _parse_entry(e)
        for a in aliases:
            out[a.lower()] = correct
    return out


def _priority_names():
    """Canonical names flagged '*' or carrying aliases — the must-get-right set
    primed into the OCR model so it reads them correctly at the source."""
    names = []
    for e in _load_lexicon_raw():
        correct, is_priority, aliases = _parse_entry(e)
        if is_priority or aliases:
            names.append(correct)
    return sorted(set(names))


def _apply_aliases(text):
    """Deterministically replace known OCR misreads with the correct name
    (whole-word, case-insensitive) — guarantees flagged names come out right
    even if the model missed them. Only NON-word misreads are listed (see the
    lexicon file), so this cannot clobber legitimate English."""
    aliases = _load_aliases()
    if not aliases:
        return text
    keys = sorted(aliases, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b",
                     re.IGNORECASE)
    return pat.sub(lambda m: aliases[m.group(0).lower()], text)

# OCR sometimes splits a written "##" into "# #" and "--" into "- -". Rejoin
# them at the start of a line only, so a heading or sub-bullet keeps its level.
_SPLIT_HASHES_RE = re.compile(r"(?m)^([ \t]*)#[ \t]+#(?:[ \t]+#)?(?=[ \t])")
_SPLIT_DASHES_RE = re.compile(r"(?m)^([ \t]*)-[ \t]+-(?:[ \t]+-)?(?=[ \t])")


def _join_markers(text):
    """Rejoin heading hashes and bullet dashes that OCR split with spaces."""
    def join(m):
        return m.group(1) + re.sub(r"[ \t]", "", m.group(0)[len(m.group(1)):])
    return _SPLIT_DASHES_RE.sub(join, _SPLIT_HASHES_RE.sub(join, text))


TRANSCRIBE_PROMPT = (
    "Transcribe exactly what is written in this image. Do not correct, "
    "interpret, edit, or paraphrase anything. If any word is illegible, "
    "write [illegible] rather than guessing.\n"
    "- Preserve symbols and shorthand EXACTLY as written: ampersands (&), "
    "slashes (/), and forms like 'b/c', 'A/P', 'FP&A', 'w/'. Never convert "
    "'&' into '+', 'd', or 'and'.\n"
    "- '1/1' means a one-on-one meeting; transcribe it literally as '1/1', "
    "never as letters like 'Vi', 'V', or 'VI'.\n"
    "- IGNORE any embedded audio-recording widget or its label (e.g. a "
    "'Recording1' chip, a timestamp like '00:20:46', or a size like "
    "'4.75MB') — it is a device UI element, not part of the handwritten note.\n"
    "- Notes use plain-text markers. Copy each one exactly as written:\n"
    "  * Dashes at the start of a line: write the exact number of dashes ('-', "
    "'--', '---'). Two dashes means a sub-bullet, so never merge '--' into '-'.\n"
    "  * Heading hashes: write '##' or '###' with no space between the hashes.\n"
    "  * Tags start with '#': #FU, #TODO, #PREP, #REF, #URGENT.\n"
    "  * A date written with #FU or #TODO is digits, either MM/DD/YY (such as "
    "12/01/26) or YYYY-MM-DD (such as 2026-12-01). Read it as digits: a vertical "
    "stroke is 1, never the letter l, I or i; a round shape is 0, never o or O."
)

CLEANUP_PROMPT = (
    "You will receive raw OCR output from a handwritten note. Some line "
    "breaks are artifacts of the physical page width, not intentional — "
    "the writer's paper only fits a few words per line. Others are "
    "genuine bullet points, marked by a line starting with a dash (-).\n"
    "\n"
    "Your job:\n"
    "1. Treat every line that starts with one or more dashes (\"-\", \"--\", "
    "\"---\", \"----\") as the beginning of a NEW, separate bullet. Never merge "
    "it into the previous line or bullet, even if it looks short. The NUMBER of "
    "leading dashes is the bullet's nesting depth: 1 dash = top level, 2 = "
    "sub-bullet, 3 = sub-sub-bullet, 4 = one deeper, and so on.\n"
    "2. Within a single bullet, reflow/join any wrapped continuation "
    "lines that do NOT start with \"-\" into that bullet's own text — "
    "these are just page-width wraps of the same thought.\n"
    "3. Preserve a paragraph break only where there's a genuine blank "
    "line in the source and no bullet is involved.\n"
    "4. CRITICAL: output each bullet with its EXACT number of leading dashes "
    "followed by a single space, one bullet per line (\"- top level\", "
    "\"-- sub-bullet\", \"--- sub-sub-bullet\"). Never add, remove, or "
    "normalize the dash count — it encodes the hierarchy and must be preserved "
    "exactly as written.\n"
    "5. Fix obvious spelling and grammar errors from handwriting or "
    "transcription — but do not change wording, meaning, tone, or "
    "add/remove content.\n"
    "6. CRITICAL: if the text contains any of these exact tags, copy them "
    "through completely unchanged: #FU, #TODO, #PREP, #REF, #URGENT — "
    "do not reword or reformat anything inside or immediately "
    "following these tags.\n"
    "7. CRITICAL: preserve markdown heading markers EXACTLY. A line "
    "starting with \"#\", \"##\", or \"###\" must keep the SAME number of "
    "\"#\" characters in your output — never add or remove a \"#\", and "
    "never \"correct\" a single, doubled, or tripled hash as if it were a "
    "typo. Keep the heading's text on the same line, right after the "
    "marker.\n"
    "8. Do not summarize, expand, or add anything not in the original.\n"
    "9. Output ONLY the cleaned text. No preamble, no explanation."
)


def call_ollama(payload):
    """POST to Ollama's /api/generate and return the parsed JSON.

    Raises RuntimeError with the actual server response text on any failure,
    so the caller can surface a real error instead of a generic traceback.
    """
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"could not reach Ollama at {OLLAMA_URL}: {exc}")

    if resp.status_code != 200:
        raise RuntimeError(
            f"Ollama returned HTTP {resp.status_code}:\n{resp.text}"
        )

    try:
        return resp.json()
    except ValueError:
        raise RuntimeError(f"Ollama returned non-JSON body:\n{resp.text}")


def strip_thinking(raw):
    """Remove qwen3-vl's reasoning/thinking preamble from a response string.

    Handles the common shapes:
      1. Explicit <think>...</think> blocks (qwen's native format).
      2. A "...done thinking." style marker — everything up to and including
         the last such marker is discarded.
    If neither is found the text is returned as-is (already clean, or an
    unrecognized marker — run with --raw to inspect and adjust this function).
    """
    text = raw

    # 1. <think>...</think> block(s).
    if "<think>" in text.lower():
        text = re.sub(r"(?is)<think>.*?</think>", "", text)
        # An unterminated block: strip from the opening tag to end-of-text.
        text = re.sub(r"(?is)<think>.*$", "", text)

    # 2. A "done thinking" marker anywhere in the text — keep what follows the
    #    last occurrence. Tolerant of surrounding punctuation/whitespace/ellipsis.
    marker = re.compile(r"(?is).*done\s+thinking[.!:…]*")
    m = marker.match(text)
    if m:
        text = text[m.end():]

    return text.strip()


def _pdf_page_count(pdf_path):
    """Return the number of pages in *pdf_path* using pdfinfo (poppler-utils).

    Raises RuntimeError with the real tool output on any failure so the caller
    can surface exactly what went wrong instead of a generic traceback.
    """
    try:
        result = subprocess.run(
            ["pdfinfo", pdf_path],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "pdfinfo not found — install poppler-utils (apt install poppler-utils)."
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"pdfinfo failed on {pdf_path}:\n{exc.stderr or exc.stdout}"
        )

    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                break
    raise RuntimeError(
        f"could not determine page count from pdfinfo output:\n{result.stdout}"
    )


def _run_pdftoppm(args, pdf_path):
    """Run pdftoppm with *args*, surfacing real errors as RuntimeError."""
    try:
        subprocess.run(
            ["pdftoppm", *args],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "pdftoppm not found — install poppler-utils (apt install poppler-utils)."
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"pdftoppm failed on {pdf_path}:\n{exc.stderr or exc.stdout}"
        )


def pdf_to_pngs(pdf_path):
    """Convert a PDF to one PNG per page; return the page PNG paths in order.

    PNGs are written alongside the original PDF so they persist for reuse/
    inspection rather than being invisible intermediates:
      - Single-page PDF -> "<name>.png" (via -singlefile; unchanged behavior).
      - Multi-page PDF  -> "<name>-1.png", "<name>-2.png", ... (no -singlefile).

    Returns a list of length == page count. Raises RuntimeError if the produced
    page files can't be found or don't match the expected count.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    pages = _pdf_page_count(pdf_path)
    prefix = os.path.splitext(pdf_path)[0]

    if pages == 1:
        # -singlefile omits the page suffix and writes "<prefix>.png" — this is
        # exactly the previous single-page behavior, deliberately untouched.
        png_path = prefix + ".png"
        _run_pdftoppm(["-png", "-singlefile", pdf_path, prefix], pdf_path)
        if not os.path.exists(png_path):
            raise RuntimeError(
                f"pdftoppm reported success but {png_path} was not created."
            )
        return [png_path]

    # Multi-page: one pdftoppm call (no -singlefile) writes "<prefix>-<n>.png".
    # pdftoppm zero-pads <n> to the page-count width, so discover the outputs by
    # pattern and order them by the actual integer page number (padding-proof).
    _run_pdftoppm(["-png", pdf_path, prefix], pdf_path)

    directory = os.path.dirname(prefix) or "."
    base = os.path.basename(prefix)
    pat = re.compile(re.escape(base) + r"-(\d+)\.png$")
    found = []
    for name in os.listdir(directory):
        m = pat.match(name)
        if m:
            found.append((int(m.group(1)), os.path.join(directory, name)))
    found.sort(key=lambda t: t[0])
    paths = [p for _, p in found]

    if len(paths) != pages:
        raise RuntimeError(
            f"expected {pages} page PNG(s) from {pdf_path} but found "
            f"{len(paths)}: {paths}"
        )
    return paths


def resolve_input(path):
    """Return the LIST of image paths to OCR (one per page).

    - Non-PDF (PNG/JPG/etc.): returns [path] unchanged — image inputs behave
      exactly as before.
    - PDF: converts to one PNG per page and returns them in page order. A
      single-page PDF returns a one-element list (unchanged single-page path);
      a multi-page PDF returns one element per page.
    """
    if os.path.splitext(path)[1].lower() == ".pdf":
        return pdf_to_pngs(path)
    return [path]


def _ocr_image(image_path):
    """Stage 1 for one image: base64 -> Ollama vision call -> raw response str."""
    with open(image_path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")

    prompt = TRANSCRIBE_PROMPT
    priority = _priority_names()
    if priority:
        prompt += (
            "\n- IMPORTANT names that appear often in these notes — when a word "
            "is ambiguous, prefer these exact spellings: " + ", ".join(priority) + "."
        )
    payload = {
        "model": VISION_MODEL,
        "prompt": prompt,
        "images": [b64],
        "stream": False,
        # A SMALL temperature (not 0): greedy decoding (temp 0) sends qwen3-vl
        # into a runaway repetition loop on some pages — it never emits the
        # transcription and burns the entire 32k context (~16 min → 600s
        # timeout). 0.4 breaks the loop with no measurable accuracy loss.
        # num_predict bounds the worst case (~175s) even if a page still loops.
        "options": {"temperature": 0.4, "num_predict": 6000},
    }
    data = call_ollama(payload)
    return data.get("response", "")


def transcribe(image_path, show_raw=False, save_raw=False):
    # Stage 0 lives here so EVERY caller (the CLI, push_to_notion.py, any future
    # importer) gets PDF support automatically. resolve_input returns one image
    # path per page: a single element for images/single-page PDFs, or one per
    # page for a multi-page PDF. Each page is OCR'd separately (Ollama's vision
    # endpoint takes one image at a time) and the results are concatenated in
    # page order, separated by a single newline, into one raw_ocr string.
    #
    # save_raw (default OFF): after the full string is assembled, also write it
    # to "<original-name>.raw.txt" alongside the input as an audit trail.
    image_paths = resolve_input(image_path)
    multi = len(image_paths) > 1

    if multi:
        print(
            f"NOTE: multi-page PDF — running Stage 1 OCR on {len(image_paths)} "
            "pages separately and concatenating them in page order."
        )

    page_texts = []
    for i, path in enumerate(image_paths, 1):
        raw_response = _ocr_image(path)

        if show_raw:
            print("=" * 60)
            label = "RAW VISION-MODEL RESPONSE (untouched)"
            if multi:
                label += f" — page {i}/{len(image_paths)}"
            print(label + ":")
            print("=" * 60)
            print(raw_response)
            print()

        page_texts.append(strip_thinking(raw_response))

    # Single-page/image: join of one element is that element verbatim — behavior
    # is identical to before. Multi-page: join pages with a SINGLE newline, so
    # the page seam looks like an ordinary page-width line wrap rather than a
    # forced paragraph break — cleanup's existing reflow then rejoins a thought
    # that was split across the boundary, with no page-specific logic added.
    raw_ocr = "\n".join(page_texts)

    if save_raw:
        # Name from the ORIGINAL input, alongside it: "Infinite-1.pdf" ->
        # "Infinite-1.raw.txt" (works the same for a .png input).
        raw_path = os.path.splitext(image_path)[0] + ".raw.txt"
        with open(raw_path, "w", encoding="utf-8") as fh:
            fh.write(raw_ocr)
        print(f"NOTE: wrote raw OCR audit trail to {raw_path}")

    return raw_ocr


def cleanup(ocr_text):
    prompt = CLEANUP_PROMPT
    lexicon = _load_lexicon()
    if lexicon:
        prompt += (
            "\n\nKNOWN NAMES — the following people, companies, and terms recur "
            "in these notes. If a word is clearly an OCR misspelling of one of "
            "them, correct it to the EXACT spelling shown (for example "
            "'Akme' -> 'Acme', 'Jonsen' -> 'Jensen'). Do NOT change words "
            "that are not clearly one of these. Known: " + ", ".join(lexicon) + "."
        )
    payload = {
        "model": TEXT_MODEL,
        "prompt": f"{prompt}\n\n---\n\n{ocr_text}",
        "stream": False,
        "options": {"temperature": 0.2},  # low but non-zero to avoid greedy loops
    }
    data = call_ollama(payload)
    # The text model may also emit a thinking preamble; strip it the same way.
    # Then deterministically fix any known misreads the model still let through.
    return _join_markers(_apply_aliases(strip_thinking(data.get("response", ""))))


def main():
    parser = argparse.ArgumentParser(
        description="Boox handwriting-to-text OCR pipeline test harness."
    )
    parser.add_argument("image", help="path to a PNG (or other image) or PDF file")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="also print the untouched vision-model response (for tuning the "
        "thinking-marker parser)",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="also write the full raw OCR string to <input-name>.raw.txt "
        "alongside the input (audit trail; off by default)",
    )
    args = parser.parse_args()

    # transcribe() now handles PDF->PNG (and the multi-page stop) internally,
    # so callers just pass the path straight in — PNG or PDF alike.
    try:
        raw_ocr = transcribe(args.image, show_raw=args.raw, save_raw=args.save_raw)
    except FileNotFoundError:
        print(f"ERROR: input file not found: {args.image}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"ERROR during input preparation or transcription:\n{exc}", file=sys.stderr)
        sys.exit(1)

    try:
        cleaned = cleanup(raw_ocr)
    except RuntimeError as exc:
        print(f"ERROR during cleanup call:\n{exc}", file=sys.stderr)
        # Still show what we got from stage 1 so the run isn't wasted.
        print("\n" + "=" * 60)
        print("RAW OCR OUTPUT:")
        print("=" * 60)
        print(raw_ocr)
        sys.exit(1)

    print("=" * 60)
    print("RAW OCR OUTPUT:")
    print("=" * 60)
    print(raw_ocr)
    print()
    print("=" * 60)
    print("CLEANED OUTPUT:")
    print("=" * 60)
    print(cleaned)


if __name__ == "__main__":
    main()
