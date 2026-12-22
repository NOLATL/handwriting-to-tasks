#!/usr/bin/env python3
"""directive_parser.py — extract structured directives from cleaned OCR text.

Standalone, testable unit. Not wired into ocr_pipeline.py and no Notion here.

Directive grammar (case-insensitive; tolerant of zero or one space between the
"#" and the tag name, since OCR sometimes splits them — "#FU" and "# FU" both
match):

    #FU <MM/DD/YY> <text>   -> type "followup"   (has a due date + text;
                                                   YYYY-MM-DD also accepted)
    #TODO [<MM/DD/YY>] <text> [<MM/DD/YY>]  -> type "todo"
                                                  (optional due date, first or
                                                   last, same shapes as #FU;
                                                   no date -> no date, not
                                                   flagged "needs date")
    #PREP <name/company>    -> type "prep"        (meeting-prep flag + text)
    #REF                    -> type "reference"   (no trailing text expected)
    #URGENT                 -> type "urgent"      (priority flag; standalone or
                                                   right after another directive)

A directive's free-text field runs from the end of its fixed part (the tag,
plus the date for #FU) up to the start of the NEXT directive tag, or the end of
the string. #REF and #URGENT are flags — they capture no free text of their
own, so any prose after them (e.g. "send pricing" in
"#FU 08/25/26 #URGENT send pricing") stays as narrative in cleaned_text.
"""

import datetime
import re
import sys

# Boundary directives — each one opens a new free-text region. #URGENT is
# deliberately NOT here: it is an inline flag, not a text boundary.
# "#" + optional single whitespace + tag name + word boundary.
BOUNDARY_RE = re.compile(r"#\s?(FU|TODO|PREP|REF)\b", re.IGNORECASE)

# #URGENT — an inline priority flag. Found within another directive's captured
# text it flags that directive; found on its own it is a standalone global flag.
URGENT_RE = re.compile(r"#\s?URGENT\b", re.IGNORECASE)

# The start of a new bullet line ("-" as the first non-space char of a line).
# A directive's text region ends here, so a directive on a later bullet is not
# swept into an earlier one's span.
BULLET_RE = re.compile(r"\n[ \t]*-")

# The date after #FU is handled as ONE atomic whitespace-delimited token (see
# _parse_leading_date). These match valid date shapes ANCHORED at the token's start;
# whatever the token contains beyond a match is discarded with the token, never
# left as leftover text.
#
# Digit groups must match a valid shape EXACTLY — month/day are 1-2 digits, year
# is 2 or 4 digits. The lookaheads reject digit-count anomalies rather than
# extracting a false-confidence partial: `(?!\d)` forbids an over-long trailing
# group (e.g. the "128" in "08/128/26"), and `(?!/\d)` on the MM/DD form forbids
# a following slash-plus-digits (a malformed third group, e.g. a 3-digit year).
# A valid MM/DD followed by NON-digit junk (e.g. "08/25/as") still parses — that
# junk is discarded with the token.
FIRST_TOKEN_RE = re.compile(r"(\s*)(\S+)")           # leading ws + first token
DATE_ATTEMPT_RE = re.compile(r"\d{1,2}/|\d{4}-")     # token looks date-ish
DATE_MDY_RE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?!\d)")  # MM/DD/YY(YY)
DATE_MD_RE = re.compile(r"(\d{1,2})/(\d{1,2})(?!\d)(?!/\d)")          # MM/DD (year assumed)
DATE_ISO_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")          # YYYY-MM-DD

TYPE_NAMES = {
    "FU": "followup",
    "TODO": "todo",
    "PREP": "prep",
    "REF": "reference",
    "URGENT": "urgent",
}

# A #TODO's due date is as often written at the END of the line ("Jan Kickoff
# timing 2026-12-22") as right after the tag, unlike #FU which always leads
# with it. This matches a trailing date token, with an optional lead-in word
# that is dropped with it ("... by 12/22"), so it can be pulled out of the
# text instead of left in the task title.
TODO_TRAILING_DATE_RE = re.compile(
    r"(?:^|\s+)(?:(?:due(?:\s+(?:by|on))?|by|on)[:\s]\s*|[-–—:]\s*)?"
    r"\(?(?P<date>\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}(?:/(?:\d{4}|\d{2}))?)\)?[.,;]?\s*$",
    re.IGNORECASE,
)


def _valid_date_token(token):
    """Return *token* as MM/DD/YY(YY) if it is a real calendar date, else None.

    A bare "1/1" is shorthand for a one-on-one meeting in these notes (see
    ocr_pipeline.TRANSCRIBE_PROMPT), so it is never read as January 1st.
    """
    if token == "1/1":
        return None
    date, needs_date, text_start = _parse_leading_date(token, required=True)
    # Only accept it if the WHOLE token was consumed as the date (no leftover
    # junk) — a partial/garbled match here should fall through as plain text.
    if needs_date or date is None or text_start != len(token):
        return None
    # _parse_leading_date only checks digit-count shape, not calendar range
    # (e.g. "13/45/26" matches MM/DD/YY shape) — reject anything that isn't a
    # real date.
    mm, dd, yy = (int(p) for p in date.split("/"))
    try:
        datetime.date(yy + 2000 if yy < 100 else yy, mm, dd)
    except ValueError:
        return None
    return date


def _split_trailing_todo_date(field):
    """Pull a trailing due date out of a #TODO's text field, if any.

    Returns (date, text). Only strips the date when doing so leaves some text
    behind — a to-do that is only a date keeps it as its text so the task
    still has a name.
    """
    m = TODO_TRAILING_DATE_RE.search(field)
    if not m:
        return None, field
    date = _valid_date_token(m.group("date"))
    if not date:
        return None, field
    rest = field[: m.start()].rstrip(" \t–—-:,;")
    if not rest:
        return None, field
    return date, rest


def _parse_leading_date(body, required):
    """Parse the date immediately following a #FU/#TODO tag from its *body*.

    The date is treated as ONE atomic whitespace-delimited token — everything
    from the first non-space char up to the next space. Whatever valid MM/DD or
    MM/DD/YY digit groups exist at the token's start are extracted; the ENTIRE
    token is then discarded regardless of any garbled remainder, so nothing
    (e.g. "/as", the trailing "8/26" of "08/128/26") bleeds into the text.

    *required* controls what happens when there is no date-looking token at
    all (empty body, or a plain word like "test"): True (#FU — a date is
    always expected) reports needs_date=True so the caller flags it; False
    (#TODO — a date is optional) reports needs_date=False and simply leaves
    the word as text. A token that DOES look like a date attempt but fails to
    parse (garbled) is always flagged needs_date=True either way, since the
    writer clearly tried to give a date.

    Returns (date, needs_date, text_start):
      - date: completed MM/DD/YY string, or None if no valid date was found.
      - needs_date: see above.
      - text_start: index into *body* where the free-text field begins. For a
        date-attempt token that's just past the token; for a plain word (not a
        date attempt, e.g. "test") it's 0 so the word stays as text.
    """
    m = FIRST_TOKEN_RE.match(body)
    if not m:
        return None, required, 0  # empty body — nothing to consume, no date

    token = m.group(2)
    token_end = m.end()  # index in body just past the token

    # A plain word (no leading "<digits>/") is not a date attempt: leave it as
    # text rather than swallowing it.
    if not DATE_ATTEMPT_RE.match(token):
        return None, required, 0

    # It IS a date attempt — the whole token is consumed no matter what parses.
    iso = DATE_ISO_RE.match(token)
    if iso:
        # Returned in the same MM/DD/YYYY shape as the other forms, so callers
        # (push_to_notion._iso_date) need no change.
        return f"{iso.group(2)}/{iso.group(3)}/{iso.group(1)}", False, token_end
    mdy = DATE_MDY_RE.match(token)
    if mdy:
        return f"{mdy.group(1)}/{mdy.group(2)}/{mdy.group(3)}", False, token_end
    md = DATE_MD_RE.match(token)
    if md:
        yy = f"{datetime.date.today().year % 100:02d}"
        return f"{md.group(1)}/{md.group(2)}/{yy}", False, token_end
    # Looks date-ish but nothing valid could be pulled out — still consume it.
    return None, True, token_end


def _extract_text_field(text, region_start, region_end, urgents, consumed):
    """Return (text_field, urgent_flag) for a directive's body region.

    Any #URGENT inside [region_start, region_end) is stripped out (its start is
    recorded in *consumed* so it isn't later treated as standalone) and flips
    the flag; the remaining text is whitespace-cleaned.
    """
    region = text[region_start:region_end]
    flagged = False
    kept = []
    last = region_start
    for u in urgents:
        if region_start <= u.start() < region_end:
            flagged = True
            consumed.add(u.start())
            kept.append(text[last:u.start()])
            last = u.end()
    kept.append(text[last:region_end])
    field = "".join(kept) if flagged else region
    field = re.sub(r"[ \t]{2,}", " ", field).strip()
    return field, flagged


def extract_directives(text: str) -> dict:
    """Parse directives out of *text*.

    Returns a dict with:
      - "directives": list of dicts, one per matched tag, in source order. Each
        has "type", "raw_match", and captured fields: "date"/"text" for #FU,
        "text" for #TODO/#PREP, plus "urgent" (bool) on #FU/#TODO/#PREP when an
        inline #URGENT flag was folded into it.
      - "urgent": bool — whether #URGENT appeared anywhere (inline or standalone).
      - "cleaned_text": the original text with every matched tag removed (and
        the #FU date), leaving the surrounding prose intact.

    #URGENT does not terminate a #FU/#TODO/#PREP text region. Found within one,
    it is stripped out, sets "urgent": True on that directive, and the rest of
    the span becomes the directive's "text". A #URGENT that falls in no such
    region is a standalone directive and only sets the global flag.
    """
    boundaries = list(BOUNDARY_RE.finditer(text))
    urgents = list(URGENT_RE.finditer(text))
    urgent_any = bool(urgents)

    # (start_pos, entry) so the final list stays in source order regardless of
    # whether an entry came from a boundary tag or a standalone #URGENT.
    collected = []
    removal_spans = []  # (start, end) slices to drop from cleaned_text
    consumed_urgents = set()  # start positions absorbed by a directive's text

    for i, m in enumerate(boundaries):
        tag = m.group(1).upper()
        dtype = TYPE_NAMES[tag]
        tag_start, tag_end = m.start(), m.end()

        # Body region ends at whichever comes first after this tag: the next
        # directive tag, the start of a new bullet line, or end of string.
        seg_end = boundaries[i + 1].start() if i + 1 < len(boundaries) else len(text)
        bullet = BULLET_RE.search(text, tag_end)
        if bullet:
            seg_end = min(seg_end, bullet.start())
        body = text[tag_end:seg_end]

        if tag in ("FU", "TODO"):
            # #FU always expects a date (required=True); #TODO's is optional
            # (required=False) — see _parse_leading_date's *required* docs.
            entry = {"type": dtype}
            date, needs_date, text_start = _parse_leading_date(
                body, required=(tag == "FU")
            )
            entry["date"] = date
            entry["needs_date"] = needs_date
            # The date token (if any) is fully consumed from cleaned_text/text.
            text_abs_start = tag_end + text_start
            removal_spans.append((tag_start, tag_end + text_start))
            field, flagged = _extract_text_field(
                text, text_abs_start, seg_end, urgents, consumed_urgents
            )
            if tag == "TODO" and entry["date"] is None and not entry["needs_date"]:
                trailing_date, field = _split_trailing_todo_date(field)
                if trailing_date:
                    entry["date"] = trailing_date
            entry["text"] = field
            entry["urgent"] = flagged
            entry["raw_match"] = text[tag_start:seg_end].strip()
            collected.append((tag_start, entry))

        elif tag == "PREP":
            field, flagged = _extract_text_field(
                text, tag_end, seg_end, urgents, consumed_urgents
            )
            removal_spans.append((tag_start, tag_end))
            collected.append(
                (
                    tag_start,
                    {
                        "type": dtype,
                        "text": field,
                        "urgent": flagged,
                        "raw_match": text[tag_start:seg_end].strip(),
                    },
                )
            )

        elif tag == "REF":
            # Unaffected by the #URGENT change: captures no text, no flag.
            removal_spans.append((tag_start, tag_end))
            collected.append(
                (tag_start, {"type": dtype, "raw_match": text[tag_start:tag_end]})
            )

    # Any #URGENT not absorbed by a directive's text is a standalone flag.
    for u in urgents:
        removal_spans.append((u.start(), u.end()))  # every #URGENT leaves cleaned_text
        if u.start() not in consumed_urgents:
            # Capture the ORIGINAL full line this #URGENT sits on (tags still
            # present, before cleaned_text strips them) so a downstream renderer
            # can match it back to the corresponding bullet. This is what lets a
            # standalone #URGENT be rendered as a callout on its own bullet.
            line_start = text.rfind("\n", 0, u.start()) + 1
            nl = text.find("\n", u.start())
            line_end = nl if nl != -1 else len(text)
            source_line = text[line_start:line_end]
            collected.append(
                (
                    u.start(),
                    {
                        "type": TYPE_NAMES["URGENT"],
                        "raw_match": text[u.start():u.end()],
                        "source_line": source_line,
                    },
                )
            )

    collected.sort(key=lambda pair: pair[0])
    directives = [entry for _, entry in collected]
    urgent = urgent_any

    # Build cleaned_text by dropping the removal spans, then tidy whitespace.
    pieces = []
    last = 0
    for start, end in sorted(removal_spans):
        pieces.append(text[last:start])
        last = end
    pieces.append(text[last:])
    cleaned = "".join(pieces)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +\n", "\n", cleaned)
    cleaned = cleaned.strip()

    return {"directives": directives, "urgent": urgent, "cleaned_text": cleaned}


def _pretty(result: dict) -> str:
    lines = []
    lines.append(f"urgent flag : {result['urgent']}")
    lines.append(f"directives  : {len(result['directives'])} found")
    for i, d in enumerate(result["directives"], 1):
        lines.append(f"  [{i}] type      = {d['type']}")
        lines.append(f"      raw_match = {d['raw_match']!r}")
        if "date" in d:
            lines.append(f"      date      = {d['date']!r}")
        if "needs_date" in d:
            lines.append(f"      needs_date = {d['needs_date']!r}")
        if "text" in d:
            lines.append(f"      text      = {d['text']!r}")
        if "urgent" in d:
            lines.append(f"      urgent    = {d['urgent']!r}")
    lines.append("")
    lines.append("cleaned_text:")
    lines.append(f"  {result['cleaned_text']!r}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(_pretty(extract_directives(sys.argv[1])))
        sys.exit(0)

    # No argument: run the full demo suite. Each entry is (label, text).
    demo_cases = [
        (
            # Every directive type, both spaced and un-spaced tags
            # ("#"/"# " tolerance), an inline #URGENT folded into a #FU's
            # text, and a bullet boundary keeping a later directive separate.
            "MIXED — all types, inline urgent, bullet boundary",
            "#FU 08/25/26 #URGENT send pricing sheet. "
            "# TODO update the CRM. #PREP Acme Corp #REF #URGENT\n"
            "- #PREP Acme Corp\n"
            "- #URGENT check on invoice status",
        ),
        (
            "CASE 1 — plain note, no directives at all",
            "- Talked about Q3 budget with the team\n"
            "- Discussed timeline for the rollout\n"
            "- Everyone agreed to reconvene next week",
        ),
        (
            "CASE 2 — #REF exercised, must not swallow following bullets",
            "- #REF Reference notes on the vendor contract terms\n"
            "- Net 30 payment terms\n"
            "- Auto-renews annually",
        ),
        (
            "CASE 3 — two separate #FU tags in one note",
            "- #FU 08/25/26 send pricing sheet to Chance\n"
            "- #FU 08/28/26 schedule follow-up call with Jason",
        ),
        (
            "CASE 4 — malformed/incomplete #FU (missing date)",
            "- #FU send pricing sheet, forgot to add a date",
        ),
        (
            "CASE 4b — #FU with MM/DD, no year (auto-fill current year)",
            "#FU 08/25 test case",
        ),
        (
            "CASE 4c — #FU with garbage year fragment (OCR '26' -> 'as')",
            "#FU 08/25/as #URGENT send pricing sheet to Chance.",
        ),
        (
            "CASE 4e — #FU with an ISO date (YYYY-MM-DD)",
            "- #FU 2026-12-01 #URGENT book flights ATL to Lisbon",
        ),
        (
            "CASE 4f — #FU with a garbled ISO date (bad month digits)",
            "- #FU 2026-123-01 book flights",
        ),
        (
            "CASE 4d — #FU with extra digit in date token (garbled)",
            "#FU 08/128/26 test",
        ),
        (
            "CASE 5 — long natural bullet, multiple sentences, no directive",
            "- Talked about the Q3 roadmap. Also mentioned the new hire "
            "starting in September.",
        ),
    ]

    for label, text in demo_cases:
        print("=" * 68)
        print(label)
        print("=" * 68)
        print(f"input: {text!r}\n")
        print(_pretty(extract_directives(text)))
        print()
