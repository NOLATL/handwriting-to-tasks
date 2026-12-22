# Handwriting to Tasks

Handwritten notes on an e-ink tablet become structured Notion pages and to-dos within minutes, read by local AI models.
Write `#TODO` in the margin, and it shows up as a task a few minutes later.

The story behind it, with screenshots on a synthetic note: **[jaredcarollo.com/projects/notes-pipeline](https://jaredcarollo.com/projects/notes-pipeline)**

## How it works

```
Syncthing ItemFinished event (a notebook page finished syncing)
  -> OCR, per page            qwen3-vl (local, via Ollama)
  -> cleanup                  qwen3:30b-a3b (local): fixes OCR errors without changing meaning or structure
  -> directive parser         # headings, nested dash bullets, #TODO / #FU <date> / #PREP / #REF / #URGENT
  -> Notion                   a meeting page; #FU -> Work Follow-ups database, #TODO -> To-Dos database, each dated and flagged
  -> PDF attached             Ghostscript strips embedded audio to fit Notion's 5 MiB limit
  -> ntfy push                with a deep link that opens the page
```

- **Fully local OCR.** No note leaves the machine to be read.
- **Proper nouns were 90% of the errors.** An optional lexicon of recurring names works in three layers: primed into the OCR
  prompt, injected into the cleanup prompt, and a deterministic whole-word fix for known misreads after the model runs.
- **Temperature 0 was catastrophic.** Greedy decoding sent the vision model into a repetition loop. Temperature 0.4 with an output
  cap gives clean transcriptions in under a minute (about 40 s a page).
- **The right model for each step.** Text cleanup on the vision model was about 18x slower than on a text-only mixture-of-experts model.
- **Event cursors lie after restarts.** Syncthing's filtered event ids reset when it restarts; the watcher notices mid-run and recovers.
- **Best-effort extras never fail the note.** If the PDF attach fails, the page and tasks still land.

## Files

| File | What |
|---|---|
| `boox_pipeline_watcher.py` | The service: long-polls Syncthing's Event API, dedups by content hash in SQLite, runs the pipeline, sends the push. |
| `push_to_notion.py` | The pipeline: OCR, cleanup, directives, Notion pages and follow-ups, PDF attach. Also runs by hand on one file. |
| `ocr_pipeline.py` | OCR and cleanup against a local Ollama. |
| `directive_parser.py` | Turns the inline markers into tasks. `python3 directive_parser.py` runs its self-test cases. |
| `ops/boox_pipeline.env.example` | Settings template (Syncthing, Notion, ntfy). |
| `ops/boox-pipeline-watcher.service` | systemd user unit. |

## Setup

Needs Python 3 with `requests`, [Ollama](https://ollama.com) with `qwen3-vl` and `qwen3:30b-a3b` pulled, Ghostscript, Syncthing
syncing the tablet's export folder, and a Notion integration with three databases (meetings, follow-ups, and to-dos). The
follow-ups and to-dos databases are expected to share the same property schema (Task / Status / Priority / Due Date / Source
Meeting).

1. `mkdir -p ~/boox-ops && cp ops/boox_pipeline.env.example ~/boox-ops/boox_pipeline.env && chmod 600 ~/boox-ops/boox_pipeline.env`, then fill it in.
   The comments in the template say where each value comes from.
2. Optional: a lexicon of recurring names, one per line, at `~/boox-ops/names_lexicon.txt` (or `$BOOX_LEXICON`). Keep it out of git.
3. Put the Python files where the unit's `ExecStart` points (or edit it), then
   `ln -sf "$PWD/ops/boox-pipeline-watcher.service" ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user enable --now boox-pipeline-watcher`.

Credentials come only from the environment file. Nothing is embedded in the code.

Built with Claude Code. MIT licence.
