---
name: transcribe
description: 'Transcribe a long recording (meeting, interview, rehearsal, lecture; any format ffmpeg reads) of English speech with Hebrew words in it, using the Hebrish models through the user''s own Hebrish Transcribe deployment on Modal, with optional speaker labels (diarization) and timestamps. Writes .md, .json, .srt and .vtt. Use on "transcribe this recording", "who said what", "transcript with speakers", "subtitles for this", or when a recording is too long for a dictation endpoint. Not for live dictation, and not for audio entirely in Hebrew.'
license: MIT
compatibility: A Hebrish Transcribe deployment (github.com/Hebrish-ASR/Transcribe, modal_app.py) and its URL plus API key; uv; ffmpeg not needed locally.
---

# Transcribe a recording with Hebrish Transcribe

The service runs on Modal in the user's own workspace. The client `transcribe.py` (repo root) uploads
the file, polls the job and writes the outputs. The text is English, with Hebrew words in romanized
form (*Yerushalayim*, *Chanukah*), never Hebrew script.

## 1. Find the deployment

The client looks for the deployment in this order:
1. `--url` and `--api-key`;
2. `TRANSCRIBE_URL` and `TRANSCRIBE_API_KEY`;
3. `~/.config/hebrish-transcribe/config.json`, as `{"url": ..., "api_key": ...}` or `{"url": ..., "api_key_cmd": ...}`.

If none is set, ask the user for the URL and where the key is kept. Don't invent one. If they have no
deployment yet, point them to "Deploy" in the repo README (two `modal secret create` commands and
`modal deploy modal_app.py`).

Check it is up: `curl -s <url>/health` returns `{"status": "ok", ...}`.

## 2. Run it

```bash
uv run <repo>/transcribe.py "<audio>" -o "<out base>" [--diarize] [--speakers N] [--timestamps none|segment|word]
```

- `--diarize` when more than one person speaks or the user wants "who said what". Add `--speakers N`
  when the number is known: it is more reliable than letting the model guess.
- `--timestamps segment` (default) gives `.srt` and `.vtt` too. Use `word` for word-level times in the
  JSON, and `none` for text only.
- Send the file as it is. Don't convert, resample or split it: the service does that.
- It prints `processing (N s)` lines while it waits. On a GPU, a 22-minute file took about 100 s.
  A container's first job is slower (cold start).
- To cut part of a recording first (for example, someone asked for a section to be left out),
  cut it with ffmpeg before uploading, and tell the user that the timestamps then follow the
  edited audio.

## 3. Name the speakers

Diarization labels speakers `Speaker 1`, `Speaker 2`, … in order of first appearance. It does not know
who they are. Read the opening of `<out>.md`, work out who is who from the content (who presents,
who asks, names used), then tell the user which mapping you inferred and on what basis, and ask them
to confirm it before you rely on it. Then rewrite the outputs without calling the service again:

```bash
uv run <repo>/transcribe.py "<out>.json" --render-only -o "<out>" --rename "Speaker 1=<name>" --rename "Speaker 2=<name>"
```

## Errors

- HTTP 401: wrong or missing key.
- `status: error` with `could not decode audio`: the file isn't audio ffmpeg can read.
- Right after the service was redeployed, a job can still run on an old warm container. If an error
  looks like one that was already fixed, wait about 2 minutes and submit again.

## Limits

- The models are tuned on one speaker's voice: other voices work, with more errors.
- Overlapping speech goes to one speaker (exclusive diarization).
- Speech entirely in Hebrew is out of scope.
