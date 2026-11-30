# Transcribe

Long-form transcription with the Hebrish models (English with Hebrew words written in romanized form,
e.g. *makolet*, *arnona*), with two optional extras the Hebrish dictation server does not offer:

- **Timestamps**: segment or word start/end times (`timestamps=none|segment|word`).
- **Speaker diarization**: `Speaker 1`, `Speaker 2`, … (`diarize=true`, optional `num_speakers`).
  Putting names on the speakers is up to you (`--rename "Speaker 1=Name"`).

It runs on [Modal](https://modal.com) in your own workspace, behind an async HTTP API:
submit a file, get a job id, poll until it is done. Long recordings are fine.

Status: **working** (first end-to-end run 2026-11-30).

## How it works

```
upload ──► run_job (CPU) ──┬─► Asr (GPU): Sabich-Rolling, chunks cut at silences, word timestamps ─┐
                           └─► Diarizer (GPU): pyannote speaker-diarization-community-1 ──────────┴─► words get speakers ─► segments
```

- `modal_app.py`: the whole service. `Asr` and `Diarizer` have separate images, so NeMo's and
  pyannote's dependencies never meet, and they run at the same time.
  - ASR model: `Hebrish/Sabich-Rolling` at `main` by default. The resolved commit is returned in `model`.
  - GPU: first available of L4, A10G, T4.
  - Model downloads are cached on the Modal Volume `hebrish-transcribe-cache`.
- Each word goes to the speaker turn covering its midpoint (pyannote's
  `exclusive_speaker_diarization`). Segments break on a speaker change, a pause over 1.5 s, or
  a sentence end after 40 words.
- `transcribe.py`: a client (a uv script). It writes `.json` (full result), `.md` (readable,
  one paragraph per speaker turn) and, with timestamps, `.srt` and `.vtt`.

## Known speakers (voiceprints)

With `--voiceprints hf:<user>/<private repo>` (or `"voiceprints"` in the client config), each
diarized speaker is compared against a pool of enrolled voices and named when it matches.
- **Format:** the voiceprint repo holds `voiceprints.npz` (`names`, L2-normalised `centroids`) and
  `config.json` (`embedding_model`), the format written by
  [Known-Speaker-Transcription](https://github.com/danielrosehill/Known-Speaker-Transcription) `enroll`.
- **Embedding:** each speaker is embedded from their 30 longest turns of 1 s or more
  (`pyannote/wespeaker-voxceleb-resnet34-LM`).
- **Matching:** names are assigned one-to-one by Hungarian assignment on cosine similarity, so the pool can be much
  larger than the cast of a recording. A match also needs `min_similarity` (default **0.5**).
- **Unmatched speakers** become `Unknown 1`, `Unknown 2`, …
- **Output:** the result's `identification` field has the mapping and each speaker's best match with its score.

Threshold evidence (2026-11-30, pool of 5):

| Speaker | Best match | Cosine | Correct? |
|---|---|---|---|
| Mike, rehearsal chunk | Mike Nash | 0.93, 0.98 | yes (enrolled from the same recording) |
| Moshe, rehearsal chunk | Moshe Silver | 0.94 | yes (same recording) |
| AI voice clone of Daniel, podcast intro | Daniel | 0.72 | the voice is a clone of Daniel |
| unrelated AI narrator | AC | 0.33 | **no**: below 0.5, stays Unknown |

Not measured yet: true matches on held-out recordings. Raise `--min-similarity` if a stranger gets a
name, lower it if a known person stays Unknown.

**Voice clones match.** An AI clone of an enrolled voice can score as that person, as Daniel's
clone did here (0.72).

## Deploy (your own Modal workspace)

```bash
modal secret create huggingface HF_TOKEN=hf_...      # the token's account must accept the terms of
                                                    # pyannote/speaker-diarization-community-1 on Hugging Face
modal secret create hebrish-transcribe TRANSCRIBE_API_KEY="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')"
modal deploy modal_app.py                           # prints the api URL: https://<workspace>--hebrish-transcribe-api.<region>.modal.run
```

The first deploy builds the images on Modal (about 3 minutes). Later deploys take seconds.

## Use

```bash
uv run transcribe.py meeting.m4a --diarize --speakers 2            # meeting.json / .md / .srt / .vtt
uv run transcribe.py meeting.json --render-only --rename "Speaker 1=Dana" --rename "Speaker 2=Avi"
uv run transcribe.py note.mp3 --timestamps none                    # plain text only
```

Where the deployment is: `--url` and `--api-key`, or `TRANSCRIBE_URL` and `TRANSCRIBE_API_KEY`, or
`~/.config/hebrish-transcribe/config.json`:

```json
{"url": "https://<workspace>--hebrish-transcribe-api.<region>.modal.run",
 "api_key_cmd": "<command that prints the key, e.g. from your password manager>"}
```

### HTTP API

| Method | Path | Body / result |
|---|---|---|
| `GET` | `/health` | `{"status": "ok", ...}`, no auth |
| `POST` | `/v1/transcripts` | multipart: `file`, `timestamps` (`none` / `segment` / `word`), `diarize` (`true` / `false`), `num_speakers` → `{"id": "fc-...", "status": "queued"}` |
| `GET` | `/v1/transcripts/{id}` | `{"status": "processing"}`, `{"status": "completed", "result": {...}}` or `{"status": "error", "error": "..."}` |

Every route except `/health` needs `Authorization: Bearer <TRANSCRIBE_API_KEY>`.

The result contains:
- `text`, `duration`, `model`, `gpu`, `chunks`, `asr_s`;
- with diarization, also `speakers`, `diarization_model`, `diarization_s`;
- `segments`, each with `start`, `end`, `text`, `speaker`, and `words` when `timestamps=word`.

## Measured

| Date | Audio | GPU | ASR | Diarization | Wall time (client) |
|---|---|---|---|---|---|
| 2026-11-30 | 3:01, 2 speakers (FLAC) | A10G | 1.9 s | 8.8 s | 69 s, including cold starts of both GPU containers |
| 2026-11-30 | 22:20, 2 speakers (M4A) | A10G | 6.7 s (15 chunks) | 53.4 s | about 100 s |

Diarization takes most of the GPU time. On these two runs the L4 was not available and the A10G
fallback served both.

## Agent Skill

`skills/transcribe/SKILL.md` (Agent Skills format; `.claude-plugin/plugin.json` makes the repo a
Claude Code plugin) teaches an agent to run the client against your deployment.

## Bugs fixed (2026-11-30)

- **HTTP 500 on every submit**: `PydanticUserError ... ForwardRef('UploadFile')`. The FastAPI imports
  were inside the `api()` function. Removing `from __future__ import annotations` was not enough.
  Fixed by importing FastAPI at module level under `with api_image.imports():`.
- **`'waveform' must be provided as a (channel, time) torch Tensor`** on an M4A: ffmpeg was reading
  from stdin. An MP4/M4A with its index (moov atom) at the end cannot be decoded from a pipe, and ffmpeg
  returned no samples. Fixed by decoding from a temp file, and failing loudly on empty audio.
  FLAC was not affected.
- **After a redeploy, the next job can still run the old code.** A warm container (scaledown 120 s)
  took the job, which showed up as the old traceback with the old line numbers. Wait for the
  scaledown window to pass, or stop the app's containers, before testing a fix.

## Not done yet

- Speaker identification accuracy on held-out recordings (see Known speakers).
- Exact (non-pause-stretched) alignment of NeMo word times at chunk edges has not been checked
  against a reference.
- Diarization without `--speakers` merged two people into one speaker on a 3-minute chunk (2026-11-30): pass `--speakers N` when you know it.
- No speed figures yet for the L4 or T4 fallbacks.
