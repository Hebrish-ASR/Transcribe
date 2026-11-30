# Transcribe

Long-form transcription with the Hebrish models (English with Hebrew words written in romanized form,
e.g. *makolet*, *arnona*), with two optional extras the dictation server does not offer:

- **Timestamps**: word and segment start/end times (`timestamps=none|segment|word`).
- **Speaker diarization**: `Speaker 1`, `Speaker 2`, … turns (`diarize=true`, optional `num_speakers`).
  Naming the speakers (mapping `Speaker 1` to a person) is left to the caller.

Status: **design only** (repo created 2026-11-30). No code yet.

## Why this exists

The Hebrish dictation server (`Hebrish-ASR/Server`, deployed at `https://api.hebrish.app`) is built
for dictation. On 2026-11-30 a 22-minute two-person rehearsal recording exposed three gaps:

1. `POST /v1/audio/transcriptions` is synchronous. Cloudflare closes proxied requests after 100 s, so a
   22-minute file returned **HTTP 524** (the CPU decode on the VPS takes longer than that).
2. `response_format=verbose_json` returns only `text`, `duration`, `model` and `language`. The model
   produces token timestamps (used internally by `hebrish_server/segment.py` to cut chunks), but they
   are discarded.
3. There is no speaker diarization.

AssemblyAI handles all three for long-form work, but it does not handle English/Hebrew code-switching.

## Design

```
audio ──► diarization (pyannote community-1)  ──► speaker turns  ─┐
   │                                                              ├─► assign each word to a speaker turn
   └──► Hebrish ASR (Sabich, word timestamps) ──► timed words   ──┘    ──► segments / turns / SRT / VTT / text
```

- **ASR**: Sabich (Parakeet/NeMo) with word timestamps, decoded in chunks split at silences. Word times
  are offset per chunk. Do **not** reuse the dictation preprocessing that changes the time axis
  (`stretch_pauses`, `shorten_silences` in `Hebrish-ASR/Server`) without mapping times back to the
  original audio.
- **Diarization**: `pyannote/speaker-diarization-community-1` (gated on Hugging Face, so the Space's HF
  token must have accepted the terms). Alternative: NeMo Sortformer.
- **Merge**: each word goes to the speaker turn it overlaps most (the WhisperX approach), then runs of
  the same speaker become turns.
- **Outputs**: `text`, `json` (segments with `start`, `end`, `speaker`, `words`), `srt`, `vtt`.

## Hosting: Hugging Face ZeroGPU Space (chosen)

A Gradio Space on ZeroGPU hardware. Its API is callable with `gradio_client` and an HF token, so a
client "brings a key" and the GPU work runs on Hugging Face.

Facts from https://huggingface.co/docs/hub/spaces-zerogpu, read 2026-11-30:

- Gradio SDK only (Gradio 4+). PyTorch 2.8.0 to latest. `torch.compile` unsupported.
- GPU: half an NVIDIA RTX Pro 6000 Blackwell (48 GB) by default, full card with `size="xlarge"` (2× quota).
- Daily GPU quota: 2 min unauthenticated, 5 min free account, 40 min PRO / Team, 60 min Enterprise.
  Past quota: $1 per 10 GPU-minutes (PRO/Team/Enterprise).
- `@spaces.GPU(duration=...)`: default 60 s. Set it per call, or compute it from the audio length.
  The page states no maximum.
- Hosting limits: 2 ZeroGPU Spaces on a free account, 10 on PRO, 50 for a Team/Enterprise org.

Not yet verified (check before relying on it):

- Whose quota is charged when the Space is called through the API with a caller's HF token. The docs
  page does not say. Assumed: the caller's.
- Whether NeMo (Sabich) and pyannote install and run under ZeroGPU's PyTorch builds.
- Real GPU seconds per audio minute for ASR plus diarization. This sets `duration` and how much audio
  fits in one call. Long files may need several GPU calls (one per chunk).

Fallback if ZeroGPU does not fit: a dedicated GPU Space (T4 small $0.40/h, L4 $0.80/h, per
https://huggingface.co/docs/hub/spaces-gpus, 2026-11-30) with a sleep timeout. A stopped Space is
not billed and wakes on the next request.

## Plan

1. Gradio Space with ASR only and word timestamps. Test on one 3-minute clip.
2. Add diarization and the merge step. Test on the same clip.
3. Measure GPU seconds per audio minute and set `duration` from the audio length.
4. Client (`transcribe` CLI) that uploads a file, calls the Space and writes `.txt` / `.json` / `.srt`.
