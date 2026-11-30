"""Hebrish Transcribe on Modal: long-form transcription with optional word timestamps and speaker
diarization, behind an async HTTP API (submit a file, get a job id, poll until done).

Deploy into your own Modal workspace:

    modal secret create huggingface HF_TOKEN=hf_...            # must have accepted the pyannote terms
    modal secret create hebrish-transcribe TRANSCRIBE_API_KEY=<random string>
    modal deploy modal_app.py

Pieces:
- `Asr` (GPU): Sabich-Rolling (NeMo Parakeet TDT 0.6B), decoded in chunks cut at silences,
  with word timestamps from NeMo.
- `Diarizer` (GPU, its own image so pyannote's and NeMo's dependencies never meet):
  pyannote speaker-diarization-community-1.
- `run_job` (CPU): runs both at once, then gives each word the speaker whose turn it falls in.
- `api` (CPU, FastAPI): POST /v1/transcripts, GET /v1/transcripts/{id}. Bearer TRANSCRIBE_API_KEY.
"""

import os
import subprocess

import modal

APP_NAME = os.environ.get("TRANSCRIBE_APP_NAME", "hebrish-transcribe")
ASR_REPO = os.environ.get("TRANSCRIBE_ASR_REPO", "Hebrish/Sabich-Rolling")
ASR_FILE = os.environ.get("TRANSCRIBE_ASR_FILE", "Sabich-Rolling.nemo")
ASR_REVISION = os.environ.get("TRANSCRIBE_ASR_REVISION", "main")
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
# Voiceprints (optional): a HF repo with voiceprints.npz (names, L2-normalised centroids) and config.json, in the
# format written by github.com/danielrosehill/Known-Speaker-Transcription `enroll`.
EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
MIN_SIMILARITY = 0.5  # under this a cluster stays unknown. 2026-11-30: true matches 0.72-0.98, an unknown AI voice scored 0.33 against AC
# Fallback order: the first type Modal can place wins (L4 24 GB is plenty for a 0.6B model).
GPUS = ["L4", "A10G", "T4"]
SR = 16000
CHUNK_S = 90.0        # target chunk length for ASR; cuts land on the quietest point within +-CHUNK_SLACK_S
CHUNK_SLACK_S = 15.0
CACHE = "/cache"      # Modal Volume: Hugging Face downloads survive between containers

app = modal.App(APP_NAME)
cache = modal.Volume.from_name(f"{APP_NAME}-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")
api_secret = modal.Secret.from_name("hebrish-transcribe")

asr_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch==2.11.0", "torchaudio==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("nemo_toolkit[asr]==2.7.3", "huggingface_hub>=0.25", "numpy")
)
diar_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("pyannote.audio==4.1.1", "huggingface_hub>=0.25", "numpy", "scipy")
)
api_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")


def _env_cache() -> None:
    # Set here, not in Image.env: Modal writes to the image's paths at build time and a volume
    # mounted on a non-empty path fails ("non-empty path").
    os.environ["HF_HOME"] = f"{CACHE}/hf"


def decode_audio(data: bytes):
    """Any format ffmpeg reads -> 16 kHz mono float32.

    Decoded from a temp file, not stdin: MP4/M4A files with the index (moov atom) at the end
    cannot be read from a pipe, and ffmpeg then returns no samples (seen 2026-11-30)."""
    import tempfile
    import numpy as np
    with tempfile.NamedTemporaryFile() as f:
        f.write(data)
        f.flush()
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                           capture_output=True)
    x = np.frombuffer(p.stdout, dtype=np.float32).copy()
    if p.returncode or len(x) < SR // 10:
        raise ValueError(f"could not decode audio (ffmpeg exit {p.returncode}): {p.stderr.decode(errors='replace')[-300:]}")
    return x


def chunk_bounds(x, target_s: float = CHUNK_S, slack_s: float = CHUNK_SLACK_S) -> list[tuple[int, int]]:
    """Cut points near every `target_s`, each at the quietest 20 ms frame within +-`slack_s`."""
    import numpy as np
    hop = SR // 50
    n = len(x) // hop
    if n == 0:
        return [(0, len(x))]
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    cuts, pos = [0], 0
    while len(x) - pos > (target_s + slack_s) * SR:
        lo, hi = int((pos / SR + target_s - slack_s) * 50), int((pos / SR + target_s + slack_s) * 50)
        f = lo + int(np.argmin(rms[lo:hi]))
        pos = f * hop
        cuts.append(pos)
    cuts.append(len(x))
    return list(zip(cuts, cuts[1:]))


@app.cls(image=asr_image, gpu=GPUS, secrets=[hf_secret], volumes={CACHE: cache}, timeout=3600, scaledown_window=120)
class Asr:
    @modal.enter()
    def load(self):
        _env_cache()
        import torch
        import nemo.collections.asr as nemo_asr
        from huggingface_hub import HfApi, hf_hub_download
        self.revision = HfApi().model_info(ASR_REPO, revision=ASR_REVISION).sha
        path = hf_hub_download(ASR_REPO, ASR_FILE, revision=self.revision)
        cache.commit()
        m = nemo_asr.models.ASRModel.restore_from(path, map_location=torch.device("cuda"))
        m.eval()
        m.freeze()
        self.m, self.torch = m, torch
        self.gpu = torch.cuda.get_device_name(0)

    @modal.method()
    def transcribe(self, data: bytes) -> dict:
        import time
        t0 = time.monotonic()
        x = decode_audio(data)
        bounds = chunk_bounds(x)
        pieces = [x[a:b] for a, b in bounds]
        with self.torch.inference_mode():
            hyps = self.m.transcribe(pieces, batch_size=4, timestamps=True, verbose=False)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        words = []
        for (a, _), h in zip(bounds, hyps):
            off = a / SR
            for w in (h.timestamp or {}).get("word", []):
                words.append({"word": w["word"], "start": round(w["start"] + off, 2), "end": round(w["end"] + off, 2)})
        return {"words": words, "duration": round(len(x) / SR, 2), "chunks": len(bounds),
                "model": f"{ASR_REPO}@{self.revision[:10]}", "gpu": self.gpu, "asr_s": round(time.monotonic() - t0, 1)}


@app.cls(image=diar_image, gpu=GPUS, secrets=[hf_secret], volumes={CACHE: cache}, timeout=3600, scaledown_window=120)
class Diarizer:
    @modal.enter()
    def load(self):
        _env_cache()
        import torch
        from pyannote.audio import Pipeline
        self.p = Pipeline.from_pretrained(DIARIZATION_MODEL, token=os.environ["HF_TOKEN"])
        self.p.to(torch.device("cuda"))
        cache.commit()
        self.torch = torch

    @modal.method()
    def diarize(self, data: bytes, num_speakers: int | None = None, voiceprints: str | None = None,
                min_similarity: float = MIN_SIMILARITY) -> dict:
        import time
        t0 = time.monotonic()
        x = decode_audio(data)
        audio = {"waveform": self.torch.from_numpy(x).unsqueeze(0), "sample_rate": SR}
        kw = {"num_speakers": num_speakers} if num_speakers else {}
        out = self.p(audio, **kw)
        # exclusive_speaker_diarization: one speaker at a time, meant for aligning with transcripts
        ann = getattr(out, "exclusive_speaker_diarization", None) or getattr(out, "speaker_diarization", out)
        turns = [{"start": round(t.start, 2), "end": round(t.end, 2), "speaker": str(s)} for t, s in ann]
        res = {"diarization_model": DIARIZATION_MODEL}
        if voiceprints:
            ident = self.identify(audio, ann, voiceprints, min_similarity)
            for t in turns:
                t["name"] = ident["mapping"].get(t["speaker"])
            res["identification"] = ident
        res.update({"turns": turns, "diarization_s": round(time.monotonic() - t0, 1)})
        return res

    def identify(self, audio: dict, ann, ref: str, min_similarity: float) -> dict:
        """Match each diarized cluster against a pool of enrolled voiceprints. Each name goes to at most one
        cluster (Hungarian assignment on cosine), and only at or above `min_similarity`; the pool may be much
        larger than the number of people in the recording."""
        import json
        import numpy as np
        from huggingface_hub import snapshot_download
        from pyannote.audio import Inference, Model
        from pyannote.core import Segment
        from scipy.optimize import linear_sum_assignment
        repo = ref[3:] if ref.startswith("hf:") else ref
        d = snapshot_download(repo, token=os.environ["HF_TOKEN"], allow_patterns=["voiceprints.npz", "config.json"])
        vp = np.load(os.path.join(d, "voiceprints.npz"))
        cfg = json.load(open(os.path.join(d, "config.json")))
        names = [str(n) for n in vp["names"]]
        cent = vp["centroids"].astype(np.float64)
        cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        emb_model = cfg.get("embedding_model", EMBEDDING_MODEL)
        if getattr(self, "emb_name", None) != emb_model:
            self.inf = Inference(Model.from_pretrained(emb_model, token=os.environ["HF_TOKEN"]), window="whole",
                                 device=self.torch.device("cuda"))
            self.emb_name = emb_model
        labels = sorted(ann.labels())
        emb = {}
        for lab in labels:
            # the 30 longest turns of 1 s or more are plenty for a stable centroid
            segs = sorted((t for t, _, l in ann.itertracks(yield_label=True) if l == lab and t.duration >= 1.0),
                          key=lambda t: -t.duration)[:30]
            # pyannote rejects a crop that ends past the waveform (diarization can overshoot the end by ~0.1 s)
            dur = audio["waveform"].shape[-1] / SR
            es = [np.asarray(self.inf.crop(audio, Segment(t.start, min(t.end, dur)))).ravel()
                  for t in segs if min(t.end, dur) - t.start >= 1.0]
            es = [e / np.linalg.norm(e) for e in es if np.all(np.isfinite(e))]
            if es:
                m = np.mean(es, axis=0)
                emb[lab] = m / np.linalg.norm(m)
        S = np.array([[float(emb[lab] @ c) if lab in emb else -1.0 for c in cent] for lab in labels])
        mapping = {}
        if labels and names:
            for i, j in zip(*linear_sum_assignment(-S)):
                if S[i, j] >= min_similarity:
                    mapping[labels[i]] = names[j]
        best = {lab: {"name": names[int(np.argmax(S[i]))], "similarity": round(float(S[i].max()), 3)}
                for i, lab in enumerate(labels)}
        return {"voiceprints": ref, "pool_size": len(names), "min_similarity": min_similarity,
                "mapping": mapping, "best_match": best}


def assign_speakers(words: list[dict], turns: list[dict], identified: bool = False) -> None:
    """Each word gets the speaker of the turn covering its midpoint, else the nearest turn.
    Identified speakers keep their enrolled name. The rest are renamed in order of first appearance:
    `Speaker 1`, `Speaker 2`, ... or, when voiceprints were used, `Unknown 1`, `Unknown 2`, ..."""
    if not turns:
        return
    names: dict[str, str] = {}
    prefix = "Unknown" if identified else "Speaker"
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        best = min(turns, key=lambda t: 0 if t["start"] <= mid <= t["end"] else min(abs(mid - t["start"]), abs(mid - t["end"])))
        if best["speaker"] not in names:
            names[best["speaker"]] = best.get("name") or f"{prefix} {sum(1 for n in names.values() if n.startswith(prefix + ' ')) + 1}"
        w["speaker"] = names[best["speaker"]]


def build_segments(words: list[dict], max_gap: float = 1.5, max_words: int = 40) -> list[dict]:
    """Segments break on a speaker change, a pause over `max_gap` s, or after a sentence end once
    the segment has `max_words` words."""
    segs: list[dict] = []
    for w in words:
        s = segs[-1] if segs else None
        new = (s is None or w.get("speaker") != s.get("speaker") or w["start"] - s["end"] > max_gap
               or (len(s["words"]) >= max_words and s["words"][-1]["word"][-1:] in ".?!"))
        if new:
            s = {"start": w["start"], "end": w["end"], "words": []}
            if "speaker" in w:
                s["speaker"] = w["speaker"]
            segs.append(s)
        s["words"].append(w)
        s["end"] = w["end"]
    for s in segs:
        s["text"] = " ".join(w["word"] for w in s["words"])
    return segs


@app.function(image=api_image.pip_install("numpy"), timeout=3600)
def run_job(data: bytes, timestamps: str = "segment", diarize: bool = False, num_speakers: int | None = None,
            voiceprints: str | None = None, min_similarity: float = MIN_SIMILARITY) -> dict:
    asr_call = Asr().transcribe.spawn(data)
    diarize = diarize or bool(voiceprints)
    diar = Diarizer().diarize.remote(data, num_speakers, voiceprints, min_similarity) if diarize else None
    asr = asr_call.get()
    words = asr.pop("words")
    if diar:
        assign_speakers(words, diar["turns"], identified=bool(voiceprints))
    segs = build_segments(words)
    result = {"text": " ".join(s["text"] for s in segs), **asr}
    if diar:
        result.update({k: v for k, v in diar.items() if k != "turns"})
        seen: list[str] = []
        for s in segs:
            if "speaker" in s and s["speaker"] not in seen:
                seen.append(s["speaker"])
        result["speakers"] = seen  # in order of first appearance
    if timestamps == "none" and not diar:
        return result
    for s in segs:
        if timestamps != "word":
            s.pop("words")
        if timestamps == "none":
            s.pop("start"), s.pop("end")
    result["segments"] = segs
    return result


with api_image.imports():
    # Module level so FastAPI can resolve the endpoint annotations (local imports left
    # `UploadFile` as an unresolved forward ref: HTTP 500 on every submit, 2026-11-30).
    from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


@app.function(image=api_image, secrets=[api_secret])
@modal.asgi_app()
def api():
    web = FastAPI(title="Hebrish Transcribe")
    bearer = HTTPBearer(auto_error=False)

    def auth(c: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if c is None or c.credentials != os.environ["TRANSCRIBE_API_KEY"]:
            raise HTTPException(401, "missing or wrong bearer token")

    @web.get("/health")
    def health():
        return {"status": "ok", "app": APP_NAME, "asr": f"{ASR_REPO}@{ASR_REVISION}", "diarization": DIARIZATION_MODEL}

    @web.post("/v1/transcripts", dependencies=[Depends(auth)])
    async def submit(file: UploadFile = File(...), timestamps: str = Form("segment"),
                     diarize: bool = Form(False), num_speakers: int | None = Form(None),
                     voiceprints: str | None = Form(None), min_similarity: float = Form(MIN_SIMILARITY)):
        if timestamps not in ("none", "segment", "word"):
            raise HTTPException(400, "timestamps must be none, segment or word")
        call = run_job.spawn(await file.read(), timestamps, diarize, num_speakers, voiceprints or None, min_similarity)
        return {"id": call.object_id, "status": "queued"}

    @web.get("/v1/transcripts/{job_id}", dependencies=[Depends(auth)])
    def status(job_id: str):
        try:
            call = modal.FunctionCall.from_id(job_id)
            return {"id": job_id, "status": "completed", "result": call.get(timeout=0)}
        except TimeoutError:
            return {"id": job_id, "status": "processing"}
        except Exception as e:  # noqa: BLE001 - surface the job's own error to the caller
            return {"id": job_id, "status": "error", "error": f"{type(e).__name__}: {e}"}

    return web
