"""Embedding backends (OpenAI or local fastembed). Vectors are L2-normalized float32."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from functools import lru_cache

import httpx
import numpy as np

from . import config, llm

_fe = None
# One shared model. Without this lock, parallel requests right after a restart (Ask & compare runs
# several modes at once) each load their own ~1 GB copy and the app is killed for memory.
_fe_lock = threading.Lock()


def embed(texts: list[str], batch: int = 256) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    out = []
    if config.EMBED_BACKEND == "openai":
        cli = llm.openai_client()
        for i in range(0, len(texts), batch):
            chunk = [t[:8000] or " " for t in texts[i:i + batch]]
            r = cli.embeddings.create(model=config.EMBED_MODEL, input=chunk)
            out.extend(d.embedding for d in r.data)
    elif config.EMBED_BACKEND == "perplexity":
        # pplx-embed only returns base64 int8 vectors; the OpenAI SDK can't decode them
        url = f"{config.OPENAI_BASE_URL.rstrip('/')}/embeddings"
        hdr = {"Authorization": f"Bearer {config.OPENAI_API_KEY}"}
        for i in range(0, len(texts), 64):
            chunk = [t[:6000] or " " for t in texts[i:i + 64]]
            for attempt in range(5):
                r = httpx.post(url, headers=hdr, timeout=120, json={
                    "model": config.EMBED_MODEL, "input": chunk, "encoding_format": "base64_int8"})
                if r.status_code < 500 and r.status_code != 429:
                    break
                time.sleep(2 ** attempt)
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
            out.extend(np.frombuffer(base64.b64decode(d["embedding"]), dtype=np.int8).astype(np.float32)
                       for d in data)
    elif len(texts) > SEGMENT:
        return _embed_segmented(texts)
    else:
        model = _local()
        with _fe_lock:  # also keeps onnxruntime from growing one arena per concurrent call
            out = list(model.embed(texts, batch_size=16))
    m = np.asarray(out, dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    return m


def _local():
    global _fe
    with _fe_lock:
        if _fe is None:
            from fastembed import TextEmbedding
            _fe = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.CACHE_DIR / "fastembed"),
                                threads=int(os.environ.get("EMBED_THREADS", "2")))
    return _fe


# onnxruntime keeps growing its memory arena over long runs; on a shared VPS that is dangerous.
# Bulk jobs therefore run in fresh subprocesses of SEGMENT texts each, checkpointed to disk.
SEGMENT = 1000


def _embed_segmented(texts: list[str]) -> np.ndarray:
    key = hashlib.sha1(("\x00".join(texts) + config.EMBED_MODEL).encode("utf8")).hexdigest()[:12]
    work = config.CACHE_DIR / f"embed_{key}"
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    for n, i in enumerate(range(0, len(texts), SEGMENT)):
        out = work / f"{n:04d}.npy"
        if not out.exists():
            src = work / f"{n:04d}.json"
            src.write_text(json.dumps(texts[i:i + SEGMENT], ensure_ascii=False), encoding="utf8")
            subprocess.run([sys.executable, "-m", "bakg.embed", str(src), str(out)], check=True)
            src.unlink()
        parts.append(np.load(out))
        print(f"embedded {min(i + SEGMENT, len(texts))}/{len(texts)}", flush=True)
    m = np.concatenate(parts)
    shutil.rmtree(work)
    return m


@lru_cache(maxsize=4096)
def embed_one(text: str) -> np.ndarray:
    return embed([text])[0]


if __name__ == "__main__":  # worker: python -m bakg.embed in.json out.npy
    vecs = embed(json.loads(open(sys.argv[1], encoding="utf8").read()))
    np.save(sys.argv[2] + ".tmp.npy", vecs)
    os.replace(sys.argv[2] + ".tmp.npy", sys.argv[2])
