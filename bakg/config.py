"""Central settings, read from environment / .env. Every path lives inside the project folder."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


DATA_DIR = Path(_env("BAKG_DATA_DIR", str(ROOT / "data")))
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"
DB_PATH = Path(_env("BAKG_DB_PATH", str(DATA_DIR / "bakg.sqlite3")))
CACHE_DIR = Path(_env("BAKG_CACHE_DIR", str(ROOT / ".cache")))

HF_DATASET = "RaiyanKhaan/KrishokChat"

# ---- Large LLM ----
# LLM_PROVIDER=openai     -> api.openai.com, Chat Completions, models "gpt-5.5"
# LLM_PROVIDER=perplexity -> Perplexity Agent API (Responses format, web search OFF: no tools
#                            are sent), same OpenAI models under the "openai/" prefix
LLM_PROVIDER = _env("LLM_PROVIDER", "openai")
_PPLX = LLM_PROVIDER == "perplexity"
OPENAI_API_KEY = _env("PERPLEXITY_API_KEY") if _PPLX else _env("OPENAI_API_KEY")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL", "https://api.perplexity.ai/v1" if _PPLX else "") or None
_P = "openai/" if _PPLX else ""
LLM_MODEL = _env("LLM_MODEL", _P + "gpt-5.5")                # large-LLM comparison system
EXTRACT_MODEL = _env("EXTRACT_MODEL", _P + "gpt-5.4-mini")   # triple extraction + question drafting
JUDGE_MODEL = _env("JUDGE_MODEL", _P + "gpt-5.4-mini")       # optional LLM-judge
OPENAI_REASONING_EFFORT = _env("OPENAI_REASONING_EFFORT", "low")  # "" to omit the parameter

# ---- Small LM ----
# SLM_BACKEND=ollama  -> native Ollama API (default; runs on the VPS CPU)
# SLM_BACKEND=openai  -> any OpenAI-compatible server (vLLM / llama.cpp server on a GPU box)
SLM_BACKEND = _env("SLM_BACKEND", "ollama")
SLM_BASE_URL = _env("SLM_BASE_URL", "http://localhost:11434")
# qwen3:4b on Ollama is now the always-thinking 2507 build; the instruct build answers directly
SLM_MODEL = _env("SLM_MODEL", "qwen3:4b-instruct")
SLM_API_KEY = _env("SLM_API_KEY", "none")
SLM_TIMEOUT = float(_env("SLM_TIMEOUT", "600"))
MAX_ANSWER_TOKENS = int(_env("MAX_ANSWER_TOKENS", "700"))
SLM_CONCURRENCY = int(_env("SLM_CONCURRENCY", "1"))  # >1 only on a GPU server
# how long Ollama keeps the model in RAM after a request; short on a shared VPS
SLM_KEEP_ALIVE = _env("SLM_KEEP_ALIVE", "5m")

# ---- Embeddings (retrieval for vector-RAG and KG-RAG) ----
# openai     -> text-embedding-3-small (better Bengali, tiny cost)
# perplexity -> pplx-embed-v1 (multilingual; int8 vectors, decoded here)
# fastembed  -> local ONNX multilingual model (fully offline)
EMBED_BACKEND = _env("EMBED_BACKEND", "perplexity" if _PPLX else "openai")
EMBED_MODEL = _env("EMBED_MODEL", {
    "openai": "text-embedding-3-small",
    "perplexity": "pplx-embed-v1-0.6b",
}.get(EMBED_BACKEND, "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"))

# ---- Retrieval ----
TOP_K_CHUNKS = int(_env("TOP_K_CHUNKS", "5"))
TOP_K_TRIPLES = int(_env("TOP_K_TRIPLES", "15"))
KG_HOPS = int(_env("KG_HOPS", "2"))
# which triples the KG retriever may use: "accepted" (human-verified only) or "non_rejected"
KG_TRIPLE_FILTER = _env("KG_TRIPLE_FILTER", "non_rejected")

# ---- Pricing, USD per 1M tokens: {"model": [input, output]} ----
# Fill from https://openai.com/api/pricing ; unknown models report cost = null.
PRICES: dict[str, list[float]] = json.loads(_env("PRICES_JSON", "{}") or "{}")

# ---- Web auth: "user1:pass1,user2:pass2". Usernames double as annotator ids. ----
APP_USERS = {
    u.split(":", 1)[0]: u.split(":", 1)[1]
    for u in _env("APP_USERS", "admin:admin").split(",")
    if ":" in u
}

for d in (DATA_DIR, RAW_DIR, INDEX_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
# keep third-party caches inside the project
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(CACHE_DIR / "fastembed"))
