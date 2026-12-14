"""LLM clients with uniform output: text, token usage, latency, cost."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx
from openai import OpenAI

from . import config


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost: float | None = None
    raw: dict = field(default_factory=dict)


def price(model: str, pt: int, ct: int) -> float | None:
    p = config.PRICES.get(model)
    if not p:
        return None
    return (pt * p[0] + ct * p[1]) / 1_000_000


_openai: OpenAI | None = None


def openai_client() -> OpenAI:
    global _openai
    if _openai is None:
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set (.env)")
        _openai = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL,
                         max_retries=4, timeout=180)
    return _openai


def _json_only(text: str) -> str:
    """Trim fences/prose around the first {...} object so callers can json.loads()."""
    a, b = text.find("{"), text.rfind("}")
    return text[a:b + 1] if a != -1 and b > a else text


def _responses_chat(messages: list[dict], model: str, json_mode: bool, max_tokens: int | None) -> LLMResult:
    """Perplexity Agent API (Responses format). No `tools` are sent, so no web search happens."""
    sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    if json_mode:  # its json_object flag returns empty objects; ask for JSON in the prompt instead
        sys_txt += "\n\nReturn only one valid JSON object, no markdown fences."
    kw: dict = {"model": model, "input": [m for m in messages if m["role"] != "system"]}
    if sys_txt:
        kw["instructions"] = sys_txt
    if max_tokens:
        kw["max_output_tokens"] = max_tokens
    if config.OPENAI_REASONING_EFFORT and model.split("/")[-1].startswith(("gpt-5", "gpt-6", "o")):
        kw["reasoning"] = {"effort": config.OPENAI_REASONING_EFFORT}
    t0 = time.perf_counter()
    r = openai_client().responses.create(**kw)
    dt = (time.perf_counter() - t0) * 1000
    u = r.usage
    pt, ct = (u.input_tokens, u.output_tokens) if u else (0, 0)
    cost = (getattr(u, "cost", None) or {}).get("total_cost") if u else None
    text = r.output_text or ""
    return LLMResult(_json_only(text) if json_mode else text, model, pt, ct, dt,
                     cost if cost is not None else price(model, pt, ct))


def openai_chat(messages: list[dict], model: str | None = None, json_mode: bool = False,
                max_tokens: int | None = None) -> LLMResult:
    model = model or config.LLM_MODEL
    if config.LLM_PROVIDER == "perplexity":
        return _responses_chat(messages, model, json_mode, max_tokens)
    kw: dict = {"model": model, "messages": messages}
    if max_tokens:
        kw["max_completion_tokens"] = max_tokens
    if config.OPENAI_REASONING_EFFORT and model.startswith(("gpt-5", "gpt-6", "o")):
        kw["reasoning_effort"] = config.OPENAI_REASONING_EFFORT
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    r = openai_client().chat.completions.create(**kw)
    dt = (time.perf_counter() - t0) * 1000
    u = r.usage
    pt, ct = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
    return LLMResult(r.choices[0].message.content or "", model, pt, ct, dt, price(model, pt, ct))


def slm_chat(messages: list[dict], max_tokens: int | None = None) -> LLMResult:
    """Small model. Ollama native API (thinking disabled) or any OpenAI-compatible server."""
    max_tokens = max_tokens or config.MAX_ANSWER_TOKENS
    t0 = time.perf_counter()
    if config.SLM_BACKEND == "ollama":
        body = {
            "model": config.SLM_MODEL,
            "messages": messages,
            "stream": False,
            "think": False,  # Qwen3: answer directly, no hidden reasoning trace
            "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 8192},
            "keep_alive": config.SLM_KEEP_ALIVE,
        }
        r = httpx.post(f"{config.SLM_BASE_URL.rstrip('/')}/api/chat", json=body, timeout=config.SLM_TIMEOUT)
        r.raise_for_status()
        d = r.json()
        text = d.get("message", {}).get("content", "")
        pt, ct = d.get("prompt_eval_count", 0), d.get("eval_count", 0)
    else:
        c = OpenAI(base_url=config.SLM_BASE_URL, api_key=config.SLM_API_KEY, timeout=config.SLM_TIMEOUT)
        r = c.chat.completions.create(model=config.SLM_MODEL, messages=messages,
                                      temperature=0, max_tokens=max_tokens)
        text = r.choices[0].message.content or ""
        pt, ct = (r.usage.prompt_tokens, r.usage.completion_tokens) if r.usage else (0, 0)
        d = {}
    dt = (time.perf_counter() - t0) * 1000
    text = strip_think(text)
    return LLMResult(text, config.SLM_MODEL, pt, ct, dt, price(config.SLM_MODEL, pt, ct) or 0.0)


def strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def health() -> dict:
    out = {"openai": False, "slm": False, "slm_detail": ""}
    try:
        if config.LLM_PROVIDER == "perplexity":
            ids = {m.id for m in openai_client().models.list().data}
            if config.LLM_MODEL not in ids:
                raise RuntimeError(f"{config.LLM_MODEL} not offered by Perplexity")
        else:
            openai_client().models.retrieve(config.LLM_MODEL)
        out["openai"] = True
    except Exception as e:  # noqa: BLE001
        out["openai_detail"] = str(e)[:200]
    try:
        if config.SLM_BACKEND == "ollama":
            r = httpx.get(f"{config.SLM_BASE_URL.rstrip('/')}/api/tags", timeout=5)
            names = [m["name"] for m in r.json().get("models", [])]
            out["slm"] = any(n.startswith(config.SLM_MODEL) for n in names)
            out["slm_detail"] = "pulled" if out["slm"] else f"model not pulled; have {names}"
        else:
            httpx.get(f"{config.SLM_BASE_URL.rstrip('/')}/models", timeout=5)
            out["slm"] = True
    except Exception as e:  # noqa: BLE001
        out["slm_detail"] = f"unreachable: {str(e)[:150]}"
    return out
