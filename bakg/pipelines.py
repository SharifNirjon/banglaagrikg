"""Experimental conditions. Every mode returns the same result dict so evaluation is uniform.

slm_closed  : small model, question only                       (RQ2 baseline)
slm_vector  : small model + flat-text dense RAG                (RQ2 baseline, KrishokBondhu-style)
slm_kg      : small model + KG retrieval, triples only         (proposed system, pure graph context)
slm_kgev    : small model + KG retrieval + each triple's verbatim evidence span (graph-guided evidence)
llm_closed  : large LLM, question only                         (RQ3 reference)
llm_kg      : large LLM + KG retrieval                         (ablation / upper bound)
slm_oracle  : small model + gold source fact                   (KrishokChat-style oracle, if gold fact known)
"""
from __future__ import annotations

import time

from . import config, db, llm
from .retrieval import KG, VECTOR, Hit

MODES = {
    "slm_closed": "SLM · closed-book",
    "slm_vector": "SLM + vector RAG",
    "slm_kg": "SLM + KG-RAG",
    "slm_kgev": "SLM + KG-RAG + evidence",
    "llm_closed": "LLM · closed-book",
    "llm_kg": "LLM + KG-RAG",
    "slm_oracle": "SLM + oracle fact",
}
DEFAULT_MODES = ["slm_closed", "slm_vector", "slm_kg", "slm_kgev", "llm_closed"]

SYS_CLOSED = (
    "আপনি বাংলাদেশের কৃষি বিষয়ক একজন সহায়ক। প্রশ্নের সংক্ষিপ্ত, নির্ভুল উত্তর বাংলায় দিন। "
    "রাসায়নিকের নাম ও মাত্রা কেবল নিশ্চিত হলে বলুন। উত্তর না জানলে স্পষ্ট করে বলুন \"আমি নিশ্চিত নই\"।"
)
SYS_GROUNDED = (
    "আপনি বাংলাদেশের কৃষি বিষয়ক একজন সহায়ক। শুধুমাত্র নিচের 'তথ্যসূত্র' অংশের তথ্য ব্যবহার করে প্রশ্নের "
    "সংক্ষিপ্ত, নির্ভুল উত্তর বাংলায় দিন। তথ্যসূত্রে নেই এমন কোনো রাসায়নিক, মাত্রা বা তথ্য যোগ করবেন না; "
    "রাসায়নিকের নাম ও মাত্রা হুবহু লিখুন। প্রতিটি দাবির পরে উৎস নম্বর দিন, যেমন [১]। "
    "তথ্যসূত্রে উত্তর না থাকলে বলুন \"প্রদত্ত তথ্যে এর উত্তর নেই\"।"
)

BN_NUM = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def format_context(hits: list[Hit], with_evidence: bool = False) -> tuple[str, list[dict]]:
    """Group hits by source; number sources [১], [২] ... ; return prompt text + source list."""
    groups: dict[int, list[Hit]] = {}
    for h in hits:
        groups.setdefault(h.fact_id, []).append(h)
    lines, sources = [], []
    for n, (fid, hs) in enumerate(groups.items(), 1):
        lines.append(f"[{str(n).translate(BN_NUM)}] উৎস: {hs[0].citation}")
        for h in hs:
            lines.append(("- " + h.text) if h.kind == "triple" else h.text)
        if with_evidence:
            evs = list(dict.fromkeys(e for h in hs if (e := (h.extra or {}).get("evidence"))))
            if evs:
                lines.append("মূল পাঠ্য: " + " … ".join(evs))
        lines.append("")
        sources.append({"n": n, "fact_id": fid, "citation": hs[0].citation})
    return "\n".join(lines).strip(), sources


def _messages(sys: str, question: str, context: str | None) -> list[dict]:
    user = question if context is None else f"তথ্যসূত্র:\n{context}\n\nপ্রশ্ন: {question}"
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def answer(question: str, mode: str, gold_fact_id: int | None = None) -> dict:
    t0 = time.perf_counter()
    hits: list[Hit] = []
    info: dict = {}
    context = None
    if mode in ("slm_vector",):
        hits = VECTOR.search(question)
    elif mode in ("slm_kg", "slm_kgev", "llm_kg"):
        hits, info = KG.search(question)
    elif mode == "slm_oracle":
        f = db.q1("SELECT id, text, citation FROM facts WHERE id=?", (gold_fact_id,)) if gold_fact_id else None
        if not f:
            raise ValueError("slm_oracle needs a question with a known gold fact")
        hits = [Hit("chunk", f["text"], 1.0, f["id"], f["citation"])]
    retrieval_ms = (time.perf_counter() - t0) * 1000
    sources: list[dict] = []
    if mode not in ("slm_closed", "llm_closed"):
        context, sources = format_context(hits, with_evidence=(mode == "slm_kgev"))
    msgs = _messages(SYS_CLOSED if context is None else SYS_GROUNDED, question, context)
    if mode.startswith("slm"):
        res = llm.slm_chat(msgs)
    else:
        res = llm.openai_chat(msgs, model=config.LLM_MODEL, max_tokens=config.MAX_ANSWER_TOKENS * 4)
    return {
        "mode": mode,
        "model": res.model,
        "answer": res.text,
        "hits": [h.as_dict() for h in hits],
        "sources": sources,
        "linked_entities": info.get("linked", []),
        "retrieval_ms": round(retrieval_ms, 1),
        "latency_ms": round(retrieval_ms + res.latency_ms, 1),
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "cost": res.cost,
    }
