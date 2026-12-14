"""BanglaAgriQA: draft questions from KG triples/paths with an LLM, then humans accept/edit/reject.

single_hop : answer = one triple
multi_hop  : answer needs a 2-triple path A-B-C through a bridge entity B (preferably across two source facts)
code_mixed : a single/multi-hop question rewritten in Banglish / Bengali-English mixing
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from . import config, db, llm
from .retrieval import TRIPLE_SQL, verbalize

SET = "banglaagriqa"
GOOD = "t.status != 'rejected' AND t.relation != 'other' AND t.confidence >= 0.8"

GEN_SYS = """You write benchmark questions for a Bengali agricultural QA benchmark, as a Bangladeshi farmer would ask.
You get knowledge-graph FACTS (verified triples with their source text). Write ONE question whose correct answer
is fully determined by the facts, plus the short gold answer.
- Natural, standard Bengali (unless told otherwise); do not copy the triple wording mechanically.
- For MULTI-HOP: the question must name only the START entity and require BOTH facts; NEVER name the bridge entity.
  Example: facts "ব্লাস্ট রোগ affects ধান" + "ব্লাস্ট রোগ controlled_by ট্রাইসাইক্লাজল" is NOT multi-hop if the question
  names ব্লাস্ট. Good: "ব্রি ধান২৮ যে রোগে কম আক্রান্ত হয়, সেটি কোন ছত্রাকের কারণে হয়?"
- Gold answer: short (one phrase or sentence), Bengali, copying chemical names, doses and units exactly.
- If the facts cannot form a sensible, unambiguous question of the requested type, return {"valid": false}.
Return JSON {"valid": true, "question": "", "answer": ""}"""

MIX_SYS = """Rewrite the Bengali farmer question the way Bangladeshi farmers type on Facebook/WhatsApp.
STYLE banglish: romanized Bengali in Latin script (e.g. "amar boro dhane blast hoise, ki spray dibo?").
STYLE mixed: Bengali script with common English agri terms in English (e.g. "ধানে blast disease হলে কোন fungicide দিব?").
Keep the meaning, crop, entity and number details identical. Return JSON {"question": ""}"""


def _fact_text(fid: int) -> str:
    return (db.scalar("SELECT text FROM facts WHERE id=?", (fid,)) or "")[:1500]


def _llm_json(sys: str, user: str) -> dict:
    """One drafting call. Rate limits (429) back off and retry; a call that still fails returns {"error": ...}
    so one bad request no longer kills the whole generation job."""
    import time

    import openai
    r = None
    for attempt in range(6):
        try:
            r = llm.openai_chat([{"role": "system", "content": sys}, {"role": "user", "content": user}],
                                model=config.EXTRACT_MODEL, json_mode=True, max_tokens=3000)
            break
        except openai.RateLimitError:
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"[:300]}
    if r is None:
        return {"error": "rate limited"}
    try:
        return json.loads(r.text)
    except json.JSONDecodeError:
        return {}


def _insert(qtype: str, question: str, answer: str, triples: list[dict], meta: dict) -> int:
    ctypes = ("Chemical", "Fertilizer", "Nutrient")
    chems = sorted({t["tail"] for t in triples if t["tail_type"] in ctypes} |
                   {t["head"] for t in triples if t["head_type"] in ctypes})
    safety = int(bool(chems) or any(t["relation"] in ("controlled_by", "requires_fertilizer") and
                                    db.j(t["qualifiers"], {}).get("dose") for t in triples))
    with db.tx() as c:
        cur = c.execute(
            """INSERT INTO questions(set_name,qtype,question,gold_answer,gold_triples,gold_chemicals,gold_fact_id,
               safety_critical,meta,status) VALUES(?,?,?,?,?,?,?,?,?,'pending')""",
            (SET, qtype, question, answer, db.dumps([t["id"] for t in triples]), db.dumps(chems),
             triples[-1]["fact_id"], safety, db.dumps(meta)))
        return cur.lastrowid


def _used_triples() -> set[int]:
    used = set()
    for r in db.q("SELECT gold_triples FROM questions WHERE set_name=?", (SET,)):
        used |= set(db.j(r["gold_triples"], []))
    return used


def sample_single(n: int, rng: random.Random) -> list[list[dict]]:
    used = _used_triples()
    rows = [dict(r) for r in db.q(TRIPLE_SQL + f" WHERE {GOOD}") if r["id"] not in used]
    by_rel: dict[str, list] = {}
    for r in rows:
        by_rel.setdefault(r["relation"], []).append(r)
    out = []
    rels = list(by_rel)
    while len(out) < n and rels:  # round-robin over relations for coverage
        for rel in list(rels):
            if not by_rel[rel]:
                rels.remove(rel)
                continue
            out.append([by_rel[rel].pop(rng.randrange(len(by_rel[rel])))])
            if len(out) >= n:
                break
    return out


BRIDGE_TYPES = {"Disease", "Pest", "Pathogen", "Weed", "Variety"}


def _other(t: dict, eid: int) -> tuple[int, str, str]:
    return (t["tail_id"], t["tail"], t["tail_type"]) if t["head_id"] == eid else \
           (t["head_id"], t["head"], t["head_type"])


def sample_paths(n: int, rng: random.Random, cross_doc: bool = True) -> list[list[dict]]:
    """2-hop paths t1=(A,B), t2=(B,C) through a specific bridge entity B.

    Validity constraints (a KG path is only a valid question if the composition holds in context):
      - B is a specific Disease/Pest/Pathogen/Weed/Variety (or a Crop reached from a Variety via variety_of);
        never a generic hub or a context-free entity like a nutrient or "সার প্রয়োগ"
      - unambiguous first hop: A has exactly one neighbour of B's type through t1's relation
      - t1 and t2 come from different source facts when cross_doc (true cross-document multi-hop)"""
    from .retrieval import GENERIC
    from .textnorm import norm as _norm
    rows = [dict(r) for r in db.q(TRIPLE_SQL + f" WHERE {GOOD}")]
    by_ent: dict[int, list] = {}
    for r in rows:
        by_ent.setdefault(r["head_id"], []).append(r)
        by_ent.setdefault(r["tail_id"], []).append(r)
    etype = {r["head_id"]: r["head_type"] for r in rows} | {r["tail_id"]: r["tail_type"] for r in rows}
    ename = {r["head_id"]: r["head"] for r in rows} | {r["tail_id"]: r["tail"] for r in rows}

    def ok_bridge(b, t1):
        if _norm(ename[b]) in GENERIC or not (2 <= len(by_ent[b]) <= 120):
            return False
        return etype[b] in BRIDGE_TYPES or (etype[b] == "Crop" and t1["relation"] == "variety_of")

    bridges = [e for e in by_ent if etype[e] in BRIDGE_TYPES | {"Crop"}]
    rng.shuffle(bridges)
    out, seen = [], set()
    for b in bridges:
        ts = by_ent[b]
        if len(ts) < 2:
            continue
        for _ in range(8):
            t1, t2 = rng.sample(ts, 2)
            if t1["relation"] == t2["relation"] or not ok_bridge(b, t1):
                continue
            a, _, _ = _other(t1, b)
            c, _, c_type = _other(t2, b)
            if a == c or (cross_doc and t1["fact_id"] == t2["fact_id"]):
                continue
            # A must reach exactly one entity of B's type via t1's relation, else the question is ambiguous
            same = {(_other(t, a)[0]) for t in by_ent.get(a, [])
                    if t["relation"] == t1["relation"] and etype[_other(t, a)[0]] == etype[b]}
            if len(same) != 1:
                continue
            key = tuple(sorted((t1["id"], t2["id"])))
            if key in seen:
                continue
            seen.add(key)
            out.append([t1, t2])
            break
        if len(out) >= n:
            break
    return out


def _draft(qtype: str, triples: list[dict]) -> int | str | None:
    facts = "\n".join(f"FACT {i+1}: {verbalize(t)}\n  source text: {_fact_text(t['fact_id'])[:600]}"
                      for i, t in enumerate(triples))
    kind = "MULTI-HOP (needs both facts; do not name the bridge entity)" if qtype == "multi_hop" else "SINGLE-HOP"
    d = _llm_json(GEN_SYS, f"TYPE: {kind}\n\n{facts}")
    if d.get("error"):
        return "error"
    if not d.get("valid") or not d.get("question"):
        return None
    return _insert(qtype, d["question"].strip(), d.get("answer", "").strip(), triples,
                   {"generator": config.EXTRACT_MODEL})


def generate(n_single: int = 0, n_multi: int = 0, n_mixed: int = 0, seed: int = 13, workers: int = 2) -> dict:
    rng = random.Random(seed)
    jobs = [("single_hop", ts) for ts in sample_single(n_single, rng)]
    jobs += [("multi_hop", ts) for ts in sample_paths(n_multi, rng)]
    made = {"single_hop": 0, "multi_hop": 0, "code_mixed": 0, "invalid": 0, "errors": 0}
    with ThreadPoolExecutor(workers) as ex:
        for (qt, _), qid in zip(jobs, ex.map(lambda j: _draft(*j), jobs)):
            if qid == "error":
                made["errors"] += 1
            elif qid:
                made[qt] += 1
            else:
                made["invalid"] += 1
    if n_mixed:
        already = {db.j(r["meta"], {}).get("from_question") for r in
                   db.q("SELECT meta FROM questions WHERE set_name=? AND qtype='code_mixed'", (SET,))}
        base = [q for q in db.q("SELECT * FROM questions WHERE set_name=? AND qtype IN ('single_hop','multi_hop') "
                                "AND status!='rejected' ORDER BY random()", (SET,)) if q["id"] not in already][:n_mixed]

        def mix(q):
            style = rng.choice(["banglish", "mixed"])
            d = _llm_json(MIX_SYS, f"STYLE: {style}\nQUESTION: {q['question']}")
            if d.get("error"):
                made["errors"] += 1
                return None
            if not d.get("question") or d["question"].strip() == q["question"].strip():
                return None
            meta = {"generator": config.EXTRACT_MODEL, "style": style, "from_question": q["id"],
                    "base_qtype": q["qtype"]}
            with db.tx() as c:
                c.execute("""INSERT INTO questions(set_name,qtype,question,gold_answer,gold_triples,gold_chemicals,
                             gold_fact_id,safety_critical,meta,status) VALUES(?,?,?,?,?,?,?,?,?,'pending')""",
                          (SET, "code_mixed", d["question"], q["gold_answer"], q["gold_triples"],
                           q["gold_chemicals"], q["gold_fact_id"], q["safety_critical"], db.dumps(meta)))
            return True

        with ThreadPoolExecutor(workers) as ex:
            made["code_mixed"] = sum(1 for ok in ex.map(mix, base) if ok)
    return made
