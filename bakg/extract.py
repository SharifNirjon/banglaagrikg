"""LLM-assisted triple extraction: facts -> (head, relation, tail, qualifiers, evidence) triples."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config, db, llm
from .textnorm import canonical_chemical, norm

ENTITY_TYPES = [
    "Crop", "Variety", "Livestock", "Fish", "Disease", "Pest", "Pathogen", "Weed", "Symptom",
    "Chemical", "Fertilizer", "Nutrient", "Practice", "Season", "Region", "Soil", "GrowthStage",
    "Equipment", "Value", "Other",
]

# relation -> (Bengali label, description)
RELATIONS = {
    "affects": ("আক্রমণ করে", "Disease/Pest/Weed -> Crop/Livestock/Fish it damages"),
    "caused_by": ("কারণ", "Disease -> Pathogen (fungus, bacterium, virus) or cause"),
    "has_symptom": ("লক্ষণ", "Disease/Pest/Nutrient deficiency -> Symptom"),
    "controlled_by": ("দমন করা যায়", "Disease/Pest/Weed -> Chemical/Practice that controls it (dose in qualifiers)"),
    "prevented_by": ("প্রতিরোধ করা যায়", "Disease/Pest -> preventive Practice/Variety"),
    "requires_fertilizer": ("সার প্রয়োজন", "Crop/Variety -> Fertilizer/Nutrient (dose, unit, timing in qualifiers)"),
    "variety_of": ("জাত", "Variety -> Crop"),
    "resistant_to": ("প্রতিরোধী", "Variety -> Disease/Pest/stress (salinity, drought, flood)"),
    "sown_in": ("বপন/রোপণ সময়", "Crop/Variety -> Season or month"),
    "harvested_in": ("সংগ্রহ সময়", "Crop/Variety -> Season or month"),
    "suitable_for": ("উপযোগী", "Crop/Variety/Practice -> Region/Soil/condition"),
    "has_yield": ("ফলন", "Crop/Variety -> Value (yield with unit)"),
    "has_duration": ("জীবনকাল", "Crop/Variety -> Value (days to maturity)"),
    "deficiency_causes": ("ঘাটতিতে হয়", "Nutrient -> Symptom"),
    "applied_at": ("প্রয়োগের সময়", "Chemical/Fertilizer/Practice -> GrowthStage/time"),
    "part_of": ("অংশ", "Practice -> broader Practice (e.g. IPM component, step of pond preparation)"),
    "applied_to": ("প্রয়োগ করা হয়", "Fertilizer/Chemical/Practice -> Crop/Livestock/Fish/Soil it is applied to"),
    "uses": ("ব্যবহার করা হয়", "Practice -> Chemical/Fertilizer/Equipment/feed/material it uses (amount in qualifiers)"),
    "causes": ("ঘটায়", "condition/Practice/Pest/Nutrient excess -> problem or effect it causes"),
    "reduces": ("কমায়", "Practice/Chemical/Variety -> problem, loss or risk it reduces"),
    "improves": ("বাড়ায়/উন্নত করে", "Practice/Fertilizer -> property it improves (soil fertility, yield, quality)"),
    "has_property": ("বৈশিষ্ট্য", "any entity -> Value; qualifiers.attribute names the property (threshold, cost, "
                                  "profit, temperature, spacing, seed rate, depth, pH ...)"),
    "other": ("অন্যান্য", "anything important that fits none of the above; put the predicate in qualifiers.predicate"),
}

SYSTEM = f"""You build a Bengali agricultural knowledge graph from official Bangladeshi extension text.
Extract the actionable agronomic facts stated in the TEXT as (head, relation, tail) triples.

ENTITIES
- Short canonical noun phrases (1-5 words), never sentences, instructions or explanations.
  Good: "ধান", "ব্লাস্ট রোগ", "ট্রাইসাইক্লাজল", "বোরো মৌসুম", "পাতায় বাদামী দাগ". Bad: "রোগমুক্ত বীজ ব্যবহার করুন".
- Write names in Bengali as in the text; if the text also gives an English/scientific name, put it in head_en/tail_en.
  If the text names something only in English (e.g. "Stem Rust"), use that name.
- Lists MUST be split: "সরিষা, পাট ও আমন ধান" -> three separate triples, one per crop.
- Use the specific crop/disease the text is about rather than generic words like "ফসল" or "রোগ".
- Types: {", ".join(ENTITY_TYPES)}.

RELATIONS (exact keys, direction is head -> tail)
{chr(10).join(f"  {k}: {v[1]}" for k, v in RELATIONS.items())}
- prevented_by / controlled_by always start from the Disease/Pest/Weed, never from a Practice.
- Use "other" only for an important agronomic fact no key fits; set qualifiers.predicate to a short Bengali verb.
- Skip generic benefits, motivation and background (e.g. "মাছ চাষ পারিবারিক পুষ্টি পূরণ করে").

- Numeric facts (spacing, seed rate, threshold, cost, temperature) -> has_property with qualifiers.attribute,
  tail = the value with its unit, e.g. কার্বন ডাই অক্সাইড has_property "১৬ mg/L এর বেশি" {{"attribute": "বিষাক্ত মাত্রা (মাছের জন্য)"}}.

QUALIFIERS: dose, unit, timing, interval, method, condition, season, region, attribute, predicate. Copy numbers, units and
chemical doses EXACTLY as written (e.g. {{"dose": "২ গ্রাম", "unit": "প্রতি লিটার পানিতে", "interval": "১০ দিন পর পর"}}).

EVIDENCE: the shortest verbatim span of the TEXT supporting the triple.
Use ONLY what the TEXT states. No outside knowledge. No near-duplicate triples. Return [] if nothing fits.

EXAMPLE TEXT: "ধানের ব্লাস্ট রোগ Pyricularia oryzae ছত্রাকের কারণে হয়। পাতায় চোখের আকৃতির দাগ দেখা যায়। ট্রাইসাইক্লাজল
৭৫ ডব্লিউপি প্রতি লিটার পানিতে ০.৮ গ্রাম মিশিয়ে ছিটাতে হবে। ব্রি ধান২৮ এ রোগ কম হয়।"
EXAMPLE OUTPUT triples:
  ব্লাস্ট রোগ[Disease] affects ধান[Crop]
  ব্লাস্ট রোগ[Disease] caused_by Pyricularia oryzae[Pathogen]
  ব্লাস্ট রোগ[Disease] has_symptom পাতায় চোখের আকৃতির দাগ[Symptom]
  ব্লাস্ট রোগ[Disease] controlled_by ট্রাইসাইক্লাজল ৭৫ ডব্লিউপি[Chemical] {{"dose":"০.৮ গ্রাম","unit":"প্রতি লিটার পানিতে","method":"ছিটাতে হবে"}}
  ব্রি ধান২৮[Variety] variety_of ধান[Crop]
  ব্রি ধান২৮[Variety] resistant_to ব্লাস্ট রোগ[Disease] {{"condition":"এ রোগ কম হয়"}}

Return JSON: {{"triples": [{{"head": "", "head_type": "", "head_en": "", "relation": "", "tail": "",
"tail_type": "", "tail_en": "", "qualifiers": {{}}, "evidence": ""}}]}}"""


def _user_prompt(fact) -> str:
    chems = db.j(fact["chemicals"], [])
    hint = f"\nCHEMICALS NAMED IN SOURCE (canonical): {', '.join(chems)}" if chems else ""
    return f"CATEGORY: {fact['category']}\nSOURCE: {fact['citation']}{hint}\n\nTEXT:\n{fact['text']}"


_ent_lock = threading.Lock()


def entity_id(c, name: str, etype: str, alias: str = "") -> int | None:
    name = (name or "").strip()
    if not name:
        return None
    etype = etype if etype in ENTITY_TYPES else "Other"
    canon = None
    if etype in ("Chemical", "Fertilizer", "Nutrient"):
        canon = canonical_chemical(name) or (canonical_chemical(alias) if alias else None)
    key = norm(canon or name)
    if not key:
        return None
    with _ent_lock:
        row = c.execute("SELECT id, aliases FROM entities WHERE norm=? AND type=?", (key, etype)).fetchone()
        if row:
            al = set(db.j(row["aliases"], []))
            new = {a for a in (name, alias, canon) if a} - al
            if new:
                c.execute("UPDATE entities SET aliases=? WHERE id=?", (db.dumps(sorted(al | new)), row["id"]))
            return row["id"]
        cur = c.execute("INSERT INTO entities(name, norm, type, aliases) VALUES(?,?,?,?)",
                        (name, key, etype, db.dumps(sorted({a for a in (name, alias, canon) if a}))))
        return cur.lastrowid


def _evidence_score(evidence: str, text: str) -> float:
    """1.0 if evidence is a verbatim span of the source; else token-overlap ratio."""
    if not evidence:
        return 0.0
    ne, nt = norm(evidence), norm(text)
    if ne and ne in nt:
        return 1.0
    et = set(ne.split())
    return round(len(et & set(nt.split())) / max(1, len(et)), 3)


def extract_fact(fact) -> int:
    res = llm.openai_chat(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _user_prompt(fact)}],
        model=config.EXTRACT_MODEL, json_mode=True, max_tokens=6000,
    )
    try:
        items = json.loads(res.text).get("triples", [])
    except json.JSONDecodeError:
        items = []
    n = 0
    with db.tx() as c:
        for t in items:
            rel = t.get("relation", "other")
            rel = rel if rel in RELATIONS else "other"
            h = entity_id(c, t.get("head", ""), t.get("head_type", "Other"), t.get("head_en", ""))
            tl = entity_id(c, t.get("tail", ""), t.get("tail_type", "Other"), t.get("tail_en", ""))
            if not h or not tl or h == tl:
                continue
            quals = {k: v for k, v in (t.get("qualifiers") or {}).items() if v not in ("", None, [], {})}
            c.execute(
                """INSERT INTO triples(head_id, relation, tail_id, qualifiers, evidence, fact_id, confidence, model)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (h, rel, tl, db.dumps(quals), t.get("evidence", ""), fact["id"],
                 _evidence_score(t.get("evidence", ""), fact["text"]), res.model),
            )
            n += 1
        c.execute("UPDATE facts SET extracted=1 WHERE id=?", (fact["id"],))
    return n


def run(limit: int | None = None, workers: int = 8, fact_ids: list[int] | None = None,
        progress=None) -> dict:
    db.init()
    if fact_ids:
        facts = db.q(f"SELECT * FROM facts WHERE id IN ({','.join('?' * len(fact_ids))})", fact_ids)
    else:
        sql = "SELECT * FROM facts WHERE extracted=0 ORDER BY id"
        facts = db.q(sql + (f" LIMIT {int(limit)}" if limit else ""))
    stats = {"facts": len(facts), "triples": 0, "errors": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(extract_fact, f): f["id"] for f in facts}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                stats["triples"] += fu.result()
            except Exception as e:  # noqa: BLE001
                stats["errors"] += 1
                print(f"fact {futs[fu]} failed: {e}")
            if progress:
                progress(i, len(facts))
    return stats
