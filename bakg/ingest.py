"""Load KrishokChat into the facts table (KG extraction source) and import its eval sets."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import httpx

from . import config, db

FILES = [
    "general_qa/full.jsonl", "general_qa/test.jsonl",
    "treatment_qa/full.jsonl", "treatment_qa/test.jsonl",
    "treatment_qa/chemical_alias_dictionary.json",
    "semantic_units/units.jsonl",
    "farmer_benchmark/eval_350.jsonl", "farmer_benchmark/officer_verified_69.jsonl",
    "safety_qa/taxonomy.json", "safety_qa/slots.json",
]
GOOD_STATUS = {"verified", "translated", None}
MAX_FACT_CHARS = 3500


def download(force: bool = False) -> None:
    base = f"https://huggingface.co/datasets/{config.HF_DATASET}/resolve/main"
    for p in FILES:
        dst = config.RAW_DIR / p
        if dst.exists() and not force:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", p)
        with httpx.stream("GET", f"{base}/{p}", follow_redirects=True, timeout=300) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chem_names(trace) -> list[str]:
    out = []
    for c in trace or []:
        if isinstance(c, dict):
            out.append(c.get("canonical") or c.get("raw") or "")
        elif isinstance(c, str):
            out.append(c)
    return sorted({c for c in out if c})


def _merge_answers(answers: list[str]) -> str:
    """Distinct answers, dropping ones fully contained in a longer one."""
    uniq = sorted({a.strip() for a in answers if a and a.strip()}, key=len, reverse=True)
    kept: list[str] = []
    for a in uniq:
        if not any(a in k for k in kept):
            kept.append(a)
    text, total = [], 0
    for a in kept:
        if total + len(a) > MAX_FACT_CHARS:
            break
        text.append(a)
        total += len(a)
    return "\n\n".join(text)


def ingest_facts() -> int:
    """One fact per source node. A node can feed both General and Treatment QA; answers are merged."""
    db.init()
    groups: dict[str, list[dict]] = defaultdict(list)
    test_nodes: set[str] = set()
    for track in ("general", "treatment"):
        for r in read_jsonl(config.RAW_DIR / f"{track}_qa/full.jsonl"):
            if r.get("node_id") and r.get("answer_status") in GOOD_STATUS:
                r["_track"] = track
                groups[r["node_id"]].append(r)
        test_nodes |= {r["node_id"] for r in read_jsonl(config.RAW_DIR / f"{track}_qa/test.jsonl")}
    with db.tx() as c:
        for node_id, rs in groups.items():
            rs.sort(key=lambda r: r.get("dialect") != "standard")  # answers are dialect-frozen anyway
            r0 = rs[0]
            tracks = sorted({r["_track"] for r in rs})
            chems = sorted({ch for r in rs for ch in chem_names(r.get("chemical_trace"))})
            c.execute(
                """INSERT INTO facts(node_id, track, category, text, citation, publisher, source_md,
                   pages, chemicals, in_test) VALUES(?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(node_id) DO UPDATE SET track=excluded.track, text=excluded.text,
                   chemicals=excluded.chemicals, in_test=excluded.in_test""",
                (node_id, "+".join(tracks), r0.get("category"), _merge_answers([r["answer"] for r in rs]),
                 r0.get("citation"), r0.get("publisher"), r0.get("source_md"),
                 db.dumps(r0.get("source_pages")), db.dumps(chems), int(node_id in test_nodes)),
            )
    return len(groups)


def _fact_id(node_id: str | None):
    return db.scalar("SELECT id FROM facts WHERE node_id=?", (node_id,)) if node_id else None


def import_eval_sets() -> dict:
    """KrishokChat held-out sets, imported as already-accepted question sets."""
    db.init()
    counts = {}
    specs = [
        ("krishok_general_test", "general_qa/test.jsonl", "general"),
        ("krishok_treatment_test", "treatment_qa/test.jsonl", "treatment"),
    ]
    with db.tx() as c:
        for set_name, path, qtype in specs:
            if c.execute("SELECT count(*) FROM questions WHERE set_name=?", (set_name,)).fetchone()[0]:
                counts[set_name] = "already imported"  # keep ids stable: eval results reference them
                continue
            rows = read_jsonl(config.RAW_DIR / path)
            for r in rows:
                chems = chem_names(r.get("chemical_trace"))
                c.execute(
                    """INSERT INTO questions(set_name,qtype,question,gold_answer,gold_chemicals,gold_fact_id,
                       safety_critical,meta,status) VALUES(?,?,?,?,?,?,?,?,'accepted')""",
                    (set_name, qtype, r["question"], r["answer"], db.dumps(chems), _fact_id(r.get("node_id")),
                     int(qtype == "treatment"),
                     db.dumps({k: r.get(k) for k in ("dialect", "category", "qtype", "bloom", "citation", "cell_id")})),
                )
            counts[set_name] = len(rows)
        for set_name, path in (("farmer_eval_350", "farmer_benchmark/eval_350.jsonl"),
                               ("farmer_officer_69", "farmer_benchmark/officer_verified_69.jsonl")):
            p = config.RAW_DIR / path
            if not p.exists():
                continue
            if c.execute("SELECT count(*) FROM questions WHERE set_name=?", (set_name,)).fetchone()[0]:
                counts[set_name] = "already imported"
                continue
            rows = read_jsonl(p)
            for r in rows:
                c.execute(
                    """INSERT INTO questions(set_name,qtype,question,gold_answer,meta,status)
                       VALUES(?,?,?,?,?,'accepted')""",
                    (set_name, "farmer", r["question"], r.get("ground_truth") or r.get("answer", ""),
                     db.dumps({k: r.get(k) for k in ("row_id", "channel", "source")})),
                )
            counts[set_name] = len(rows)
    return counts
