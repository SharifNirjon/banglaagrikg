"""Two retrievers over the same source facts:
- VectorIndex: flat-text dense RAG over fact chunks (KrishokBondhu-style baseline)
- KGIndex:     graph retrieval: dense triple seeds + entity linking + k-hop expansion + path bonus
"""
from __future__ import annotations

import itertools
import json
import math
import threading
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from . import config, db
from .embed import embed, embed_one
from .extract import RELATIONS
from .textnorm import norm

CHUNK_CHARS = 700
# generic words that must not act as linked entities (they connect everything)
GENERIC = {norm(w) for w in [
    "সার", "ফসল", "রোগ", "পোকা", "গাছ", "জমি", "মাটি", "বীজ", "চাষ", "পানি", "ফলন", "জাত", "মাছ", "পুকুর",
    "কৃষক", "প্রয়োগ", "সার প্রয়োগ", "ব্যবস্থাপনা", "দমন", "রাসায়নিক সার", "বালাইনাশক", "কীটনাশক", "ছত্রাকনাশক",
    "রোগবালাই", "ভাইরাসজনিত রোগ", "ছত্রাকজনিত রোগ", "ব্যাকটেরিয়াজনিত রোগ", "পোকামাকড়", "আগাছা", "সবজি",
    "crop", "fertilizer", "disease", "pest", "plant", "soil", "seed", "water", "yield", "variety", "fish",
]}


def chunk_text(text: str) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > CHUNK_CHARS:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class Hit:
    kind: str                 # chunk | triple
    text: str
    score: float
    fact_id: int
    citation: str
    triple_id: int | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return self.__dict__


# ------------------------------------------------------------------ vector RAG
class VectorIndex:
    def __init__(self):
        self.vecs = None
        self.meta: list[dict] = []

    @property
    def path(self):
        return config.INDEX_DIR / "chunks"

    def build(self) -> int:
        meta = []
        for f in db.q("SELECT id, text, citation FROM facts ORDER BY id"):
            for ch in chunk_text(f["text"]):
                meta.append({"fact_id": f["id"], "text": ch, "citation": f["citation"]})
        vecs = embed([m["text"] for m in meta])
        np.save(self.path.with_suffix(".npy"), vecs)
        self.path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
        self.vecs, self.meta = vecs, meta
        return len(meta)

    def load(self) -> bool:
        if self.vecs is not None:
            return True
        if not self.path.with_suffix(".npy").exists():
            return False
        self.vecs = np.load(self.path.with_suffix(".npy"))
        self.meta = json.loads(self.path.with_suffix(".json").read_text(encoding="utf8"))
        return True

    def search(self, question: str, k: int | None = None, qvec=None) -> list[Hit]:
        if not self.load():
            raise RuntimeError("vector index not built (run: python -m bakg.cli build-index)")
        k = k or config.TOP_K_CHUNKS
        qv = qvec if qvec is not None else embed_one(question)
        s = self.vecs @ qv
        idx = np.argsort(-s)[:k]
        return [Hit("chunk", self.meta[i]["text"], float(s[i]), self.meta[i]["fact_id"],
                    self.meta[i]["citation"]) for i in idx]


# ------------------------------------------------------------------ KG RAG
def verbalize(r) -> str:
    rel = RELATIONS.get(r["relation"], (r["relation"],))[0]
    quals = db.j(r["qualifiers"], {}) or {}
    if r["relation"] == "other" and quals.get("predicate"):
        rel = quals.pop("predicate")
    q = "; ".join(f"{k}: {v}" for k, v in quals.items())
    return f"{r['head']} —{rel}→ {r['tail']}" + (f" ({q})" if q else "")


TRIPLE_SQL = """
SELECT t.id, t.relation, t.qualifiers, t.status, t.fact_id, t.head_id, t.tail_id, t.evidence,
       h.name AS head, h.type AS head_type, tl.name AS tail, tl.type AS tail_type, f.citation
FROM triples t JOIN entities h ON h.id=t.head_id JOIN entities tl ON tl.id=t.tail_id
JOIN facts f ON f.id=t.fact_id
"""


class KGIndex:
    def __init__(self):
        self.lock = threading.Lock()
        self.vecs = None
        self.ids: list[int] = []
        self.rows: dict[int, dict] = {}
        self.g: nx.MultiDiGraph | None = None
        self.ent_names: list[tuple[str, int]] = []
        self.version = None

    @property
    def path(self):
        return config.INDEX_DIR / "triples"

    def build(self) -> int:
        rows = db.q(TRIPLE_SQL + " ORDER BY t.id")
        texts = [verbalize(r) for r in rows]
        vecs = embed(texts) if texts else np.zeros((0, 1), np.float32)
        np.save(self.path.with_suffix(".npy"), vecs)
        self.path.with_suffix(".json").write_text(json.dumps([r["id"] for r in rows]), encoding="utf8")
        self.version = None
        self.vecs = None
        return len(rows)

    def _db_version(self):
        return (db.scalar("SELECT count(*) FROM triples"), db.scalar("SELECT max(id) FROM triple_reviews"))

    def load(self) -> bool:
        with self.lock:
            v = self._db_version()
            if self.vecs is not None and v == self.version:
                return True
            if not self.path.with_suffix(".npy").exists():
                return False
            all_vecs = np.load(self.path.with_suffix(".npy"))
            all_ids = json.loads(self.path.with_suffix(".json").read_text(encoding="utf8"))
            allowed = ("accepted",) if config.KG_TRIPLE_FILTER == "accepted" else ("accepted", "pending")
            rows = {r["id"]: dict(r) for r in db.q(TRIPLE_SQL + f" WHERE t.status IN ({','.join('?'*len(allowed))})", allowed)}
            keep = [i for i, tid in enumerate(all_ids) if tid in rows]
            self.vecs = all_vecs[keep] if keep else np.zeros((0, all_vecs.shape[1] if all_vecs.ndim == 2 else 1), np.float32)
            self.ids = [all_ids[i] for i in keep]
            self.rows = rows
            for r in rows.values():
                r["text"] = verbalize(r)
            g = nx.MultiDiGraph()
            for r in rows.values():
                g.add_edge(r["head_id"], r["tail_id"], key=r["id"])
            self.g = g
            names = []
            for e in db.q("SELECT id, norm, aliases FROM entities"):
                if e["id"] not in g:
                    continue
                for a in {e["norm"], *map(norm, db.j(e["aliases"], []))}:
                    if len(a) >= 3:
                        names.append((a, e["id"]))
            names.sort(key=lambda x: -len(x[0]))
            self.ent_names = names
            self.version = v
            return True

    def link_entities(self, question: str, max_n: int = 8) -> list[int]:
        """Lexical entity linking: longest normalized names found in the question (generic words skipped)."""
        qn = f" {norm(question)} "
        found: list[int] = []
        covered: list[tuple[int, int]] = []
        for name, eid in self.ent_names:
            if name in GENERIC:
                continue
            pos = qn.find(name)
            if pos < 0 or eid in found:
                continue
            # must start at a word boundary; Bengali case suffixes after the name are fine (ধানের, পটলে)
            if qn[pos - 1:pos].strip():
                continue
            span = (pos, pos + len(name))
            if any(s <= span[0] and span[1] <= e for s, e in covered):  # inside a longer match
                continue
            found.append(eid)
            covered.append(span)
            if len(found) >= max_n:
                break
        return found

    def specificity(self, eid: int) -> float:
        """1.0 for rare entities, -> ~0.3 for hubs (IDF-like)."""
        deg = self.g.degree(eid) if eid in self.g else 1
        return 1.0 / (1.0 + math.log1p(deg) / 3)

    def _incident(self, eid: int) -> list[int]:
        g = self.g
        out = [k for _, _, k in g.out_edges(eid, keys=True)] + [k for _, _, k in g.in_edges(eid, keys=True)]
        return out

    def search(self, question: str, k: int | None = None, qvec=None) -> tuple[list[Hit], dict]:
        if not self.load():
            raise RuntimeError("KG index not built (run: python -m bakg.cli build-index)")
        k = k or config.TOP_K_TRIPLES
        if not self.ids:
            return [], {"linked": []}
        qv = qvec if qvec is not None else embed_one(question)
        sims = self.vecs @ qv
        sim_of = dict(zip(self.ids, sims.tolist()))

        # 1) dense seeds
        hop_of: dict[int, int] = {}
        for i in np.argsort(-sims)[: 4 * k]:
            hop_of[self.ids[i]] = 0

        # 2) entity anchors: lexical links; if none, entities of the best dense hits
        linked = self.link_entities(question)
        anchors = {e: self.specificity(e) for e in linked}
        if not anchors:
            for tid in list(hop_of)[:3]:
                for e in (self.rows[tid]["head_id"], self.rows[tid]["tail_id"]):
                    anchors.setdefault(e, 0.5 * self.specificity(e))

        # 3) k-hop expansion from anchors (hubs keep only their most question-similar edges)
        frontier, seen = set(anchors), set(anchors)
        for hop in range(config.KG_HOPS):
            nxt = set()
            for eid in frontier:
                inc = self._incident(eid)
                if len(inc) > 150:
                    inc = sorted(inc, key=lambda t: -sim_of.get(t, 0))[:60 if hop == 0 else 20]
                for tid in inc:
                    hop_of[tid] = min(hop_of.get(tid, hop), hop)
                    r = self.rows[tid]
                    nxt |= {r["head_id"], r["tail_id"]}
            frontier = nxt - seen
            seen |= nxt

        # 4) score: similarity + anchor bonus (scaled by entity specificity) - hop penalty - off-topic penalty
        cand: dict[int, float] = {}
        for tid, hop in hop_of.items():
            r = self.rows[tid]
            ends = [anchors[e] for e in (r["head_id"], r["tail_id"]) if e in anchors]
            s = sim_of.get(tid, 0.0) - 0.04 * hop
            if ends:
                s += 0.15 * max(ends) + (0.03 if len(ends) == 2 else 0.0)
            elif linked:
                s -= 0.06
            cand[tid] = s

        # 5) source coherence: triples whose source fact has several strong matches rise together
        by_fact: dict[int, list[float]] = {}
        for tid, s in cand.items():
            by_fact.setdefault(self.rows[tid]["fact_id"], []).append(s)
        fact_q = {f: sum(sorted(v, reverse=True)[:3]) / 3 for f, v in by_fact.items()}
        for tid in cand:
            cand[tid] = 0.8 * cand[tid] + 0.2 * fact_q[self.rows[tid]["fact_id"]]

        # multi-hop: paths that connect two linked entities get a bonus
        path_edges: set[int] = set()
        if len(linked) >= 2:
            ug = self.g.to_undirected(as_view=True)
            for a, b in itertools.combinations(linked[:5], 2):
                try:
                    p = nx.shortest_path(ug, a, b)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                if len(p) - 1 > 3:
                    continue
                for u, v in zip(p, p[1:]):
                    ks = list(self.g.get_edge_data(u, v, default={}).keys()) + \
                         list(self.g.get_edge_data(v, u, default={}).keys())
                    best = max(ks, key=lambda t: sim_of.get(t, 0)) if ks else None
                    if best:
                        path_edges.add(best)
        for tid in path_edges:
            cand[tid] = cand.get(tid, sim_of.get(tid, 0)) + 0.12

        # identical statements extracted from several guides: keep the best-scoring copy only
        top, seen_text = [], set()
        for t, s in sorted(cand.items(), key=lambda x: -x[1]):
            if self.rows[t]["text"] in seen_text:
                continue
            seen_text.add(self.rows[t]["text"])
            top.append((t, s))
            if len(top) >= k:
                break
        hits = [Hit("triple", self.rows[t]["text"], s, self.rows[t]["fact_id"], self.rows[t]["citation"],
                    triple_id=t, extra={"status": self.rows[t]["status"], "path": t in path_edges,
                                        "evidence": self.rows[t].get("evidence", "")})
                for t, s in top]
        return hits, {"linked": linked, "path_edges": sorted(path_edges)}


VECTOR = VectorIndex()
KG = KGIndex()


def build_all() -> dict:
    return {"chunks": VECTOR.build(), "triples": KG.build()}
