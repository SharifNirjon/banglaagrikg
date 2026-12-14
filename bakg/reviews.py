"""Human verification of triples and benchmark questions + agreement statistics (RQ1)."""
from __future__ import annotations

from collections import Counter, defaultdict

from . import db
from .extract import entity_id

TRIPLE_ERRORS = ["wrong_entity", "wrong_relation", "wrong_direction", "wrong_qualifier",
                 "not_in_source", "too_vague", "duplicate", "other"]


def _recompute_triple(c, triple_id: int) -> None:
    """Status = majority over reviews (ties -> pending). 'edited' counts as accept of the corrected triple."""
    vs = [r["verdict"] for r in c.execute("SELECT verdict FROM triple_reviews WHERE triple_id=?", (triple_id,))]
    pos = sum(v in ("correct", "edited") for v in vs)
    neg = sum(v == "incorrect" for v in vs)
    status = "pending" if not vs or pos == neg else ("accepted" if pos > neg else "rejected")
    c.execute("UPDATE triples SET status=? WHERE id=?", (status, triple_id))


def review_triple(triple_id: int, annotator: str, verdict: str, error_type: str = "", note: str = "",
                  edit: dict | None = None) -> None:
    with db.tx() as c:
        if verdict == "edited" and edit:
            t = c.execute("SELECT * FROM triples WHERE id=?", (triple_id,)).fetchone()
            h = entity_id(c, edit["head"], edit["head_type"]) if edit.get("head") else t["head_id"]
            tl = entity_id(c, edit["tail"], edit["tail_type"]) if edit.get("tail") else t["tail_id"]
            c.execute("UPDATE triples SET head_id=?, tail_id=?, relation=?, qualifiers=? WHERE id=?",
                      (h, tl, edit.get("relation") or t["relation"],
                       db.dumps(edit.get("qualifiers", db.j(t["qualifiers"], {}))), triple_id))
        c.execute("""INSERT INTO triple_reviews(triple_id, annotator, verdict, error_type, edit, note)
                     VALUES(?,?,?,?,?,?) ON CONFLICT(triple_id, annotator) DO UPDATE SET verdict=excluded.verdict,
                     error_type=excluded.error_type, edit=excluded.edit, note=excluded.note,
                     created_at=CURRENT_TIMESTAMP""",
                  (triple_id, annotator, verdict, error_type, db.dumps(edit) if edit else None, note))
        _recompute_triple(c, triple_id)


def next_triples(annotator: str, n: int = 1, mode: str = "sample", focus: str = "") -> list:
    """Triples this annotator has not reviewed yet.
    mode=sample  : random order (unbiased precision estimate)
    mode=overlap : triples already reviewed by someone else (to build an agreement set)
    mode=gold    : triples used as gold evidence by BanglaAgriQA questions (must be verified)"""
    base = """SELECT t.id FROM triples t WHERE NOT EXISTS
              (SELECT 1 FROM triple_reviews r WHERE r.triple_id=t.id AND r.annotator=?)"""
    args: list = [annotator]
    if mode == "overlap":
        base += " AND EXISTS (SELECT 1 FROM triple_reviews r WHERE r.triple_id=t.id AND r.annotator!=?)"
        args.append(annotator)
    elif mode == "gold":
        ids = set()
        for r in db.q("SELECT gold_triples FROM questions WHERE set_name='banglaagriqa' AND status!='rejected'"):
            ids |= set(db.j(r["gold_triples"], []))
        if not ids:
            return []
        base += f" AND t.id IN ({','.join(map(str, ids))})"
    if focus:
        base += " AND t.relation=?"
        args.append(focus)
    base += " ORDER BY " + ("t.id" if mode == "gold" else "random()") + f" LIMIT {int(n)}"
    return [r["id"] for r in db.q(base, args)]


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(items: list[list[str]]) -> float | None:
    """items: list of rating lists (same number of raters per item)."""
    items = [it for it in items if len(it) >= 2]
    if not items:
        return None
    m = len(items[0])
    items = [it for it in items if len(it) == m]
    cats = sorted({v for it in items for v in it})
    N = len(items)
    p_j = {c: sum(it.count(c) for it in items) / (N * m) for c in cats}
    P_i = [(sum(it.count(c) ** 2 for c in cats) - m) / (m * (m - 1)) for it in items]
    Pbar, Pe = sum(P_i) / N, sum(v * v for v in p_j.values())
    return None if Pe == 1 else (Pbar - Pe) / (1 - Pe)


def triple_stats() -> dict:
    """RQ1 numbers: extraction precision (first-review, unbiased if sampled randomly), errors, agreement."""
    rows = db.q("SELECT triple_id, annotator, verdict, error_type FROM triple_reviews ORDER BY id")
    by_t: dict[int, dict[str, str]] = defaultdict(dict)
    errors = Counter()
    for r in rows:
        by_t[r["triple_id"]][r["annotator"]] = r["verdict"]  # correct | edited | incorrect
        if r["verdict"] in ("incorrect", "edited"):
            errors[r["error_type"] or "unspecified"] += 1
    first = [next(iter(d.values())) for d in by_t.values()]
    edited = db.scalar("SELECT count(DISTINCT triple_id) FROM triple_reviews WHERE verdict='edited'") or 0
    annotators = sorted({r["annotator"] for r in rows})
    pairs = []
    for i, a in enumerate(annotators):
        for b in annotators[i + 1:]:
            common = [t for t, d in by_t.items() if a in d and b in d]
            if common:
                pairs.append({"a": a, "b": b, "n": len(common),
                              "kappa": cohen_kappa([by_t[t][a] for t in common], [by_t[t][b] for t in common]),
                              "agree": sum(by_t[t][a] == by_t[t][b] for t in common) / len(common)})
    multi = [list(d.values()) for d in by_t.values() if len(d) >= 2]
    per_rel = db.q("""SELECT t.relation, count(*) n, sum(t.status='accepted') acc, sum(t.status='rejected') rej
                      FROM triples t WHERE EXISTS (SELECT 1 FROM triple_reviews r WHERE r.triple_id=t.id)
                      GROUP BY t.relation ORDER BY n DESC""")
    return {
        "reviewed": len(by_t),
        "total": db.scalar("SELECT count(*) FROM triples"),
        # first review per triple; unbiased when reviewed in 'sample' (random) mode
        "precision_strict": (sum(v == "correct" for v in first) / len(first)) if first else None,
        "precision_lenient": (sum(v in ("correct", "edited") for v in first) / len(first)) if first else None,
        "edited": edited,
        "errors": errors.most_common(),
        "pairs": pairs,
        "fleiss": fleiss_kappa(multi),
        "multi_n": len(multi),
        "per_relation": [dict(r) for r in per_rel],
        "status": {r["status"]: r["n"] for r in db.q("SELECT status, count(*) n FROM triples GROUP BY status")},
    }


def review_question(qid: int, annotator: str, verdict: str, note: str = "", question: str | None = None,
                    answer: str | None = None) -> None:
    with db.tx() as c:
        if verdict == "edited":
            c.execute("UPDATE questions SET question=COALESCE(?, question), gold_answer=COALESCE(?, gold_answer) "
                      "WHERE id=?", (question or None, answer or None, qid))
        c.execute("""INSERT INTO question_reviews(question_id, annotator, verdict, note) VALUES(?,?,?,?)
                     ON CONFLICT(question_id, annotator) DO UPDATE SET verdict=excluded.verdict, note=excluded.note,
                     created_at=CURRENT_TIMESTAMP""", (qid, annotator, verdict, note))
        vs = [r["verdict"] for r in c.execute("SELECT verdict FROM question_reviews WHERE question_id=?", (qid,))]
        pos, neg = sum(v in ("accept", "edited") for v in vs), sum(v == "reject" for v in vs)
        status = "pending" if pos == neg else ("accepted" if pos > neg else "rejected")
        c.execute("UPDATE questions SET status=? WHERE id=?", (status, qid))


def question_stats() -> dict:
    rows = db.q("SELECT question_id, annotator, verdict FROM question_reviews")
    by_q: dict[int, dict] = defaultdict(dict)
    for r in rows:
        by_q[r["question_id"]][r["annotator"]] = "reject" if r["verdict"] == "reject" else "accept"
    multi = [list(d.values()) for d in by_q.values() if len(d) >= 2]
    counts = db.q("""SELECT qtype, status, count(*) n FROM questions WHERE set_name='banglaagriqa'
                     GROUP BY qtype, status""")
    return {"fleiss": fleiss_kappa(multi), "multi_n": len(multi), "counts": [dict(r) for r in counts]}
