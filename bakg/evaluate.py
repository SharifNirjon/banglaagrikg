"""Evaluation runs: questions x modes -> results, resumable, run in a background thread."""
from __future__ import annotations

import csv
import io
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import config, db, metrics, pipelines

_running: dict[int, threading.Event] = {}  # run_id -> cancel flag


def create_run(name: str, set_name: str, modes: list[str], limit: int | None = None,
               use_judge: bool = False, status_filter: str = "accepted") -> int:
    """status_filter: 'accepted' (human-verified only) or 'non_rejected' (accepted + pending drafts)."""
    cond = "status='accepted'" if status_filter == "accepted" else "status!='rejected'"
    qs = db.q(f"SELECT id FROM questions WHERE set_name=? AND {cond} ORDER BY id"
              + (f" LIMIT {int(limit)}" if limit else ""), (set_name,))
    cfg = {
        "question_ids": [r["id"] for r in qs], "use_judge": use_judge,
        "slm_model": config.SLM_MODEL, "slm_backend": config.SLM_BACKEND, "llm_model": config.LLM_MODEL,
        "embed": f"{config.EMBED_BACKEND}:{config.EMBED_MODEL}", "top_k_chunks": config.TOP_K_CHUNKS,
        "top_k_triples": config.TOP_K_TRIPLES, "kg_hops": config.KG_HOPS, "kg_filter": config.KG_TRIPLE_FILTER,
        "triples_in_kg": db.scalar("SELECT count(*) FROM triples WHERE status!='rejected'"),
    }
    with db.tx() as c:
        cur = c.execute("INSERT INTO runs(name,set_name,modes,config,total) VALUES(?,?,?,?,?)",
                        (name, set_name, db.dumps(modes), db.dumps(cfg), len(qs) * len(modes)))
        return cur.lastrowid


def _one(run_id: int, q, mode: str, use_judge: bool):
    if db.q1("SELECT 1 FROM results WHERE run_id=? AND question_id=? AND mode=? AND error IS NULL",
             (run_id, q["id"], mode)):
        return
    try:
        res = pipelines.answer(q["question"], mode, gold_fact_id=q["gold_fact_id"])
        m = metrics.score(q, res)
        if use_judge:
            m.update(metrics.judge(q, res["answer"]))
        row = (res["answer"], db.dumps({"hits": res["hits"], "sources": res["sources"],
                                        "linked": res["linked_entities"]}),
               res["latency_ms"], res["prompt_tokens"], res["completion_tokens"], res["cost"], db.dumps(m), None)
    except Exception as e:  # noqa: BLE001
        row = ("", "{}", None, None, None, None, "{}", f"{type(e).__name__}: {e}")
    with db.tx() as c:
        c.execute("""INSERT INTO results(run_id,question_id,mode,answer,retrieved,latency_ms,prompt_tokens,
                     completion_tokens,cost,metrics,error) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                     ON CONFLICT(run_id,question_id,mode) DO UPDATE SET answer=excluded.answer,
                     retrieved=excluded.retrieved, latency_ms=excluded.latency_ms,
                     prompt_tokens=excluded.prompt_tokens, completion_tokens=excluded.completion_tokens,
                     cost=excluded.cost, metrics=excluded.metrics, error=excluded.error""",
                  (run_id, q["id"], mode, *row))
        c.execute("UPDATE runs SET progress=(SELECT count(*) FROM results WHERE run_id=?) WHERE id=?",
                  (run_id, run_id))


def execute(run_id: int) -> None:
    run = db.q1("SELECT * FROM runs WHERE id=?", (run_id,))
    cfg = db.j(run["config"], {})
    modes = db.j(run["modes"], [])
    ids = cfg["question_ids"]
    qs = db.q(f"SELECT * FROM questions WHERE id IN ({','.join('?' * len(ids))})", ids) if ids else []
    cancel = _running.setdefault(run_id, threading.Event())
    with db.tx() as c:
        c.execute("UPDATE runs SET status='running', error=NULL WHERE id=?", (run_id,))
    try:
        slm_modes = [m for m in modes if m.startswith("slm")]
        llm_modes = [m for m in modes if not m.startswith("slm")]
        # SLM on a CPU box: one request at a time; API models in parallel
        slm_pool = ThreadPoolExecutor(max_workers=config.SLM_CONCURRENCY)
        llm_pool = ThreadPoolExecutor(max_workers=6)
        futs = []
        for q in qs:
            for m in slm_modes:
                futs.append(slm_pool.submit(lambda q=q, m=m: None if cancel.is_set() else _one(run_id, q, m, cfg["use_judge"])))
            for m in llm_modes:
                futs.append(llm_pool.submit(lambda q=q, m=m: None if cancel.is_set() else _one(run_id, q, m, cfg["use_judge"])))
        for f in futs:
            f.result()
        slm_pool.shutdown()
        llm_pool.shutdown()
        status = "cancelled" if cancel.is_set() else "done"
        with db.tx() as c:
            c.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))
    except Exception:  # noqa: BLE001
        with db.tx() as c:
            c.execute("UPDATE runs SET status='failed', error=? WHERE id=?", (traceback.format_exc()[-2000:], run_id))
    finally:
        _running.pop(run_id, None)


def start_background(run_id: int) -> None:
    _running[run_id] = threading.Event()
    threading.Thread(target=execute, args=(run_id,), daemon=True).start()


def cancel(run_id: int) -> None:
    if run_id in _running:
        _running[run_id].set()


def export_csv(run_id: int) -> str:
    rows = db.q("""SELECT r.*, q.question, q.gold_answer, q.qtype, q.set_name FROM results r
                   JOIN questions q ON q.id=r.question_id WHERE r.run_id=? ORDER BY r.question_id, r.mode""",
                (run_id,))
    buf = io.StringIO()
    keys = metrics.NUMERIC_KEYS
    w = csv.writer(buf)
    w.writerow(["question_id", "set", "qtype", "mode", "question", "gold_answer", "answer", "latency_ms",
                "prompt_tokens", "completion_tokens", "cost", "error", *keys])
    for r in rows:
        m = db.j(r["metrics"], {})
        w.writerow([r["question_id"], r["set_name"], r["qtype"], r["mode"], r["question"], r["gold_answer"],
                    r["answer"], r["latency_ms"], r["prompt_tokens"], r["completion_tokens"], r["cost"],
                    r["error"], *[m.get(k) for k in keys]])
    return buf.getvalue()
