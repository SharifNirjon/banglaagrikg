"""FastAPI web app: dashboard, ask/compare, KG explorer, triple review, benchmark review, evaluation."""
from __future__ import annotations

import secrets
import threading
import time
import traceback
from pathlib import Path

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import config, db, evaluate, llm, metrics, pipelines, reviews
from .extract import ENTITY_TYPES, RELATIONS
from .retrieval import KG, TRIPLE_SQL, verbalize

HERE = Path(__file__).parent
app = FastAPI(title="BanglaAgriKG", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
tpl = Jinja2Templates(directory=HERE / "templates")
tpl.env.globals.update(MODES=pipelines.MODES, RELATIONS=RELATIONS, ENTITY_TYPES=ENTITY_TYPES, cfg=config,
                       TRIPLE_ERRORS=reviews.TRIPLE_ERRORS)
tpl.env.filters["fromjson"] = lambda s: db.j(s, {})
tpl.env.filters["pct"] = lambda v: "–" if v is None else f"{100 * v:.1f}%"
tpl.env.filters["num"] = lambda v, d=3: "–" if v is None else f"{v:.{d}f}"
security = HTTPBasic()
db.init()


def user(creds: HTTPBasicCredentials = Depends(security)) -> str:
    pw = config.APP_USERS.get(creds.username)
    if not pw or not secrets.compare_digest(pw.encode(), creds.password.encode()):
        raise HTTPException(401, "auth required", headers={"WWW-Authenticate": "Basic"})
    return creds.username


def render(request: Request, name: str, **ctx):
    return tpl.TemplateResponse(request, name, ctx)


# ------------------------------------------------------------------ background jobs (extraction, index, QA gen)
JOBS: dict[str, dict] = {}


def _job(kind: str, fn, *args):
    if JOBS.get(kind, {}).get("status") == "running":
        return
    JOBS[kind] = {"status": "running", "started": time.time(), "progress": "", "result": None}

    def run():
        try:
            JOBS[kind]["result"] = fn(*args)
            JOBS[kind]["status"] = "done"
        except Exception:  # noqa: BLE001
            JOBS[kind]["status"] = "failed"
            JOBS[kind]["result"] = traceback.format_exc()[-1500:]
    threading.Thread(target=run, daemon=True).start()


@app.post("/jobs/{kind}")
def start_job(kind: str, u: str = Depends(user), limit: int = Form(0), workers: int = Form(8),
              n_single: int = Form(0), n_multi: int = Form(0), n_mixed: int = Form(0)):
    if kind == "extract":
        from . import extract

        def prog(i, n):
            JOBS["extract"]["progress"] = f"{i}/{n}"
        _job(kind, lambda: extract.run(limit=limit or None, workers=workers, progress=prog))
    elif kind == "index":
        from . import retrieval
        _job(kind, retrieval.build_all)
    elif kind == "generate":
        from . import benchmark
        _job(kind, benchmark.generate, n_single, n_multi, n_mixed)
    elif kind == "setup":
        from . import ingest
        _job(kind, lambda: (ingest.download(), ingest.ingest_facts(), ingest.import_eval_sets())[1:])
    return RedirectResponse("/", 303)


@app.get("/jobs", response_class=HTMLResponse)
def jobs(request: Request, u: str = Depends(user)):
    return render(request, "_jobs.html", jobs=JOBS)


# ------------------------------------------------------------------ dashboard
@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, u: str = Depends(user)):
    s = {
        "facts": db.scalar("SELECT count(*) FROM facts"),
        "extracted": db.scalar("SELECT count(*) FROM facts WHERE extracted=1"),
        "entities": db.scalar("SELECT count(*) FROM entities"),
        "triples": db.scalar("SELECT count(*) FROM triples"),
        "status": {r["status"]: r["n"] for r in db.q("SELECT status, count(*) n FROM triples GROUP BY status")},
        "reviews": db.scalar("SELECT count(*) FROM triple_reviews"),
        "sets": db.q("SELECT set_name, status, count(*) n FROM questions GROUP BY set_name, status ORDER BY set_name"),
        "rel": db.q("SELECT relation, count(*) n FROM triples GROUP BY relation ORDER BY n DESC"),
        "types": db.q("SELECT type, count(*) n FROM entities GROUP BY type ORDER BY n DESC"),
        "index_built": (config.INDEX_DIR / "triples.npy").exists(),
    }
    return render(request, "dashboard.html", s=s, jobs=JOBS, user=u)


@app.get("/health", response_class=HTMLResponse)
def health(request: Request, u: str = Depends(user)):
    return render(request, "_health.html", h=llm.health())


# ------------------------------------------------------------------ ask / compare
@app.get("/ask", response_class=HTMLResponse)
def ask(request: Request, q: str = "", u: str = Depends(user)):
    return render(request, "ask.html", q=q, modes=pipelines.DEFAULT_MODES, user=u)


@app.post("/ask", response_class=HTMLResponse)
def ask_run(request: Request, q: str = Form(...), modes: list[str] = Form(...), u: str = Depends(user)):
    return render(request, "_ask_slots.html", q=q, modes=modes)


@app.get("/ask/one", response_class=HTMLResponse)
def ask_one(request: Request, q: str, mode: str, u: str = Depends(user)):
    try:
        r = pipelines.answer(q, mode)
        chems = sorted(metrics.find_chemicals(r["answer"]))
        ctx_chems = metrics.find_chemicals("\n".join(h["text"] for h in r["hits"]))
        r["chems"] = [(c, c in ctx_chems) for c in chems]
        if r["linked_entities"]:
            r["linked_names"] = [db.scalar("SELECT name FROM entities WHERE id=?", (e,)) for e in r["linked_entities"]]
        return render(request, "_answer.html", r=r, error=None)
    except Exception as e:  # noqa: BLE001
        return render(request, "_answer.html", r={"mode": mode}, error=f"{type(e).__name__}: {e}")


# ------------------------------------------------------------------ KG explorer
@app.get("/kg", response_class=HTMLResponse)
def kg(request: Request, q: str = "", etype: str = "", u: str = Depends(user)):
    where, args = ["1=1"], []
    if q:
        where.append("(name LIKE ? OR aliases LIKE ?)")
        args += [f"%{q}%", f"%{q}%"]
    if etype:
        where.append("type=?")
        args.append(etype)
    ents = db.q(f"""SELECT e.*, (SELECT count(*) FROM triples t WHERE t.head_id=e.id OR t.tail_id=e.id) deg
                    FROM entities e WHERE {' AND '.join(where)} ORDER BY deg DESC LIMIT 100""", args)
    return render(request, "kg.html", ents=ents, q=q, etype=etype)


@app.get("/kg/entity/{eid}", response_class=HTMLResponse)
def entity(request: Request, eid: int, u: str = Depends(user)):
    e = db.q1("SELECT * FROM entities WHERE id=?", (eid,))
    if not e:
        raise HTTPException(404)
    rows = db.q(TRIPLE_SQL + " WHERE t.head_id=? OR t.tail_id=? ORDER BY t.relation LIMIT 500", (eid, eid))
    trs = [{**dict(r), "text": verbalize(r)} for r in rows]
    nodes = {eid: {"id": eid, "label": e["name"], "type": e["type"], "center": True}}
    edges = []
    for r in trs[:80]:
        for nid, nm, ty in ((r["head_id"], r["head"], r["head_type"]), (r["tail_id"], r["tail"], r["tail_type"])):
            nodes.setdefault(nid, {"id": nid, "label": nm, "type": ty})
        edges.append({"from": r["head_id"], "to": r["tail_id"], "label": RELATIONS.get(r["relation"], ("",))[0],
                      "status": r["status"]})
    return render(request, "entity.html", e=e, trs=trs, graph={"nodes": list(nodes.values()), "edges": edges})


# ------------------------------------------------------------------ triple review
def _triple_ctx(tid: int):
    t = db.q1(TRIPLE_SQL.replace("f.citation", "f.citation, f.text AS fact_text, f.node_id, "
                                 "t.confidence, t.model") + " WHERE t.id=?", (tid,))
    return t


@app.get("/review", response_class=HTMLResponse)
def review(request: Request, mode: str = "sample", focus: str = "", u: str = Depends(user)):
    ids = reviews.next_triples(u, 1, mode, focus)
    t = _triple_ctx(ids[0]) if ids else None
    siblings = []
    if t:
        siblings = [{**dict(r), "text": verbalize(r)} for r in
                    db.q(TRIPLE_SQL + " WHERE t.fact_id=? AND t.id!=? LIMIT 40", (t["fact_id"], t["id"]))]
    done = db.scalar("SELECT count(*) FROM triple_reviews WHERE annotator=?", (u,))
    return render(request, "review.html", t=t, mode=mode, focus=focus, done=done, user=u, siblings=siblings,
                  quals=db.j(t["qualifiers"], {}) if t else {})


@app.post("/review/{tid}")
def review_post(tid: int, verdict: str = Form(...), error_type: str = Form(""), note: str = Form(""),
                mode: str = Form("sample"), focus: str = Form(""), head: str = Form(""), head_type: str = Form(""),
                relation: str = Form(""), tail: str = Form(""), tail_type: str = Form(""),
                qualifiers: str = Form(""), u: str = Depends(user)):
    edit = None
    if verdict == "edited":
        edit = {"head": head, "head_type": head_type, "relation": relation, "tail": tail, "tail_type": tail_type,
                "qualifiers": db.j(qualifiers, {}) if qualifiers.strip() else {}}
    reviews.review_triple(tid, u, verdict, error_type, note, edit)
    return RedirectResponse(f"/review?mode={mode}&focus={focus}", 303)


@app.get("/review/stats", response_class=HTMLResponse)
def review_stats(request: Request, u: str = Depends(user)):
    return render(request, "review_stats.html", s=reviews.triple_stats(), qs=reviews.question_stats())


# ------------------------------------------------------------------ benchmark (BanglaAgriQA)
@app.get("/bench", response_class=HTMLResponse)
def bench(request: Request, set_name: str = "banglaagriqa", status: str = "", qtype: str = "", page: int = 0,
          u: str = Depends(user)):
    where, args = ["set_name=?"], [set_name]
    if status:
        where.append("status=?")
        args.append(status)
    if qtype:
        where.append("qtype=?")
        args.append(qtype)
    rows = db.q(f"SELECT * FROM questions WHERE {' AND '.join(where)} ORDER BY id LIMIT 50 OFFSET ?",
                (*args, page * 50))
    total = db.scalar(f"SELECT count(*) FROM questions WHERE {' AND '.join(where)}", args)
    sets = [r[0] for r in db.q("SELECT DISTINCT set_name FROM questions ORDER BY set_name")]
    return render(request, "bench.html", rows=rows, set_name=set_name, status=status, qtype=qtype, page=page,
                  total=total, sets=sets or ["banglaagriqa"])


@app.get("/bench/review", response_class=HTMLResponse)
def bench_review(request: Request, qid: int = 0, u: str = Depends(user)):
    if not qid:
        qid = db.scalar("""SELECT q.id FROM questions q WHERE q.set_name='banglaagriqa' AND q.status!='rejected' AND
                           NOT EXISTS (SELECT 1 FROM question_reviews r WHERE r.question_id=q.id AND r.annotator=?)
                           ORDER BY q.id LIMIT 1""", (u,))
    qrow = db.q1("SELECT * FROM questions WHERE id=?", (qid,)) if qid else None
    gold = []
    if qrow:
        ids = db.j(qrow["gold_triples"], [])
        for tid in ids:
            t = _triple_ctx(tid)
            if t:
                gold.append({**dict(t), "text": verbalize(t)})
    return render(request, "bench_review.html", qrow=qrow, gold=gold, user=u)


@app.post("/bench/{qid}")
def bench_post(qid: int, verdict: str = Form(...), note: str = Form(""), question: str = Form(""),
               answer: str = Form(""), gold_ok: list[int] = Form([]), u: str = Depends(user)):
    reviews.review_question(qid, u, verdict, note, question, answer)
    # gold triples ticked as correct are recorded as triple reviews too
    for tid in gold_ok:
        if not db.q1("SELECT 1 FROM triple_reviews WHERE triple_id=? AND annotator=?", (tid, u)):
            reviews.review_triple(tid, u, "correct")
    return RedirectResponse("/bench/review", 303)


# ------------------------------------------------------------------ evaluation
@app.get("/eval", response_class=HTMLResponse)
def eval_page(request: Request, u: str = Depends(user)):
    runs = db.q("SELECT * FROM runs ORDER BY id DESC LIMIT 50")
    sets = db.q("SELECT set_name, sum(status='accepted') acc, sum(status!='rejected') usable FROM questions "
                "GROUP BY set_name ORDER BY set_name")
    return render(request, "eval.html", runs=runs, sets=sets)


@app.post("/eval/start")
def eval_start(name: str = Form(""), set_name: str = Form(...), modes: list[str] = Form(...), limit: int = Form(0),
               judge: bool = Form(False), include_pending: bool = Form(False), u: str = Depends(user)):
    rid = evaluate.create_run(name or f"{set_name} by {u}", set_name, modes, limit or None, judge,
                              "non_rejected" if include_pending else "accepted")
    evaluate.start_background(rid)
    return RedirectResponse(f"/eval/run/{rid}", 303)


@app.get("/eval/run/{rid}", response_class=HTMLResponse)
def eval_run(request: Request, rid: int, by: str = "mode", u: str = Depends(user)):
    run = db.q1("SELECT * FROM runs WHERE id=?", (rid,))
    if not run:
        raise HTTPException(404)
    return render(request, "run.html", run=run, agg=metrics.aggregate(rid, by), by=by,
                  cfg=db.j(run["config"], {}), modes=db.j(run["modes"], []))


@app.get("/eval/run/{rid}/progress", response_class=HTMLResponse)
def eval_progress(request: Request, rid: int, u: str = Depends(user)):
    return render(request, "_progress.html", run=db.q1("SELECT * FROM runs WHERE id=?", (rid,)))


@app.post("/eval/run/{rid}/cancel")
def eval_cancel(rid: int, u: str = Depends(user)):
    evaluate.cancel(rid)
    return RedirectResponse(f"/eval/run/{rid}", 303)


@app.post("/eval/run/{rid}/resume")
def eval_resume(rid: int, u: str = Depends(user)):
    evaluate.start_background(rid)
    return RedirectResponse(f"/eval/run/{rid}", 303)


@app.get("/eval/run/{rid}/csv")
def eval_csv(rid: int, u: str = Depends(user)):
    return Response(evaluate.export_csv(rid), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="run_{rid}.csv"'})


@app.get("/eval/run/{rid}/questions", response_class=HTMLResponse)
def eval_questions(request: Request, rid: int, page: int = 0, u: str = Depends(user)):
    run = db.q1("SELECT * FROM runs WHERE id=?", (rid,))
    qids = db.j(run["config"], {}).get("question_ids", [])[page * 20:(page + 1) * 20]
    items = []
    for qid in qids:
        qrow = db.q1("SELECT * FROM questions WHERE id=?", (qid,))
        res = db.q("SELECT * FROM results WHERE run_id=? AND question_id=? ORDER BY mode", (rid, qid))
        items.append((qrow, res))
    return render(request, "run_questions.html", run=run, items=items, page=page)


@app.get("/robots.txt", response_class=PlainTextResponse)
def robots():
    return "User-agent: *\nDisallow: /\n"
