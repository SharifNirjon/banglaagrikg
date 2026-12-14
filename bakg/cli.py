"""Command line: python -m bakg.cli <command>"""
from __future__ import annotations

import argparse
import json
import sys

from . import db


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(prog="bakg")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="download KrishokChat, build facts table, import eval sets")
    e = sub.add_parser("extract", help="LLM triple extraction over facts not yet extracted")
    e.add_argument("--limit", type=int)
    e.add_argument("--workers", type=int, default=8)
    sub.add_parser("build-index", help="embed chunks + triples")
    g = sub.add_parser("generate-qa", help="draft BanglaAgriQA questions")
    g.add_argument("--single", type=int, default=0)
    g.add_argument("--multi", type=int, default=0)
    g.add_argument("--mixed", type=int, default=0)
    g.add_argument("--seed", type=int, default=13)
    ev = sub.add_parser("eval", help="run an evaluation")
    ev.add_argument("--set", required=True)
    ev.add_argument("--modes", default="slm_closed,slm_vector,slm_kg,llm_closed")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--judge", action="store_true")
    ev.add_argument("--name", default="")
    ev.add_argument("--include-pending", action="store_true", help="also use unreviewed questions")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--mode", default="slm_kg")
    sub.add_parser("stats")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    db.init()

    if args.cmd == "setup":
        from . import ingest
        ingest.download()
        print("facts:", ingest.ingest_facts())
        print("eval sets:", ingest.import_eval_sets())
    elif args.cmd == "extract":
        from . import extract
        print(extract.run(limit=args.limit, workers=args.workers,
                          progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True)))
    elif args.cmd == "build-index":
        from . import retrieval
        print(retrieval.build_all())
    elif args.cmd == "generate-qa":
        from . import benchmark
        print(benchmark.generate(args.single, args.multi, args.mixed, seed=args.seed))
    elif args.cmd == "eval":
        from . import evaluate, metrics
        rid = evaluate.create_run(args.name or f"{args.set} cli", args.set, args.modes.split(","), args.limit,
                                  args.judge, "non_rejected" if args.include_pending else "accepted")
        print("run", rid)
        evaluate.execute(rid)
        for row in metrics.aggregate(rid):
            print(json.dumps({k: v for k, v in row.items() if not k.endswith("_n")}, ensure_ascii=False))
    elif args.cmd == "ask":
        from . import pipelines
        r = pipelines.answer(args.question, args.mode)
        print(r["answer"])
        print("\n--- evidence ---")
        for h in r["hits"]:
            print(f"{h['score']:.3f} {h['text'][:200]}")
        print({k: r[k] for k in ("latency_ms", "prompt_tokens", "completion_tokens", "cost")})
    elif args.cmd == "stats":
        from . import reviews
        print({"facts": db.scalar("SELECT count(*) FROM facts"),
               "extracted": db.scalar("SELECT count(*) FROM facts WHERE extracted=1"),
               "entities": db.scalar("SELECT count(*) FROM entities"),
               "triples": db.scalar("SELECT count(*) FROM triples")})
        print(json.dumps(reviews.triple_stats(), ensure_ascii=False, indent=1, default=str))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("bakg.web:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
