# BanglaAgriKG: research evaluation app

A web app for building **BanglaAgriKG** (a human-verified Bengali agricultural knowledge graph) from the
KrishokChat dataset, building the **BanglaAgriQA** benchmark on top of it, and running the experiments in the
research proposal. It is a research tool, not a farmer-facing advisory service. KrishokChat is CC-BY-NC-SA 4.0,
so keep this non-commercial.

## Research questions → app features

| Research question | Where in the app | Output for the paper |
|---|---|---|
| RQ1: how accurately can LLMs extract triples? | **Verify triples** (random-sample / overlap / gold queues), **Agreement** page | strict and lenient precision, error taxonomy, precision per relation, Cohen's and Fleiss' κ |
| RQ2: does KG retrieval help the small model over no retrieval and vector RAG? | **Evaluation**: `slm_closed`, `slm_vector`, `slm_kg`, `slm_kgev` | judge correctness, token F1, chemical F1, hallucinated and unsupported chemicals, abstention, retrieval recall |
| RQ3: how close does KG + small model get to a large LLM, and at what cost? | adds `llm_closed` (plus the `llm_kg` upper bound) | the same metrics plus p50/p95 latency, tokens and $/question |
| RQ4: which question types benefit? | run page "group by mode × type" | single-hop / multi-hop / code-mixed breakdown, safety-critical subset |

Each run stores its full configuration (models, retriever settings, KG size and filter) and exports CSV.

## Experimental conditions

| mode | context given to the model |
|---|---|
| `slm_closed` | none (question only) |
| `slm_vector` | top-5 text chunks by dense similarity (the flat-chunk RAG used in KrishokBondhu) |
| `slm_kg` | top-15 KG triples: dense seeds + entity linking + 2-hop expansion + a bonus for paths between linked entities |
| `slm_kgev` | `slm_kg` plus each triple's verbatim evidence span (graph-guided evidence) |
| `llm_closed` | none, large LLM |
| `llm_kg` | large LLM + KG triples (ablation / upper bound) |
| `slm_oracle` | the gold source fact (the KrishokChat oracle condition) |

## Pipeline

1. **Ingest**: KrishokChat General and Treatment QA rows (40k, mostly dialect copies of the same facts) are
   merged into **1,836 source facts**, one per source node, each with its citation and chemical trace. The
   released `semantic_units` text is cut at 512 characters, so facts are built from the verbatim QA answers.
2. **Extract**: `gpt-5.4-mini` extracts typed triples (20 entity types, 23 relations) with qualifiers (dose,
   unit, timing …) and a verbatim evidence span. Chemical names are normalised with KrishokChat's alias dictionary.
3. **Verify**: annotators accept, reject (with an error type) or edit triples. A triple's status is the
   majority vote. Review a random sample for an unbiased precision estimate, and the overlap queue for κ.
4. **Index**: text chunks and triples are embedded (`text-embedding-3-small` by default).
5. **BanglaAgriQA**: questions are drafted from single triples, from cross-document 2-hop paths (through
   specific Disease/Pest/Variety bridges, with an unambiguous first hop) and as code-mixed rewrites
   (Banglish / Bengali with English terms). A person must accept each one. Gold triples are stored, so
   retrieval recall can be measured.
6. **Evaluate**: KrishokChat test sets (`krishok_general_test` 358, `krishok_treatment_test` 346,
   `farmer_eval_350`, `farmer_officer_69`) are imported as well as BanglaAgriQA.

Pilot numbers (225 facts extracted, 2,396 triples, 2,012 entities): 10.6 triples per fact, 92% of evidence
spans are exact verbatim substrings of the source (average token overlap 0.99), 8% of triples use the catch-all
`other` relation. Expect roughly 19k triples once all 1,836 facts are extracted. These automatic checks are
not precision: only human verification measures that.

## Deploy on the VPS (Docker)

```bash
# on the VPS (Ubuntu), once
curl -fsSL https://get.docker.com | sh
git clone <your repo> banglaagrikg && cd banglaagrikg      # or scp this folder (without .venv/.cache)
cp .env.example .env && nano .env                            # API key, APP_USERS passwords, prices
nano Caddyfile                                               # your domain (A record -> VPS IP)
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct     # ~2.5 GB (not plain qwen3:4b: thinking-only build)
docker compose exec app python -m bakg.cli setup             # download KrishokChat, build facts, import test sets
docker compose exec app python -m bakg.cli extract --limit 200   # or use the dashboard buttons
docker compose exec app python -m bakg.cli build-index
```

To reuse the pilot extraction done locally, copy `data/bakg.sqlite3` and `data/index/` into `data/` on the
server before running `setup`. `setup` keeps existing triples.

**CPU sizing.** Qwen3-4B (Q4) needs about 4 GB RAM. Measured on the 2-vCPU Hostinger VPS: ~8 tokens/s generation,
~29 tokens/s prompt processing, so about 40–120 s per Bengali answer.

**Current deployment** (VPS shared with n8n and other apps): `docker-compose.shared-host.yml` reuses the host's
native Ollama and the existing n8n Caddy (site block between `# >>> banglaagrikg` markers in
`/opt/n8n/Caddyfile`). The app binds only to the Docker gateway `172.18.0.1:8090`. URL: https://srv1868274.hstgr.cloud That is fine for demos and small pilots. For full benchmark runs, point the small model at a
rented GPU running vLLM (`SLM_BACKEND=openai`, see `.env.example`), and **report which hardware produced each
latency number**.

**Backups.** Everything (triples, reviews, questions, runs) is in `data/bakg.sqlite3`. Copy it regularly.

## Local development

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows
.venv/Scripts/python -m bakg.cli setup
.venv/Scripts/python -m bakg.cli serve            # http://127.0.0.1:8000 (login from APP_USERS, default admin:admin)
```

CLI: `setup`, `extract [--limit N]`, `build-index`, `generate-qa --single N --multi N --mixed N`,
`eval --set NAME [--modes ...] [--limit N] [--judge] [--include-pending]`, `ask "প্রশ্ন" --mode slm_kg`, `stats`.

## Known limitations (state these in the paper)

- Facts come from KrishokChat's extracted answers, not the full source PDFs (the released units are truncated).
- The chemical audit detects chemicals in the alias dictionary plus the KG's own chemical names. A chemical
  that appears in neither is invisible to it. The LLM judge's `unsafe` flag partly covers this gap.
- Token F1 penalises correct paraphrases against long verbatim golds (KrishokChat §7). Report the judge
  score next to it, and validate the judge against a human-scored sample.
- Different guides sometimes disagree (e.g. fertilizer timing for পটল). The KG keeps both with citations.
