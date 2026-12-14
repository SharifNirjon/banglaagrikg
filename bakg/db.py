"""SQLite storage: facts, KG (entities/triples), human reviews, benchmark questions, eval runs."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager

from . import config

SCHEMA = """
PRAGMA journal_mode=WAL;

-- One row per KrishokChat source node: deduplicated verbatim answer text + provenance.
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    node_id TEXT UNIQUE,
    track TEXT,              -- general | treatment
    category TEXT,
    text TEXT,
    citation TEXT,
    publisher TEXT,
    source_md TEXT,
    pages TEXT,
    chemicals TEXT,          -- JSON list (from chemical_trace)
    in_test INTEGER DEFAULT 0,
    extracted INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    name TEXT,
    norm TEXT,
    type TEXT,
    aliases TEXT DEFAULT '[]',
    UNIQUE(norm, type)
);

CREATE TABLE IF NOT EXISTS triples (
    id INTEGER PRIMARY KEY,
    head_id INTEGER REFERENCES entities(id),
    relation TEXT,
    tail_id INTEGER REFERENCES entities(id),
    qualifiers TEXT DEFAULT '{}',   -- JSON: dose, unit, timing, condition, season ...
    evidence TEXT,                  -- verbatim span from the fact text
    fact_id INTEGER REFERENCES facts(id),
    confidence REAL,
    status TEXT DEFAULT 'pending',  -- pending | accepted | rejected  (derived from reviews)
    model TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_triples_head ON triples(head_id);
CREATE INDEX IF NOT EXISTS ix_triples_tail ON triples(tail_id);
CREATE INDEX IF NOT EXISTS ix_triples_fact ON triples(fact_id);

CREATE TABLE IF NOT EXISTS triple_reviews (
    id INTEGER PRIMARY KEY,
    triple_id INTEGER REFERENCES triples(id),
    annotator TEXT,
    verdict TEXT,          -- correct | incorrect | edited
    error_type TEXT,       -- wrong_entity | wrong_relation | not_in_source | incomplete | other
    edit TEXT,             -- JSON of corrected fields, if edited
    note TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(triple_id, annotator)
);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    set_name TEXT,          -- banglaagriqa | krishok_general_test | krishok_treatment_test | farmer_eval_350
    qtype TEXT,             -- single_hop | multi_hop | code_mixed | general | treatment | farmer
    question TEXT,
    gold_answer TEXT,
    gold_triples TEXT DEFAULT '[]',   -- JSON list of triple ids
    gold_chemicals TEXT DEFAULT '[]',
    gold_fact_id INTEGER,
    safety_critical INTEGER DEFAULT 0,
    meta TEXT DEFAULT '{}',
    status TEXT DEFAULT 'pending',    -- pending | accepted | rejected (for imported sets: accepted)
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_questions_set ON questions(set_name, status);

CREATE TABLE IF NOT EXISTS question_reviews (
    id INTEGER PRIMARY KEY,
    question_id INTEGER REFERENCES questions(id),
    annotator TEXT,
    verdict TEXT,           -- accept | reject | edited
    note TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(question_id, annotator)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    name TEXT,
    set_name TEXT,
    modes TEXT,
    config TEXT,
    status TEXT DEFAULT 'queued',  -- queued | running | done | failed | cancelled
    progress INTEGER DEFAULT 0,
    total INTEGER DEFAULT 0,
    error TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY,
    run_id INTEGER REFERENCES runs(id),
    question_id INTEGER REFERENCES questions(id),
    mode TEXT,
    answer TEXT,
    retrieved TEXT,
    latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost REAL,
    metrics TEXT,
    error TEXT,
    UNIQUE(run_id, question_id, mode)
);
"""

_local = threading.local()
_write_lock = threading.Lock()


def connect() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(config.DB_PATH, check_same_thread=False, timeout=60)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
    return conn


def init() -> None:
    connect().executescript(SCHEMA)


@contextmanager
def tx():
    """Serialized write transaction (SQLite allows one writer)."""
    conn = connect()
    with _write_lock:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def q(sql: str, args=()) -> list[sqlite3.Row]:
    return connect().execute(sql, args).fetchall()


def q1(sql: str, args=()):
    return connect().execute(sql, args).fetchone()


def scalar(sql: str, args=()):
    row = connect().execute(sql, args).fetchone()
    return row[0] if row else None


def j(s, default=None):
    if s is None or s == "":
        return default
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return default


def dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False)
