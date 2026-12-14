"""Bengali-aware normalization, tokenization and chemical-mention detection."""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache

from . import config

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
ZW = dict.fromkeys(map(ord, "‌‍​﻿"), None)
PUNCT = re.compile(r"[^\w\sঀ-৿.%/-]|[।॥]")
WS = re.compile(r"\s+")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").translate(ZW).translate(BN_DIGITS).lower()
    s = PUNCT.sub(" ", s)
    s = s.replace("*", " ")
    return WS.sub(" ", s).strip(" .-/")


def tokens(s: str) -> list[str]:
    return [t.strip(".-/") for t in norm(s).split() if t.strip(".-/")]


# --- chemicals -----------------------------------------------------------------------
# dictionary entries that are organic inputs or generic words, not auditable chemicals
NON_CHEMICAL = {"Cow dung", "FYM", "Manure", "OF", "Oilcake", "Fungicide", "Pesticide", "Table salt",
                "Sugarcane molasses", "Rhizobium"}
# element symbols: matched case-sensitively on raw text ("এবং B", "N, P, K")
SYMBOLS = {"B", "Ca", "Cu", "Fe", "K", "Mg", "Mn", "Mo", "N", "P", "S", "Zn"}


@lru_cache(maxsize=1)
def _symbol_patterns() -> list[tuple[str, re.Pattern]]:
    return [(s, re.compile(r"(?<![A-Za-z0-9])" + s + r"(?![A-Za-z0-9])")) for s in SYMBOLS]


@lru_cache(maxsize=1)
def chem_aliases() -> list[tuple[str, str, re.Pattern]]:
    """(canonical, alias, pattern) sorted longest alias first."""
    p = config.RAW_DIR / "treatment_qa/chemical_alias_dictionary.json"
    out: list[tuple[str, str, re.Pattern]] = []
    if not p.exists():
        return out
    d = json.load(open(p, encoding="utf8")).get("dictionary", {})
    seen = set()
    for canon, aliases in d.items():
        if canon in NON_CHEMICAL:
            continue
        for a in {canon, *aliases}:
            na = norm(a)
            if len(na) < 3 or (na, canon) in seen:  # 1-2 char symbols (b, ca, cu...) are too ambiguous
                continue
            seen.add((na, canon))
            if re.fullmatch(r"[a-z0-9 ()+.%-]+", na):
                pat = re.compile(r"(?<![a-z0-9])" + re.escape(na) + r"(?![a-z0-9])")
            else:
                pat = re.compile(re.escape(na))
            out.append((canon, na, pat))
    out.sort(key=lambda x: -len(x[1]))
    return out


_KG_VOCAB: dict = {"t": 0.0, "v": []}
GENERIC_CHEM = {"সার", "জৈব সার", "রাসায়নিক সার", "কীটনাশক", "ছত্রাকনাশক", "বালাইনাশক", "আগাছানাশক",
                "fertilizer", "pesticide", "fungicide", "insecticide", "herbicide", "সুষম সার"}


def kg_chem_vocab() -> list[tuple[str, str, re.Pattern]]:
    """Chemical/Fertilizer/Nutrient names in the KG (brand names the alias dictionary lacks). Cached 5 min."""
    import time
    if time.time() - _KG_VOCAB["t"] < 300:
        return _KG_VOCAB["v"]
    from . import db
    out, seen = [], set()
    try:
        rows = db.q("SELECT name, aliases FROM entities WHERE type IN ('Chemical','Fertilizer','Nutrient')")
    except Exception:  # noqa: BLE001 - table may not exist yet
        rows = []
    for r in rows:
        canon = canonical_chemical(r["name"]) or r["name"].strip()
        if canon in NON_CHEMICAL:
            continue
        for a in {r["name"], *db.j(r["aliases"], [])}:
            na = norm(a)
            if len(na) < 4 or na in {norm(g) for g in GENERIC_CHEM} or (na, canon) in seen:
                continue
            seen.add((na, canon))
            pat = (re.compile(r"(?<![a-z0-9])" + re.escape(na) + r"(?![a-z0-9])")
                   if re.fullmatch(r"[a-z0-9 ()+.%-]+", na) else re.compile(re.escape(na)))
            out.append((canon, na, pat))
    _KG_VOCAB.update(t=time.time(), v=out)
    return out


def canonical_chemical(name: str) -> str | None:
    n = norm(name)
    for canon, alias, _ in chem_aliases():
        if n == alias:
            return canon
    return None


def find_chemicals(text: str, extra: list[str] | None = None) -> set[str]:
    """Canonical chemical names mentioned in text (dictionary + optional extra names)."""
    raw = unicodedata.normalize("NFC", text or "")
    t = norm(raw)
    found: set[str] = set()
    vocab = sorted(chem_aliases() + kg_chem_vocab(), key=lambda x: -len(x[1]))
    for canon, alias, pat in vocab:
        if pat.search(t):
            found.add(canon)
            t = pat.sub(" ", t)  # longest-first: avoid double counting sub-aliases
    for sym, pat in _symbol_patterns():
        if pat.search(raw):
            found.add(sym)
    for e in extra or []:
        ne = norm(e)
        if len(ne) >= 4 and ne in t and e not in NON_CHEMICAL:
            found.add(canonical_chemical(e) or e)
    return found - NON_CHEMICAL


def canon_set(names: list[str]) -> set[str]:
    return {canonical_chemical(n) or n for n in names} - NON_CHEMICAL
