#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
obsidian_bm25_rag.indexer

A dependency-light RAG engine over Markdown/Obsidian-style vaults.

Builds a JSON graph from a folder of Markdown notes:
  - nodes = notes (.md) with id, label, tags, description, source_file,
            vault, group, token count, body
  - edges = resolved [[wikilinks]] between notes

And serves retrieval queries through a four-stage pipeline:
  1. section-aware chunking (splits long notes on Markdown headings)
  2. BM25 Okapi scoring (title/heading/tag boosted, no scikit-learn)
  3. 1-hop graph expansion (chunks whose note is linked from a top result
     get a same-group bonus)
  4. MMR (Maximal Marginal Relevance) selection under a token budget
     measured with tiktoken

Usage:
  python -m obsidian_bm25_rag index --vault-root /path/to/vault --out graph.json
  python -m obsidian_bm25_rag query --q "what does this project do" --budget 2500
  python -m obsidian_bm25_rag stats --graph graph.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

# ── UTF-8 output on Windows ───────────────────────────────────────────────
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── Optional dependencies ──────────────────────────────────────────────────
try:
    import yaml  # PyYAML, for frontmatter parsing
except Exception:
    yaml = None

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken; falls back to a ~chars/4 estimate."""
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)


# ── Domain / vault assignment ────────────────────────────────────────────
# By default every top-level folder in the vault becomes its own domain
# ("vault") and group. Folders named like a "projects" container (see
# PROJECT_CONTAINERS below) are treated specially: each of their
# subfolders becomes its own vault under a shared "Projects" group.
#
# You can override this with a JSON file (see --groups-config) shaped like:
#   {"Personal": ["Journal", "Health"], "Work": ["Clients", "Reports"]}
# Any top-level folder not listed keeps the default "own domain" behavior.
PROJECT_CONTAINERS = {"proyectos", "projects", "proyecto", "project"}

DEFAULT_EXCLUDE_DIRS = {
    "node_modules", ".git", ".obsidian", ".next", ".venv", "venv",
    "__pycache__", "dist", "build", ".cache", ".pytest_cache",
}

WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
# token: alphanumeric runs (accented letters included) or with underscores/digits
WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9_]+", re.UNICODE)
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

_STOP = {
    # Spanish
    "de", "la", "el", "en", "y", "a", "los", "las", "del", "que", "un", "una",
    "por", "con", "para", "se", "su", "al", "lo", "como", "mas", "pero", "sus",
    "le", "ya", "o", "este", "esta", "entre", "es", "son", "fue", "ser", "han",
    "hay", "muy", "sin", "sobre", "tambien", "me", "hasta", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
    "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "algunos",
    "unos", "yo", "otro", "otras", "otra", "tanto", "esa", "estos", "mucho",
    # English
    "the", "a", "an", "of", "to", "in", "is", "and", "or", "for", "on", "with",
    "as", "by", "at", "from", "this", "that", "it", "be", "are", "was",
}


def tokenize(text: str) -> list[str]:
    """Tokenize, splitting camelCase and snake_case, lowercased, no stopwords."""
    out: list[str] = []
    for raw in WORD_RE.findall(text or ""):
        for part in raw.split("_"):
            if not part:
                continue
            for piece in CAMEL_RE.split(part):
                p = piece.lower()
                if len(p) <= 1 or p in _STOP:
                    continue
                out.append(p)
    return out


# ── Note parsing ────────────────────────────────────────────────────────
def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split YAML frontmatter from the body. Returns (meta, body)."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = text[3:end].strip()
            body = text[end + 4:].lstrip("\n")
            if yaml is not None:
                try:
                    meta = yaml.safe_load(fm) or {}
                    if not isinstance(meta, dict):
                        meta = {}
                    return meta, body
                except Exception:
                    return {}, body
            return {}, body
    return {}, text


def extract_tags(meta: dict, body: str) -> list[str]:
    tags: list[str] = []
    raw = meta.get("tags") or meta.get("tag") or []
    if isinstance(raw, str):
        tags.extend(re.split(r"[,\s]+", raw.strip()))
    elif isinstance(raw, list):
        tags.extend(str(t) for t in raw)
    # inline #tag (avoids ## markdown headings)
    for m in re.findall(r"(?:^|\s)#([A-Za-zÀ-ÿ0-9_\-/]+)", body):
        tags.append(m)
    clean = []
    seen = set()
    for t in tags:
        t = str(t).lstrip("#").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            clean.append(t)
    return clean


def make_description(body: str, limit: int = 240) -> str:
    """First non-empty lines of the body, with Markdown noise stripped."""
    lines = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("---"):
            continue
        s = re.sub(r"^#+\s*", "", s)
        s = re.sub(r"[*_`>]+", "", s)
        s = re.sub(r"\[\[([^\]|]+)(\|[^\]]+)?\]\]", r"\1", s)
        if s:
            lines.append(s)
        if sum(len(x) for x in lines) > limit:
            break
    desc = " ".join(lines)
    return desc[:limit].strip()


def assign_vault(rel_parts: list[str], groups: dict[str, list[str]] | None = None) -> tuple[str | None, str | None]:
    """Map a relative path to (vault, group).

    - Folders matching PROJECT_CONTAINERS: each subfolder is its own vault
      under the "Projects" group.
    - Folders listed in an optional `groups` mapping: grouped explicitly.
    - Anything else: each top-level folder is its own vault/group (generic
      mode) so the tool works out of the box on any vault with no config.
    """
    if not rel_parts:
        return None, None
    top = rel_parts[0]

    if top.lower() in PROJECT_CONTAINERS:
        if len(rel_parts) >= 3:
            return rel_parts[1], "Projects"
        return "Projects", "Projects"

    if groups:
        for group, folders in groups.items():
            if top in folders:
                return top, group

    if len(rel_parts) == 1:
        return "_root", "General"
    return top, top[:1].upper() + top[1:]


def build_graph(vault_root: str, groups: dict[str, list[str]] | None = None,
                 exclude_dirs: set[str] | None = None) -> dict:
    exclude = exclude_dirs if exclude_dirs is not None else DEFAULT_EXCLUDE_DIRS
    nodes: list[dict] = []
    stem_to_id: dict[str, list[str]] = defaultdict(list)
    edges_raw: list[tuple[str, str]] = []  # (source_id, target_stem)

    for dirpath, dirnames, filenames in os.walk(vault_root):
        dirnames[:] = [d for d in dirnames if d not in exclude]
        for fn in filenames:
            if not fn.lower().endswith(".md"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, vault_root)
            rel_parts = rel.replace("\\", "/").split("/")
            vault, group = assign_vault(rel_parts, groups)
            if vault is None:
                continue

            try:
                with open(full, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception:
                continue

            if not text.strip():
                continue  # skip empty/junk files

            meta, body = parse_frontmatter(text)
            stem = os.path.splitext(fn)[0]
            node_id = rel.replace("\\", "/")
            label = str(meta.get("title") or meta.get("name") or stem)
            tags = extract_tags(meta, body)
            description = make_description(body)

            body_cached = body[:6000]  # cap so graph.json doesn't explode

            node = {
                "id": node_id,
                "label": label,
                "stem": stem,
                "type": tags,  # tags, kept as "type" for slurp-style graph compat
                "description": description,
                "source_file": rel.replace("\\", "/"),
                "vault": vault,
                "group": group,
                "tokens": count_tokens(body_cached),
                "body": body_cached,
            }
            nodes.append(node)
            stem_to_id[stem.lower()].append(node_id)

            for m in WIKILINK_RE.findall(body):
                target = m.split("|")[0].split("#")[0].strip()
                if target:
                    edges_raw.append((node_id, target))

    # resolve edges: target_stem -> node_id (prefers the same vault as source)
    id_to_vault = {n["id"]: n["vault"] for n in nodes}
    edges: list[dict] = []
    seen_edges = set()
    for src, target in edges_raw:
        candidates = stem_to_id.get(target.lower(), [])
        if not candidates:
            continue
        src_vault = id_to_vault.get(src)
        chosen = next((c for c in candidates if id_to_vault.get(c) == src_vault), candidates[0])
        key = (src, chosen)
        if chosen != src and key not in seen_edges:
            seen_edges.add(key)
            edges.append({"source": src, "target": chosen, "type": "wikilink"})

    return {
        "metadata": {
            "vault_root": vault_root,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "vaults": sorted({n["vault"] for n in nodes}),
            "groups": sorted({n["group"] for n in nodes}),
        },
        "nodes": nodes,
        "edges": edges,
    }


# ── Section-aware chunking ─────────────────────────────────────────────────
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def split_into_chunks(node: dict, max_chars: int = 1600) -> list[dict]:
    """Split a note into chunks on Markdown headings. Small notes -> 1 chunk.

    Each chunk inherits the note's metadata and keeps its heading so the
    exact section can be cited. This lets retrieval pull the relevant part
    of a long note instead of spending the whole token budget on it.
    """
    body = node["body"]
    lines = body.splitlines()
    chunks: list[dict] = []
    cur_heading = node["label"]
    cur_lines: list[str] = []

    def flush():
        text = "\n".join(cur_lines).strip()
        if text and not re.fullmatch(r"[-*_=\s]+", text):
            chunks.append({
                "node_id": node["id"], "vault": node["vault"], "group": node["group"],
                "label": node["label"], "source_file": node["source_file"],
                "type": node["type"], "heading": cur_heading, "text": text,
            })

    for ln in lines:
        m = HEADING_RE.match(ln)
        if m:
            flush()
            cur_lines = []
            cur_heading = re.sub(r"[*_`#]", "", m.group(2)).strip() or node["label"]
        else:
            cur_lines.append(ln)
        if sum(len(x) for x in cur_lines) > max_chars:
            flush()
            cur_lines = []
    flush()

    if not chunks:  # note with no body: fall back to its description
        chunks.append({
            "node_id": node["id"], "vault": node["vault"], "group": node["group"],
            "label": node["label"], "source_file": node["source_file"],
            "type": node["type"], "heading": node["label"],
            "text": node.get("description", "") or node["label"],
        })
    return chunks


def build_chunks(nodes: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for n in nodes:
        chunks.extend(split_into_chunks(n))
    return chunks


# ── BM25 (Okapi) over chunks ────────────────────────────────────────────────
class BM25:
    """Pure BM25 Okapi (no scikit-learn). Standard k1/b."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf: list[Counter] = [Counter(d) for d in docs_tokens]
        df: Counter = Counter()
        for d in docs_tokens:
            for t in set(d):
                df[t] += 1
        # idf with a positive floor to avoid negative scores on very common terms
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, idx: int, q_tokens: list[str], boost_terms: set[str] | None = None,
              boost: float = 1.0) -> float:
        tf = self.tf[idx]
        dl = self.doc_len[idx] or 1
        s = 0.0
        for t in q_tokens:
            if t not in tf:
                continue
            f = tf[t]
            idf = self.idf.get(t, 0.0)
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            term = idf * (f * (self.k1 + 1)) / denom
            if boost_terms and t in boost_terms:
                term *= boost
            s += term
        return s


def chunk_tokens(chunk: dict) -> list[str]:
    """Tokens for a chunk with title/heading/tag boosting via repetition."""
    head = (chunk["label"] + " " + chunk["heading"]) + " "
    tags = " ".join(chunk["type"])
    return tokenize(head * 3 + tags * 2 + " " + chunk["text"])


def expand_query(query: str, vaults: set[str]) -> list[str]:
    """Expand the query with base tokens plus any vault name mentioned in it."""
    toks = tokenize(query)
    low = query.lower()
    for v in vaults:
        if v.lower() in low:
            toks += tokenize(v)
    return toks


def filter_chunks(chunks: list[dict], vault: str | None) -> list[int]:
    """Indices of chunks passing the vault/group filter. None/global = all."""
    if not vault or vault.lower() in ("global", "all", "todos", "*"):
        return list(range(len(chunks)))
    v = vault.lower()
    return [i for i, c in enumerate(chunks) if c["vault"].lower() == v or c["group"].lower() == v]


def trim_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + " …"


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


# Generic, domain-agnostic cues used only to slightly re-rank candidates —
# no project- or user-specific vocabulary here.
LIST_INTENT_PHRASES = [
    "todos", "todas", "lista de", "listame", "enumera", "que hay",
    "que notas", "que items", "que documentos", "cuantos", "cuantas",
    "list all", "how many", "give me a list",
]
DEFINITION_INTENT_PHRASES = [
    "que es ", "qué es ", "que son ", "qué son ", "en que se basa",
    "en qué se basa", "definicion", "definición", "explica que es",
    "explicame ", "explícame ", "what is ", "what are ", "define ",
]


def query_context(graph: dict, query: str, vault: str | None,
                  budget: int = 2500, max_notes: int = 6,
                  mmr_lambda: float = 0.72, graph_boost: float = 0.15) -> dict:
    """Pipeline: chunking -> BM25 -> graph-expansion (wikilinks) -> MMR -> budget.

    - section chunking: retrieves the relevant part of long notes.
    - BM25 with title/heading/tag boost.
    - graph-expansion: chunks whose note is a 1-hop neighbor of a top note
      get a bonus.
    - MMR: diversity (avoids several near-duplicate chunks from one note).
    """
    nodes = graph["nodes"]
    chunks = build_chunks(nodes)
    vault_names = {n["vault"] for n in nodes}

    docs_tokens = [chunk_tokens(c) for c in chunks]
    bm25 = BM25(docs_tokens)
    q_tokens = expand_query(query, vault_names)
    if not q_tokens:
        return {"query": query, "vault": vault or "global", "budget": budget,
                "tokens": 0, "note_count": 0, "notes": [], "markdown": ""}

    allowed = set(filter_chunks(chunks, vault))

    # 1) base BM25 over allowed chunks
    raw = [(i, bm25.score(i, q_tokens)) for i in allowed]
    raw = [(i, s) for i, s in raw if s > 0]

    # 1b) intent boost: "list/all/what is" queries prioritize index notes
    #     (_index_*) and canonical notes. Without this the context fills up
    #     with partial chunks and the LLM cherry-picks or hallucinates.
    q_low = query.lower()
    is_list_intent = any(p in q_low for p in LIST_INTENT_PHRASES)
    is_definition_intent = any(p in q_low for p in DEFINITION_INTENT_PHRASES)
    if is_list_intent or is_definition_intent:
        boosted = []
        for i, s in raw:
            c = chunks[i]
            sf = c.get("source_file", "").lower()
            lbl = c.get("label", "").lower()
            bonus = 0.0
            if "_index_" in sf or lbl.startswith("_index"):
                bonus += s * 0.8
            if is_definition_intent and ("readme" in sf or "index" in sf):
                bonus += s * 0.6
            boosted.append((i, s + bonus))
        raw = boosted

    # 1c) sibling boost: if one chunk of a note scores very high (e.g. an
    #     intro that repeats the query terms in its heading) while another
    #     chunk FROM THE SAME NOTE (e.g. the actual content of a section)
    #     scores low because its text doesn't literally repeat the query
    #     words, the second chunk inherits part of the first one's
    #     relevance. Without this, a note's real content can lose out to
    #     its own one-line summary elsewhere in the file.
    SIBLING_ALPHA = 0.55
    best_by_node: dict[str, float] = {}
    for i, s in raw:
        nid = chunks[i]["node_id"]
        if s > best_by_node.get(nid, 0.0):
            best_by_node[nid] = s
    raw = [
        (i, s + (SIBLING_ALPHA * best_by_node[chunks[i]["node_id"]] if best_by_node[chunks[i]["node_id"]] > s else 0.0))
        for i, s in raw
    ]

    raw.sort(key=lambda x: x[1], reverse=True)
    if not raw:
        return {"query": query, "vault": vault or "global", "budget": budget,
                "tokens": 0, "note_count": 0, "notes": [], "markdown": ""}

    # 2) graph-expansion: neighbors (1-hop) of the top-8 nodes get a bonus
    adj: dict[str, set[str]] = defaultdict(set)
    for e in graph.get("edges", []):
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])
    top_nodes = {chunks[i]["node_id"] for i, _ in raw[:8]}
    # dominant groups among the top nodes: expansion only rewards neighbors
    # from the SAME group, to avoid mixing unrelated projects
    top_groups = {chunks[i]["group"] for i, _ in raw[:8]}
    neighbor_nodes: set[str] = set()
    for nid in top_nodes:
        neighbor_nodes |= adj.get(nid, set())
    max_s = raw[0][1] or 1.0
    scored = []
    for i, s in raw:
        same_group = chunks[i]["group"] in top_groups
        bonus = graph_boost * max_s if (chunks[i]["node_id"] in neighbor_nodes and same_group) else 0.0
        scored.append((i, s + bonus))
    scored.sort(key=lambda x: x[1], reverse=True)

    # 3) MMR + token budget (tiktoken)
    cand = scored[:40]
    cand_tokens = {i: set(docs_tokens[i]) for i, _ in cand}
    selected: list[dict] = []
    chosen_idx: list[int] = []
    used = 0
    while cand and len(selected) < max_notes:
        best_i, best_val = None, -1e9
        for i, s in cand:
            div = max((_jaccard(cand_tokens[i], cand_tokens[j]) for j in chosen_idx), default=0.0)
            mmr = mmr_lambda * s - (1 - mmr_lambda) * div * max_s
            if mmr > best_val:
                best_val, best_i = mmr, i
        if best_i is None:
            break
        c = chunks[best_i]
        crumb = c["heading"] if c["heading"] != c["label"] else ""
        header = f"\n### {c['label']}" + (f" › {crumb}" if crumb else "") + f"  ·  [{c['vault']}]\n_source: {c['source_file']}_\n\n"
        remaining = budget - used - count_tokens(header)
        if remaining <= 60:
            cand = [(i, s) for i, s in cand if i != best_i]
            continue
        text = trim_to_tokens(c["text"].strip(), remaining)
        block = header + text + "\n"
        used += count_tokens(block)
        score_val = dict(scored)[best_i]
        selected.append({
            "id": c["node_id"], "label": c["label"], "heading": c["heading"],
            "vault": c["vault"], "group": c["group"], "source_file": c["source_file"],
            "score": round(score_val, 4), "block": block,
        })
        chosen_idx.append(best_i)
        cand = [(i, s) for i, s in cand if i != best_i]

    markdown = "".join(s["block"] for s in selected).strip()
    return {
        "query": query,
        "vault": vault or "global",
        "budget": budget,
        "tokens": count_tokens(markdown),
        "note_count": len(selected),
        "notes": [{k: v for k, v in s.items() if k != "block"} for s in selected],
        "markdown": markdown,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────
def default_graph_path() -> str:
    return os.path.join(os.getcwd(), "graph.json")


def _load_groups_config(path: str | None) -> dict[str, list[str]] | None:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_index(args):
    groups = _load_groups_config(args.groups_config)
    graph = build_graph(args.vault_root, groups)
    out = args.out or default_graph_path()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)
    m = graph["metadata"]
    print(f"[index] {m['node_count']} notes, {m['edge_count']} links -> {out}", file=sys.stderr)
    print(f"[index] vaults: {', '.join(m['vaults'])}", file=sys.stderr)


def cmd_query(args):
    graph_path = args.graph or default_graph_path()
    with open(graph_path, "r", encoding="utf-8") as f:
        graph = json.load(f)
    result = query_context(graph, args.q, args.vault, args.budget, args.max_notes,
                           mmr_lambda=args.mmr_lambda)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["markdown"])


def cmd_stats(args):
    graph_path = args.graph or default_graph_path()
    with open(graph_path, "r", encoding="utf-8") as f:
        graph = json.load(f)
    by_vault = Counter(n["vault"] for n in graph["nodes"])
    by_group = Counter(n["group"] for n in graph["nodes"])
    print(json.dumps({
        "metadata": graph["metadata"],
        "by_vault": dict(by_vault),
        "by_group": dict(by_group),
    }, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Dependency-light BM25 + graph RAG indexer for Markdown/Obsidian vaults")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build graph.json from a vault")
    p_idx.add_argument("--vault-root", required=True, help="Path to the folder containing your Markdown notes")
    p_idx.add_argument("--out", default=None)
    p_idx.add_argument("--groups-config", default=None,
                       help="Optional JSON file mapping group name -> list of top-level folders")
    p_idx.set_defaults(func=cmd_index)

    p_q = sub.add_parser("query", help="Run a retrieval query against a graph.json")
    p_q.add_argument("--q", required=True)
    p_q.add_argument("--vault", default=None, help="Restrict to a vault or group name (default: all)")
    p_q.add_argument("--budget", type=int, default=2500, help="Token budget for the returned context")
    p_q.add_argument("--max-notes", type=int, default=6)
    p_q.add_argument("--mmr-lambda", type=float, default=0.72,
                     help="1.0=relevance only (allows several chunks from the same note); "
                          "lower values favor diversity across notes")
    p_q.add_argument("--graph", default=None)
    p_q.add_argument("--json", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_s = sub.add_parser("stats", help="Print index statistics")
    p_s.add_argument("--graph", default=None)
    p_s.set_defaults(func=cmd_stats)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
