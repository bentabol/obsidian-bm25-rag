# obsidian-bm25-rag

A dependency-light retrieval engine for Markdown / Obsidian-style vaults. No
vector database, no embedding API, no scikit-learn — just BM25, your notes'
`[[wikilink]]` graph, and MMR, running fully offline.

Point it at a folder of `.md` files and it builds a JSON graph of notes and
links; then it answers retrieval queries with a ranked, token-budgeted
Markdown context block you can drop straight into an LLM prompt.

## Why

Most "chat with your notes" tools reach for embeddings and a vector store,
which means an API bill (or a local embedding model) before you've asked a
single question. For a personal knowledge base that's usually overkill: BM25
lexical search, combined with your notes' own link graph, gets you
surprisingly far — anchored, low-hallucination retrieval with a codebase you
can read end to end in one sitting.

## How it works

```
your-vault/*.md
    │  index
    ▼
graph.json   ← nodes = notes, edges = resolved [[wikilinks]]
    │  query
    │    1. section-aware chunking (splits on Markdown headings)
    │    2. BM25 Okapi, boosted by title/heading/tags
    │    3. 1-hop graph expansion (linked notes get a same-group bonus)
    │    4. MMR selection under a token budget (tiktoken-aware)
    ▼
ranked Markdown context, ready to inject into a prompt
```

A few details that aren't in a typical BM25 tutorial:

- **Section chunking, not fixed-size chunking.** Notes are split on Markdown
  headings, so retrieval can pull the one relevant section of a long note
  instead of the whole file — and cites the exact heading it came from.
- **Sibling boost.** If one chunk of a note scores very high (say, an intro
  that repeats the query terms) while a sibling chunk from the *same* note
  scores low because its wording differs, the sibling inherits part of the
  top chunk's relevance. Without this, a note's actual content can lose out
  to its own one-line summary sitting elsewhere in the file.
- **Group-scoped graph expansion.** Linked notes get a relevance bonus only
  if they belong to the same group as the top results, so linking across
  unrelated projects doesn't bleed context between them.
- **MMR with a tunable lambda**, so you can trade off "just give me the most
  relevant chunk, even if it's from the same note twice" against "diversify
  across notes."

## Install

```bash
pip install obsidian-bm25-rag
# optional extras: frontmatter parsing (PyYAML) and accurate token counts (tiktoken)
pip install "obsidian-bm25-rag[frontmatter,tokens]"
```

Both extras are optional — the tool degrades gracefully without them
(frontmatter is skipped, token counts fall back to a `chars / 4` estimate).

## Usage

```bash
# Build the graph
obsidian-bm25-rag index --vault-root /path/to/your/vault --out graph.json

# Query it
obsidian-bm25-rag query --graph graph.json --q "what does this project do" --budget 2500

# Inspect the index
obsidian-bm25-rag stats --graph graph.json
```

Or as a library:

```python
from obsidian_bm25_rag import build_graph, query_context

graph = build_graph("/path/to/your/vault")
result = query_context(graph, "what are the open action items?", vault=None, budget=2000)
print(result["markdown"])
```

### Domains / grouping

By default every top-level folder in your vault becomes its own retrieval
domain ("vault") — no configuration needed. Folders that act as a container
for sub-projects (`Projects/`, `Proyectos/`, ...) are handled specially: each
subfolder becomes its own vault under a shared `"Projects"` group.

If you want custom grouping (e.g. several folders that should be treated as
one domain), pass a JSON file:

```json
{
  "Personal": ["Journal", "Health", "Finance"],
  "Work": ["Clients", "Reports"]
}
```

```bash
obsidian-bm25-rag index --vault-root /path/to/vault --groups-config groups.json
```

Any query can then be restricted with `--vault <name>` to either a specific
vault or one of these groups.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests run against a small synthetic vault in `tests/fixtures/demo_vault` —
no real personal data involved.

## License

MIT — see [LICENSE](LICENSE).
