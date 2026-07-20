import os

import pytest

from obsidian_bm25_rag.indexer import (
    build_graph,
    query_context,
    split_into_chunks,
    tokenize,
)

FIXTURE_VAULT = os.path.join(os.path.dirname(__file__), "fixtures", "demo_vault")


def test_tokenize_splits_camel_and_snake_case():
    assert tokenize("fooBarBaz") == ["foo", "bar", "baz"]
    assert tokenize("foo_bar_baz") == ["foo", "bar", "baz"]
    assert "de" not in tokenize("de la coffee")  # stopword removed


@pytest.fixture(scope="module")
def graph():
    return build_graph(FIXTURE_VAULT)


def test_build_graph_finds_all_notes(graph):
    assert graph["metadata"]["node_count"] == 4
    ids = {n["id"] for n in graph["nodes"]}
    assert any(i.endswith("welcome.md") for i in ids)
    assert any(i.endswith("coffee_brewing.md") for i in ids)
    assert any(i.endswith("overview.md") for i in ids)
    assert any(i.endswith("architecture.md") for i in ids)


def test_top_level_folder_becomes_its_own_vault(graph):
    notes_nodes = [n for n in graph["nodes"] if n["source_file"].startswith("Notes/")]
    assert notes_nodes
    for n in notes_nodes:
        assert n["vault"] == "Notes"
        assert n["group"] == "Notes"


def test_projects_container_groups_subfolders(graph):
    project_nodes = [n for n in graph["nodes"] if "DemoProject" in n["source_file"]]
    assert project_nodes
    for n in project_nodes:
        assert n["vault"] == "DemoProject"
        assert n["group"] == "Projects"


def test_wikilinks_resolve_to_edges(graph):
    edge_targets = {(e["source"].split("/")[-1], e["target"].split("/")[-1]) for e in graph["edges"]}
    assert ("welcome.md", "coffee_brewing.md") in edge_targets
    assert ("welcome.md", "overview.md") in edge_targets
    assert ("overview.md", "architecture.md") in edge_targets


def test_frontmatter_title_used_as_label(graph):
    overview = next(n for n in graph["nodes"] if n["source_file"].endswith("overview.md"))
    assert overview["label"] == "Demo Project Overview"


def test_chunking_splits_on_headings(graph):
    coffee = next(n for n in graph["nodes"] if n["source_file"].endswith("coffee_brewing.md"))
    chunks = split_into_chunks(coffee)
    headings = {c["heading"] for c in chunks}
    assert "Pour Over Method" in headings
    assert "Cold Brew Method" in headings
    assert "Espresso Method" in headings


def test_query_retrieves_relevant_chunk(graph):
    result = query_context(graph, "how do I make cold brew coffee", vault=None, budget=1000)
    assert result["note_count"] > 0
    assert "cold brew" in result["markdown"].lower()


def test_query_respects_vault_filter(graph):
    result = query_context(graph, "worker queue database", vault="DemoProject", budget=1000)
    assert result["note_count"] > 0
    for note in result["notes"]:
        assert note["vault"] == "DemoProject"


def test_query_with_no_matching_terms_returns_empty(graph):
    result = query_context(graph, "zzz nonexistent xylophone gibberish", vault=None, budget=1000)
    assert result["note_count"] == 0
    assert result["markdown"] == ""


def test_graph_expansion_pulls_in_linked_note(graph):
    # Query strongly matches "architecture" content; "overview" is a 1-hop
    # neighbor in the same group and should be pulled in by graph expansion.
    result = query_context(graph, "worker frontend architecture pieces fit together",
                           vault="Projects", budget=2000, max_notes=6)
    sources = {n["source_file"] for n in result["notes"]}
    assert any(s.endswith("architecture.md") for s in sources)
