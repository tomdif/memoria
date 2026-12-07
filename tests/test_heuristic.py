"""Model-free extraction and re-extraction of hook-captured facts."""

import json
import time

import pytest

from memoria.core import Memoria
from memoria.heuristic import extract_facts


def triples(text):
    return [(f["subject"], f["predicate"], f["object"], f["replace_existing"]) for f in extract_facts(text)]


def test_plain_statements_about_named_or_definite_subjects():
    assert triples("The app database is Postgres for now.") == [("app database", "is", "Postgres for now", True)]
    assert triples("Project Alpha uses Postgres") == [("Project Alpha", "uses", "Postgres", False)]
    assert triples("We switched to uv; I prefer tabs.") == [
        ("We", "switched_to", "uv", False), ("User", "prefers", "tabs", False),
    ]
    assert triples("memoria uses SQLite for storage, and FAISS for vectors.") == [
        ("memoria", "uses", "SQLite for storage", False),
    ]


@pytest.mark.parametrize("text", [
    "This is progress toward RH.",
    "What is now formalized?",
    "So it is nonpositive.",
    "can we use this for training",
    "The key change is to copy the file.",
    "The remaining gap is all-order positivity.",
    "I was wrong.",
    "derivative expansion was also established",
    "```\nx is y\n```",
])
def test_fragments_pronouns_and_filler_are_not_facts(text):
    assert triples(text) == []


def test_hedged_or_descriptive_objects_never_replace_a_fact():
    assert triples("RH is still not proved.") == [("RH", "is", "still not proved", False)]
    assert triples("The worktree is clean and tests pass.") == [("worktree", "is", "clean", False)]
    assert triples("The overshoot block is all-order.")[0][3] is False


def test_unrelated_statements_no_longer_supersede_each_other(tmp_path):
    with Memoria(tmp_path / "m.db", enable_embeddings=False) as memory:
        memory.remember("This is progress toward the bound. What is now formalized is the base case.")
        memory.remember("This is a different topic entirely. What is next is the cleanup.")
        assert memory.db.execute("SELECT COUNT(*) FROM triples WHERE valid_until IS NOT NULL").fetchone()[0] == 0
        assert all(not p.superseded for p in memory.recall("progress bound").passages)


LEGACY_JUNK = [("This", "is", "progress toward"), ("This", "is", "a different")]


def _hook_store(path):
    memory = Memoria(path, enable_embeddings=False)
    texts = [
        "This is progress toward the bound. The app database is Postgres for now.",
        "This is a different topic. The app database is SQLite since the migration.",
    ]
    ids = []
    for offset, text in enumerate(texts):
        conv = memory.store.append(text, metadata={"source": "codex-hook", "memory_kind": "work_outcome"})
        memory.db.execute("UPDATE conversations SET timestamp = ? WHERE id = ?", (1_000 + offset, conv))
        ids.append(conv)
    # What the pre-0.3.1 extractor stored: fragments that supersede each other.
    this = memory.kg.add_entity("This")
    first, _ = memory.kg.add_triple(this, "is", object_value="progress toward", valid_from=1_000, source_ref=ids[0])
    memory.kg.add_triple(this, "is", object_value="a different", valid_from=1_001, source_ref=ids[1])
    # A fact written through the API that a junk hook fact wrongly closed.
    api_conv = memory.store.append("Our project codename is Bluebird.")
    project = memory.kg.add_entity("Codename")
    kept, _ = memory.kg.add_triple(project, "is", object_value="Bluebird", valid_from=500, source_ref=api_conv)
    memory.kg.add_triple(project, "is", object_value="junk", valid_from=1_000, source_ref=ids[0])
    memory.db.commit()
    return memory, ids, kept


def test_reextract_hook_facts_previews_then_rebuilds(tmp_path):
    memory, ids, kept = _hook_store(tmp_path / "m.db")
    with memory:
        before = memory.db.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
        preview = memory.cleanup("reextract_hook_facts")
        assert preview["dry_run"] is True and preview["hook_turns"] == 2 and preview["old_superseded"] == 1
        assert memory.db.execute("SELECT COUNT(*) FROM triples").fetchone()[0] == before

        result = memory.cleanup("reextract_hook_facts", apply=True)
        assert result["removed_facts"] == 3 and result["restored_facts"] == 1

        rows = memory.db.execute(
            """SELECT e.name, t.object_value, t.valid_from, t.valid_until, t.created_at
               FROM triples t JOIN entities e ON e.id = t.subject_id
               WHERE t.source_ref IN (?, ?)""", ids,
        ).fetchall()
        assert {(r[0], r[1]) for r in rows} == {("app database", "Postgres for now"), ("app database", "SQLite")}
        by_value = {r[1]: r for r in rows}
        assert by_value["Postgres for now"][2:] == (1_000, 1_001, 1_000)  # original dates, replaced by the later turn
        assert by_value["SQLite"][3] is None
        assert memory.db.execute("SELECT valid_until FROM triples WHERE id = ?", (kept,)).fetchone()[0] is None
        flagged = {p.text.split(".")[0]: p.superseded for p in memory.recall("app database").passages}
        assert flagged == {"This is progress toward the bound": True, "This is a different topic": False}

        again = memory.cleanup("reextract_hook_facts", apply=True)
        assert again["written_facts"] == result["written_facts"] and again["notes_added"] == 0


def test_reextract_leaves_non_hook_turns_and_adds_notes(tmp_path):
    with Memoria(tmp_path / "m.db", enable_embeddings=False) as memory:
        memory.remember("Remember that the deploy key lives in vault path secret/deploy.")
        conv = memory.store.append("Fixed the flaky test by pinning the seed.",
                                   metadata={"source": "claude-code-hook", "memory_kind": "project_fact"})
        memory.db.commit()
        api_facts = memory.db.execute("SELECT id, object_value FROM triples").fetchall()
        result = memory.cleanup("reextract_hook_facts", apply=True)
        assert result["notes_added"] == 1
        assert memory.db.execute(
            "SELECT confidence FROM triples WHERE source_ref = ? AND predicate = 'records'", (conv,)
        ).fetchone()[0] == pytest.approx(0.9)
        assert set(api_facts) <= set(memory.db.execute("SELECT id, object_value FROM triples").fetchall())
