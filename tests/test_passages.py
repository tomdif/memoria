"""Recall searches the original stored text, not only the facts extracted from it."""
import time

import pytest

from memoria.core import Memoria
from memoria.passages import split_passages

NOTE = (
    "Quarterly infra review. The billing service moved to region eu-west-3 after the outage. "
    "Latency fell from 412 ms to 187 ms at p95. " + "Filler sentence about nothing in particular. " * 12 +
    "The on-call rotation is owned by the platform team and the runbook lives at docs/runbooks/billing.md. "
    "Budget approved: 48,500 dollars for the next two quarters."
)


@pytest.fixture
def memory(tmp_path):
    with Memoria(tmp_path / "m.db", enable_embeddings=False) as m:
        yield m


def test_split_keeps_every_sentence_and_overlaps():
    windows = split_passages(NOTE)
    assert len(windows) > 1 and all(len(w) <= 420 for w in windows)
    for sentence in ("eu-west-3", "187 ms", "docs/runbooks/billing.md", "48,500 dollars"):
        assert any(sentence in w for w in windows)
    assert split_passages("short note") == ["short note"]
    assert split_passages("   ") == []
    assert all(len(w) <= 420 for w in split_passages("x" * 2000))


def test_recall_returns_detail_the_extracted_facts_dropped(memory):
    memory.remember(NOTE)
    memory.remember("Unrelated: the cafeteria menu changes on Mondays.")
    facts_only = memory.recall_formatted("billing latency p95", passages=0)
    assert "187 ms" not in facts_only
    response = memory.recall("What was the billing latency at p95?")
    assert response.passages and "passages" in response.passes_used
    assert "187 ms" in response.passages[0].text
    assert "187 ms" in memory.recall_formatted("What was the billing latency at p95?")
    payload = memory.recall_json("billing budget approved")
    assert any("48,500" in p["text"] for p in payload["passages"])
    assert {"conversation_id", "timestamp", "role", "truncated", "superseded"} <= set(payload["passages"][0])


def test_long_notes_are_excerpted_around_the_match(memory):
    memory.remember(NOTE)
    passage = memory.recall("budget approved dollars").passages[0]
    assert passage.truncated and len(passage.text) <= 702 and "48,500" in passage.text


def test_existing_turns_are_indexed_on_first_recall_and_removed_with_their_turn(memory):
    conv = memory.store.append("Legacy turn: the staging database password rotation happens every 90 days.")
    entity = memory.kg.add_entity("Staging")
    memory.kg.add_triple(entity, "has", object_value="a database", source_ref=conv)
    memory.db.commit()
    assert memory.db.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 0
    assert "90 days" in memory.recall("password rotation").passages[0].text
    assert memory.db.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 1
    memory.db.execute("DELETE FROM conversations WHERE id = ?", (conv,))
    memory.db.commit()
    assert memory.db.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 0
    assert memory.recall("password rotation").passages == []


def test_as_of_hides_later_turns_and_superseded_turns_are_flagged(memory):
    memory.remember("The app database is Postgres for now.")
    cutoff = time.time()
    time.sleep(0.02)
    memory.remember("The app database is SQLite since the migration.")
    assert all("SQLite" not in p.text for p in memory.recall("app database", as_of=cutoff).passages)
    flagged = {p.text: p.superseded for p in memory.recall("app database").passages}
    assert flagged["The app database is Postgres for now."] is True
    assert flagged["The app database is SQLite since the migration."] is False


def test_lexical_only_recall_returns_nothing_for_unrelated_queries(memory):
    memory.remember(NOTE)
    assert memory.recall("zebra xylophone quasar").passages == []


def test_text_recall_does_not_repeat_a_turn_shown_as_a_passage(memory):
    long_note = "Deployed the billing service to staging. " + "Latency held at 187 ms p95 under load. " * 30
    memory.remember(long_note)
    text = memory.recall_formatted("billing service staging latency")
    assert text.count("Deployed the billing service") == 1  # once, as the original-text passage
    assert "records" not in text and "Spectral gap" not in text
    facts_only = memory.recall_formatted("billing service staging latency", passages=0)
    assert facts_only.count("Deployed the billing service") == 1
    assert len(facts_only) < 500  # the note is shortened when it is the only copy
