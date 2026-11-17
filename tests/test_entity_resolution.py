"""Write-time entity resolution: spelling variants share one node; distinct things stay distinct."""
import sqlite3

import pytest

from memoria.core import Memoria
from memoria.extractor import ingest_extraction
from memoria.graph import KnowledgeGraph, entity_key
from memoria.schema import SCHEMA_SQL


@pytest.fixture
def kg():
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA_SQL)
    return KnowledgeGraph(db)


@pytest.mark.parametrize("a,b", [
    ("End-effect gate", "end effect gate"),
    ("the Knowledge Graph", "knowledge_graph"),
    ("  Memoria  ", "memoria."),
    ('"Unison"', "UNISON"),
    ("An  API   key", "api key"),
])
def test_variants_share_a_key(a, b):
    assert entity_key(a) == entity_key(b)


@pytest.mark.parametrize("a,b", [
    ("PostgreSQL 14", "PostgreSQL 15"),
    ("x_1", "x-1"),
    ("a_b.py", "a-b.py"),
    ("src/a_b", "src/a-b"),
    ("b_17", "b_19"),
    ("Kaggle", "Kaggle API key"),
    ("p-adic", "padic"),
])
def test_distinct_things_keep_distinct_keys(a, b):
    assert entity_key(a) != entity_key(b)


def test_add_entity_resolves_variants(kg):
    first = kg.add_entity("End-effect gate", entity_type="concept")
    assert kg.add_entity("the end effect gate") == first
    assert kg.add_entity("end_effect gate", entity_type="concept") == first
    assert kg.add_entity("end effect gates") != first          # no guessing at plurals
    assert kg.entity_count() == 2


def test_ingest_links_to_existing_entities(kg):
    ingest_extraction(kg, {
        "entities": [{"name": "Quill", "type": "project"}, {"name": "SQLite", "type": "tool"},
                     {"name": "sqlite", "type": "tool"}],
        "facts": [{"subject": "Quill", "predicate": "uses", "object": "SQLite"}],
    })
    assert kg.entity_count() == 2
    # A later turn that does not declare entities still lands on the same nodes.
    stats = ingest_extraction(kg, {
        "facts": [{"subject": "quill", "predicate": "stores_data_in", "object": "sqlite"},
                  {"subject": "the Quill", "predicate": "has_version", "object": "3"}],
    })
    assert stats["entities_added"] == 0 and kg.entity_count() == 2
    quill = kg.resolve_entity_id("QUILL")
    triples = kg.get_triples(subject_id=quill)
    assert len(triples) == 3
    by_pred = {t["predicate"]: t for t in triples}
    assert by_pred["stores_data_in"]["object_id"] == kg.resolve_entity_id("SQLite")
    assert by_pred["has_version"]["object_value"] == "3"         # literals stay literals


def test_restating_a_fact_as_literal_or_entity_is_not_a_contradiction(kg):
    app = kg.add_entity("App")
    kg.add_triple(app, "database", object_value="sqlite")
    _, contradictions = kg.add_triple(app, "database", object_id=kg.add_entity("SQLite"))
    assert contradictions == []
    _, contradictions = kg.add_triple(app, "database", object_value="Postgres")
    assert len(contradictions) == 2


def test_legacy_database_is_migrated_and_duplicates_resolve(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript(SCHEMA_SQL.replace(",\n    name_key TEXT", "").replace(
        "embedding BLOB,  --", "embedding BLOB  --"))
    assert "name_key" not in {r[1] for r in db.execute("PRAGMA table_info(entities)")}
    rows = [("1", "Hodge wall", 1.0), ("2", "hodge-wall", 2.0), ("3", "the Hodge Wall", 3.0), ("4", "Other", 4.0)]
    db.executemany("INSERT INTO entities (id, name, created_at) VALUES (?, ?, ?)", rows)
    db.executemany(
        "INSERT INTO triples (id, subject_id, predicate, object_id, object_value, created_at) VALUES (?,?,?,?,?,?)",
        [("t1", "2", "blocks", "4", None, 1.0), ("t2", "2", "found_on", None, "10-11", 1.0),
         ("t3", "3", "related_to", "1", None, 1.0)])
    db.commit(); db.close()

    with Memoria(db_path=path, enable_embeddings=False) as m:
        preview = m.cleanup("resolve_duplicates")
        assert preview["dry_run"] and preview["entities_mergeable"] == 2 and m.kg.entity_count() == 4
        done = m.cleanup("resolve_duplicates", apply=True)
        assert done["entities_merged"] == 2 and done["self_references_removed"] == 1
        assert m.kg.entity_count() == 2
        survivor = m.kg.resolve_entity_id("Hodge Wall")
        assert survivor == "2"                                     # best connected wins
        assert {t["id"] for t in m.kg.get_triples(subject_id=survivor)} == {"t1", "t2"}
        assert m.cleanup("find_duplicates")["count"] == 0


def test_restating_a_current_fact_does_not_store_a_copy(kg):
    fact = {"entities": [{"name": "Quill"}, {"name": "Frankfurt"}],
            "facts": [{"subject": "Quill", "predicate": "is_deployed_in", "object": "Frankfurt", "confidence": 0.6}]}
    assert ingest_extraction(kg, fact)["triples_added"] == 1
    fact["facts"][0]["confidence"] = 0.9
    again = ingest_extraction(kg, fact)
    assert again["triples_added"] == 0 and again["facts_restated"] == 1
    triples = kg.get_triples(subject_id=kg.resolve_entity_id("Quill"), active_only=False)
    assert len(triples) == 1 and triples[0]["confidence"] == 0.9
