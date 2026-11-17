"""
Layer 2: Knowledge graph — the primary retrieval target.

Entity-Attribute-Value triples with temporal validity windows,
causal/supersedes/depends edges, and confidence scores.
Contradiction detection on the write path.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
import uuid
from dataclasses import dataclass, field

import numpy as np

from .embeddings import deserialize_embedding, serialize_embedding
from .database import transactional
from . import validation


# These predicates describe additive relationships. Other fact predicates are
# treated as stateful attributes unless the caller explicitly overrides the
# behavior with replace_existing=False.
MULTI_VALUED_PREDICATES = {
    "caused",
    "contains",
    "depends",
    "depends_on",
    "includes",
    "implements",
    "knows",
    "likes",
    "member_of",
    "related_to",
    "requires",
    "supports",
    "uses",
    "works_on",
    "works_with",
}


_LETTER = r"[^\W\d_]"
_WORD_JOINER = re.compile(rf"(?<={_LETTER}{{2}})[_\-\u2010\u2011]+(?={_LETTER}{{2}})")
_FILE_LIKE = re.compile(r"^\S+\.\w{1,5}$")


def entity_key(name: str) -> str:
    """Canonical key under which two names are the same entity.

    Deliberately conservative: it folds only differences that never change
    meaning (case, Unicode form, surrounding quotes, runs of whitespace, a
    leading article, trailing punctuation, and ``-``/``_`` between two words).
    Digits, symbols, and file paths are left alone, so ``PostgreSQL 14`` and
    ``PostgreSQL 15``, ``x_1`` and ``x-1``, or ``a_b.py`` and ``a-b.py`` stay
    distinct. A wrong merge corrupts memory; a missed one only costs a link.
    """
    text = unicodedata.normalize("NFKC", name).strip().strip("\"'`\u201c\u201d\u2018\u2019").strip()
    key = text.casefold()
    if "/" in key or "\\" in key or _FILE_LIKE.match(key):
        return key or name.casefold()
    key = _WORD_JOINER.sub(" ", key)
    key = re.sub(r"\s+", " ", key)
    key = re.sub(r"^(?:the|an|a) (?=\S)", "", key)
    key = key.rstrip(".,;:!?").strip()
    return key or name.casefold()


@dataclass
class Entity:
    id: str
    name: str
    entity_type: str | None = None
    confidence: float = 1.0
    created_at: float = field(default_factory=time.time)
    access_count: int = 0
    last_accessed: float | None = None
    embedding: np.ndarray | None = None


@dataclass
class Triple:
    id: str
    subject_id: str
    predicate: str
    object_id: str | None = None
    object_value: str | None = None
    relation_type: str = "fact"
    confidence: float = 1.0
    valid_from: float | None = None
    valid_until: float | None = None
    source_ref: str | None = None
    created_at: float = field(default_factory=time.time)
    access_count: int = 0
    last_accessed: float | None = None


class KnowledgeGraph:
    """SQLite-backed knowledge graph with contradiction detection."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self._ensure_name_keys()

    def _ensure_name_keys(self) -> None:
        """Add and backfill the canonical-name column on databases that predate it."""
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(entities)")}
        if not columns:
            return  # schema not created yet
        if "name_key" not in columns:
            self.db.execute("ALTER TABLE entities ADD COLUMN name_key TEXT")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_entities_name_key ON entities(name_key)")
        missing = self.db.execute("SELECT id, name FROM entities WHERE name_key IS NULL").fetchall()
        if missing:
            self.db.executemany(
                "UPDATE entities SET name_key = ? WHERE id = ?",
                [(entity_key(name), eid) for eid, name in missing],
            )
        self.db.commit()

    def resolve_entity_id(self, name: str) -> str | None:
        """Return the entity a name refers to, or None if it is new.

        Exact (case-insensitive) name first, then the canonical key, so
        ``end-effect gate``, ``End effect gate`` and ``the end_effect gate``
        all land on one node. Among several legacy candidates the best
        connected one wins.
        """
        name = name.strip()
        row = self.db.execute(
            "SELECT id FROM entities WHERE LOWER(name) = LOWER(?) LIMIT 1", (name,),
        ).fetchone()
        if row:
            return row[0]
        row = self.db.execute(
            """SELECT e.id FROM entities e WHERE e.name_key = ?
               ORDER BY (SELECT COUNT(*) FROM triples t
                         WHERE t.subject_id = e.id OR t.object_id = e.id) DESC,
                        e.created_at, e.id
               LIMIT 1""",
            (entity_key(name),),
        ).fetchone()
        return row[0] if row else None

    # --- Entity operations ---

    @transactional
    def add_entity(self, name: str, entity_type: str | None = None,
                   confidence: float = 1.0, embedding: np.ndarray | None = None) -> str:
        """Add or return an entity, deduplicating names case-insensitively."""
        name = validation.text(name, "name").strip()
        validation.text(entity_type, "entity_type", optional=True)
        validation.number(confidence, "confidence", minimum=0, maximum=1)
        # Exact match on (name, type) first
        existing = self.db.execute(
            "SELECT id FROM entities WHERE LOWER(name) = LOWER(?) AND entity_type IS ?",
            (name, entity_type),
        ).fetchone()
        if existing:
            if embedding is not None:
                self.db.execute(
                    "UPDATE entities SET embedding = COALESCE(embedding, ?) WHERE id = ?",
                    (serialize_embedding(embedding), existing[0]),
                )
            return existing[0]
        # Fall back to name-only match to prevent duplicates
        existing = self.db.execute(
            "SELECT id FROM entities WHERE LOWER(name) = LOWER(?) LIMIT 1",
            (name,),
        ).fetchone()
        if existing:
            # Fill missing metadata without overwriting an established type.
            self.db.execute(
                """UPDATE entities
                   SET entity_type = COALESCE(entity_type, ?),
                       embedding = COALESCE(embedding, ?)
                   WHERE id = ?""",
                (entity_type, serialize_embedding(embedding), existing[0]),
            )
            return existing[0]
        # Same entity written differently (case/punctuation/article variants).
        resolved = self.resolve_entity_id(name)
        if resolved:
            self.db.execute(
                """UPDATE entities
                   SET entity_type = COALESCE(entity_type, ?),
                       embedding = COALESCE(embedding, ?)
                   WHERE id = ?""",
                (entity_type, serialize_embedding(embedding), resolved),
            )
            return resolved

        eid = str(uuid.uuid4())
        emb_bytes = serialize_embedding(embedding)
        self.db.execute(
            """INSERT INTO entities (id, name, entity_type, created_at, confidence, embedding, name_key)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (eid, name, entity_type, time.time(), confidence, emb_bytes, entity_key(name)),
        )
        return eid

    def get_entity(self, entity_id: str) -> Entity | None:
        row = self.db.execute(
            """SELECT id, name, entity_type, created_at, confidence,
                      access_count, last_accessed, embedding
               FROM entities WHERE id = ?""",
            (entity_id,),
        ).fetchone()
        if not row:
            return None
        emb = deserialize_embedding(row[7])
        return Entity(
            id=row[0], name=row[1], entity_type=row[2], created_at=row[3],
            confidence=row[4], access_count=row[5], last_accessed=row[6],
            embedding=emb,
        )

    def find_entities(self, name: str, *, exact: bool = False) -> list[Entity]:
        """Find entities by name (case-insensitive prefix match)."""
        validation.text(name, "name")
        escaped = name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        condition = "LOWER(name) = LOWER(?)" if exact else "LOWER(name) LIKE LOWER(?) ESCAPE '\\'"
        rows = self.db.execute(
            f"""SELECT id, name, entity_type, created_at, confidence,
                      access_count, last_accessed
               FROM entities WHERE {condition}
               ORDER BY (LOWER(name) = LOWER(?)) DESC, confidence DESC, access_count DESC, id
               LIMIT 20""",
            (name if exact else escaped + "%", name),
        ).fetchall()
        if not rows:
            rows = self.db.execute(
                """SELECT id, name, entity_type, created_at, confidence,
                          access_count, last_accessed
                   FROM entities WHERE name_key = ?
                   ORDER BY confidence DESC, access_count DESC, id LIMIT 20""",
                (entity_key(name),),
            ).fetchall()
        return [
            Entity(id=r[0], name=r[1], entity_type=r[2], created_at=r[3],
                   confidence=r[4], access_count=r[5], last_accessed=r[6])
            for r in rows
        ]

    def entity_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM entities").fetchone()[0]

    # --- Triple operations ---

    @transactional
    def add_triple(
        self,
        subject_id: str,
        predicate: str,
        object_id: str | None = None,
        object_value: str | None = None,
        relation_type: str = "fact",
        confidence: float = 1.0,
        valid_from: float | None = None,
        source_ref: str | None = None,
        replace_existing: bool | None = None,
    ) -> tuple[str, list[dict]]:
        """Add a triple, detecting contradictions.

        Returns (triple_id, contradictions) where contradictions is a list
        of existing triples that conflict with this one.
        """
        validation.text(predicate, "predicate")
        validation.number(confidence, "confidence", minimum=0, maximum=1)
        if valid_from is not None:
            validation.number(valid_from, "valid_from")
        if replace_existing is not None:
            validation.boolean(replace_existing, "replace_existing")
        if (object_id is None) == (object_value is None):
            raise ValueError("provide exactly one of object_id or object_value")
        if object_id is not None:
            validation.text(object_id, "object_id")
        elif not isinstance(object_value, str):
            raise ValueError("object_value must be a string")
        contradictions = []
        if replace_existing is None:
            replace_existing = (
                relation_type == "fact"
                and predicate.lower() not in MULTI_VALUED_PREDICATES
            )

        if relation_type == "fact" and replace_existing:
            contradictions = self._detect_contradictions(
                subject_id, predicate, object_id, object_value
            )

        tid = str(uuid.uuid4())
        now = time.time()
        effective_from = now if valid_from is None else valid_from
        if any(old["valid_from"] is not None and old["valid_from"] > effective_from for old in contradictions):
            raise ValueError("replacement cannot predate the current fact")
        self.db.execute(
            """INSERT INTO triples
               (id, subject_id, predicate, object_id, object_value,
                relation_type, confidence, valid_from, valid_until,
                source_ref, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
            (tid, subject_id, predicate, object_id, object_value,
             relation_type, confidence, effective_from, source_ref, now),
        )

        # If contradictions found, close old facts (valid_until marks them as superseded)
        for old in contradictions:
            self.db.execute(
                "UPDATE triples SET valid_until = ? WHERE id = ?",
                (effective_from, old["id"]),
            )

        return (tid, contradictions)

    def _detect_contradictions(
        self, subject_id: str, predicate: str,
        object_id: str | None, object_value: str | None,
    ) -> list[dict]:
        """Find active triples about the same (subject, predicate) with different values."""
        rows = self.db.execute(
            """SELECT id, subject_id, predicate, object_id, object_value,
                      confidence, valid_from, source_ref
               FROM triples
               WHERE subject_id = ? AND predicate = ?
                 AND relation_type = 'fact'
                 AND valid_until IS NULL""",
            (subject_id, predicate),
        ).fetchall()

        contradictions = []
        for r in rows:
            old_obj = r[3]
            old_val = r[4]
            # Different object entity or different literal value. A literal that
            # names the same thing as an entity object is not a change.
            if (object_id, object_value) != (old_obj, old_val) and (
                self._object_key(object_id, object_value) != self._object_key(old_obj, old_val)
            ):
                contradictions.append({
                    "id": r[0], "subject_id": r[1], "predicate": r[2],
                    "object_id": r[3], "object_value": r[4],
                    "confidence": r[5], "valid_from": r[6], "source_ref": r[7],
                })
        return contradictions

    @transactional
    def reinforce_existing(self, subject_id: str, predicate: str, object_id: str | None,
                           object_value: str | None, relation_type: str, confidence: float) -> bool:
        """If this exact fact is already current, strengthen it instead of storing a copy.

        Returns True when an identical active triple exists. Its confidence
        rises to the larger of the two; nothing else changes.
        """
        row = self.db.execute(
            """SELECT id FROM triples
               WHERE subject_id = ? AND predicate = ? AND relation_type = ?
                 AND object_id IS ? AND object_value IS ? AND valid_until IS NULL
               LIMIT 1""",
            (subject_id, predicate, relation_type, object_id, object_value),
        ).fetchone()
        if row is None:
            return False
        self.db.execute(
            "UPDATE triples SET confidence = MAX(confidence, ?) WHERE id = ?", (confidence, row[0]),
        )
        return True

    def _object_key(self, object_id: str | None, object_value: str | None) -> str:
        if object_id is not None:
            row = self.db.execute("SELECT name FROM entities WHERE id = ?", (object_id,)).fetchone()
            return entity_key(row[0]) if row else object_id
        return entity_key(object_value or "")

    def get_triples(
        self,
        subject_id: str | None = None,
        predicate: str | None = None,
        object_id: str | None = None,
        active_only: bool = True,
        relation_type: str | None = None,
        as_of: float | None = None,
    ) -> list[dict]:
        """Query triples with optional filters."""
        conditions = []
        params = []

        if subject_id:
            conditions.append("subject_id = ?")
            params.append(subject_id)
        if predicate:
            conditions.append("predicate = ?")
            params.append(predicate)
        if object_id:
            conditions.append("object_id = ?")
            params.append(object_id)
        if relation_type:
            conditions.append("relation_type = ?")
            params.append(relation_type)
        if active_only and as_of is None:
            conditions.append("valid_until IS NULL")
        if as_of is not None:
            conditions.append("valid_from <= ? AND (valid_until IS NULL OR valid_until > ?)")
            params.extend([as_of, as_of])

        where = " AND ".join(conditions) if conditions else "1=1"
        rows = self.db.execute(
            f"""SELECT id, subject_id, predicate, object_id, object_value,
                       relation_type, confidence, valid_from, valid_until,
                       source_ref, created_at, access_count
                FROM triples WHERE {where}
                ORDER BY confidence DESC, created_at DESC""",
            params,
        ).fetchall()

        return [
            {
                "id": r[0], "subject_id": r[1], "predicate": r[2],
                "object_id": r[3], "object_value": r[4], "relation_type": r[5],
                "confidence": r[6], "valid_from": r[7], "valid_until": r[8],
                "source_ref": r[9], "created_at": r[10], "access_count": r[11],
            }
            for r in rows
        ]

    def neighbors(
        self,
        entity_id: str,
        max_depth: int = 1,
        active_only: bool = True,
        as_of: float | None = None,
    ) -> dict:
        """BFS neighbor walk from entity. Returns {depth: [triples]}."""
        result = {}
        visited_entities = {entity_id}
        frontier = {entity_id}

        for depth in range(1, max_depth + 1):
            triples_at_depth = []
            next_frontier = set()

            for eid in frontier:
                # Outgoing
                for t in self.get_triples(
                    subject_id=eid, active_only=active_only, as_of=as_of
                ):
                    triples_at_depth.append(t)
                    if t["object_id"] and t["object_id"] not in visited_entities:
                        next_frontier.add(t["object_id"])
                # Incoming
                for t in self.get_triples(
                    object_id=eid, active_only=active_only, as_of=as_of
                ):
                    triples_at_depth.append(t)
                    if t["subject_id"] not in visited_entities:
                        next_frontier.add(t["subject_id"])

            if triples_at_depth:
                result[depth] = triples_at_depth

            visited_entities.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break

        return result

    @transactional
    def touch(self, triple_ids: list[str]):
        """Update access count and last_accessed for retrieved triples."""
        triple_ids = list(dict.fromkeys(triple_ids))
        if not triple_ids:
            return
        now = time.time()
        for tid in triple_ids:
            self.db.execute(
                "UPDATE triples SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                (now, tid),
            )
        # Also touch the entities involved
        self.db.execute(
            f"""UPDATE entities SET access_count = access_count + 1, last_accessed = ?
                WHERE id IN (
                    SELECT DISTINCT subject_id FROM triples WHERE id IN ({','.join('?' * len(triple_ids))})
                    UNION
                    SELECT DISTINCT object_id FROM triples WHERE id IN ({','.join('?' * len(triple_ids))}) AND object_id IS NOT NULL
                )""",
            [now] + triple_ids + triple_ids,
        )

    def all_triples_for_spectral(self) -> tuple[list[dict], dict[str, int]]:
        """Get all active triples and entity index for spectral analysis."""
        entities = self.db.execute(
            "SELECT id FROM entities ORDER BY id"
        ).fetchall()
        entity_index = {r[0]: i for i, r in enumerate(entities)}

        triples = self.get_triples(active_only=True)
        # Filter to triples with entity objects (not literal-value-only)
        edge_triples = [t for t in triples if t["object_id"] is not None]
        return edge_triples, entity_index

    @transactional
    def delete_entity(self, entity_id: str) -> int:
        """Delete an entity and all its triples (both as subject and object). Returns count of deleted triples."""
        # Delete triples where this entity is subject or object
        c1 = self.db.execute(
            "DELETE FROM triples WHERE subject_id = ?", (entity_id,)
        ).rowcount
        c2 = self.db.execute(
            "DELETE FROM triples WHERE object_id = ?", (entity_id,)
        ).rowcount
        # Delete the entity itself
        self.db.execute("DELETE FROM entities WHERE id = ?", (entity_id,))
        return c1 + c2

    @transactional
    def delete_triple(self, triple_id: str) -> bool:
        """Hard-delete a specific triple. Returns True if found."""
        result = self.db.execute(
            "DELETE FROM triples WHERE id = ?", (triple_id,)
        )
        return result.rowcount > 0

    @transactional
    def merge_entities(self, keep_id: str, merge_id: str) -> int:
        """Merge merge_id into keep_id: reassign all triples, then delete merge_id.
        Returns number of triples reassigned."""
        if keep_id == merge_id:
            return 0
        if self.get_entity(keep_id) is None or self.get_entity(merge_id) is None:
            raise ValueError("both entities must exist before merging")
        reassigned = 0
        # Reassign triples where merge_id is subject
        r1 = self.db.execute(
            "UPDATE triples SET subject_id = ? WHERE subject_id = ?",
            (keep_id, merge_id),
        )
        reassigned += r1.rowcount
        # Reassign triples where merge_id is object
        r2 = self.db.execute(
            "UPDATE triples SET object_id = ? WHERE object_id = ?",
            (keep_id, merge_id),
        )
        reassigned += r2.rowcount
        # Keep metadata the survivor lacks, then delete the merged entity
        self.db.execute(
            """UPDATE entities
               SET entity_type = COALESCE(entity_type, (SELECT entity_type FROM entities WHERE id = ?)),
                   embedding = COALESCE(embedding, (SELECT embedding FROM entities WHERE id = ?))
               WHERE id = ?""",
            (merge_id, merge_id, keep_id),
        )
        self.db.execute("DELETE FROM entities WHERE id = ?", (merge_id,))
        return reassigned

    def list_entities(self, limit: int = 100) -> list[dict]:
        """List all entities with their triple counts."""
        rows = self.db.execute(
            """SELECT e.id, e.name, e.entity_type, e.confidence, e.created_at,
                      e.access_count,
                      (SELECT COUNT(*) FROM triples t
                       WHERE (t.subject_id = e.id OR t.object_id = e.id)
                         AND t.valid_until IS NULL) as active_triples
               FROM entities e
               ORDER BY active_triples DESC, e.confidence DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
        return [
            {"id": r[0], "name": r[1], "type": r[2], "confidence": round(r[3], 3),
             "created_at": r[4], "access_count": r[5], "active_triples": r[6]}
            for r in rows
        ]

    def list_triples_enriched(self, limit: int = 100) -> list[dict]:
        """List all active triples with resolved entity names."""
        rows = self.db.execute(
            """SELECT t.id, e1.name as subj, t.predicate,
                      COALESCE(e2.name, t.object_value) as obj,
                      t.confidence, t.created_at, t.relation_type
               FROM triples t
               JOIN entities e1 ON t.subject_id = e1.id
               LEFT JOIN entities e2 ON t.object_id = e2.id
               WHERE t.valid_until IS NULL
               ORDER BY t.confidence DESC, t.created_at DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
        return [
            {"id": r[0], "subject": r[1], "predicate": r[2], "object": r[3],
             "confidence": round(r[4], 3), "created_at": r[5], "type": r[6]}
            for r in rows
        ]

    def find_orphan_entities(self) -> list[dict]:
        """Find entities with no triples at all (active or historical)."""
        rows = self.db.execute(
            """SELECT e.id, e.name, e.entity_type, e.confidence
               FROM entities e
               WHERE NOT EXISTS (
                   SELECT 1 FROM triples t
                   WHERE t.subject_id = e.id OR t.object_id = e.id
               )
               ORDER BY e.name"""
        ).fetchall()
        return [{"id": r[0], "name": r[1], "type": r[2], "confidence": r[3]} for r in rows]

    def find_duplicate_entities(self, limit: int | None = None) -> list[list[dict]]:
        """Groups of entities that are the same thing written differently.

        Each group shares a canonical key (see :func:`entity_key`). The first
        member is the one a merge would keep: the best connected, then oldest.
        """
        rows = self.db.execute(
            """SELECT e.name_key, e.id, e.name,
                      (SELECT COUNT(*) FROM triples t
                       WHERE t.subject_id = e.id OR t.object_id = e.id) AS degree
               FROM entities e
               WHERE e.name_key IN (
                   SELECT name_key FROM entities GROUP BY name_key HAVING COUNT(*) > 1
               )
               ORDER BY e.name_key, degree DESC, e.created_at, e.id"""
        ).fetchall()
        groups: list[list[dict]] = []
        last_key = None
        for key, eid, name, degree in rows:
            if key != last_key:
                if limit is not None and len(groups) >= limit:
                    break
                groups.append([])
                last_key = key
            groups[-1].append({"id": eid, "name": name, "triples": degree})
        return groups

    @transactional
    def resolve_duplicate_entities(self) -> dict:
        """Merge every group of same-key entities into its best-connected member."""
        merged = reassigned = 0
        for group in self.find_duplicate_entities():
            keep = group[0]["id"]
            for other in group[1:]:
                reassigned += self.merge_entities(keep, other["id"])
                merged += 1
        # A merge can turn two facts into the same fact, or a fact into a self-loop.
        self_refs = self.db.execute(
            "DELETE FROM triples WHERE object_id IS NOT NULL AND subject_id = object_id"
        ).rowcount
        return {"entities_merged": merged, "triples_reassigned": reassigned, "self_references_removed": self_refs}

    @transactional
    def purge_expired(self) -> int:
        """Hard-delete all soft-deleted triples (valid_until IS NOT NULL)."""
        result = self.db.execute(
            "DELETE FROM triples WHERE valid_until IS NOT NULL"
        )
        return result.rowcount

    def triple_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM triples").fetchone()[0]

    def history(self, subject_id: str, predicate: str) -> list[dict]:
        """Get the full history of a (subject, predicate) pair, including superseded values."""
        return self.get_triples(
            subject_id=subject_id, predicate=predicate, active_only=False
        )
