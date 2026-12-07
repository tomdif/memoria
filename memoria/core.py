"""
Memoria: the orchestrator.

Ties together all layers:
  L1 — Raw conversation store (ground truth)
  L2 — Knowledge graph (primary retrieval target)
  L3 — Emergent cluster summaries

Provides the unified API that the MCP server and CLI consume.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from .schema import SCHEMA_SQL
from .storage import ConversationStore
from .graph import KnowledgeGraph
from .extractor import extract_from_text, ingest_extraction, prepare_embeddings, validate_extraction
from .database import transaction, transactional
from . import heuristic, validation
from .retriever import Retriever, RetrievalMode, RetrievalResponse, format_results
from .consolidator import Consolidator
from .compressor import compress, budget_report, CompressedMemory
from .embeddings import Embedder
from .scopes import MemoryScope, resolve_scope, scoped_db_path
from .maintenance import (
    all_database_usage,
    clean_stale_pending,
    compact_database,
    database_usage,
    default_archive_path,
    hard_quota_bytes,
    pending_state_usage,
)


class Memoria:
    """Main interface to the memoria system."""

    def __init__(
        self,
        db_path: str | Path = "~/.memoria/memoria.db",
        model_name: str = "all-MiniLM-L6-v2",
        llm_call=None,
        scope: MemoryScope | str | None = None,
        scope_cwd: str | Path | None = None,
        embedder: Embedder | None = None,
        enable_embeddings: bool | None = None,
    ):
        """Initialize memoria.

        Args:
            db_path: Path to SQLite database.
            model_name: Sentence transformer model for embeddings.
            llm_call: Optional callable(prompt: str) -> str for extraction/summarization.
                      If None, uses heuristic extraction (no LLM dependency).
            scope: ``global`` (legacy default), ``auto``, ``project:/path``, or
                   a resolved :class:`MemoryScope`.
            scope_cwd: Working directory used when resolving ``scope="auto"``.
            embedder: Optional shared embedder for multi-scope callers.
            enable_embeddings: False disables local embedding and reranking
                               models. None honors MEMORIA_NO_MODELS.
        """
        self.base_db_path = Path(db_path).expanduser()
        self.scope = resolve_scope(scope, cwd=scope_cwd)
        self.db_path = scoped_db_path(self.base_db_path, self.scope)
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            fd = os.open(self.db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)

        self.db = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA_SQL)
        except BaseException:
            self.db.close()
            raise
        if enable_embeddings is None:
            enable_embeddings = os.environ.get("MEMORIA_NO_MODELS", "").lower() not in {"1", "true", "yes"}

        self.store = ConversationStore(self.db)
        self.kg = KnowledgeGraph(self.db)
        self.embedder = (embedder or Embedder(model_name)) if enable_embeddings else None
        self.llm_call = llm_call
        self.retriever = Retriever(self.kg, self.embedder, llm_call, enable_reranking=enable_embeddings)
        self.consolidator = Consolidator(self.kg, self.embedder, llm_call)

    def remember(
        self,
        text: str,
        role: str = "user",
        session_id: str | None = None,
        metadata: dict | None = None,
        ensure_retrievable: bool = True,
        fallback_confidence: float = 0.7,
    ) -> dict:
        """Ingest a conversation turn: store raw, extract knowledge, update graph.

        This is the primary write path. Returns extraction stats. Raw provenance,
        facts, and supersession commit together. Unstructured input gets a
        searchable note unless ensure_retrievable is explicitly False.
        """
        validation.text(text, "text")
        validation.text(role, "role")
        validation.text(session_id, "session_id", optional=True)
        validation.boolean(ensure_retrievable, "ensure_retrievable")
        validation.number(fallback_confidence, "fallback_confidence", minimum=0, maximum=1)
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        stored_metadata = dict(metadata or {})
        stored_metadata.setdefault("scope", self.scope.scope_id)
        stored_metadata.setdefault("scope_label", self.scope.label)
        try:
            json.dumps(stored_metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must contain JSON-serializable values") from exc

        # Provider and model work happens before taking SQLite's writer lock.
        extraction = validate_extraction(
            extract_from_text(text, self.llm_call)
            if self.llm_call else self._heuristic_extract(text)
        )
        embeddings = prepare_embeddings(extraction, self.embedder)
        prepared_passages = self.retriever.passage_index.prepare(text)
        needs_note = ensure_retrievable and not any(
            extraction[key] for key in ("facts", "causal", "decisions")
        )
        note_embedding = (
            self.embedder.embed_single(text[:2000])
            if needs_note and self.embedder else None
        )
        with transaction(self.db):
            hard_limit = hard_quota_bytes()
            if hard_limit is not None:
                usage = database_usage(self.db, self.db_path)
                if usage["physical_bytes"] >= hard_limit:
                    raise RuntimeError(
                        "MEMORIA_HARD_MAX_DB_MB reached for this scope; "
                        "run `memoria storage status` and retention maintenance."
                    )
            conv_id = self.store.append(
                text, role=role, session_id=session_id, metadata=stored_metadata,
            )
            self.retriever.passage_index.add(conv_id, prepared_passages)
            stats = ingest_extraction(
                self.kg, extraction, source_ref=conv_id, embeddings=embeddings,
            )
            if needs_note:
                self._add_note(conv_id, text, fallback_confidence, note_embedding)
                stats["entities_added"] += 1
                stats["triples_added"] = 1
                stats["fallback_note"] = True
        stats["conversation_id"] = conv_id
        stats["scope"] = self.scope.scope_id
        if os.environ.get("MEMORIA_MAX_DB_MB"):
            quota = database_usage(self.db, self.db_path)
            if quota["quota_exceeded"]:
                stats["storage_warning"] = {
                    "quota_bytes": quota["quota_bytes"],
                    "physical_bytes": quota["physical_bytes"],
                    "message": "MEMORIA_MAX_DB_MB soft quota exceeded; run `memoria storage status`.",
                }
        return stats

    def _add_note(self, conv_id: str, text: str, confidence: float, embedding=None,
                  valid_from: float | None = None) -> None:
        """Store a whole turn as a searchable note when it yields no facts."""
        note_entity = self.kg.add_entity(
            f"Memory {conv_id}", entity_type="memory", embedding=embedding,
        )
        self.kg.add_triple(
            note_entity, "records", object_value=text,
            relation_type="fact", confidence=confidence,
            valid_from=valid_from, source_ref=conv_id, replace_existing=False,
        )

    def reextract_hook_facts(self, apply: bool = False) -> dict:
        """Rebuild the facts of hook-captured turns with the current heuristic extractor.

        Hooks never use an LLM, so every fact they stored came from the
        model-free extractor. Versions before 0.3.1 used a regular expression
        that stored sentence fragments as facts ("This | is | progress toward")
        and let them supersede one another, which made recall flag many
        unrelated turns as out of date. This replays those turns in the order
        they were stored: their old facts are removed (anything they wrongly
        superseded is restored), the new extractor runs on the original text
        with the original dates, and a turn that now yields no facts gets a
        whole-text note. Turns written through the CLI, MCP or Python API are
        untouched. Preview unless ``apply`` is True.
        """
        validation.boolean(apply, "apply")
        turns = self.db.execute(
            """SELECT id, content, timestamp, json_extract(metadata, '$.memory_kind')
               FROM conversations
               WHERE json_extract(metadata, '$.source') LIKE '%-hook'
               ORDER BY timestamp, rowid"""
        ).fetchall()
        hook_ids = [row[0] for row in turns]
        old = []
        for start in range(0, len(hook_ids), 500):
            batch = hook_ids[start:start + 500]
            marks = ",".join("?" for _ in batch)
            old.extend(self.db.execute(
                f"""SELECT id, subject_id, predicate, valid_from, valid_until FROM triples
                    WHERE source_ref IN ({marks}) AND predicate != 'records'""", batch,
            ).fetchall())
        old_ids = {row[0] for row in old}
        report = {
            "dry_run": not apply,
            "hook_turns": len(turns),
            "old_facts": len(old),
            "old_superseded": sum(row[4] is not None for row in old),
        }
        new_facts = [heuristic.extract(content) for _, content, _, _ in turns]
        report["new_facts"] = sum(len(item["facts"]) for item in new_facts)
        report["new_replacing_facts"] = sum(
            fact["replace_existing"] for item in new_facts for fact in item["facts"]
        )
        if not apply:
            return report

        # Model work happens before taking SQLite's writer lock.
        prepared = [
            (validate_extraction(item), prepare_embeddings(item, self.embedder))
            for item in new_facts
        ]
        note_embeddings = {
            conv_id: self.embedder.embed_single(content[:2000])
            for (conv_id, content, _, _), item in zip(turns, new_facts)
            if self.embedder is not None and not item["facts"] and content.strip()
        }
        with transaction(self.db):
            report.update(self._rebuild_hook_facts(turns, prepared, note_embeddings, old))
        return report

    def _rebuild_hook_facts(self, turns, prepared, note_embeddings, old) -> dict:
        hook_ids = [row[0] for row in turns]
        old_ids = {row[0] for row in old}
        # Restore facts outside this set that one of the old facts closed.
        restored = 0
        for _, subject_id, predicate, valid_from, _ in old:
            for (tid,) in self.db.execute(
                """SELECT id FROM triples WHERE subject_id = ? AND predicate = ?
                   AND valid_until = ?""", (subject_id, predicate, valid_from),
            ).fetchall():
                if tid not in old_ids:
                    self.db.execute("UPDATE triples SET valid_until = NULL WHERE id = ?", (tid,))
                    restored += 1
        for start in range(0, len(hook_ids), 500):
            batch = hook_ids[start:start + 500]
            marks = ",".join("?" for _ in batch)
            self.db.execute(
                f"DELETE FROM triples WHERE source_ref IN ({marks}) AND predicate != 'records'", batch,
            )
        has_note = {
            row[0] for row in self.db.execute(
                "SELECT DISTINCT source_ref FROM triples WHERE predicate = 'records'"
            )
        }
        note_confidence = {"user_preference": 0.95, "project_fact": 0.9}
        written = notes = 0
        for (conv_id, content, timestamp, kind), (extraction, embeddings) in zip(turns, prepared):
            try:
                stats = ingest_extraction(
                    self.kg, extraction, source_ref=conv_id,
                    embeddings=embeddings, valid_from=timestamp,
                )
            except ValueError:
                # A replacement would predate a newer current fact (written later
                # through another interface): keep both rather than rewrite history.
                additive = dict(extraction, facts=[
                    dict(fact, replace_existing=False) for fact in extraction["facts"]
                ])
                stats = ingest_extraction(
                    self.kg, additive, source_ref=conv_id,
                    embeddings=embeddings, valid_from=timestamp,
                )
            written += stats["triples_added"]
            if not extraction["facts"] and conv_id not in has_note and content.strip():
                self._add_note(conv_id, content, note_confidence.get(kind, 0.65),
                               note_embeddings.get(conv_id), timestamp)
                notes += 1
            # Date the rebuilt facts by their turn so recency ranking is unchanged.
            self.db.execute(
                "UPDATE triples SET created_at = ? WHERE source_ref = ? AND created_at > ?",
                (timestamp, conv_id, timestamp),
            )
        return {
            "removed_facts": len(old), "restored_facts": restored,
            "written_facts": written, "notes_added": notes,
            "orphan_entities": len(self.kg.find_orphan_entities()),
        }

    def recall(self, query: str, top_k: int = 20, as_of: float | None = None,
               mode: str = "balanced", passages: int | None = None) -> RetrievalResponse:
        """Retrieve memories relevant to a query: ranked facts plus original text.

        Args:
            mode: ``speed``, ``balanced``, or ``quality``. The modes select
                  reranking depth; measured latency depends on corpus and hardware.
            passages: How many original stored turns to return with the facts.
                  None means up to 3 (never more than ``top_k``); 0 disables.
        """
        validation.text(query, "query")
        validation.integer(top_k, "top_k", maximum=1000)
        if as_of is not None:
            validation.number(as_of, "as_of")
        if passages is not None:
            validation.integer(passages, "passages", maximum=50)
        retrieval_mode = RetrievalMode(mode)
        return self.retriever.retrieve(
            query, top_k=top_k, as_of=as_of, mode=retrieval_mode, passages=passages,
        )

    def recall_formatted(self, query: str, top_k: int = 20, mode: str = "balanced",
                         as_of: float | None = None, passages: int | None = None) -> str:
        """Retrieve and format results as readable text."""
        response = self.recall(query, top_k=top_k, mode=mode, as_of=as_of, passages=passages)
        return format_results(response, self.kg)

    def consolidate(self, **kwargs) -> dict:
        """Run memory consolidation. Call periodically or before sessions."""
        return self.consolidator.consolidate(**kwargs)

    def recall_json(self, query: str, top_k: int = 20, mode: str = "balanced",
                    as_of: float | None = None, passages: int | None = None) -> dict:
        """Return ranked facts with stable IDs, temporal validity, and provenance."""
        response = self.recall(query, top_k=top_k, mode=mode, as_of=as_of, passages=passages)
        results = []
        for result in response.results:
            fact = dict(result.triple)
            subject = self.kg.get_entity(fact["subject_id"])
            obj = self.kg.get_entity(fact["object_id"]) if fact.get("object_id") else None
            fact["subject_name"] = subject.name if subject else None
            fact["object_name"] = obj.name if obj else None
            source = self.store.get(fact["source_ref"]) if fact.get("source_ref") else None
            results.append({
                "fact": fact, "score": result.score, "source": result.source,
                "depth": result.depth, "provenance": source,
            })
        return {
            "results": results, "count": len(results), "mode": response.mode,
            "passages": [
                {"conversation_id": p.conversation_id, "text": p.text, "score": p.score,
                 "timestamp": p.timestamp, "role": p.role, "session_id": p.session_id,
                 "truncated": p.truncated, "superseded": p.superseded}
                for p in response.passages
            ],
            "scope": self.scope.scope_id, "query_entities": response.query_entities,
            "passes_used": response.passes_used,
            "screening_depth": response.screening_depth,
            "local_spectral_gap": response.local_spectral_gap,
        }

    def compress(self, budget_tokens: int = 200) -> CompressedMemory:
        """Compress full memory state into a token budget.

        Uses spectral ranking: project graph onto top eigenvectors of the
        Laplacian, keep triples with highest spectral importance. The number
        of eigenvectors scales with the budget — more tokens, more detail.

        Tiers:  L0 (≤50) identity only
                L1 (≤200) key facts, compact
                L2 (≤2000) cluster summaries + facts
                L3 (>2000) full detail
        """
        validation.integer(budget_tokens, "budget_tokens", minimum=1)
        return compress(self.kg, budget_tokens=budget_tokens, llm_call=self.llm_call)

    def budget_report(self) -> dict:
        """Show what you'd get at each compression tier."""
        return budget_report(self.kg)

    def history(self, entity_name: str, predicate: str | None = None) -> list[dict]:
        """Get the full history of an entity, including superseded values."""
        entities = self.kg.find_entities(entity_name)
        if not entities:
            return []

        results = []
        for entity in entities:
            if predicate:
                triples = self.kg.history(entity.id, predicate)
            else:
                triples = self.kg.get_triples(subject_id=entity.id, active_only=False)
            for t in triples:
                t["entity_name"] = entity.name
            results.extend(triples)

        return sorted(results, key=lambda t: t.get("created_at", 0))

    def graph_stats(self) -> dict:
        """Get full system statistics including spectral analysis."""
        base = self.consolidator.stats()
        base["conversations"] = self.store.count()
        base["db_path"] = str(self.db_path)
        base["scope"] = self.scope.scope_id
        base["scope_label"] = self.scope.label
        return base

    def storage_status(self, *, all_scopes: bool = False) -> dict:
        """Report current-scope database usage and temporary hook state."""
        state_dir = Path(
            os.environ.get("MEMORIA_HOOK_STATE_DIR", "~/.memoria/hook-state")
        ).expanduser()
        current = database_usage(self.db, self.db_path)
        result = {
            "scope": self.scope.scope_id,
            "database": current,
            "pending_hook_state": pending_state_usage(state_dir),
        }
        if all_scopes:
            result["all_scopes"] = all_database_usage(
                self.base_db_path,
                current_path=self.db_path,
                current_usage=current,
            )
        return result

    def backup(self, destination: str | Path) -> dict:
        """Save a verified, complete snapshot of this scope to a new file."""
        from .maintenance import backup_database
        return backup_database(self.db, destination)

    def check_storage(self) -> dict:
        """Inspect SQLite, foreign-key, and full-text index integrity."""
        from .maintenance import check_database
        return check_database(self.db)

    @transactional
    def retain_raw_history(
        self,
        *,
        older_than_days: float | None = None,
        keep_latest: int | None = None,
        limit: int | None = None,
        archive_path: str | Path | None = None,
        apply: bool = False,
    ) -> dict:
        """Preview or archive old raw provenance while preserving graph facts."""
        validation.boolean(apply, "apply")
        if older_than_days is not None:
            validation.number(older_than_days, "older_than_days", minimum=0)
        cutoff = (
            time.time() - older_than_days * 86400
            if older_than_days is not None
            else None
        )
        candidates = self.store.retention_candidates(
            older_than=cutoff,
            keep_latest=keep_latest,
            limit=limit,
        )
        raw_bytes = sum(len(item["content"].encode("utf-8")) for item in candidates)
        result = {
            "dry_run": not apply,
            "candidates": len(candidates),
            "raw_content_bytes": raw_bytes,
            "archive_path": str(
                Path(archive_path).expanduser()
                if archive_path
                else default_archive_path(self.db_path)
            ),
            "graph_facts_preserved": True,
        }
        if not apply or not candidates:
            return result
        archived = self.store.archive_and_delete(candidates, result["archive_path"])
        result.update(archived)
        return result

    def maintain_storage(
        self,
        *,
        vacuum: bool = False,
        stale_pending_days: float | None = None,
        apply_stale_cleanup: bool = False,
    ) -> dict:
        """Checkpoint storage, optionally vacuum, and inspect stale hook state."""
        validation.boolean(vacuum, "vacuum")
        validation.boolean(apply_stale_cleanup, "apply_stale_cleanup")
        if stale_pending_days is not None:
            validation.number(stale_pending_days, "stale_pending_days", minimum=0)
        result = {"database": compact_database(self.db, self.db_path, vacuum=vacuum)}
        if stale_pending_days is not None:
            state_dir = Path(
                os.environ.get("MEMORIA_HOOK_STATE_DIR", "~/.memoria/hook-state")
            ).expanduser()
            result["stale_pending"] = clean_stale_pending(
                state_dir,
                older_than_days=stale_pending_days,
                dry_run=not apply_stale_cleanup,
            )
        return result

    def restore_raw_history(
        self,
        archive_path: str | Path,
        *,
        limit: int | None = None,
        apply: bool = False,
    ) -> dict:
        """Validate and optionally restore a raw-provenance JSONL archive."""
        validation.boolean(apply, "apply")
        rows = self.store.read_archive(archive_path, limit=limit)
        existing = 0
        for row in rows:
            if self.store.get(str(row["id"])) is not None:
                existing += 1
        result = {
            "dry_run": not apply,
            "archive_path": str(Path(archive_path).expanduser()),
            "candidates": len(rows),
            "already_present": existing,
        }
        if apply:
            result.update(self.store.restore_archive(rows))
        return result

    def entity_context(self, entity_name: str) -> dict:
        """Get everything known about an entity — current facts, history, neighbors."""
        entities = self.kg.find_entities(entity_name)
        if not entities:
            return {"error": f"No entity found matching '{entity_name}'"}

        entity = entities[0]
        current = self.kg.get_triples(subject_id=entity.id, active_only=True)
        incoming = self.kg.get_triples(object_id=entity.id, active_only=True)
        historical = self.kg.get_triples(subject_id=entity.id, active_only=False)

        # Resolve entity names for readability
        def enrich(triples):
            enriched = []
            for t in triples:
                t = dict(t)
                if t.get("object_id"):
                    obj = self.kg.get_entity(t["object_id"])
                    t["object_name"] = obj.name if obj else None
                subj = self.kg.get_entity(t["subject_id"])
                t["subject_name"] = subj.name if subj else None
                enriched.append(t)
            return enriched

        return {
            "entity": {"id": entity.id, "name": entity.name, "type": entity.type if hasattr(entity, 'type') else entity.entity_type},
            "current_facts": enrich(current),
            "incoming_relations": enrich(incoming),
            "history": enrich(historical),
            "superseded_count": sum(1 for t in historical if t.get("valid_until")),
        }

    def _heuristic_extract(self, text: str) -> dict:
        """Fallback extraction without an LLM; see :mod:`memoria.heuristic`."""
        return heuristic.extract(text)

    @transactional
    def cleanup(
        self,
        action: str,
        entity_name: str | None = None,
        entity_id: str | None = None,
        triple_id: str | None = None,
        merge_into: str | None = None,
        apply: bool = False,
    ) -> dict:
        """Clean up the knowledge graph.

        Actions:
          - "list_entities": Show all entities with triple counts
          - "list_triples": Show all active triples with resolved names
          - "delete_entity": Delete entity by name or ID and all its triples
          - "delete_triple": Delete a specific triple by ID
          - "merge_entities": Merge entity_name into merge_into (keeps merge_into)
          - "find_duplicates": Find entities that are the same name written differently
          - "resolve_duplicates": Merge those groups (preview unless apply=True)
          - "find_orphans": Find entities with no active or historical triples
          - "purge_orphans": Delete all true orphan entities
          - "purge_expired": Permanently delete superseded/expired history
          - "reextract_hook_facts": Rebuild hook-captured facts with the current
            extractor (preview unless apply=True)
        """
        if action == "list_entities":
            entities = self.kg.list_entities()
            return {"entities": entities, "count": len(entities)}

        elif action == "list_triples":
            triples = self.kg.list_triples_enriched()
            return {"triples": triples, "count": len(triples)}

        elif action == "delete_entity":
            if entity_id:
                deleted = self.kg.delete_entity(entity_id)
                return {"deleted_triples": deleted, "entity_id": entity_id}
            elif entity_name:
                entities = self.kg.find_entities(entity_name)
                if not entities:
                    return {"error": f"No entity found matching '{entity_name}'"}
                # Exact match only
                exact = [e for e in entities if e.name.lower() == entity_name.lower()]
                if not exact:
                    return {
                        "error": "No exact match. Candidates:",
                        "candidates": [{"id": e.id, "name": e.name} for e in entities],
                    }
                total = 0
                deleted_ids = []
                for e in exact:
                    total += self.kg.delete_entity(e.id)
                    deleted_ids.append(e.id)
                return {"deleted_triples": total, "deleted_entities": deleted_ids}
            else:
                return {"error": "Provide entity_name or entity_id"}

        elif action == "delete_triple":
            if not triple_id:
                return {"error": "Provide triple_id"}
            found = self.kg.delete_triple(triple_id)
            return {"deleted": found, "triple_id": triple_id}

        elif action == "merge_entities":
            if not entity_name or not merge_into:
                return {"error": "Provide entity_name (to remove) and merge_into (to keep)"}
            src = self.kg.find_entities(entity_name)
            dst = self.kg.find_entities(merge_into)
            if not src:
                return {"error": f"Source entity '{entity_name}' not found"}
            if not dst:
                return {"error": f"Target entity '{merge_into}' not found"}
            src_exact = [e for e in src if e.name.lower() == entity_name.lower()]
            dst_exact = [e for e in dst if e.name.lower() == merge_into.lower()]
            if not src_exact:
                return {"error": f"No exact match for '{entity_name}'",
                        "candidates": [{"id": e.id, "name": e.name} for e in src]}
            if not dst_exact:
                return {"error": f"No exact match for '{merge_into}'",
                        "candidates": [{"id": e.id, "name": e.name} for e in dst]}
            reassigned = self.kg.merge_entities(dst_exact[0].id, src_exact[0].id)
            return {"merged": entity_name, "into": merge_into, "triples_reassigned": reassigned}

        elif action == "find_duplicates":
            dupes = self.kg.find_duplicate_entities()
            shown = dupes[:50]
            return {"duplicates": shown, "count": len(dupes), "truncated": len(dupes) > len(shown),
                    "entities_mergeable": sum(len(g) - 1 for g in dupes)}

        elif action == "resolve_duplicates":
            dupes = self.kg.find_duplicate_entities()
            preview = {"groups": len(dupes), "entities_mergeable": sum(len(g) - 1 for g in dupes),
                       "examples": [[e["name"] for e in g] for g in dupes[:10]]}
            if not apply:
                return {"dry_run": True, **preview}
            return {"dry_run": False, **preview, **self.kg.resolve_duplicate_entities()}

        elif action == "find_orphans":
            orphans = self.kg.find_orphan_entities()
            return {"orphans": orphans, "count": len(orphans)}

        elif action == "purge_orphans":
            orphans = self.kg.find_orphan_entities()
            for o in orphans:
                self.kg.delete_entity(o["id"])
            return {"purged": len(orphans)}

        elif action == "purge_expired":
            count = self.kg.purge_expired()
            return {"purged_triples": count}

        elif action == "reextract_hook_facts":
            return self.reextract_hook_facts(apply=apply)

        else:
            return {"error": f"Unknown action: {action}. "
                    "Valid: list_entities, list_triples, delete_entity, delete_triple, "
                    "merge_entities, find_duplicates, resolve_duplicates, find_orphans, purge_orphans, purge_expired, "
                    "reextract_hook_facts"}

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
