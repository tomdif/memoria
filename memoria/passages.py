"""
Passage index over the raw conversation store.

Graph facts are a lossy index: an extracted triple keeps the gist of a note but
drops most numbers, names, and qualifiers. The original text is the ground
truth, so recall also searches it directly. Each stored turn is split into
short overlapping windows, embedded once at write time, and ranked with the
same recipe the session benchmarks use: dense and BM25 ranks fused by
reciprocal rank, with a cross-encoder as an advisory signal.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass

import numpy as np

from .embeddings import deserialize_embedding, serialize_embedding


PASSAGE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    content TEXT NOT NULL,
    start INTEGER NOT NULL DEFAULT 0,  -- character offset of the window in its turn
    embedding BLOB,
    UNIQUE(conversation_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_passages_conversation ON passages(conversation_id);
CREATE TRIGGER IF NOT EXISTS passages_conversation_deleted AFTER DELETE ON conversations BEGIN
    DELETE FROM passages WHERE conversation_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS passages_conversation_updated AFTER UPDATE OF content ON conversations BEGIN
    DELETE FROM passages WHERE conversation_id = old.id;
END;
"""

WINDOW_CHARS = 420
WINDOW_OVERLAP = 100
MAX_INDEXED_CHARS = 40_000
_RRF_CONSTANT = 60.0
_RERANK_WINDOWS = {"speed": 12, "balanced": 24, "quality": 40}
_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|\n+")


@dataclass
class PassageResult:
    """A stretch of an original stored turn that matches the query."""
    conversation_id: str
    text: str
    score: float
    timestamp: float
    role: str
    session_id: str | None = None
    truncated: bool = False
    superseded: bool = False  # a fact extracted from this turn was later replaced


def split_passages(text: str, size: int = WINDOW_CHARS, overlap: int = WINDOW_OVERLAP) -> list[str]:
    """Split text into overlapping windows that end on sentence boundaries when possible."""
    return [window for window, _ in split_with_offsets(text, size, overlap)]


def split_with_offsets(text: str, size: int = WINDOW_CHARS,
                       overlap: int = WINDOW_OVERLAP) -> list[tuple[str, int]]:
    """Windows plus the character offset in ``text`` where each one starts."""
    text = text[:MAX_INDEXED_CHARS]
    if not text.strip():
        return []
    if len(text.strip()) <= size:
        return [(text.strip(), len(text) - len(text.lstrip()))]
    pieces: list[tuple[str, int]] = []
    position = 0
    for boundary in list(_BOUNDARY.finditer(text)) + [None]:
        end = boundary.start() if boundary else len(text)
        raw = text[position:end]
        start = position + (len(raw) - len(raw.lstrip()))
        piece = raw.strip()
        while len(piece) > size:  # an unbroken run longer than a window
            pieces.append((piece[:size], start))
            piece, start = piece[size:], start + size
        if piece:
            pieces.append((piece, start))
        position = boundary.end() if boundary else len(text)

    windows: list[tuple[str, int]] = []
    current: list[tuple[str, int]] = []
    length = 0
    for piece, start in pieces:
        if current and length + len(piece) + 1 > size:
            windows.append((" ".join(p for p, _ in current), current[0][1]))
            # Carry the tail of this window forward so a fact that straddles
            # the boundary is whole in at least one window.
            carried: list[tuple[str, int]] = []
            carried_length = 0
            for previous in reversed(current):
                if carried_length + len(previous[0]) + 1 > overlap:
                    break
                carried.insert(0, previous)
                carried_length += len(previous[0]) + 1
            current, length = carried, carried_length
        current.append((piece, start))
        length += len(piece) + 1
    if current:
        windows.append((" ".join(p for p, _ in current), current[0][1]))
    return windows


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1-based descending ranks."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class PassageIndex:
    """Windows of stored turns, embedded once and searched on every recall."""

    def __init__(self, db: sqlite3.Connection, embedder=None):
        self.db = db
        self.embedder = embedder
        self._cache_key: tuple | None = None
        self._cache: dict | None = None
        self._ready = False
        self._has_conversations()

    def _has_conversations(self) -> bool:
        """True once the raw store exists; creates the index tables the first time it does."""
        if not self._ready:
            if self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'conversations'"
            ).fetchone() is None:
                return False
            self.db.executescript(PASSAGE_SCHEMA_SQL)
            self._ready = True
        return True

    # --- write path ---

    def prepare(self, text: str) -> list[tuple[str, int, np.ndarray | None]]:
        """Split and embed a turn into (window, start offset, vector). Call before taking the write lock."""
        windows = split_with_offsets(text)
        if not windows:
            return []
        if self.embedder is None:
            return [(window, start, None) for window, start in windows]
        vectors = self.embedder.embed([window for window, _ in windows])
        return [(window, start, vector) for (window, start), vector in zip(windows, vectors)]

    def add(self, conversation_id: str, prepared: list[tuple[str, int, np.ndarray | None]]) -> int:
        """Store prepared windows for a turn. Runs inside the caller's transaction."""
        self.db.execute("DELETE FROM passages WHERE conversation_id = ?", (conversation_id,))
        self.db.executemany(
            "INSERT INTO passages (conversation_id, seq, content, start, embedding) VALUES (?, ?, ?, ?, ?)",
            [
                (conversation_id, seq, window, start, serialize_embedding(vector))
                for seq, (window, start, vector) in enumerate(prepared)
            ],
        )
        return len(prepared)

    def sync(self, batch_size: int = 256) -> dict:
        """Index turns that have no windows yet and embed windows that lack a vector.

        Covers databases written before the index existed, restored archives,
        and turns stored while models were disabled. Idempotent and cheap when
        there is nothing to do.
        """
        if not self._has_conversations():
            return {"indexed_turns": 0, "embedded_windows": 0}
        missing = self.db.execute(
            """SELECT c.id, c.content FROM conversations c
               WHERE NOT EXISTS (SELECT 1 FROM passages p WHERE p.conversation_id = c.id)
                 AND LENGTH(TRIM(c.content)) > 0"""
        ).fetchall()
        for conversation_id, content in missing:
            self.add(conversation_id, [(window, start, None) for window, start in split_with_offsets(content)])
        embedded = 0
        if self.embedder is not None:
            while True:
                rows = self.db.execute(
                    "SELECT id, content FROM passages WHERE embedding IS NULL LIMIT ?", (batch_size,)
                ).fetchall()
                if not rows:
                    break
                vectors = self.embedder.embed([content for _, content in rows])
                self.db.executemany(
                    "UPDATE passages SET embedding = ? WHERE id = ?",
                    [(serialize_embedding(vector), pid) for (pid, _), vector in zip(rows, vectors)],
                )
                embedded += len(rows)
        if missing or embedded:
            self.db.commit()
        return {"indexed_turns": len(missing), "embedded_windows": embedded}

    # --- read path ---

    def _load(self) -> dict:
        key = self.db.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM passages").fetchone()
        if self._cache is not None and self._cache_key == key:
            return self._cache
        rows = self.db.execute(
            """SELECT p.id, p.conversation_id, p.seq, p.content, p.embedding, c.timestamp, p.start
               FROM passages p JOIN conversations c ON c.id = p.conversation_id
               ORDER BY p.conversation_id, p.seq"""
        ).fetchall()
        dimension = None
        vectors = []
        for row in rows:
            vector = deserialize_embedding(row[4])
            if vector is not None and dimension is None:
                dimension = vector.size
            vectors.append(vector)
        has_vector = np.array(
            [v is not None and v.size == dimension and bool(np.isfinite(v).all()) for v in vectors], dtype=bool
        )
        matrix = (
            np.stack([v if ok else np.zeros(dimension, dtype=np.float32) for v, ok in zip(vectors, has_vector)])
            if dimension and len(rows) else np.zeros((len(rows), 0), dtype=np.float32)
        )
        tokens = [_tokenize(row[3]) for row in rows]
        bm25 = None
        if any(tokens):
            # BM25Plus keeps IDF positive, so a term shared by most windows of a
            # small store still counts and a zero score means no shared term.
            from rank_bm25 import BM25Plus
            bm25 = BM25Plus(tokens, delta=0)
        self._cache = {
            "conversation_ids": [row[1] for row in rows],
            "starts": [row[6] for row in rows],
            "texts": [row[3] for row in rows],
            "timestamps": np.array([row[5] for row in rows], dtype=float),
            "matrix": matrix, "has_vector": has_vector, "bm25": bm25,
        }
        self._cache_key = key
        return self._cache

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        as_of: float | None = None,
        mode: str = "balanced",
        reranker=None,
        max_chars: int = 700,
    ) -> list[PassageResult]:
        """Return the best-matching stretch of each of the top_k most relevant turns."""
        if top_k <= 0 or not self._has_conversations():
            return []
        self.sync()
        index = self._load()
        texts = index["texts"]
        if not texts:
            return []
        n = len(texts)
        eligible = np.ones(n, dtype=bool) if as_of is None else index["timestamps"] <= as_of
        if not eligible.any():
            return []

        stage = np.zeros(n)
        signals = 0
        if self.embedder is not None and index["matrix"].shape[1] and index["has_vector"].any():
            query_vector = np.asarray(self.embedder.embed_single(query), dtype=np.float32)
            if query_vector.size == index["matrix"].shape[1]:
                dense = index["matrix"] @ query_vector
                dense[~index["has_vector"]] = -np.inf
                dense[~eligible] = -np.inf
                stage += 1.0 / (_RRF_CONSTANT + _ranks(dense))
                signals += 1
        lexical = None
        if index["bm25"] is not None:
            lexical = np.asarray(index["bm25"].get_scores(_tokenize(query)), dtype=float)
            lexical[~eligible] = -np.inf
            if np.isfinite(lexical).any() and lexical[np.isfinite(lexical)].max() > 0:
                stage += 1.0 / (_RRF_CONSTANT + _ranks(lexical))
                signals += 1
            else:
                lexical = None
        if not signals:
            return []
        stage[~eligible] = -np.inf
        if signals == 1 and lexical is not None:
            # Lexical only (models disabled): a window sharing no term is not a match.
            stage[lexical <= 0] = -np.inf

        final = stage.copy()
        if reranker is not None:
            if callable(reranker) and not hasattr(reranker, "predict"):
                reranker = reranker()  # loaded only now that there is something to rank
            count = min(_RERANK_WINDOWS.get(mode, 24), int(np.isfinite(stage).sum()))
            candidates = np.argsort(-stage, kind="stable")[:count]
            cross = np.asarray(
                reranker.predict([(query, texts[int(i)]) for i in candidates]), dtype=float
            ).reshape(-1)
            # Advisory: the cross-encoder can promote a window but cannot erase
            # a strong full-corpus dense or lexical rank.
            final[candidates] += 0.5 / (_RRF_CONSTANT + _ranks(cross))

        best: dict[str, int] = {}
        for i in np.argsort(-final, kind="stable"):
            i = int(i)
            if not np.isfinite(final[i]):
                break
            conversation_id = index["conversation_ids"][i]
            if conversation_id not in best:
                best[conversation_id] = i
                if len(best) >= top_k:
                    break
        if not best:
            return []

        meta = {}
        ids = list(best)
        placeholders = ",".join("?" for _ in ids)
        for row in self.db.execute(
            f"""SELECT c.id, c.content, c.timestamp, c.role, c.session_id,
                       EXISTS (SELECT 1 FROM triples t
                               WHERE t.source_ref = c.id AND t.valid_until IS NOT NULL)
                FROM conversations c WHERE c.id IN ({placeholders})""", ids,
        ):
            meta[row[0]] = row
        top_score = max(float(final[i]) for i in best.values())
        results = []
        for conversation_id, i in best.items():
            row = meta.get(conversation_id)
            if row is None:
                continue
            text, truncated = self._excerpt(row[1], index["starts"][i], len(texts[i]), max_chars)
            results.append(PassageResult(
                conversation_id=conversation_id, text=text,
                score=float(final[i]) / top_score if top_score > 0 else 0.0,
                timestamp=row[2], role=row[3], session_id=row[4],
                truncated=truncated, superseded=bool(row[5]),
            ))
        return results

    @staticmethod
    def _excerpt(full_text: str, window_start: int, window_length: int, max_chars: int) -> tuple[str, bool]:
        """The whole turn if it fits, otherwise max_chars of it around the matching window."""
        if len(full_text.strip()) <= max_chars:
            return full_text.strip(), False
        lead = max(0, (max_chars - window_length) // 4)  # a little context before, more after
        start = max(0, min(window_start - lead, len(full_text) - max_chars))
        if 0 < start < window_start:  # begin on a word
            space = full_text.find(" ", start, window_start)
            if space >= 0:
                start = space + 1
        text = full_text[start:start + max_chars].strip()
        return ("…" if start > 0 else "") + text + ("…" if start + max_chars < len(full_text) else ""), True


NOTE_PREDICATE = "records"  # whole-turn notes: "Memory <id> records <text>"


def is_note(triple: dict) -> bool:
    """True for a whole-turn note stored when a turn yielded no facts."""
    return triple.get("predicate") == NOTE_PREDICATE and bool(triple.get("object_value"))


def compact(text: str, limit: int) -> str:
    """Collapse whitespace and cut at a word boundary to at most ``limit`` characters."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] if " " in text[:limit] else text[:limit]
    return cut + "…"


def format_passages(passages: list[PassageResult]) -> list[str]:
    """Readable lines for text recall output."""
    lines = []
    for number, passage in enumerate(passages, start=1):
        date = time.strftime("%Y-%m-%d", time.localtime(passage.timestamp))
        flags = " [contains a fact that was later superseded]" if passage.superseded else ""
        lines.append(f"  [P{number}] ({date}, {passage.role}, score={passage.score:.3f}){flags}")
        lines.append(f"       {compact(passage.text, len(passage.text))}")
    return lines
