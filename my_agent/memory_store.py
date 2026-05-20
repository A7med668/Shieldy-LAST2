from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    from my_agent.memory import clean_memory_text, should_store_user_preference
except Exception:
    def clean_memory_text(text: str, max_chars: int = 1200) -> str:
        text = re.sub(r"\s+", " ", str(text or "")).strip()
        return text[:max_chars].rstrip() + "..." if len(text) > max_chars else text

    def should_store_user_preference(text: str) -> bool:
        lowered = (text or "").lower()
        return any(x in lowered for x in ["from now on", "always", "prefer", "من دلوقتي", "دايما", "خليك"])


# ============================================================
# CONFIG
# ============================================================

DB_PATH = Path(os.getenv("MEMORY_DB_PATH", "data/memory/shieldy_memory.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

EMBED_DIM = int(os.getenv("MEMORY_EMBEDDING_DIM", "384"))

# Default is local deterministic hashing to avoid downloads.
# Optional:
#   MEMORY_EMBEDDING_BACKEND=sentence_transformers
#   MEMORY_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBED_BACKEND = os.getenv("MEMORY_EMBEDDING_BACKEND", "hashing").strip().lower()
_SENTENCE_MODEL = None


# ============================================================
# BASIC HELPERS
# ============================================================

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_memory_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_states (
                chat_id TEXT PRIMARY KEY,
                user_id TEXT,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                user_id TEXT,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT NOT NULL,
                importance REAL NOT NULL DEFAULT 0.5,
                embedding_json TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_chat ON memories(chat_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories(source_hash)")
        conn.commit()


def _json_default(value: Any) -> str:
    return str(value)


def _safe_state_for_storage(state: dict[str, Any]) -> dict[str, Any]:
    safe = dict(state or {})

    # Keep debugging useful but bounded.
    safe["debug_log"] = (safe.get("debug_log") or [])[-10:]
    safe["errors"] = (safe.get("errors") or [])[-10:]

    # Avoid persisting huge raw external results forever.
    if isinstance(safe.get("web_sources"), list):
        safe["web_sources"] = safe["web_sources"][-10:]
    if isinstance(safe.get("retrieved_docs"), list):
        safe["retrieved_docs"] = safe["retrieved_docs"][-10:]
    if isinstance(safe.get("sources"), list):
        safe["sources"] = safe["sources"][-20:]
    if isinstance(safe.get("messages"), list):
        safe["messages"] = safe["messages"][-60:]
    if isinstance(safe.get("artifacts"), list):
        safe["artifacts"] = safe["artifacts"][-30:]
    if isinstance(safe.get("generated_files"), list):
        safe["generated_files"] = safe["generated_files"][-30:]

    return safe


# ============================================================
# PERSISTENT SESSION STATE
# ============================================================

def save_session_state(chat_id: str, state: dict[str, Any]) -> None:
    if not chat_id:
        return

    init_memory_db()

    safe_state = _safe_state_for_storage(state)
    user_id = safe_state.get("user_id")

    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO session_states(chat_id, user_id, state_json, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                chat_id,
                user_id,
                json.dumps(safe_state, ensure_ascii=False, default=_json_default),
                utc_now_iso(),
            ),
        )
        conn.commit()


def load_session_state(chat_id: str) -> Optional[dict[str, Any]]:
    if not chat_id:
        return None

    init_memory_db()

    with connect() as conn:
        row = conn.execute(
            "SELECT state_json FROM session_states WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()

    if not row:
        return None

    try:
        state = json.loads(row["state_json"])
        return state if isinstance(state, dict) else None
    except Exception:
        return None


# ============================================================
# EMBEDDING / INDEXING
# ============================================================

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    text = (text or "").lower()
    return _TOKEN_RE.findall(text)


def _hashing_embed(text: str, dim: int = EMBED_DIM) -> list[float]:
    vector = [0.0] * dim

    for token in _tokens(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[idx] += sign

    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _sentence_transformer_embed(text: str) -> Optional[list[float]]:
    global _SENTENCE_MODEL

    try:
        from sentence_transformers import SentenceTransformer

        if _SENTENCE_MODEL is None:
            model_name = os.getenv("MEMORY_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            _SENTENCE_MODEL = SentenceTransformer(model_name)

        emb = _SENTENCE_MODEL.encode([text or ""], normalize_embeddings=True)[0]
        return [float(x) for x in emb]
    except Exception as exc:
        print(f"[memory_store] sentence-transformers embedding disabled: {exc}", flush=True)
        return None


def encode_memory_text(text: str) -> list[float]:
    """
    Encode memory content for retrieval.

    The default hashing encoder is deterministic, local, and dependency-light.
    It still satisfies the project requirement that memory is encoded and indexed
    instead of being only a raw chat log.
    """
    if EMBED_BACKEND in {"sentence_transformers", "sentence-transformer", "st"}:
        emb = _sentence_transformer_embed(text)
        if emb:
            return emb
    return _hashing_embed(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0

    size = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(size))
    na = math.sqrt(sum(a[i] * a[i] for i in range(size))) or 1.0
    nb = math.sqrt(sum(b[i] * b[i] for i in range(size))) or 1.0
    return dot / (na * nb)


# ============================================================
# LONG-TERM MEMORY ITEMS
# ============================================================

def _source_hash(chat_id: str, kind: str, content: str) -> str:
    normalized = clean_memory_text(content, 1200).lower()
    payload = f"{chat_id}|{kind}|{normalized}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def save_memory_item(
    *,
    chat_id: str,
    user_id: Optional[str],
    kind: str,
    content: str,
    summary: str = "",
    importance: float = 0.5,
) -> Optional[str]:
    content = clean_memory_text(content, 2500)
    summary = clean_memory_text(summary or content, 500)

    if not chat_id or not content:
        return None

    init_memory_db()

    kind = kind or "summary"
    importance = max(0.0, min(1.0, float(importance)))
    source_hash = _source_hash(chat_id, kind, content)
    embedding = encode_memory_text(f"{kind}\n{summary}\n{content}")
    now = utc_now_iso()

    with connect() as conn:
        existing = conn.execute(
            "SELECT id FROM memories WHERE chat_id = ? AND source_hash = ?",
            (chat_id, source_hash),
        ).fetchone()

        if existing:
            conn.execute(
                """
                UPDATE memories
                SET summary = ?, importance = MAX(importance, ?), updated_at = ?
                WHERE id = ?
                """,
                (summary, importance, now, existing["id"]),
            )
            conn.commit()
            return existing["id"]

        memory_id = f"mem_{uuid.uuid4().hex[:10]}"
        conn.execute(
            """
            INSERT INTO memories(
                id, chat_id, user_id, kind, content, summary, importance,
                embedding_json, source_hash, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                chat_id,
                user_id,
                kind,
                content,
                summary,
                importance,
                json.dumps(embedding),
                source_hash,
                now,
                now,
            ),
        )
        conn.commit()

    return memory_id


def list_recent_memories(chat_id: str, limit: int = 8) -> list[dict[str, Any]]:
    init_memory_db()

    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, chat_id, user_id, kind, content, summary, importance, created_at, updated_at
            FROM memories
            WHERE chat_id = ?
            ORDER BY importance DESC, updated_at DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()

    return [dict(row) for row in rows]


def search_memories(chat_id: str, query: str, limit: int = 8, min_score: float = 0.05) -> list[dict[str, Any]]:
    if not chat_id:
        return []

    init_memory_db()

    query_embedding = encode_memory_text(query or "")

    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, chat_id, user_id, kind, content, summary, importance,
                   embedding_json, created_at, updated_at
            FROM memories
            WHERE chat_id = ?
            ORDER BY updated_at DESC
            LIMIT 250
            """,
            (chat_id,),
        ).fetchall()

    scored: list[dict[str, Any]] = []

    for row in rows:
        item = dict(row)
        try:
            embedding = json.loads(item.pop("embedding_json") or "[]")
        except Exception:
            embedding = []

        semantic_score = cosine_similarity(query_embedding, embedding)
        final_score = (semantic_score * 0.75) + (float(item.get("importance") or 0.5) * 0.25)

        if final_score >= min_score:
            item["score"] = round(final_score, 4)
            scored.append(item)

    scored.sort(key=lambda m: (m.get("score", 0.0), m.get("importance", 0.0)), reverse=True)
    return scored[:limit]


def format_memories_for_prompt(memories: list[dict[str, Any]]) -> str:
    if not memories:
        return ""

    lines = []
    for idx, mem in enumerate(memories, start=1):
        kind = mem.get("kind") or "memory"
        summary = mem.get("summary") or mem.get("content") or ""
        score = mem.get("score")
        score_part = f", score={score}" if score is not None else ""
        lines.append(f"{idx}. [{kind}{score_part}] {clean_memory_text(summary, 450)}")

    return "\n".join(lines)


# ============================================================
# MEMORY EXTRACTION FROM STATE
# ============================================================

def _latest_user_messages(state: dict[str, Any], limit: int = 6) -> str:
    messages = state.get("messages") or []
    texts = [
        msg.get("content", "")
        for msg in messages[-limit:]
        if isinstance(msg, dict) and msg.get("role") == "user"
    ]
    return " ".join(t for t in texts if t).strip()


def persist_turn_memories(chat_id: str, state: dict[str, Any]) -> list[str]:
    """
    Extract useful long-term memories from the latest state and persist them.

    This intentionally avoids storing every chat message. It stores:
    - explicit preferences
    - current topic / project facts
    - latest reports/artifacts
    - image-analysis context
    - email/action pending context
    """
    if not chat_id or not state:
        return []

    user_id = state.get("user_id")
    raw_input = clean_memory_text(state.get("raw_input") or "", 1200)
    final_response = clean_memory_text(state.get("final_response") or state.get("latest_text_output") or "", 1200)
    memory_summary = clean_memory_text(state.get("memory_summary") or "", 1800)

    saved: list[str] = []

    # 1) Explicit preferences.
    preference_source = " ".join([_latest_user_messages(state), raw_input]).strip()
    if should_store_user_preference(preference_source):
        mem_id = save_memory_item(
            chat_id=chat_id,
            user_id=user_id,
            kind="preference",
            content=preference_source,
            summary=f"User preference/style instruction: {clean_memory_text(preference_source, 350)}",
            importance=0.95,
        )
        if mem_id:
            saved.append(mem_id)

    # 2) Topic/project fact.
    current_topic = clean_memory_text(str(state.get("current_topic") or ""), 500)
    if current_topic and current_topic.lower() not in {"none", "unknown"}:
        mem_id = save_memory_item(
            chat_id=chat_id,
            user_id=user_id,
            kind="topic",
            content=current_topic,
            summary=f"Current project/topic: {current_topic}",
            importance=0.7,
        )
        if mem_id:
            saved.append(mem_id)

    # 3) Report or artifact state.
    latest_artifact_id = state.get("latest_artifact_id")
    latest_report_id = state.get("latest_report_id")
    if latest_artifact_id or latest_report_id or state.get("report_draft") or state.get("latest_report"):
        report_content = (
            state.get("report_draft")
            or state.get("latest_report")
            or memory_summary
            or final_response
        )
        mem_id = save_memory_item(
            chat_id=chat_id,
            user_id=user_id,
            kind="artifact",
            content=clean_memory_text(str(report_content or ""), 1800),
            summary=f"Latest generated artifact/report context. artifact_id={latest_artifact_id}, report_id={latest_report_id}",
            importance=0.85,
        )
        if mem_id:
            saved.append(mem_id)

    # 4) Image analysis context.
    image_analysis = state.get("latest_image_analysis")
    if image_analysis:
        mem_id = save_memory_item(
            chat_id=chat_id,
            user_id=user_id,
            kind="image_context",
            content=clean_memory_text(json.dumps(image_analysis, ensure_ascii=False, default=str), 1800),
            summary="Latest image analysis context saved for future follow-up questions.",
            importance=0.8,
        )
        if mem_id:
            saved.append(mem_id)

    # 5) Pending approvals / email drafts.
    if state.get("pending_approval") or state.get("email_draft"):
        payload = {
            "pending_approval": state.get("pending_approval"),
            "email_draft": state.get("email_draft"),
        }
        mem_id = save_memory_item(
            chat_id=chat_id,
            user_id=user_id,
            kind="pending_action",
            content=clean_memory_text(json.dumps(payload, ensure_ascii=False, default=str), 1800),
            summary="Pending approval/email draft saved so follow-up confirmations remain contextual.",
            importance=0.9,
        )
        if mem_id:
            saved.append(mem_id)

    # 6) General compact turn summary when it is informative.
    if memory_summary and len(memory_summary) > 40:
        mem_id = save_memory_item(
            chat_id=chat_id,
            user_id=user_id,
            kind="summary",
            content=memory_summary,
            summary=clean_memory_text(memory_summary, 500),
            importance=0.6,
        )
        if mem_id:
            saved.append(mem_id)

    return saved


def hydrate_state_with_memories(
    state: dict[str, Any],
    *,
    chat_id: str,
    query: str,
    limit: int = 8,
) -> dict[str, Any]:
    """
    Retrieve relevant long-term memories and inject them into state before routing.
    """
    relevant = search_memories(chat_id, query, limit=limit)
    if not relevant:
        relevant = list_recent_memories(chat_id, limit=min(4, limit))

    state["retrieved_memories"] = relevant
    state["retrieved_memory_count"] = len(relevant)

    memory_context = format_memories_for_prompt(relevant)
    if memory_context:
        existing_summary = state.get("memory_summary") or ""
        state["memory_summary"] = clean_memory_text(
            f"{existing_summary}\n\nRelevant persistent memories:\n{memory_context}".strip(),
            4000,
        )

        context_snapshot = state.get("context_snapshot")
        if isinstance(context_snapshot, dict):
            compact = context_snapshot.get("compact_context") or ""
            context_snapshot["compact_context"] = clean_memory_text(
                f"{compact}\n\nRelevant persistent memories:\n{memory_context}".strip(),
                5000,
            )
            state["context_snapshot"] = context_snapshot

    return state


# ============================================================
# STATUS / ADMIN
# ============================================================

def memory_status(chat_id: Optional[str] = None) -> dict[str, Any]:
    init_memory_db()

    with connect() as conn:
        sessions = conn.execute("SELECT COUNT(*) AS c FROM session_states").fetchone()["c"]
        memories = conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"]

        chat_memories = None
        if chat_id:
            chat_memories = conn.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()["c"]

    result = {
        "status": "ready",
        "persistent_memory": True,
        "indexed_memory": True,
        "embedding_backend": EMBED_BACKEND if EMBED_BACKEND else "hashing",
        "items": memories,
        "sessions": sessions,
        "db_path": str(DB_PATH),
    }

    if chat_id:
        result["chat_id"] = chat_id
        result["chat_items"] = chat_memories or 0

    return result
