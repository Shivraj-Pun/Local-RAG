"""Isolated, bounded session management with optional JSON persistence."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rag_assistant.domain.errors import SessionError
from rag_assistant.domain.models import ConversationMessage
from rag_assistant.indexing.tokenization import estimate_token_count

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


@dataclass
class SessionState:
    session_id: str
    messages: list[ConversationMessage] = field(default_factory=list)
    document_scope: list[str] | None = None


class SessionManager:
    """Maintains isolated session contexts with strict turn and token bounds."""

    def __init__(
        self,
        *,
        sessions_dir: Path | None = None,
        max_turns: int = 10,
        max_history_tokens: int = 2000,
        persist: bool = False,
    ) -> None:
        if persist and sessions_dir is None:
            raise SessionError(
                "sessions_dir is required when persist=True.",
                safe_message="Session persistence directory is not configured.",
            )
        self._sessions_dir = sessions_dir
        self._max_turns = max(1, max_turns)
        self._max_history_tokens = max(50, max_history_tokens)
        self._persist = persist
        self._sessions: dict[str, SessionState] = {}
        if self._persist and self._sessions_dir is not None:
            self._sessions_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_session_id(session_id: str) -> str:
        if not _SESSION_ID_RE.match(session_id):
            raise SessionError(
                f"Invalid session_id: {session_id!r}",
                safe_message="Invalid session identifier.",
            )
        return session_id

    def create_session(self, session_id: str | None = None) -> SessionState:
        sid = (
            self.validate_session_id(session_id)
            if session_id
            else f"sess-{uuid.uuid4().hex[:12]}"
        )
        if sid in self._sessions:
            return self._sessions[sid]
        state = self._load_session_if_persisted(sid) or SessionState(session_id=sid)
        self._sessions[sid] = state
        return state

    def get_session(self, session_id: str) -> SessionState:
        sid = self.validate_session_id(session_id)
        if sid in self._sessions:
            return self._sessions[sid]
        return self.create_session(sid)

    def set_document_scope(self, session_id: str, document_ids: list[str] | None) -> None:
        state = self.get_session(session_id)
        state.document_scope = list(document_ids) if document_ids is not None else None
        self._persist_session(state)

    def append_message(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
        *,
        document_scope: list[str] | None = None,
    ) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        state = self.get_session(session_id)
        state.messages.append(
            ConversationMessage(
                role=role,
                content=cleaned[:8000],
                document_scope=list(document_scope) if document_scope is not None else None,
            )
        )
        self._enforce_bounds(state)
        self._persist_session(state)

    def get_history(self, session_id: str) -> list[ConversationMessage]:
        return list(self.get_session(session_id).messages)

    def reset_session(self, session_id: str) -> None:
        state = self.get_session(session_id)
        state.messages.clear()
        self._persist_session(state)

    def delete_session(self, session_id: str) -> bool:
        sid = self.validate_session_id(session_id)
        existed = sid in self._sessions
        self._sessions.pop(sid, None)
        path = self._session_path(sid)
        if path is not None and path.exists():
            path.unlink()
            existed = True
        return existed

    def _enforce_bounds(self, state: SessionState) -> None:
        max_messages = self._max_turns * 2
        if len(state.messages) > max_messages:
            state.messages = state.messages[-max_messages:]
        # Enforce approximate token cap by dropping oldest messages first.
        while (
            len(state.messages) > 1
            and sum(estimate_token_count(m.content) for m in state.messages)
            > self._max_history_tokens
        ):
            state.messages.pop(0)

    def _session_path(self, session_id: str) -> Path | None:
        if self._sessions_dir is None:
            return None
        return self._sessions_dir / f"{session_id}.json"

    def _persist_session(self, state: SessionState) -> None:
        if not self._persist or self._sessions_dir is None:
            return
        target = self._session_path(state.session_id)
        assert target is not None
        payload = json.dumps(
            {
                "session_id": state.session_id,
                "document_scope": state.document_scope,
                "messages": [m.model_dump(mode="json") for m in state.messages],
            },
            indent=2,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=self._sessions_dir, prefix=".sess_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _load_session_if_persisted(self, session_id: str) -> SessionState | None:
        if not self._persist:
            return None
        path = self._session_path(session_id)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            messages = [ConversationMessage.model_validate(m) for m in data.get("messages", [])]
            scope_raw = data.get("document_scope")
            scope = [str(x) for x in scope_raw] if isinstance(scope_raw, list) else None
            state = SessionState(session_id=session_id, messages=messages, document_scope=scope)
            self._enforce_bounds(state)
            return state
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise SessionError(
                f"Failed to load persisted session {session_id}: {exc}",
                safe_message="Saved session could not be loaded.",
            ) from exc
