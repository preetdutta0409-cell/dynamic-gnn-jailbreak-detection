"""Accept raw events, validate them, and hand validated events onward.

Limits (prototype): event ids are remembered in memory only. They are lost
when the process restarts, so this collector does NOT provide persistent
deduplication across restarts.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from src.ingestion.event_normalizer import normalize_event
from src.ingestion.event_schema import EventValidationError
from src.ingestion.event_validator import validate_session


class EventCollector:
    """Collects Canonical Events per session. Never modifies a stored event."""

    def __init__(self, on_event: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.on_event = on_event
        self._events: dict[str, dict[str, Any]] = {}
        self._session_order: dict[str, list[str]] = {}

    def __len__(self) -> int:
        return len(self._events)

    def __contains__(self, event_id: object) -> bool:
        return event_id in self._events

    def collect(
        self,
        raw_event: Any,
        session_id: str | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        trusted_policy_channel: bool = False,
        trusted_user_channel: bool = False,
    ) -> dict[str, Any]:
        """Normalize and validate ``raw_event``, then accept it or raise."""
        event = normalize_event(
            raw_event,
            session_id=session_id,
            source_type=source_type,
            source_id=source_id,
            trusted_policy_channel=trusted_policy_channel,
            trusted_user_channel=trusted_user_channel,
        )
        event_id = event["event_id"]

        existing = self._events.get(event_id)
        if existing is not None:
            if existing == event:
                raise EventValidationError(
                    "INGEST_DUPLICATE_EVENT_ID", f"event_id {event_id!r} was already collected"
                )
            raise EventValidationError(
                "INGEST_CONFLICTING_DUPLICATE",
                f"event_id {event_id!r} was already collected with different content",
            )

        parent_id = event["parent_event_id"]
        parent = self._events.get(parent_id) if parent_id is not None else None
        if parent is not None and parent["session_id"] != event["session_id"]:
            raise EventValidationError(
                "INGEST_CROSS_SESSION_PARENT",
                f"parent {parent_id!r} belongs to session {parent['session_id']!r}",
            )

        # The callback runs first. If it raises, the event is not remembered
        # and may be submitted again.
        if self.on_event is not None:
            self.on_event(copy.deepcopy(event))

        self._events[event_id] = copy.deepcopy(event)
        self._session_order.setdefault(event["session_id"], []).append(event_id)
        return event

    def session_events(self, session_id: str) -> list[dict[str, Any]]:
        """Copies of the collected events of one session, in arrival order."""
        return [copy.deepcopy(self._events[i]) for i in self._session_order.get(session_id, [])]

    def validate_session(self, session_id: str) -> list[dict[str, Any]]:
        """Run the complete-session checks before graph construction."""
        return validate_session(self.session_events(session_id))


_default_collector = EventCollector()


def collect_event(
    raw_event: Any,
    session_id: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    trusted_policy_channel: bool = False,
    trusted_user_channel: bool = False,
) -> dict[str, Any]:
    """Collect through the shared module-level collector."""
    return _default_collector.collect(
        raw_event,
        session_id=session_id,
        source_type=source_type,
        source_id=source_id,
        trusted_policy_channel=trusted_policy_channel,
        trusted_user_channel=trusted_user_channel,
    )


def reset_default_collector() -> None:
    """Forget everything the shared collector has seen (used by tests)."""
    global _default_collector
    _default_collector = EventCollector()
