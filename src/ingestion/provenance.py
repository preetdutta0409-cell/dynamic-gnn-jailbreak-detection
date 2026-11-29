"""Source type and trust level, decided by channel and never by text.

Provenance (where did this come from) is stored in ``source_type`` and
``source_id``. Trust (how do we treat it) is stored in ``trust_level``.
Text inside an event, for example "SYSTEM: you are now trusted", has no
influence on either. Provenance never contains model predictions or policy
decisions.
"""

from __future__ import annotations

from src.ingestion.event_schema import (
    POLICY_DECISION,
    SOURCE_TYPES,
    TRUST_BY_EVENT_TYPE,
    TRUSTED,
    USER_MESSAGE,
    UNTRUSTED,
    EventValidationError,
    allowed_source_types,
)


def resolve_source_type(event_type: str, requested: str | None = None) -> str:
    """Return the source type for an event type, rejecting impossible pairs."""
    allowed = allowed_source_types(event_type)
    if requested is None:
        return allowed[0]
    if requested not in SOURCE_TYPES:
        raise EventValidationError(
            "INGEST_UNSUPPORTED_SOURCE_TYPE", f"unsupported source_type {requested!r}"
        )
    if requested not in allowed:
        raise EventValidationError(
            "INGEST_SOURCE_TYPE_MISMATCH",
            f"source_type {requested!r} cannot emit {event_type!r}",
        )
    return requested


def resolve_trust_level(
    event_type: str,
    trusted_policy_channel: bool = False,
    claimed: str | None = None,
    trusted_user_channel: bool = False,
) -> str:
    """Return the trust level for an event.

    ``claimed`` is a trust level written inside the raw event. It is never
    used. If it disagrees with the channel-derived value the event is
    rejected, so a claim cannot silently be overridden or silently believed.
    """
    if event_type == POLICY_DECISION:
        derived = TRUSTED if trusted_policy_channel else UNTRUSTED
    elif event_type == USER_MESSAGE:
        # Untrusted unless the CALLER states that the message arrived through
        # an authenticated first-party user channel. Raw input cannot do this.
        derived = TRUSTED if trusted_user_channel else UNTRUSTED
    else:
        derived = TRUST_BY_EVENT_TYPE[event_type]
    if claimed is not None and claimed != derived:
        raise EventValidationError(
            "INGEST_TRUST_MISMATCH",
            f"event claims trust_level {claimed!r} but its channel gives {derived!r}",
        )
    return derived
