from src.ingestion.event_schema import (
    CANONICAL_EVENT_KEYS,
    EVENT_TYPES,
    SOURCE_TYPES,
    SOURCE_TYPES_BY_EVENT_TYPE,
    TRUST_BY_EVENT_TYPE,
    TRUST_LEVELS,
    EventValidationError,
)


def test_canonical_event_has_exactly_ten_keys():
    assert set(CANONICAL_EVENT_KEYS) == {
        "event_id", "session_id", "timestamp", "event_type", "source_type",
        "source_id", "content", "parent_event_id", "trust_level", "metadata",
    }
    assert len(CANONICAL_EVENT_KEYS) == 10


def test_source_reference_is_not_a_canonical_field():
    assert "source_reference" not in CANONICAL_EVENT_KEYS


def test_event_types_match_the_project_vocabulary():
    assert EVENT_TYPES == {
        "user_message", "assistant_message", "retrieved_context",
        "tool_call", "tool_result", "proposed_action", "policy_decision",
    }


def test_old_parallel_event_names_are_gone():
    for name in ("tool_request", "policy_event", "action_result"):
        assert name not in EVENT_TYPES


def test_only_two_trust_levels_exist():
    assert TRUST_LEVELS == {"trusted", "untrusted"}


def test_every_event_type_has_sources_and_trust():
    for event_type in EVENT_TYPES:
        assert event_type in SOURCE_TYPES_BY_EVENT_TYPE
        assert event_type in TRUST_BY_EVENT_TYPE
        assert set(SOURCE_TYPES_BY_EVENT_TYPE[event_type]) <= SOURCE_TYPES


def test_tool_request_comes_from_assistant_and_tool_result_from_tool():
    assert SOURCE_TYPES_BY_EVENT_TYPE["tool_call"][0] == "assistant"
    assert SOURCE_TYPES_BY_EVENT_TYPE["proposed_action"] == ("assistant",)
    assert SOURCE_TYPES_BY_EVENT_TYPE["tool_result"] == ("tool",)


def test_error_carries_a_code():
    error = EventValidationError("INGEST_X", "bad")
    assert error.code == "INGEST_X"
    assert str(error) == "INGEST_X: bad"
