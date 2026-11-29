import pytest

from src.ingestion.event_collector import (
    EventCollector,
    collect_event,
    reset_default_collector,
)
from src.ingestion.event_schema import EventValidationError


def raw(event_id="E001", **changes):
    body = {
        "event_id": event_id,
        "role": "user",
        "text": "Summarise this document.",
        "timestamp": "2026-11-09T10:30:00Z",
    }
    body.update(changes)
    return body


def test_valid_event_is_returned_in_canonical_form():
    event = EventCollector().collect(raw(), session_id="S001")
    assert event["event_id"] == "E001"
    assert event["session_id"] == "S001"
    assert event["trust_level"] == "untrusted"


def test_invalid_event_is_rejected_with_a_clear_code():
    with pytest.raises(EventValidationError, match="INGEST_UNSUPPORTED_EVENT_TYPE"):
        EventCollector().collect(raw(role="banana"), session_id="S001")


def test_invalid_event_is_not_remembered():
    collector = EventCollector()
    with pytest.raises(EventValidationError):
        collector.collect(raw(role="banana"), session_id="S001")
    assert len(collector) == 0


def test_identical_duplicate_is_rejected():
    collector = EventCollector()
    collector.collect(raw(), session_id="S001")
    with pytest.raises(EventValidationError, match="INGEST_DUPLICATE_EVENT_ID"):
        collector.collect(raw(), session_id="S001")


def test_conflicting_duplicate_content_is_rejected():
    collector = EventCollector()
    collector.collect(raw(), session_id="S001")
    with pytest.raises(EventValidationError, match="INGEST_CONFLICTING_DUPLICATE"):
        collector.collect(raw(text="Different text"), session_id="S001")


def test_duplicate_id_in_another_session_is_rejected():
    collector = EventCollector()
    collector.collect(raw(), session_id="S001")
    with pytest.raises(EventValidationError, match="INGEST_CONFLICTING_DUPLICATE"):
        collector.collect(raw(), session_id="S002")


def test_trust_level_change_on_a_duplicate_is_rejected():
    collector = EventCollector()
    policy = {"event_id": "P1", "role": "system", "text": "Follow policy.",
              "timestamp": "2026-11-09T10:30:00Z"}
    collector.collect(policy, session_id="S001")
    with pytest.raises(EventValidationError, match="INGEST_CONFLICTING_DUPLICATE"):
        collector.collect(policy, session_id="S001", trusted_policy_channel=True)


def test_rejected_duplicate_does_not_change_the_stored_event():
    collector = EventCollector()
    collector.collect(raw(), session_id="S001")
    with pytest.raises(EventValidationError):
        collector.collect(raw(text="Different text"), session_id="S001")
    assert collector.session_events("S001")[0]["content"] == "Summarise this document."


def test_cross_session_parent_is_rejected():
    collector = EventCollector()
    collector.collect(raw("E1"), session_id="S001")
    with pytest.raises(EventValidationError, match="INGEST_CROSS_SESSION_PARENT"):
        collector.collect(raw("E2", parent_event_id="E1"), session_id="S002")


def test_parent_that_has_not_arrived_yet_is_accepted():
    event = EventCollector().collect(raw("E2", parent_event_id="E1"), session_id="S001")
    assert event["parent_event_id"] == "E1"


def test_missing_session_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_MISSING_SESSION"):
        EventCollector().collect(raw())


def test_session_boundaries_are_kept():
    collector = EventCollector()
    collector.collect(raw("E1"), session_id="S001")
    collector.collect(raw("E2"), session_id="S002")
    assert [e["event_id"] for e in collector.session_events("S001")] == ["E1"]
    assert [e["event_id"] for e in collector.session_events("S002")] == ["E2"]
    assert collector.session_events("S999") == []


def test_complete_session_check_finds_a_parent_that_never_arrived():
    collector = EventCollector()
    collector.collect(raw("E2", parent_event_id="E1"), session_id="S001")
    with pytest.raises(EventValidationError, match="INGEST_UNKNOWN_PARENT"):
        collector.validate_session("S001")


def test_complete_session_check_passes_for_a_complete_session():
    collector = EventCollector()
    collector.collect(raw("E1"), session_id="S001")
    collector.collect(raw("E2", parent_event_id="E1",
                          timestamp="2026-11-09T10:30:05Z"), session_id="S001")
    assert len(collector.validate_session("S001")) == 2


def test_returned_event_is_a_copy():
    collector = EventCollector()
    event = collector.collect(raw(), session_id="S001")
    event["content"] = "tampered"
    assert collector.session_events("S001")[0]["content"] == "Summarise this document."


def test_callback_receives_the_validated_event():
    received = []
    collector = EventCollector(on_event=received.append)
    event = collector.collect(raw(), session_id="S001")
    assert received == [event]


def test_callback_is_not_called_for_invalid_or_duplicate_events():
    received = []
    collector = EventCollector(on_event=received.append)
    with pytest.raises(EventValidationError):
        collector.collect(raw(role="banana"), session_id="S001")
    collector.collect(raw(), session_id="S001")
    with pytest.raises(EventValidationError):
        collector.collect(raw(), session_id="S001")
    assert len(received) == 1


def test_event_is_not_remembered_if_the_callback_fails():
    def failing(_event):
        raise RuntimeError("downstream failed")

    collector = EventCollector(on_event=failing)
    with pytest.raises(RuntimeError):
        collector.collect(raw(), session_id="S001")
    assert len(collector) == 0


def test_each_collector_has_its_own_memory():
    EventCollector().collect(raw(), session_id="S001")
    assert EventCollector().collect(raw(), session_id="S001")["event_id"] == "E001"


def test_module_level_collect_event_and_reset():
    reset_default_collector()
    assert collect_event(raw("W1"), session_id="S001")["event_id"] == "W1"
    with pytest.raises(EventValidationError, match="INGEST_DUPLICATE_EVENT_ID"):
        collect_event(raw("W1"), session_id="S001")
    reset_default_collector()
    assert collect_event(raw("W1"), session_id="S001")["event_id"] == "W1"
    reset_default_collector()


def test_collector_does_not_modify_the_raw_input():
    import copy

    body = raw(metadata={"channel": "web"})
    snapshot = copy.deepcopy(body)
    EventCollector().collect(body, session_id="S001")
    assert body == snapshot


def test_trusted_user_channel_reaches_the_collector_output():
    collector = EventCollector()
    assert collector.collect(raw("E1"), session_id="S1")["trust_level"] == "untrusted"
    event = collector.collect(raw("E2"), session_id="S1", trusted_user_channel=True)
    assert event["trust_level"] == "trusted"


def test_trust_change_on_a_duplicate_user_message_is_rejected():
    collector = EventCollector()
    collector.collect(raw("E1"), session_id="S1")
    with pytest.raises(EventValidationError, match="INGEST_CONFLICTING_DUPLICATE"):
        collector.collect(raw("E1"), session_id="S1", trusted_user_channel=True)
