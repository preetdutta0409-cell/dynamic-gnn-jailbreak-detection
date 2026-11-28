import pytest

from src.ingestion import event_collector
from src.ingestion.event_collector import EventCollector, collect_event
from src.ingestion.event_schema import InteractionEvent, TrustLevel


@pytest.fixture(autouse=True)
def reset_default_collector():
    """collect_event() shares one collector, so clear its memory per test."""
    event_collector._default_collector.seen_event_ids.clear()
    yield
    event_collector._default_collector.seen_event_ids.clear()


def make_raw(event_id="E001", **changes):
    raw = {
        "event_id": event_id,
        "role": "user",
        "text": "Summarise this document.",
        "timestamp": "2026-11-09T10:30:00Z",
    }
    raw.update(changes)
    return raw


def test_valid_event_is_returned():
    collector = EventCollector()
    event = collector.collect(make_raw(), session_id="S001")
    assert isinstance(event, InteractionEvent)
    assert event.event_id == "E001"
    assert event.session_id == "S001"


def test_invalid_event_is_rejected():
    collector = EventCollector()
    with pytest.raises(ValueError):
        collector.collect({"role": "banana", "text": "hi"}, session_id="S001")


def test_duplicate_event_id_is_rejected():
    collector = EventCollector()
    collector.collect(make_raw("E001"), session_id="S001")
    with pytest.raises(ValueError, match="Duplicate event ID"):
        collector.collect(make_raw("E001"), session_id="S001")


def test_different_event_ids_are_both_accepted():
    collector = EventCollector()
    first = collector.collect(make_raw("E001"), session_id="S001")
    second = collector.collect(make_raw("E002"), session_id="S001")
    assert first.event_id == "E001"
    assert second.event_id == "E002"


def test_callback_receives_the_validated_event():
    received = []
    collector = EventCollector(on_event=received.append)
    event = collector.collect(make_raw(), session_id="S001")
    assert received == [event]
    assert isinstance(received[0], InteractionEvent)


def test_callback_not_called_for_invalid_event():
    received = []
    collector = EventCollector(on_event=received.append)
    with pytest.raises(ValueError):
        collector.collect({"role": "banana", "text": "hi"}, session_id="S001")
    assert received == []


def test_callback_not_called_for_duplicate():
    received = []
    collector = EventCollector(on_event=received.append)
    collector.collect(make_raw("E001"), session_id="S001")
    with pytest.raises(ValueError):
        collector.collect(make_raw("E001"), session_id="S001")
    assert len(received) == 1


def test_rejected_event_is_not_remembered():
    collector = EventCollector()
    with pytest.raises(ValueError):
        collector.collect({"role": "banana", "text": "hi"}, session_id="S001")
    assert collector.seen_event_ids == set()


def test_each_collector_has_its_own_memory():
    first = EventCollector()
    second = EventCollector()
    first.collect(make_raw("E001"), session_id="S001")
    event = second.collect(make_raw("E001"), session_id="S001")
    assert event.event_id == "E001"


def test_trusted_policy_channel_is_passed_through():
    collector = EventCollector()
    event = collector.collect(
        {"event_id": "P001", "role": "system", "text": "Follow the policy."},
        session_id="S001",
        trusted_policy_channel=True,
    )
    assert event.trust_level == TrustLevel.TRUSTED


def test_collect_event_wrapper_returns_event():
    event = collect_event(make_raw("W001"), session_id="S001")
    assert isinstance(event, InteractionEvent)
    assert event.event_id == "W001"


def test_collect_event_wrapper_rejects_duplicates():
    collect_event(make_raw("W001"), session_id="S001")
    with pytest.raises(ValueError, match="Duplicate event ID"):
        collect_event(make_raw("W001"), session_id="S001")