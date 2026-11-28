from src.ingestion.event_normalizer import normalize_event


class EventCollector:

    def __init__(self, on_event=None):

        self.seen_event_ids = set()
        self.on_event = on_event

    def collect(
        self,
        raw_event,
        session_id=None,
        source_type=None,
        source_id=None,
        trusted_policy_channel=False
    ):

        event = normalize_event(
            raw_event,
            session_id=session_id,
            source_type=source_type,
            source_id=source_id,
            trusted_policy_channel=trusted_policy_channel
        )

        if event.event_id in self.seen_event_ids:
            raise ValueError("Duplicate event ID detected")

        if self.on_event is not None:
            self.on_event(event)

        self.seen_event_ids.add(event.event_id)

        return event


_default_collector = EventCollector()


def collect_event(
    raw_event,
    session_id=None,
    source_type=None,
    source_id=None,
    trusted_policy_channel=False
):

    return _default_collector.collect(
        raw_event,
        session_id=session_id,
        source_type=source_type,
        source_id=source_id,
        trusted_policy_channel=trusted_policy_channel
    )
