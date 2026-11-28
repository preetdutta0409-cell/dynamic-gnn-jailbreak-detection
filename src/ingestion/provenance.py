
from src.ingestion.event_schema import (
    InteractionEvent,
    SourceType,
    TrustLevel
)


def add_provenance(
    event,
    source_type,
    source_id=None,
    source_reference=None,
    trusted_policy_channel=False
):

    source_type = SourceType(source_type)

    if source_type in [
        SourceType.USER,
        SourceType.RETRIEVAL
    ]:
        trust = TrustLevel.UNTRUSTED

    elif source_type == SourceType.POLICY:
        if trusted_policy_channel:
            trust = TrustLevel.TRUSTED
        else:
            trust = TrustLevel.UNTRUSTED

    else:
        trust = TrustLevel.UNKNOWN

    if isinstance(event, InteractionEvent):
        event_data = event.dict()
    else:
        event_data = event.copy()

    event_data["source_type"] = source_type
    event_data["source_id"] = source_id
    event_data["source_reference"] = source_reference
    event_data["trust_level"] = trust

    return InteractionEvent(**event_data)
