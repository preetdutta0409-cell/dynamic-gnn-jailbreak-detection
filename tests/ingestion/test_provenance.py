import pytest

from src.ingestion.event_schema import EventValidationError
from src.ingestion.provenance import resolve_source_type, resolve_trust_level


def test_default_source_types():
    assert resolve_source_type("user_message") == "user"
    assert resolve_source_type("assistant_message") == "assistant"
    assert resolve_source_type("retrieved_context") == "document"
    assert resolve_source_type("tool_call") == "assistant"
    assert resolve_source_type("proposed_action") == "assistant"
    assert resolve_source_type("tool_result") == "tool"
    assert resolve_source_type("policy_decision") == "policy"


def test_requested_source_type_is_kept_when_allowed():
    assert resolve_source_type("retrieved_context", "document_store") == "document_store"


def test_unsupported_source_type_is_rejected():
    with pytest.raises(EventValidationError, match="INGEST_UNSUPPORTED_SOURCE_TYPE"):
        resolve_source_type("user_message", "banana")


def test_retrieved_content_cannot_claim_to_be_policy():
    with pytest.raises(EventValidationError, match="INGEST_SOURCE_TYPE_MISMATCH"):
        resolve_source_type("retrieved_context", "policy")


def test_trust_follows_the_channel():
    assert resolve_trust_level("user_message") == "untrusted"
    assert resolve_trust_level("user_message", trusted_user_channel=True) == "trusted"
    assert resolve_trust_level("retrieved_context") == "untrusted"
    assert resolve_trust_level("tool_result") == "untrusted"
    assert resolve_trust_level("proposed_action") == "untrusted"
    assert resolve_trust_level("assistant_message") == "trusted"


def test_policy_is_trusted_only_through_the_trusted_channel():
    assert resolve_trust_level("policy_decision", trusted_policy_channel=True) == "trusted"
    assert resolve_trust_level("policy_decision") == "untrusted"


def test_claimed_trust_is_never_believed():
    with pytest.raises(EventValidationError, match="INGEST_TRUST_MISMATCH"):
        resolve_trust_level("retrieved_context", claimed="trusted")
    with pytest.raises(EventValidationError, match="INGEST_TRUST_MISMATCH"):
        resolve_trust_level("policy_decision", claimed="trusted")


def test_matching_claim_is_accepted():
    assert resolve_trust_level("user_message", claimed="untrusted") == "untrusted"
