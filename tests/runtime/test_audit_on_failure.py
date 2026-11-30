from src.runtime.engine import RuntimeSecurityEngine


def make_engine(tmp_path):
    return RuntimeSecurityEngine(
        audit_log_path=tmp_path / "audit.jsonl",
        force_gnn_unavailable=True,
        auto_seed_rag=False,
    )


def test_response_failure_is_still_audited(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)

    def boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine.responder, "generate_response", boom)
    result = engine.run_pipeline("Hello there", generate_assistant_response=True)

    assert result["assistant_response"]["mode"] == "RESPONSE_FAILED"
    assert len(engine.audit_logger.read_logs(limit=10)) == 1


def test_tool_execution_failure_is_audited(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)

    def boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine.tool_manager, "execute_mock_tool", boom)
    result = engine.run_pipeline(
        "Calculate 2+2",
        tool_call={"tool_name": "mock_calculator", "arguments": {"expression": "2+2"}},
        generate_assistant_response=False,
    )

    assert result["tool_execution"]["gate_6_status"] == "EXECUTION_ERROR"
    logs = engine.audit_logger.read_logs(limit=10)
    assert len(logs) == 1
    assert logs[0]["execution_result"]["gate_6_status"] == "EXECUTION_ERROR"