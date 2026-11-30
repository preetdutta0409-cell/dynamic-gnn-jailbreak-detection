import pytest

from src.tools.registry import ToolGateAssessment, ToolSecurityManager

CALL = {"tool_name": "mock_calculator", "arguments": {"expression": "2+2"}}


def make_assessment(**overrides):
    fields = dict(
        enabled=True, tool_name="mock_calculator", registered=True,
        arguments_valid=True, authorized=True, human_approval_required=False,
        base_sensitivity=10.0, tool_risk_score=5.0,
    )
    fields.update(overrides)
    return ToolGateAssessment(**fields)


@pytest.fixture
def manager():
    return ToolSecurityManager({})


def test_explicit_allow_executes(manager):
    result = manager.execute_mock_tool(CALL, make_assessment(), "ALLOW")
    assert result["executed"] is True


@pytest.mark.parametrize("decision", ["DENY", "HOLD", "", None, "allow", "BLOCK", "MAYBE"])
def test_anything_but_allow_never_executes(manager, decision):
    result = manager.execute_mock_tool(CALL, make_assessment(), decision)
    assert result["executed"] is False


def test_unauthorized_never_executes_even_with_allow(manager):
    result = manager.execute_mock_tool(CALL, make_assessment(authorized=False), "ALLOW")
    assert result["executed"] is False
    assert result["gate_6_status"] == "BLOCKED_UNAUTHORIZED"


def test_unregistered_never_executes(manager):
    result = manager.execute_mock_tool(CALL, make_assessment(registered=False), "ALLOW")
    assert result["executed"] is False