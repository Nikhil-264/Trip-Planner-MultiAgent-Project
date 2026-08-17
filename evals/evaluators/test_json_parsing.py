import pytest
from backend import _json_from_llm, supervisor_agent, AGENT_ORDER

def test_json_from_llm_valid():
    text = '{"allowed": true, "reason": ""}'
    result = _json_from_llm(text)
    assert result == {"allowed": True, "reason": ""}

def test_json_from_llm_surrounded_by_text():
    text = 'Here is your response:\n{"allowed": false, "reason": "blocked"}\nHope that helps!'
    result = _json_from_llm(text)
    assert result == {"allowed": False, "reason": "blocked"}

def test_json_from_llm_no_braces_raises_value_error():
    text = "Sorry, I cannot return JSON right now."
    with pytest.raises(ValueError, match="did not return a JSON object"):
        _json_from_llm(text)

def test_json_from_llm_malformed_json_raises_json_decode_error():
    text = '{"allowed": true, "reason": }'
    with pytest.raises(Exception):
        _json_from_llm(text)

def test_supervisor_fallback_on_json_parse_error(monkeypatch):
    """When _llm_text returns invalid JSON, supervisor should fallback to AGENT_ORDER."""
    def mock_llm_text(sys_p, user_p):
        if "guardrail" in sys_p.lower():
            return '{"allowed": true, "reason": ""}'
        return "I am not returning valid JSON!"

    monkeypatch.setattr("backend._llm_text", mock_llm_text)

    state = {"user_query": "Trip to Japan", "llm_calls": 0}
    res = supervisor_agent(state)

    assert res["guardrail_allowed"] is True
    assert res["selected_agents"] == AGENT_ORDER
    assert "fallback" in res["supervisor_reasoning"].lower()
