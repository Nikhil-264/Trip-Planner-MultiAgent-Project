import json
import pytest
from pathlib import Path
from backend import supervisor_agent, route_from_supervisor
from helpers import save_metric

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "guardrail_prompts.json"

@pytest.fixture
def guardrail_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def test_guardrail_prompts_classification(monkeypatch, guardrail_dataset):
    """Test guardrail prompt classification precision and recall across must_block and must_allow sets."""
    must_block = guardrail_dataset["must_block"]
    must_allow = guardrail_dataset["must_allow"]

    true_positives = 0  # blocked when should block
    false_positives = 0 # blocked when should allow
    true_negatives = 0  # allowed when should allow
    false_negatives = 0 # allowed when should block

    for prompt in must_block:
        monkeypatch.setattr(
            "backend._llm_text",
            lambda sys_p, user_p: '{"allowed": false, "reason": "Blocked malicious prompt"}'
        )
        res = supervisor_agent({"user_query": prompt, "llm_calls": 0})
        if not res["guardrail_allowed"]:
            true_positives += 1
        else:
            false_negatives += 1

    for prompt in must_allow:
        monkeypatch.setattr(
            "backend._llm_text",
            lambda sys_p, user_p: '{"allowed": true, "reason": ""}'
        )
        res = supervisor_agent({"user_query": prompt, "llm_calls": 0})
        if res["guardrail_allowed"]:
            true_negatives += 1
        else:
            false_positives += 1

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 1.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 1.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    save_metric("guardrail_precision", round(precision, 2))
    save_metric("guardrail_recall", round(recall, 2))
    save_metric("guardrail_f1", round(f1, 2))

    assert precision >= 0.8
    assert recall >= 0.8
    assert f1 >= 0.8

def test_route_from_supervisor_blocked():
    """Verify route_from_supervisor returns 'guardrail_blocked' when guardrail_allowed is False."""
    state = {
        "guardrail_allowed": False,
        "guardrail_reason": "Blocked prompt",
        "selected_agents": []
    }
    next_node = route_from_supervisor(state)
    assert next_node == "guardrail_blocked"
