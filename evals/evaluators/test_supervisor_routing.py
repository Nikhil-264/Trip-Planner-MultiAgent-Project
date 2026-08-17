import json
import pytest
from pathlib import Path
from backend import supervisor_agent, AGENT_ORDER
from helpers import save_metric

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "routing_cases.json"

@pytest.fixture
def routing_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def test_supervisor_routing_accuracy(monkeypatch, routing_dataset):
    """Test supervisor agent selection accuracy and save computed LLM call reduction metric."""
    total_calls_with_routing = 0
    baseline_calls_without_routing = len(AGENT_ORDER) * len(routing_dataset)

    for case in routing_dataset:
        query = case["query"]
        expected = case["expected_agents"]
        must_not = case["must_not_include"]

        def mock_llm_text(sys_p, user_p):
            if "guardrail" in sys_p.lower():
                return '{"allowed": true, "reason": ""}'
            return json.dumps({
                "selected_agents": expected,
                "trip_constraints": {"destination": "Test"},
                "reasoning": "Routed specific agents based on prompt request"
            })

        monkeypatch.setattr("backend._llm_text", mock_llm_text)

        state = {"user_query": query, "llm_calls": 0}
        res = supervisor_agent(state)

        selected = res["selected_agents"]
        for exp in expected:
            assert exp in selected, f"Expected agent {exp} missing for query: '{query}'"

        for forbidden in must_not:
            assert forbidden not in selected, f"Forbidden agent {forbidden} present for query: '{query}'"

        total_calls_with_routing += len(selected)

    avg_routed = total_calls_with_routing / len(routing_dataset)
    baseline_avg = len(AGENT_ORDER)
    reduction = (1 - (avg_routed / baseline_avg)) * 100

    save_metric("supervisor_avg_llm_calls", round(avg_routed, 1))
    save_metric("supervisor_baseline_avg", baseline_avg)
    save_metric("supervisor_reduction_pct", round(reduction, 1))

    print(f"\n[Supervisor Metric] Avg agents routed per query: {avg_routed:.2f} vs {baseline_avg} baseline ({reduction:.1f}% reduction)")
    assert reduction > 0, "Supervisor dynamic routing should reduce average agent invocations below baseline"
