import json
import pytest
from pathlib import Path
from backend import final_agent, llm
from helpers import MockAIMessage, save_metric

DATASET_PATH = Path(__file__).parent.parent / "datasets" / "hitl_feedback_cases.json"

@pytest.fixture
def hitl_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def test_final_agent_incorporates_human_feedback(monkeypatch, hitl_dataset):
    """Test final_agent includes revision instructions when human approval is rejected with feedback."""
    passed_cases = 0

    for case in hitl_dataset:
        approved = case["approved"]
        feedback = case["human_feedback"]
        expected_kw = case["expected_keyword"]

        captured_prompts = []
        def mock_llm_invoke(self, messages):
            prompt_content = messages[-1].content
            captured_prompts.append(prompt_content)
            response_text = f"Final itinerary updated. Includes focus on {expected_kw} as requested." if expected_kw else "Final itinerary approved and polished."
            return MockAIMessage(response_text)

        # Patch method on ChatGroq class to avoid Pydantic v2 __setattr__ instance error
        monkeypatch.setattr(type(llm), "invoke", mock_llm_invoke)

        state = {
            "approved": approved,
            "human_feedback": feedback,
            "itinerary": "Draft itinerary content",
            "user_query": case["user_query"],
            "trip_constraints": {},
            "llm_calls": 2
        }

        res = final_agent(state)

        assert res["llm_calls"] == 3
        if not approved and feedback:
            assert feedback in captured_prompts[0]
            assert expected_kw in res["final_response"].lower()
            passed_cases += 1
        elif approved:
            assert "approved" in captured_prompts[0].lower()
            passed_cases += 1

    save_metric("hitl_passed_cases", passed_cases)
    save_metric("hitl_total_cases", len(hitl_dataset))
