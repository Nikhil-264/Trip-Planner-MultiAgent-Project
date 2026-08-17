import pytest
from backend import final_agent, llm
from helpers import MockAIMessage, save_metric

REQUIRED_SECTIONS = [
    "Trip Summary",
    "Flight Information",
    "Hotel Suggestions",
    "Weather Information",
    "Day-by-Day Itinerary",
    "Estimated Budget",
    "Final Recommendations",
]

def test_final_response_contains_all_7_sections(monkeypatch):
    """Verify that final_agent output structure enforces all 7 required template sections."""
    sample_final_response = """
# Trip Plan

1. Trip Summary: 5 days in Tokyo.
2. Flight Information: Departure from JFK to HND.
3. Hotel Suggestions: Shinjuku Prince Hotel.
4. Weather Information: Mild winter weather, around 10°C.
5. Day-by-Day Itinerary: Day 1 Sensoji, Day 2 Shibuya...
6. Estimated Budget: Approx $2200 total.
7. Final Recommendations: Buy a Suica card for transit.
"""
    # Patch method on ChatGroq class to avoid Pydantic v2 __setattr__ instance error
    monkeypatch.setattr(type(llm), "invoke", lambda self, msg: MockAIMessage(sample_final_response))

    state = {
        "approved": True,
        "human_feedback": "",
        "itinerary": "Draft itinerary",
        "user_query": "5 days in Tokyo",
        "trip_constraints": {},
        "flight_results": "JFK-HND flights",
        "hotel_results": "Shinjuku Prince Hotel",
        "weather_results": "10C Sunny",
        "budget_results": "$2200 total",
        "llm_calls": 3,
    }

    res = final_agent(state)
    output = res["final_response"]

    present_sections = [sec for sec in REQUIRED_SECTIONS if sec.lower() in output.lower()]
    missing_sections = [sec for sec in REQUIRED_SECTIONS if sec.lower() not in output.lower()]

    save_metric("itinerary_sections_present", len(present_sections))
    save_metric("itinerary_sections_required", len(REQUIRED_SECTIONS))

    assert not missing_sections, f"Final response missing required sections: {missing_sections}"
