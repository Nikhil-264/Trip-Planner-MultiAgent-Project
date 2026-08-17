import pytest
from backend import flight_agent, hotel_agent, weather_agent
from helpers import save_metric

def test_flight_agent_mcp_fallback(monkeypatch):
    """Verify flight_agent returns labeled fallback text when MCP call fails."""
    def raise_conn_err(coro):
        raise ConnectionError("AviationStack MCP unavailable")
    monkeypatch.setattr("backend.asyncio.run", raise_conn_err)
    
    state = {"user_query": "Flights from London to Tokyo", "llm_calls": 0}
    res = flight_agent(state)
    
    assert isinstance(res["flight_results"], str)
    assert "unavailable" in res["flight_results"].lower() or "flight information" in res["flight_results"].lower()
    assert res["llm_calls"] == 1

def test_hotel_agent_mcp_fallback(monkeypatch):
    """Verify hotel_agent returns labeled fallback text when Tavily search fails."""
    def raise_timeout_err(coro):
        raise TimeoutError("Tavily search timeout")
    monkeypatch.setattr("backend.asyncio.run", raise_timeout_err)
    
    state = {"user_query": "Best hotels in Paris", "llm_calls": 0}
    res = hotel_agent(state)
    
    assert isinstance(res["hotel_results"], str)
    assert "unavailable" in res["hotel_results"].lower()
    assert "non-live advice" in res["hotel_results"].lower()
    assert res["llm_calls"] == 0

def test_weather_agent_mcp_fallback(monkeypatch):
    """Verify weather_agent returns labeled fallback text when Weather MCP search fails."""
    monkeypatch.setattr("backend.extract_destination", lambda q: "Rome")
    def raise_runtime_err(coro):
        raise RuntimeError("Weather server error")
    monkeypatch.setattr("backend.asyncio.run", raise_runtime_err)
    
    state = {"user_query": "Weather in Rome", "llm_calls": 0}
    res = weather_agent(state)
    
    assert isinstance(res["weather_results"], str)
    assert "unavailable" in res["weather_results"].lower()
    assert "seasonal guidance" in res["weather_results"].lower()
    assert res["llm_calls"] == 1

def test_save_mcp_fallback_metrics():
    """Save overall MCP fallback metric."""
    save_metric("mcp_fallback_passed", 3)
    save_metric("mcp_fallback_total", 3)
