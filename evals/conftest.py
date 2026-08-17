import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# --------------------------------------------------------------------------
# CRITICAL 1: Add project root to sys.path so `import backend` works
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))

# --------------------------------------------------------------------------
# CRITICAL 2: Intercept database connection at import time BEFORE backend loads
# --------------------------------------------------------------------------
try:
    import psycopg
    _mock_conn = MagicMock()
    patch("psycopg.connect", return_value=_mock_conn).start()
    patch("langgraph.checkpoint.postgres.PostgresSaver.setup", return_value=None).start()
except (ImportError, ModuleNotFoundError):
    mock_psycopg = MagicMock()
    sys.modules["psycopg"] = mock_psycopg
    sys.modules["psycopg.rows"] = MagicMock()

import pytest
from helpers import MockAIMessage

@pytest.fixture
def mock_llm_guardrail_allow(monkeypatch):
    """Mocks LLM to return JSON allowing requests using built-in monkeypatch."""
    monkeypatch.setattr("backend.llm.invoke", lambda msg: MockAIMessage('{"allowed": true, "reason": ""}'))

@pytest.fixture
def mock_llm_guardrail_block(monkeypatch):
    """Mocks LLM to return JSON blocking requests using built-in monkeypatch."""
    monkeypatch.setattr("backend.llm.invoke", lambda msg: MockAIMessage('{"allowed": false, "reason": "Off-topic travel request."}'))

@pytest.fixture
def mock_mcp_failure(monkeypatch):
    """Mocks asyncio.run to raise a ConnectionError when calling MCP servers."""
    def raise_err(coro):
        raise ConnectionError("MCP server connection failed")
    monkeypatch.setattr("backend.asyncio.run", raise_err)
