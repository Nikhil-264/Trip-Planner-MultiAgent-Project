import json
from pathlib import Path
from typing import Any

METRICS_FILE = Path(__file__).parent / "results" / "metrics.json"

class MockAIMessage:
    def __init__(self, content: str):
        self.content = str(content)

def save_metric(key: str, value: Any) -> None:
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    metrics = {}
    if METRICS_FILE.exists():
        try:
            with open(METRICS_FILE, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}

    metrics[key] = value
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

def load_metrics() -> dict[str, Any]:
    if not METRICS_FILE.exists():
        return {}
    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}
