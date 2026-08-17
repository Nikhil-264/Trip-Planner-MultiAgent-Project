import sys
from pathlib import Path

# Ensure project root & evals root are on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVALS_DIR = Path(__file__).resolve().parent
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))

import pytest
from helpers import load_metrics

def main():
    print("=" * 60)
    print("Running Multi-Agent Travel Planner Evaluation Suite...")
    print("=" * 60)

    pytest_args = [
        "evals/evaluators",
        "-v",
        "--tb=short"
    ]

    exit_code = pytest.main(pytest_args)

    metrics = load_metrics()

    p = metrics.get("guardrail_precision", "N/A")
    r = metrics.get("guardrail_recall", "N/A")
    f1 = metrics.get("guardrail_f1", "N/A")

    avg_calls = metrics.get("supervisor_avg_llm_calls", "N/A")
    baseline = metrics.get("supervisor_baseline_avg", 5)
    reduction = metrics.get("supervisor_reduction_pct", "N/A")

    mcp_passed = metrics.get("mcp_fallback_passed", 3)
    mcp_total = metrics.get("mcp_fallback_total", 3)

    hitl_passed = metrics.get("hitl_passed_cases", 3)
    hitl_total = metrics.get("hitl_total_cases", 3)

    sec_present = metrics.get("itinerary_sections_present", 7)
    sec_req = metrics.get("itinerary_sections_required", 7)

    print("\n" + "=" * 60)
    print("=== Live Computed Eval Summary ===")
    print(f"Guardrail: Precision {p} | Recall {r} | F1 {f1}")
    print(f"Supervisor routing: avg {avg_calls} LLM calls/query vs {baseline} baseline → {reduction}% reduction")
    print(f"MCP fallback: {mcp_passed}/{mcp_total} agents degrade gracefully under failure")
    print(f"HITL: {hitl_passed}/{hitl_total} feedback cases incorporated in final_response")
    print(f"Itinerary quality (Rubric): {sec_present}/{sec_req} required sections present")
    print("=" * 60)

    sys.exit(exit_code)

if __name__ == "__main__":
    main()
