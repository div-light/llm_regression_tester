"""
LLM Prompt Regression Tests

Runs every fixture prompt against a baseline model (opus) and each test model
(sonnet, haiku). Flags semantic drift when the GEval score falls below the
threshold defined in config.py.

Run:
    cd llm_regression_tester
    pytest tests/ -v
"""
import json
from pathlib import Path

import pytest

from config import BASELINE_MODEL, DRIFT_THRESHOLD, RESULTS_DIR, TEST_MODELS
from evaluator import evaluate_drift
from runner import run_prompt

FIXTURES_PATH = Path(__file__).parent.parent / "fixtures" / "prompts.json"
RESULTS_PATH = Path(__file__).parent.parent / RESULTS_DIR


def load_fixtures() -> list[dict]:
    with open(FIXTURES_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Session-scoped baseline: run each prompt against the baseline model once
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def baseline_outputs() -> dict[str, str]:
    """Collect baseline outputs for all fixtures upfront (one API call each)."""
    RESULTS_PATH.mkdir(exist_ok=True)
    fixtures = load_fixtures()
    outputs: dict[str, str] = {}
    for case in fixtures:
        print(f"\n[baseline] {BASELINE_MODEL} → {case['id']}")
        outputs[case["id"]] = run_prompt(case["prompt"], BASELINE_MODEL)
    return outputs


# ---------------------------------------------------------------------------
# Parametrised regression test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", TEST_MODELS)
@pytest.mark.parametrize("case", load_fixtures(), ids=lambda c: c["id"])
def test_no_regression(case: dict, model: str, baseline_outputs: dict[str, str]):
    """
    Assert that `model` output is semantically equivalent to the baseline.
    Saves a JSON result file regardless of pass/fail.
    """
    baseline_output = baseline_outputs[case["id"]]

    print(f"\n[test] {model} → {case['id']}")
    test_output = run_prompt(case["prompt"], model)

    score, reason = evaluate_drift(case["prompt"], baseline_output, test_output)

    # Persist result for later diffing / CI artefacts
    result = {
        "id": case["id"],
        "category": case.get("category", ""),
        "prompt": case["prompt"],
        "baseline_model": BASELINE_MODEL,
        "test_model": model,
        "baseline_output": baseline_output,
        "test_output": test_output,
        "score": score,
        "threshold": DRIFT_THRESHOLD,
        "passed": score >= DRIFT_THRESHOLD,
        "reason": reason,
    }
    safe_model = model.replace("/", "_").replace(":", "_")
    out_file = RESULTS_PATH / f"{case['id']}__{safe_model}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)

    assert score >= DRIFT_THRESHOLD, (
        f"\n{'='*60}\n"
        f"REGRESSION DETECTED\n"
        f"{'='*60}\n"
        f"  Fixture  : {case['id']} ({case.get('category', '')})\n"
        f"  Prompt   : {case['prompt']}\n"
        f"  Baseline ({BASELINE_MODEL}):\n    {baseline_output[:300]}\n"
        f"  Test     ({model}):\n    {test_output[:300]}\n"
        f"  Score    : {score:.2f}  (threshold: {DRIFT_THRESHOLD})\n"
        f"  Reason   : {reason}\n"
        f"{'='*60}"
    )
