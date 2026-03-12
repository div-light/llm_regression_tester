"""
Quick CLI summary of saved regression results.

Usage:
    python report.py
    python report.py --fails-only
"""
import argparse
import json
from pathlib import Path

from config import RESULTS_DIR

RESULTS_PATH = Path(RESULTS_DIR)


def load_results() -> list[dict]:
    if not RESULTS_PATH.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(RESULTS_PATH.glob("*.json"))]


def print_report(fails_only: bool = False) -> None:
    results = load_results()
    if not results:
        print("No results found. Run `pytest tests/ -v` first.")
        return

    passed = [r for r in results if r["passed"]]
    failed = [r for r in results if not r["passed"]]

    print(f"\n{'='*65}")
    print(f"  LLM Regression Report  |  {len(results)} checks")
    print(f"  Passed: {len(passed)}   Failed: {len(failed)}")
    print(f"{'='*65}\n")

    rows = failed if fails_only else results
    for r in rows:
        status = "PASS" if r["passed"] else "FAIL"
        bar = "#" * int(r["score"] * 20)
        print(
            f"[{status}] {r['id']:<30} {r['test_model']:<30} "
            f"score={r['score']:.2f} |{bar:<20}|"
        )
        if not r["passed"]:
            print(f"       Reason: {r['reason']}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fails-only", action="store_true")
    args = parser.parse_args()
    print_report(fails_only=args.fails_only)
