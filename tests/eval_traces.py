"""
Replays the 10 public conversation traces (download from the assignment's
"Datasets" link) against a running instance of the service and reports
Recall@10 plus basic behavior checks.

This is a SIMPLE simulated user, not an LLM-driven one like SHL's real
evaluator -- it answers deterministically from each trace's fact sheet by
picking the next unrevealed fact whenever the agent asks a question, and
stops once the agent returns a non-empty `recommendations` list. This is
enough to sanity-check your own submission before relying on SHL's harness,
which is closer to the real bar but not reproducible offline.

Expected trace format (adjust `load_trace` if the real files differ):
{
  "persona": "...",
  "facts": ["Hiring a Java developer", "Mid-level, ~4 years experience", ...],
  "expected_shortlist_urls": ["https://www.shl.com/.../java-8-new/", ...]
}

Usage:
    python tests/eval_traces.py --traces-dir path/to/downloaded/traces --base-url http://localhost:8000
"""
import argparse
import json
from pathlib import Path

import requests


def load_trace(path: Path) -> dict:
    return json.loads(path.read_text())


def recall_at_k(recommended_urls: list[str], expected_urls: list[str], k: int = 10) -> float:
    if not expected_urls:
        return 1.0
    top_k = set(recommended_urls[:k])
    hit = sum(1 for u in expected_urls if u in top_k)
    return hit / len(expected_urls)


def run_trace(base_url: str, trace: dict, max_turns: int = 8) -> dict:
    messages = [{"role": "user", "content": trace["facts"][0]}]
    facts_remaining = list(trace["facts"][1:])
    recommended_urls: list[str] = []
    turns = 0
    hallucinations = 0

    while turns < max_turns:
        resp = requests.post(f"{base_url}/chat", json={"messages": messages}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        messages.append({"role": "assistant", "content": data["reply"]})

        recs = data.get("recommendations") or []
        if recs:
            recommended_urls = [r["url"] for r in recs]
            break
        if data.get("end_of_conversation"):
            break

        # Simulate the user: give the next fact, or say "no preference" if
        # we've run out of facts to volunteer.
        next_user_msg = facts_remaining.pop(0) if facts_remaining else "I don't have a preference on that."
        messages.append({"role": "user", "content": next_user_msg})
        turns += 1

    recall = recall_at_k(recommended_urls, trace.get("expected_shortlist_urls", []))
    return {
        "recall_at_10": recall,
        "turns_used": turns,
        "got_shortlist": bool(recommended_urls),
        "transcript": messages,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    trace_files = sorted(Path(args.traces_dir).glob("*.json"))
    if not trace_files:
        print(f"No .json trace files found in {args.traces_dir}")
        return

    results = []
    for path in trace_files:
        trace = load_trace(path)
        result = run_trace(args.base_url, trace)
        results.append(result)
        print(f"{path.name}: recall@10={result['recall_at_10']:.2f} "
              f"turns={result['turns_used']} got_shortlist={result['got_shortlist']}")

    mean_recall = sum(r["recall_at_10"] for r in results) / len(results)
    print(f"\nMean Recall@10 across {len(results)} traces: {mean_recall:.3f}")


if __name__ == "__main__":
    main()
