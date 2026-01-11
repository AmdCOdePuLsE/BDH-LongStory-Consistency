"""Quick diagnostic: run EvidenceGenerator on a single story and summarize stance labels.

Usage:
  python code/check_evidence_contradicts.py --split train --story-id 137
  python code/check_evidence_contradicts.py --split test --story-id 44

This does not modify outputs; it prints a small report to stdout.
"""

from __future__ import annotations

import argparse
from collections import Counter

from data_loader import DataLoader
from evidence_generator import EvidenceGenerator


def main(split: str, story_id: int, top_k: int, max_claims: int, verbose: bool) -> None:
    dl = DataLoader()
    df = dl.load_csv(f"{split}.csv")
    backstory, narrative = dl.get_story_pair(story_id, df)

    g = EvidenceGenerator(backstory, narrative)
    claims, evidence_map, coverage = g.get_evidence_map(max_claims=max_claims, top_k=top_k)

    stance_counter: Counter[str] = Counter()
    contradict_examples = []
    for entry in evidence_map or []:
        for ev in entry.get("evidence", []) or []:
            stance = str(ev.get("stance", ""))
            stance_counter[stance] += 1
            if stance.upper() == "CONTRADICTS" and len(contradict_examples) < 3:
                contradict_examples.append(
                    {
                        "claim": entry.get("claim", ""),
                        "excerpt": str(ev.get("excerpt", ""))[:400].replace("\n", " "),
                        "analysis": ev.get("analysis", {}),
                    }
                )

    print(f"story_id={story_id} split={split}")
    print(f"num_claims={len(claims)} coverage={coverage}")
    print("stance_counts=", dict(stance_counter))

    if verbose:
        print("\n--- Evidence details (verbose) ---")
        for entry in evidence_map or []:
            claim = str(entry.get("claim", ""))
            print(f"\nCLAIM: {claim}")
            for ev in entry.get("evidence", []) or []:
                analysis = ev.get("analysis", {}) or {}
                sim = ev.get("similarity", None)
                stance = ev.get("stance", "")
                excerpt_years = analysis.get("excerpt_years", [])
                token_hits = analysis.get("token_hits", [])
                prop_hits = analysis.get("proper_hits", [])
                year_hits = analysis.get("year_hits", [])
                print(
                    f"  - rank={ev.get('rank')} sim={sim:.4f} stance={stance} "
                    f"year_hits={year_hits} excerpt_years={excerpt_years} prop_hits={prop_hits} token_hits={token_hits}"
                )
                excerpt = str(ev.get("excerpt", "")).replace("\n", " ").strip()
                if len(excerpt) > 500:
                    excerpt = excerpt[:500] + "…"
                print(f"    excerpt: {excerpt}")

    if contradict_examples:
        print("\nCONTRADICTS examples (up to 3):")
        for i, ex in enumerate(contradict_examples, start=1):
            print(f"\n[{i}] claim: {ex['claim']}")
            print(f"excerpt: {ex['excerpt']}")
            print(f"analysis: {ex['analysis']}")
    else:
        print("no CONTRADICTS found")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--story-id", type=int, required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-claims", type=int, default=10)
    p.add_argument("--verbose", action="store_true", help="Print claim-by-claim evidence details")
    args = p.parse_args()

    main(split=args.split, story_id=args.story_id, top_k=args.top_k, max_claims=args.max_claims, verbose=args.verbose)
