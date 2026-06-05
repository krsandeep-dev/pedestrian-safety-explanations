#!/usr/bin/env python3
"""
aggregate_teacher_summaries.py — One-time helper

Aggregates the three per-clip teacher annotation summaries
(annotations1_summary.json, annotations2_summary.json,
annotations3_summary.json) into a single weighted-average summary.

The output is consumed by 15_evaluate_local.py via --teacher-phase4-summary,
which uses it to compute the grounding-preservation delta in Layer 3.

This is a one-time setup step. Run it after Phase 4 completes and before
running 15_evaluate_local.py.

USAGE
    python aggregate_teacher_summaries.py \\
        --summaries data/output_batch/clip_01/features/annotations1_summary.json \\
                    data/output_batch/clip_02/features/annotations2_summary.json \\
                    data/output_batch/clip_03/features/annotations3_summary.json \\
        --output data/phase5/teacher_phase4_aggregated.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--summaries", nargs="+", type=Path, required=True,
        help="Per-clip annotations*_summary.json files",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output path for aggregated teacher summary",
    )
    args = parser.parse_args()

    summaries = []
    for path in args.summaries:
        if not path.exists():
            sys.exit(f"ERROR: file not found: {path}")
        summaries.append(json.loads(path.read_text()))

    # Each summary has shape:
    # { "model": "...", "video_id": "...", "stats": { ... } }
    # Aggregate the 'stats' subobjects with window-weighted averaging.
    total_windows = sum(s["stats"]["total_windows"] for s in summaries)
    if total_windows == 0:
        sys.exit("ERROR: total windows is zero across summaries")

    def weighted_avg(getter):
        return sum(
            getter(s["stats"]) * s["stats"]["total_windows"]
            for s in summaries
        ) / total_windows

    aggregated = {
        "total_windows": total_windows,
        "source_clips": [s.get("video_id", "unknown") for s in summaries],
        "source_files": [str(p) for p in args.summaries],
        "c1_hallucination": {
            "clean_pct": weighted_avg(
                lambda s: s["c1_hallucination"]["clean_pct"]
            ),
            "minor_pct": weighted_avg(
                lambda s: s["c1_hallucination"]["minor_pct"]
            ),
            "major_pct": weighted_avg(
                lambda s: s["c1_hallucination"]["major_pct"]
            ),
        },
        "c3_missing_safety": {
            "complete_pct": weighted_avg(
                lambda s: s["c3_missing_safety"]["complete_pct"]
            ),
            "minor_pct": weighted_avg(
                lambda s: s["c3_missing_safety"]["minor_pct"]
            ),
            "major_pct": weighted_avg(
                lambda s: s["c3_missing_safety"]["major_pct"]
            ),
        },
        "c4_numeric_accuracy_mean_pct": weighted_avg(
            lambda s: s["c4_numeric_accuracy_mean_pct"]
        ),
        "c5_prior_context_referenced_pct": weighted_avg(
            lambda s: s["c5_prior_context_referenced_pct"]
        ),
        "c7_overall_quality": {
            "mean": weighted_avg(
                lambda s: s["c7_overall_quality"]["mean"]
            ),
            "score_4_or_5_pct": weighted_avg(
                lambda s: s["c7_overall_quality"]["score_4_or_5_pct"]
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregated, indent=2), encoding="utf-8")

    print(f"Aggregated {len(summaries)} clip summaries "
          f"({total_windows} total windows)")
    print(f"Output: {args.output}")
    print()
    print("Headline teacher numbers (for grounding delta comparison):")
    print(f"  C1 clean:                {aggregated['c1_hallucination']['clean_pct']:.2f}%")
    print(f"  C3 complete:             {aggregated['c3_missing_safety']['complete_pct']:.2f}%")
    print(f"  C4 numeric accuracy:     {aggregated['c4_numeric_accuracy_mean_pct']:.2f}%")
    print(f"  C7 mean:                 {aggregated['c7_overall_quality']['mean']:.2f}")
    print(f"  C7 >= 4:                 {aggregated['c7_overall_quality']['score_4_or_5_pct']:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
