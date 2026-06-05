#!/usr/bin/env python3
"""
inspect_c6.py — Dump raw c6 fields from a fresh annotation run on student
predictions, so we can see the ground truth without interpretive code in between.

Run this; paste the output back; we'll see exactly what's in the records.

USAGE
    python inspect_c6.py \\
        --predictions data/phase5/student_predictions.jsonl \\
        --annotation-script src/10_automated_annotation.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def read_jsonl(path):
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--annotation-script", required=True, type=Path)
    args = p.parse_args()

    predictions = read_jsonl(args.predictions)
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        student = tp / "student.jsonl"
        with student.open("w", encoding="utf-8") as f:
            for pred in predictions:
                f.write(json.dumps({
                    "window_id": pred["window_id"],
                    "track_id": pred["track_id"],
                    "video_id": pred.get("clip_id", "unknown"),
                    "trigger": pred.get("trigger", "unknown"),
                    "input_text": pred["prompt"],
                    "teacher_explanation": pred["student_completion"],
                }, ensure_ascii=False) + "\n")

        out = tp / "ann.jsonl"
        print(f"Running annotation script...")
        r = subprocess.run([
            sys.executable, str(args.annotation_script),
            "--explanations", str(student),
            "--output", str(out),
        ], capture_output=True, text=True)
        if r.returncode != 0:
            print("ERROR:", r.stderr[:1500])
            return 1
        annotations = read_jsonl(out)

    print(f"Annotations produced: {len(annotations)}")
    print()

    # Tally with all possible interpretations
    print("Counts by interpretation:")
    n_total = len(annotations)

    def lookup(rec, key):
        if key in rec:
            return rec[key]
        sub = rec.get("annotation")
        if isinstance(sub, dict) and key in sub:
            return sub[key]
        return None

    n_app_true = sum(1 for a in annotations if lookup(a, "c6_tta_applicable") is True)
    n_app_truthy = sum(1 for a in annotations if lookup(a, "c6_tta_applicable"))
    n_app_present = sum(1 for a in annotations if lookup(a, "c6_tta_applicable") is not None)
    n_app_absent = sum(1 for a in annotations if lookup(a, "c6_tta_applicable") is None)

    n_correct_true = sum(1 for a in annotations if lookup(a, "c6_tta_correct") is True)
    n_correct_truthy = sum(1 for a in annotations if lookup(a, "c6_tta_correct"))
    n_correct_absent = sum(1 for a in annotations if lookup(a, "c6_tta_correct") is None)

    print(f"  c6_tta_applicable == True (strict):   {n_app_true}")
    print(f"  c6_tta_applicable truthy (loose):     {n_app_truthy}")
    print(f"  c6_tta_applicable field present:      {n_app_present}")
    print(f"  c6_tta_applicable field ABSENT:       {n_app_absent}")
    print()
    print(f"  c6_tta_correct == True (strict):      {n_correct_true}")
    print(f"  c6_tta_correct truthy (loose):        {n_correct_truthy}")
    print(f"  c6_tta_correct field ABSENT:          {n_correct_absent}")
    print()

    # Now find windows where applicable=True but correct=False
    failures = []
    not_app_but_correct = []
    for a in annotations:
        app = lookup(a, "c6_tta_applicable")
        corr = lookup(a, "c6_tta_correct")
        if app is True and corr is False:
            failures.append(a)
        if app is False and corr is True:
            not_app_but_correct.append(a)

    print(f"Windows where applicable=True and correct=False (real TTA failures): {len(failures)}")
    print(f"Windows where applicable=False but correct=True (heuristic edge):    {len(not_app_but_correct)}")

    # Show the field structure of the first 2 records so we can SEE what's there
    print()
    print("=== FIRST 2 RECORDS (full structure) ===")
    for i, a in enumerate(annotations[:2]):
        print(f"\nRecord {i}:")
        print(json.dumps(a, indent=2)[:2000])

    # Show the 2 expected failures, plus 2 "weird" records if any
    if failures:
        print()
        print(f"=== FIRST 2 FAILURE RECORDS (applicable=True, correct=False) ===")
        for i, a in enumerate(failures[:2]):
            print(f"\nFailure {i}:")
            sub = a.get("annotation", {})
            print(f"  window_id: {a.get('window_id')}")
            print(f"  video_id: {a.get('video_id')}")
            print(f"  c6_tta_applicable: {sub.get('c6_tta_applicable')}")
            print(f"  c6_tta_correct: {sub.get('c6_tta_correct')}")
            print(f"  c6_tta_expected: {sub.get('c6_tta_expected')}")
            print(f"  c6_tta_stated: {sub.get('c6_tta_stated')}")
            print(f"  teacher_explanation (student output): {a.get('teacher_explanation', '')[:200]}...")

    return 0


if __name__ == "__main__":
    sys.exit(main())
