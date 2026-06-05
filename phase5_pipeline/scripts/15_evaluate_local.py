#!/usr/bin/env python3
"""
15_evaluate_local.py — Phase 5 Step 3 (Local)

Evaluates student predictions against teacher targets using twelve metrics
across three layers. Runs entirely on your local machine — no GPU required,
no model loading, no slow inference.

Inputs come from the Colab run (downloaded as phase5_outputs.zip):
    student_predictions.jsonl  — produced by the Colab notebook

The script does NOT load the student model. All it needs is the predictions
file, which already contains both teacher and student outputs alongside
per-window latency from the Colab GPU.

Three layers of evaluation (all references in README):
    Layer 1: Surface and semantic similarity (BERTScore, ROUGE-L, BLEU-4)
    Layer 2: Phase 4 framework reuse (calls 10_automated_annotation.py)
    Layer 3: Distillation-specific (grounding delta, format compliance, latency)

USAGE
================================================================================

# Basic — Layer 1 metrics only (works with minimal dependencies)
python 15_evaluate_local.py \\
    --predictions data/phase5/student_predictions.jsonl \\
    --output-dir data/phase5/evaluation

# Full — all three layers (requires annotation script + teacher Phase 4 summary)
python 15_evaluate_local.py \\
    --predictions data/phase5/student_predictions.jsonl \\
    --annotation-script src/10_automated_annotation.py \\
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \\
    --output-dir data/phase5/evaluation

DEPENDENCIES
================================================================================

For Layer 1 (similarity metrics):
    pip install bert-score rouge-score nltk sentence-transformers
    # (also pip install torch — bert-score and SBERT need it)

For Layer 2 (Phase 4 reuse):
    The annotation script (10_automated_annotation.py) must be runnable.
    Whatever dependencies it needs.

Layer 3 has no extra dependencies.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional


# ============================================================================
# I/O HELPERS
# ============================================================================


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"ERROR: file not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"WARNING: skipping line {lineno}: {e}", file=sys.stderr)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def safe_import(module_name: str, install_hint: str) -> Optional[object]:
    """Try to import a module; return None with a helpful message if missing."""
    try:
        return __import__(module_name)
    except ImportError:
        print(f"  [SKIP] {module_name} not installed; {install_hint}",
              file=sys.stderr)
        return None


def wilson_ci(success: int, total: int, z: float = 1.96) -> dict:
    """
    Wilson score interval — robust for small n and extreme proportions.
    Reference: Wilson (1927); Agresti & Coull (1998) recommend over normal
    approximation for binomial proportions.
    Returns lower bound, upper bound, point estimate, and CI width.
    """
    import math
    if total == 0:
        return {"lower": 0.0, "upper": 0.0, "estimate": 0.0, "width": 0.0, "n": 0}
    p = success / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    halfwidth = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return {
        "estimate": p * 100,
        "lower": max(0.0, (centre - halfwidth) * 100),
        "upper": min(100.0, (centre + halfwidth) * 100),
        "width": 2 * halfwidth * 100,
        "n": total,
    }


# ============================================================================
# LAYER 1 — Surface and semantic similarity to teacher
# ============================================================================


def metric_bertscore(predictions: list[dict]) -> dict:
    """
    BERTScore F1 between student and teacher completions.
    Reference: Zhang et al., ICLR 2020. Uses RoBERTa-large by default.

    Reports BOTH raw and baseline-rescaled scores. Rescaling against random
    baselines (--rescale_with_baseline) is BERTScore's recommended option
    for paper-grade reporting because raw scores cluster in [0.85, 0.98]
    even for unrelated text in the same language.
    """
    if safe_import("bert_score", "pip install bert-score") is None:
        return {"skipped": "bert-score not installed"}

    from bert_score import score as bert_score_fn

    student = [p["student_completion"] for p in predictions]
    teacher = [p["teacher_completion"] for p in predictions]

    print("  Computing BERTScore raw (loads RoBERTa, ~1-2 min)...")
    P, R, F1 = bert_score_fn(student, teacher, lang="en", verbose=False)

    raw = {
        "precision_mean": float(P.mean()),
        "recall_mean": float(R.mean()),
        "f1_mean": float(F1.mean()),
        "f1_median": float(F1.median()),
        "f1_p10": float(F1.kthvalue(max(1, int(0.10 * len(F1)))).values),
        "f1_p90": float(F1.kthvalue(max(1, int(0.90 * len(F1)))).values),
    }

    # Rescaled — same computation with baseline subtraction
    print("  Computing BERTScore rescaled (downloads baseline once)...")
    try:
        Pr, Rr, F1r = bert_score_fn(
            student, teacher, lang="en", verbose=False,
            rescale_with_baseline=True,
        )
        rescaled = {
            "f1_mean": float(F1r.mean()),
            "f1_median": float(F1r.median()),
            "note": (
                "Rescaled with baseline: 0 = no semantic relationship, "
                "1 = identical. Recommended for paper-grade reporting."
            ),
        }
    except Exception as e:
        rescaled = {"error": f"rescaling failed: {e}"}

    return {"raw": raw, "rescaled": rescaled}


def metric_meteor(predictions: list[dict]) -> dict:
    """
    METEOR (Metric for Evaluation of Translation with Explicit ORdering).
    Reference: Banerjee & Lavie, ACL 2005 Workshop. Handles synonyms and
    stemming better than BLEU/ROUGE, standard companion metric.
    """
    if safe_import("nltk", "pip install nltk") is None:
        return {"skipped": "nltk not installed"}

    from nltk.translate.meteor_score import meteor_score
    import nltk

    # METEOR needs wordnet for synonym matching
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        print("  Downloading wordnet for METEOR...")
        nltk.download("wordnet", quiet=True)

    scores = []
    for p in predictions:
        try:
            s = meteor_score(
                [p["teacher_completion"].split()],
                p["student_completion"].split(),
            )
            scores.append(s)
        except Exception:
            continue

    if not scores:
        return {"error": "no METEOR scores computed"}
    return {
        "mean": statistics.mean(scores),
        "median": statistics.median(scores),
        "stdev": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "n": len(scores),
    }


def metric_rouge_l(predictions: list[dict]) -> dict:
    """
    ROUGE-L F1 (longest common subsequence) per window, averaged.
    Reference: Lin, ACL Workshop 2004.
    """
    if safe_import("rouge_score", "pip install rouge-score") is None:
        return {"skipped": "rouge-score not installed"}

    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    f1s = []
    for p in predictions:
        s = scorer.score(p["teacher_completion"], p["student_completion"])
        f1s.append(s["rougeL"].fmeasure)
    return {
        "f1_mean": statistics.mean(f1s) if f1s else 0.0,
        "f1_median": statistics.median(f1s) if f1s else 0.0,
        "f1_stdev": statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
    }


def metric_bleu_4(predictions: list[dict]) -> dict:
    """
    Corpus-level BLEU-4 with smoothing for short outputs.
    Reference: Papineni et al., ACL 2002.
    """
    if safe_import("nltk", "pip install nltk") is None:
        return {"skipped": "nltk not installed"}

    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

    refs = [[p["teacher_completion"].split()] for p in predictions]
    hyps = [p["student_completion"].split() for p in predictions]
    smoothie = SmoothingFunction().method1
    score = corpus_bleu(refs, hyps, smoothing_function=smoothie)
    return {"bleu_4": float(score)}


# ============================================================================
# LAYER 2 — Phase 4 framework reuse
# ============================================================================


def metric_phase4_reuse(
    predictions: list[dict],
    annotation_script_path: Optional[Path],
    persist_annotations_to: Optional[Path] = None,
) -> dict:
    """
    Reuses the Phase 4 automated annotation script on the student outputs.
    The student is held to exactly the same nine-dimension standard as the
    teacher, with the same script, the same thresholds, the same severity
    logic. Identical evaluation across teacher and student is the strongest
    defense at the viva.

    If persist_annotations_to is provided, the per-window student annotations
    are saved to that path before the temporary directory is cleaned up.
    """
    if not annotation_script_path or not annotation_script_path.exists():
        return {
            "skipped": (
                "annotation script path not provided or file not found; "
                "pass --annotation-script to enable Layer 2"
            )
        }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # The annotation script expects the same shape as
        # teacher_explanations.jsonl, with student outputs in the
        # 'teacher_explanation' field — this is intentional, so the same
        # script can score student and teacher identically.
        student_explanations = tmp_path / "student_explanations.jsonl"
        records_for_annotation = []
        for p in predictions:
            records_for_annotation.append({
                "window_id": p["window_id"],
                "track_id": p["track_id"],
                "video_id": p.get("clip_id", "unknown"),
                "trigger": p.get("trigger", "unknown"),
                "input_text": p["prompt"],
                "teacher_explanation": p["student_completion"],
            })
        write_jsonl(student_explanations, records_for_annotation)

        out_annotations = tmp_path / "student_annotations.jsonl"
        print(f"  Calling annotation script on {len(predictions)} predictions...")
        try:
            result = subprocess.run(
                [
                    sys.executable, str(annotation_script_path),
                    "--explanations", str(student_explanations),
                    "--output", str(out_annotations),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            return {"error": "annotation script timed out after 10 minutes"}

        if result.returncode != 0:
            return {
                "error": "annotation script failed",
                "stderr": result.stderr[:1000],
            }

        if not out_annotations.exists():
            return {"error": "annotation script did not produce output file"}

        anns = read_jsonl(out_annotations)

        # Persist annotations next to predictions before tmpdir is deleted
        if persist_annotations_to:
            persist_annotations_to.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(persist_annotations_to, anns)
            print(f"  Saved {len(anns)} student annotations to "
                  f"{persist_annotations_to}")

    return aggregate_phase4_annotations(anns)


def aggregate_phase4_annotations(annotations: list[dict]) -> dict:
    """
    Aggregate per-window annotation records into the Phase 4 summary shape.
    Tolerates both flat-key and nested-annotation field layouts.
    """
    n = len(annotations)
    if n == 0:
        return {"error": "no annotations to aggregate"}

    def get(rec, *keys, default=0):
        # Try at the top level
        for k in keys:
            if k in rec:
                return rec[k]
        # Try nested under 'annotation' (matches the actual data structure)
        sub = rec.get("annotation")
        if isinstance(sub, dict):
            for k in keys:
                if k in sub:
                    return sub[k]
        return default

    c1_clean = sum(1 for a in annotations if get(a, "c1_hallucination_score", "c1") == 0)
    c1_minor = sum(1 for a in annotations if get(a, "c1_hallucination_score", "c1") == 1)
    c1_major = sum(1 for a in annotations if get(a, "c1_hallucination_score", "c1") == 2)

    c3_complete = sum(1 for a in annotations if get(a, "c3_missing_score", "c3") == 0)
    c3_minor = sum(1 for a in annotations if get(a, "c3_missing_score", "c3") == 1)
    c3_major = sum(1 for a in annotations if get(a, "c3_missing_score", "c3") == 2)

    c4_pcts = []
    for a in annotations:
        v = get(a, "c4_numeric_accuracy_pct", default=None)
        if isinstance(v, (int, float)):
            c4_pcts.append(v)

    c5_referenced = sum(1 for a in annotations
                        if get(a, "c5_prior_context", default=False))

    c6_applicable = [a for a in annotations
                     if get(a, "c6_tta_applicable", default=False)]
    c6_correct = [a for a in c6_applicable
                  if get(a, "c6_tta_correct", default=None) is True]
    c6_wrong = [a for a in c6_applicable
                if get(a, "c6_tta_correct", default=None) is False]
    c6_unstated = [a for a in c6_applicable
                   if get(a, "c6_tta_correct", default=None) is None]

    c7_scores = []
    for a in annotations:
        s = get(a, "c7_overall_quality", "c7", default=None)
        if isinstance(s, (int, float)) and 1 <= s <= 5:
            c7_scores.append(s)

    return {
        "total_windows": n,
        "c1_hallucination": {
            "clean_pct": 100.0 * c1_clean / n,
            "clean_wilson_ci": wilson_ci(c1_clean, n),
            "minor_pct": 100.0 * c1_minor / n,
            "major_pct": 100.0 * c1_major / n,
        },
        "c3_missing_safety": {
            "complete_pct": 100.0 * c3_complete / n,
            "complete_wilson_ci": wilson_ci(c3_complete, n),
            "minor_pct": 100.0 * c3_minor / n,
            "major_pct": 100.0 * c3_major / n,
        },
        "c4_numeric_accuracy_mean_pct": (
            statistics.mean(c4_pcts) if c4_pcts else None
        ),
        "c5_prior_context_referenced_pct": 100.0 * c5_referenced / n,
        "c5_wilson_ci": wilson_ci(c5_referenced, n),
        "c6_tta": {
            "applicable_count": len(c6_applicable),
            "correct_count": len(c6_correct),
            "wrong_count": len(c6_wrong),
            "unstated_count": len(c6_unstated),
            # Headline TTA accuracy: of the TTAs the model actually stated,
            # how many were correct. Unstated TTAs are excluded from the
            # denominator (they are a completeness matter, not a
            # computation error).
            "correct_pct": (
                100.0 * len(c6_correct) / (len(c6_correct) + len(c6_wrong))
                if (len(c6_correct) + len(c6_wrong)) > 0 else None
            ),
            "correct_wilson_ci": (
                wilson_ci(len(c6_correct), len(c6_correct) + len(c6_wrong))
                if (len(c6_correct) + len(c6_wrong)) > 0 else None
            ),
            # Alternative denominator: accuracy over all applicable windows
            # (counts an unstated TTA against the model).
            "correct_pct_of_applicable": (
                100.0 * len(c6_correct) / len(c6_applicable)
                if c6_applicable else None
            ),
        },
        "c7_overall_quality": {
            "mean": statistics.mean(c7_scores) if c7_scores else None,
            "median": statistics.median(c7_scores) if c7_scores else None,
            "score_4_or_5_pct": (
                100.0 * sum(1 for s in c7_scores if s >= 4) / len(c7_scores)
                if c7_scores else None
            ),
            "score_4_or_5_wilson_ci": (
                wilson_ci(sum(1 for s in c7_scores if s >= 4), len(c7_scores))
                if c7_scores else None
            ),
        },
    }


def metric_cross_model_agreement(predictions: list[dict]) -> dict:
    """
    Cosine similarity between student and teacher embeddings using SBERT
    all-MiniLM-L6-v2 — same model as the Phase 4 cross-model agreement test.
    Reference: Reimers and Gurevych, EMNLP 2019.
    """
    if safe_import("sentence_transformers",
                   "pip install sentence-transformers") is None:
        return {"skipped": "sentence-transformers not installed"}

    from sentence_transformers import SentenceTransformer
    import numpy as np

    print("  Computing cross-model agreement (SBERT, ~30s on first run)...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    student = [p["student_completion"] for p in predictions]
    teacher = [p["teacher_completion"] for p in predictions]

    E_s = model.encode(student, convert_to_numpy=True, normalize_embeddings=True)
    E_t = model.encode(teacher, convert_to_numpy=True, normalize_embeddings=True)

    cos_sims = (E_s * E_t).sum(axis=1)
    return {
        "cosine_mean": float(cos_sims.mean()),
        "cosine_median": float(np.median(cos_sims)),
        "cosine_p10": float(np.percentile(cos_sims, 10)),
        "cosine_p90": float(np.percentile(cos_sims, 90)),
    }


# ============================================================================
# LAYER 3 — Distillation-specific
# ============================================================================


def metric_grounding_delta(
    student_phase4: dict,
    teacher_phase4_summary: Optional[dict],
) -> dict:
    """
    Grounding-preservation delta: student grounding rate minus teacher.
    Reference: Gudibande et al., ICLR 2024 (False Promise of Imitating LLMs).

    Working target: |delta| <= 3 percentage points. Larger negative deltas
    indicate the imitation-style failure mode where the student preserves
    surface form but loses factuality.
    """
    if not isinstance(student_phase4, dict) or "c1_hallucination" not in student_phase4:
        return {"skipped": "Layer 2 metrics unavailable; cannot compute delta"}
    if not teacher_phase4_summary:
        return {
            "skipped": (
                "teacher Phase 4 summary not provided; "
                "pass --teacher-phase4-summary to enable"
            )
        }

    s_clean = student_phase4["c1_hallucination"]["clean_pct"]
    t_clean = teacher_phase4_summary.get("c1_hallucination", {}).get("clean_pct")
    if t_clean is None:
        return {"error": "teacher c1_hallucination.clean_pct not found in summary"}

    delta = s_clean - t_clean
    if abs(delta) <= 3.0:
        interpretation = "OK: student preserved teacher grounding (within 3pp)"
    elif delta > 3.0:
        interpretation = (
            "Unusual: student exceeds teacher grounding (within 3pp tolerance "
            "this is OK; outside, may indicate evaluation artifact)"
        )
    else:
        interpretation = (
            "WARNING: student grounding more than 3pp below teacher; "
            "Gudibande failure mode (style mimicry without factuality)"
        )

    return {
        "student_clean_pct": s_clean,
        "teacher_clean_pct": t_clean,
        "delta_pct": delta,
        "interpretation": interpretation,
    }


def _count_sentences(text: str) -> int:
    """
    Sentence count that does not break on decimals.
    A sentence terminator is . ! or ? followed by whitespace or end-of-string.
    This treats '0.7m' and '1.1 seconds' as part of one sentence rather than
    splitting on every period.
    """
    import re
    if not text.strip():
        return 0
    # Match . ! or ? followed by whitespace OR end-of-string
    sentences = re.split(r'[.!?](?:\s+|$)', text.strip())
    # Filter out empty fragments
    sentences = [s for s in sentences if s.strip()]
    # If the text didn't end in punctuation the last fragment is a sentence too
    return len(sentences) if sentences else 1


def metric_format_compliance(predictions: list[dict]) -> dict:
    """
    Format compliance: sentence count in expected range and absence of
    forbidden hedging vocabulary. The thesis's anti-hallucination framing
    forbids hedging language ('possibly', 'maybe', etc.) in safety
    explanations.

    Sentence counting uses a decimal-aware regex (see _count_sentences).
    """
    forbidden_hedges = [
        "possibly", "perhaps", "maybe", "could be", "might be",
        "appears to", "seems to", "may have", "likely",
    ]

    sent_counts = []
    hedging_count = 0
    word_counts = []

    for p in predictions:
        text = p["student_completion"]
        sent_counts.append(_count_sentences(text))
        word_counts.append(len(text.split()))

        low = text.lower()
        if any(f in low for f in forbidden_hedges):
            hedging_count += 1

    n = len(predictions)
    in_range = sum(1 for c in sent_counts if 1 <= c <= 4)

    return {
        "sentence_count_in_range_pct": 100.0 * in_range / n,
        "sentence_count_mean": statistics.mean(sent_counts) if sent_counts else 0,
        "sentence_count_median": statistics.median(sent_counts) if sent_counts else 0,
        "word_count_mean": statistics.mean(word_counts) if word_counts else 0,
        "hedging_present_pct": 100.0 * hedging_count / n,
    }


def metric_latency(predictions: list[dict]) -> dict:
    """
    Inference latency from per-window timestamps recorded during generation
    (on Colab GPU). Reports median, mean, p95, p99.
    """
    latencies = [p.get("latency_ms") for p in predictions]
    latencies = [x for x in latencies if isinstance(x, (int, float))]
    if not latencies:
        return {"skipped": "no latency data in predictions"}

    sorted_lat = sorted(latencies)
    n = len(latencies)
    return {
        "median_ms": statistics.median(latencies),
        "mean_ms": statistics.mean(latencies),
        "p95_ms": sorted_lat[min(n - 1, int(0.95 * n))],
        "p99_ms": sorted_lat[min(n - 1, int(0.99 * n))],
        "n_samples": n,
        "note": (
            "Latencies measured on Colab GPU during prediction generation. "
            "Local CPU inference will be substantially slower; quantized "
            "GGUF inference on CPU should be reported separately."
        ),
    }


# ============================================================================
# MAIN
# ============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate student predictions against teacher targets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--predictions", required=True, type=Path,
        help="Path to student_predictions.jsonl from Colab",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path,
        help="Directory to write evaluation outputs",
    )
    parser.add_argument(
        "--annotation-script", type=Path, default=None,
        help="Path to 10_automated_annotation.py (enables Layer 2)",
    )
    parser.add_argument(
        "--teacher-phase4-summary", type=Path, default=None,
        help="Path to teacher's Phase 4 summary JSON (enables grounding delta)",
    )
    parser.add_argument(
        "--annotations-output", type=Path, default=None,
        help=(
            "Where to save the per-window student annotations from the "
            "Phase 4 reuse step. Defaults to <output-dir>/student_annotations.jsonl "
            "if not specified."
        ),
    )
    parser.add_argument(
        "--skip-layer-1", action="store_true",
        help="Skip Layer 1 metrics (BERTScore, ROUGE, BLEU)",
    )
    args = parser.parse_args()

    print(f"Loading predictions from {args.predictions}...")
    predictions = read_jsonl(args.predictions)
    print(f"  {len(predictions)} predictions loaded")

    if not predictions:
        sys.exit("ERROR: no predictions in input file")

    # Validate the predictions have the expected fields
    required_fields = {"prompt", "teacher_completion", "student_completion"}
    missing_fields = required_fields - set(predictions[0].keys())
    if missing_fields:
        sys.exit(f"ERROR: predictions missing required fields: {missing_fields}")

    teacher_phase4_summary = None
    if args.teacher_phase4_summary and args.teacher_phase4_summary.exists():
        teacher_phase4_summary = json.loads(
            args.teacher_phase4_summary.read_text()
        )
        if "stats" in teacher_phase4_summary:
            teacher_phase4_summary = teacher_phase4_summary["stats"]

    summary = {
        "n_predictions": len(predictions),
        "predictions_file": str(args.predictions),
    }

    # ====== LAYER 1 ======
    if not args.skip_layer_1:
        print("\n=== Layer 1: Surface and semantic similarity to teacher ===")
        bertscore = metric_bertscore(predictions)
        print(f"  BERTScore: {json.dumps(bertscore, indent=2)}")
        rouge_l = metric_rouge_l(predictions)
        print(f"  ROUGE-L:   {json.dumps(rouge_l, indent=2)}")
        bleu = metric_bleu_4(predictions)
        print(f"  BLEU-4:    {json.dumps(bleu, indent=2)}")
        meteor = metric_meteor(predictions)
        print(f"  METEOR:    {json.dumps(meteor, indent=2)}")
        summary["layer_1_similarity"] = {
            "bertscore": bertscore,
            "rouge_l": rouge_l,
            "bleu_4": bleu,
            "meteor": meteor,
        }

    # ====== LAYER 2 ======
    print("\n=== Layer 2: Phase 4 framework reuse ===")
    # Default annotations path lives next to the predictions file
    persist_path = args.annotations_output or (
        args.output_dir / "student_annotations.jsonl"
    )
    phase4 = metric_phase4_reuse(
        predictions, args.annotation_script,
        persist_annotations_to=persist_path,
    )
    print(json.dumps(phase4, indent=2))
    summary["layer_2_phase4_framework"] = phase4
    summary["student_annotations_path"] = str(persist_path)

    cross_model = metric_cross_model_agreement(predictions)
    print(f"\nCross-model agreement (student vs teacher):")
    print(json.dumps(cross_model, indent=2))
    summary["layer_2_cross_model_agreement"] = cross_model

    # ====== LAYER 3 ======
    print("\n=== Layer 3: Distillation-specific ===")
    grounding_delta = metric_grounding_delta(phase4, teacher_phase4_summary)
    print(f"Grounding delta: {json.dumps(grounding_delta, indent=2)}")
    format_compliance = metric_format_compliance(predictions)
    print(f"Format compliance: {json.dumps(format_compliance, indent=2)}")
    latency = metric_latency(predictions)
    print(f"Latency: {json.dumps(latency, indent=2)}")
    summary["layer_3_distillation"] = {
        "grounding_delta": grounding_delta,
        "format_compliance": format_compliance,
        "latency": latency,
    }

    # Write summary
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'=' * 60}")
    print(f"Summary written to {out_path}")
    print(f"{'=' * 60}")

    # Quick headline summary for the user
    print("\nHEADLINE NUMBERS (for thesis Section 5.4):")
    if "layer_1_similarity" in summary:
        bs = summary["layer_1_similarity"].get("bertscore", {})
        if isinstance(bs, dict):
            raw = bs.get("raw", {})
            rescaled = bs.get("rescaled", {})
            if "f1_mean" in raw:
                print(f"  BERTScore F1 (raw):            {raw['f1_mean']:.4f}")
            if "f1_mean" in rescaled:
                print(f"  BERTScore F1 (rescaled):       {rescaled['f1_mean']:.4f}")
        meteor = summary["layer_1_similarity"].get("meteor", {})
        if "mean" in meteor:
            print(f"  METEOR mean:                   {meteor['mean']:.4f}")
    cm = summary["layer_2_cross_model_agreement"]
    if "cosine_mean" in cm:
        print(f"  Cross-model cosine (vs teach): {cm['cosine_mean']:.4f}")
    p4 = summary["layer_2_phase4_framework"]
    if isinstance(p4, dict) and "c7_overall_quality" in p4:
        c7m = p4["c7_overall_quality"].get("mean")
        c7p = p4["c7_overall_quality"].get("score_4_or_5_pct")
        if c7m is not None:
            print(f"  Student C7 mean (1-5):         {c7m:.2f}")
        if c7p is not None:
            ci = p4["c7_overall_quality"].get("score_4_or_5_wilson_ci", {})
            if ci:
                print(f"  Student C7 >= 4:               {c7p:.2f}% "
                      f"(95% CI [{ci['lower']:.2f}%, {ci['upper']:.2f}%])")
            else:
                print(f"  Student C7 >= 4:               {c7p:.1f}%")
        c1 = p4.get("c1_hallucination", {})
        if "clean_wilson_ci" in c1:
            ci = c1["clean_wilson_ci"]
            print(f"  Student C1 clean:              {c1['clean_pct']:.2f}% "
                  f"(95% CI [{ci['lower']:.2f}%, {ci['upper']:.2f}%])")
    gd = summary["layer_3_distillation"].get("grounding_delta", {})
    if "delta_pct" in gd:
        print(f"  Grounding delta vs teacher:    {gd['delta_pct']:+.2f} pp")
    lat = summary["layer_3_distillation"].get("latency", {})
    if "median_ms" in lat:
        print(f"  Latency median (Colab GPU):    {lat['median_ms']:.0f} ms")
        print(f"  Latency p95 (Colab GPU):       {lat['p95_ms']:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())