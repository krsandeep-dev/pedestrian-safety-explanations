"""
08_evaluate_teacher.py — Phase 4: Teacher Explanation Evaluation

Evaluates teacher-generated safety explanations against serialized input data.
Implements 7 automated metrics for RQ1 (teacher quality) and 3 metrics for
RQ2 (student-teacher fidelity, run after Phase 5).

Metrics (RQ1 — Teacher Quality):
  1. Motion Grounding     — Are claims supported by the serialized input?
  2. Semantic Consistency  — Do similar inputs produce similar explanations?
  3. Safety Relevance      — Are safety-critical features covered?
  4. Completeness          — Are all input fields mentioned?
  5. Temporal Coherence    — Do consecutive windows tell a consistent story?
  6. Cross-Model Agreement — Do different teachers agree? (needs multi-model data)
  7. Output Quality        — Length, connector diversity, format compliance

Metrics (RQ2 — Student Fidelity, requires student output):
  8. Semantic Similarity   — BERTScore, ROUGE-L, cosine similarity
  9. Grounding Preservation — Does student maintain teacher's grounding?

Prerequisites:
  pip install numpy --break-system-packages
  # Optional for embedding-based metrics:
  pip install sentence-transformers rouge-score bert-score --break-system-packages

Usage:
  # Evaluate teacher explanations for one clip
  python src/08_evaluate_teacher.py \
    --explanations data/output_batch/clip_02/features/teacher_explanations.jsonl

  # Compare two models (cross-model agreement)
  python src/08_evaluate_teacher.py \
    --explanations data/output_batch/clip_02/features/teacher_explanations.jsonl \
    --compare data/output_batch/clip_02/features/teacher_explanations_gpt4o.jsonl

  # Evaluate student against teacher (Phase 5, RQ2)
  python src/08_evaluate_teacher.py \
    --explanations data/output_batch/clip_02/features/teacher_explanations.jsonl \
    --student data/output_batch/clip_02/features/student_explanations.jsonl
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# Metric 1: Motion Grounding
# ============================================================================

def extract_claims(explanation: str) -> List[Dict[str, str]]:
    """Extract verifiable factual claims from an explanation."""
    claims = []

    # Speed claims: "at X m/s", "X m/s"
    for m in re.finditer(r'(\d+\.?\d*)\s*m/s', explanation):
        claims.append({"type": "speed", "value": m.group(1), "text": m.group(0)})

    # Distance claims: "Xm from", "X m from", "X meters"
    for m in re.finditer(r'(\d+\.?\d*)\s*m(?:\s+(?:from|away|distant))', explanation):
        claims.append({"type": "distance", "value": m.group(1), "text": m.group(0)})

    # Vehicle ID claims: V + digits
    for m in re.finditer(r'V(\d+)', explanation):
        claims.append({"type": "vehicle_id", "value": m.group(0), "text": m.group(0)})

    # Vehicle class claims
    for cls in ['car', 'truck', 'bus', 'motorcycle', 'bicycle']:
        if cls in explanation.lower():
            claims.append({"type": "vehicle_class", "value": cls, "text": cls})

    # Speed in km/h
    for m in re.finditer(r'(\d+)\s*km/h', explanation):
        claims.append({"type": "vehicle_speed", "value": m.group(1), "text": m.group(0)})

    # Closing rate
    for m in re.finditer(r'(\d+\.?\d*)\s*m/s\s*clos', explanation):
        claims.append({"type": "closing_rate", "value": m.group(1), "text": m.group(0)})

    # Zone claims
    for zone in ['crosswalk', 'sidewalk', 'roadway']:
        if zone in explanation.lower():
            claims.append({"type": "zone", "value": zone, "text": zone})

    # Direction claims
    for direction in ['receding', 'approaching', 'passing']:
        if direction in explanation.lower():
            claims.append({"type": "direction", "value": direction, "text": direction})

    # Social context
    if 'alone' in explanation.lower():
        claims.append({"type": "social", "value": "alone", "text": "alone"})
    if 'with others' in explanation.lower() or 'with companions' in explanation.lower() or 'group' in explanation.lower():
        claims.append({"type": "social", "value": "with_others", "text": "with others"})

    # TTA claims
    for m in re.finditer(r'approximately\s+(\d+\.?\d*)\s+seconds', explanation):
        claims.append({"type": "tta", "value": m.group(1), "text": m.group(0)})

    # Torso angle
    for m in re.finditer(r'(\d+)°', explanation):
        claims.append({"type": "torso_angle", "value": m.group(1), "text": m.group(0)})

    # Duration from prior
    for m in re.finditer(r'for\s+(\d+\.?\d*)\s+seconds?', explanation):
        claims.append({"type": "prior_duration", "value": m.group(1), "text": m.group(0)})

    return claims


def verify_claim(claim: Dict, input_text: str) -> bool:
    """Check if a claim is grounded in the serialized input."""
    val = claim["value"]
    ctype = claim["type"]
    inp = input_text.lower()

    if ctype == "speed":
        return val in input_text  # exact numeric match
    elif ctype == "distance":
        return val in input_text
    elif ctype == "vehicle_id":
        return val in input_text
    elif ctype == "vehicle_class":
        return f"({val})" in inp or val in inp
    elif ctype == "vehicle_speed":
        return f"{val} km/h" in input_text
    elif ctype == "closing_rate":
        return f"{val} m/s closing" in input_text
    elif ctype == "zone":
        return val in inp
    elif ctype == "direction":
        return f"[{val.upper()}" in input_text
    elif ctype == "social":
        if val == "alone":
            return "[ALONE]" in input_text
        else:
            return "[WITH_OTHERS]" in input_text
    elif ctype == "tta":
        # TTA is computed, not directly in input. Verify the math.
        dist_m = re.search(r'(\d+\.?\d*)m\s*\[', input_text)
        rate_m = re.search(r'(\d+\.?\d*)\s*m/s\s*closing', input_text)
        if dist_m and rate_m:
            expected = float(dist_m.group(1)) / float(rate_m.group(1))
            actual = float(val)
            return abs(expected - actual) < 1.0  # within 1 second tolerance
        return True  # can't verify, give benefit of doubt
    elif ctype == "torso_angle":
        return f"{val}°" in input_text or f"({val}°)" in input_text
    elif ctype == "prior_duration":
        return f"for {val}s" in input_text or f"for {val} s" in input_text
    else:
        return val in input_text


def evaluate_grounding(records: List[Dict]) -> Dict:
    """Metric 1: Motion Grounding — grounding_rate and hallucination_rate."""
    total_claims = 0
    supported_claims = 0
    unsupported_details = []

    for r in records:
        claims = extract_claims(r["teacher_explanation"])
        for claim in claims:
            total_claims += 1
            if verify_claim(claim, r["input_text"]):
                supported_claims += 1
            else:
                unsupported_details.append({
                    "track_id": r["track_id"],
                    "window_id": r["window_id"],
                    "claim": claim["text"],
                    "type": claim["type"],
                    "value": claim["value"],
                })

    grounding_rate = supported_claims / total_claims if total_claims > 0 else 0
    hallucination_rate = 1 - grounding_rate

    return {
        "total_claims": total_claims,
        "supported_claims": supported_claims,
        "unsupported_claims": total_claims - supported_claims,
        "grounding_rate": grounding_rate,
        "hallucination_rate": hallucination_rate,
        "unsupported_details": unsupported_details[:20],  # top 20 for review
    }


# ============================================================================
# Metric 2: Semantic Consistency
# ============================================================================

def find_stable_pairs(records: List[Dict]) -> List[Tuple[Dict, Dict]]:
    """Find consecutive window pairs from the same track with similar input."""
    by_track = defaultdict(list)
    for r in records:
        by_track[r["track_id"]].append(r)

    pairs = []
    for track_id, windows in by_track.items():
        windows.sort(key=lambda w: w["t_start"])
        for i in range(len(windows) - 1):
            w1, w2 = windows[i], windows[i + 1]
            # "Stable" = same zone, same speed label, same vehicle state
            inp1, inp2 = w1["input_text"], w2["input_text"]
            # Check same zone
            zone1 = re.search(r'on (\S+)', inp1.lower())
            zone2 = re.search(r'on (\S+)', inp2.lower())
            if zone1 and zone2 and zone1.group(1) == zone2.group(1):
                # Check same speed label
                speed1 = re.search(r'(WALKING|STANDING|RUNNING)', inp1)
                speed2 = re.search(r'(WALKING|STANDING|RUNNING)', inp2)
                if speed1 and speed2 and speed1.group(1) == speed2.group(1):
                    pairs.append((w1, w2))
    return pairs


def evaluate_consistency(records: List[Dict], embedder=None) -> Dict:
    """Metric 2: Semantic Consistency of stable pairs."""
    pairs = find_stable_pairs(records)

    if not pairs:
        return {"stable_pairs_found": 0, "consistency_score": None, "message": "No stable pairs found"}

    if embedder is None:
        # Fallback: word overlap (Jaccard similarity)
        similarities = []
        for w1, w2 in pairs:
            words1 = set(w1["teacher_explanation"].lower().split())
            words2 = set(w2["teacher_explanation"].lower().split())
            jaccard = len(words1 & words2) / len(words1 | words2) if words1 | words2 else 0
            similarities.append(jaccard)
        method = "jaccard"
    else:
        # Embedding cosine similarity
        texts1 = [w1["teacher_explanation"] for w1, _ in pairs]
        texts2 = [w2["teacher_explanation"] for _, w2 in pairs]
        emb1 = embedder.encode(texts1, show_progress_bar=False)
        emb2 = embedder.encode(texts2, show_progress_bar=False)
        similarities = [
            float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
            for e1, e2 in zip(emb1, emb2)
        ]
        method = "cosine"

    consistency_score = float(np.mean(similarities))
    instability_count = sum(1 for s in similarities if s < 0.7)

    return {
        "stable_pairs_found": len(pairs),
        "consistency_score": round(consistency_score, 3),
        "instability_count": instability_count,
        "instability_rate": round(instability_count / len(pairs), 3) if pairs else 0,
        "similarity_stats": {
            "min": round(float(np.min(similarities)), 3),
            "p25": round(float(np.percentile(similarities, 25)), 3),
            "median": round(float(np.median(similarities)), 3),
            "p75": round(float(np.percentile(similarities, 75)), 3),
            "max": round(float(np.max(similarities)), 3),
        },
        "method": method,
    }


# ============================================================================
# Metric 3: Safety Relevance
# ============================================================================

def extract_safety_features(input_text: str) -> Dict[str, bool]:
    """Identify which safety-critical features are present in the input."""
    features = {}

    # Vehicle approaching (most critical)
    features["approaching_vehicle"] = "[APPROACHING" in input_text
    # Close vehicle
    features["close_vehicle"] = any(x in input_text for x in ["[VERY_CLOSE]", "[CLOSE]", "[ADJACENT]"])
    # On crosswalk
    features["on_crosswalk"] = "[ON_CROSSWALK]" in input_text
    # Speed change
    features["accelerating"] = "ACCELERATING" in input_text
    features["decelerating"] = "DECELERATING" in input_text
    # Zone change
    features["zone_change"] = "entering" in input_text.lower()
    # Closing rate
    features["has_closing_rate"] = "m/s closing" in input_text
    # Social context
    features["with_others"] = "[WITH_OTHERS]" in input_text

    return {k: v for k, v in features.items() if v}  # only present features


def check_safety_mention(feature: str, explanation: str) -> bool:
    """Check if a safety feature is mentioned in the explanation."""
    exp = explanation.lower()
    checks = {
        "approaching_vehicle": "approach" in exp or "closing" in exp,
        "close_vehicle": any(x in exp for x in ["close", "near", "proxim", "adjacent"]),
        "on_crosswalk": "crosswalk" in exp or "crossing" in exp,
        "accelerating": "accelerat" in exp or "increas" in exp or "faster" in exp,
        "decelerating": "decelerat" in exp or "slow" in exp or "decreas" in exp,
        "zone_change": any(x in exp for x in ["enter", "step", "transit", "moved onto", "moved into"]),
        "has_closing_rate": "closing" in exp or "m/s" in exp or "seconds" in exp,
        "with_others": any(x in exp for x in ["others", "group", "companion", "together"]),
    }
    return checks.get(feature, False)


def evaluate_safety_relevance(records: List[Dict]) -> Dict:
    """Metric 3: Safety Relevance — coverage of safety-critical features."""
    total_features = 0
    mentioned_features = 0
    per_feature_stats = Counter()
    per_feature_mentioned = Counter()
    uncovered_cases = []

    for r in records:
        features = extract_safety_features(r["input_text"])
        for feat_name in features:
            total_features += 1
            per_feature_stats[feat_name] += 1
            if check_safety_mention(feat_name, r["teacher_explanation"]):
                mentioned_features += 1
                per_feature_mentioned[feat_name] += 1
            else:
                uncovered_cases.append({
                    "track_id": r["track_id"],
                    "window_id": r["window_id"],
                    "missing_feature": feat_name,
                })

    coverage = mentioned_features / total_features if total_features > 0 else 0

    per_feature_coverage = {}
    for feat in per_feature_stats:
        total = per_feature_stats[feat]
        mentioned = per_feature_mentioned.get(feat, 0)
        per_feature_coverage[feat] = {
            "total": total,
            "mentioned": mentioned,
            "coverage": round(mentioned / total, 3) if total > 0 else 0,
        }

    return {
        "total_safety_features": total_features,
        "mentioned_safety_features": mentioned_features,
        "safety_coverage": round(coverage, 3),
        "per_feature": per_feature_coverage,
        "uncovered_cases": uncovered_cases[:15],
    }


# ============================================================================
# Metric 4: Completeness
# ============================================================================

def evaluate_completeness(records: List[Dict]) -> Dict:
    """Metric 4: Field coverage — does the explanation cover all input fields?"""
    field_checks = {
        "speed": lambda inp, exp: bool(re.search(r'\d+\.?\d*\s*m/s', exp)),
        "zone": lambda inp, exp: any(z in exp.lower() for z in ['crosswalk', 'sidewalk', 'roadway']),
        "vehicle": lambda inp, exp: (
            'none within' in inp.lower() and ('no vehicle' in exp.lower() or 'none' in exp.lower() or 'no.*within' in exp.lower())
        ) or (
            'none within' not in inp.lower() and re.search(r'V\d+', exp)
        ),
        "social": lambda inp, exp: 'alone' in exp.lower() or 'others' in exp.lower() or 'group' in exp.lower(),
        "prior": lambda inp, exp: any(x in exp.lower() for x in ['after', 'following', 'having', 'prior', 'start', 'beginning', 'continued', 'remained']),
        "posture": lambda inp, exp: any(x in exp.lower() for x in ['torso', 'lean', 'upright', 'posture']),
    }

    per_field = {f: {"covered": 0, "total": 0} for f in field_checks}
    per_window_coverage = []

    for r in records:
        window_covered = 0
        window_total = len(field_checks)
        for field, check_fn in field_checks.items():
            per_field[field]["total"] += 1
            if check_fn(r["input_text"], r["teacher_explanation"]):
                per_field[field]["covered"] += 1
                window_covered += 1
        per_window_coverage.append(window_covered / window_total)

    field_summary = {}
    for f, counts in per_field.items():
        field_summary[f] = {
            "covered": counts["covered"],
            "total": counts["total"],
            "coverage": round(counts["covered"] / counts["total"], 3) if counts["total"] > 0 else 0,
        }

    return {
        "mean_field_coverage": round(float(np.mean(per_window_coverage)), 3),
        "per_field": field_summary,
        "windows_with_full_coverage": sum(1 for c in per_window_coverage if c >= 1.0),
        "windows_below_80pct": sum(1 for c in per_window_coverage if c < 0.8),
    }


# ============================================================================
# Metric 5: Temporal Coherence
# ============================================================================

VEHICLE_TOKENS = ("car", "truck", "bus", "motorcycle", "bicycle", "vehicle")

def _pedestrian_stop_claimed(explanation: str) -> bool:
    """True only if the explanation states the PEDESTRIAN stopped / is stationary.
    A stationary *vehicle* (e.g. "car V511 is stationary at 0 km/h") is excluded:
    vehicle speed is given in km/h with a V-id or class noun, the pedestrian's in m/s.
    Only the tokens the original check used ("stopped","stationary") are matched, so
    this removes vehicle-attributed false positives without adding any new match."""
    for sentence in re.split(r'(?<=[.!?])\s+', explanation.lower()):
        if "stopped" in sentence or "stationary" in sentence:
            refers_to_vehicle = (
                "km/h" in sentence
                or re.search(r'\bv\d+\b', sentence) is not None
                or any(tok in sentence for tok in VEHICLE_TOKENS)
            )
            if not refers_to_vehicle:
                return True
    return False

def evaluate_temporal_coherence(records: List[Dict]) -> Dict:
    """Metric 5: Contradiction detection across consecutive windows."""
    by_track = defaultdict(list)
    for r in records:
        by_track[r["track_id"]].append(r)

    contradictions = []
    total_consecutive_pairs = 0

    for track_id, windows in by_track.items():
        windows.sort(key=lambda w: w["t_start"])
        for i in range(len(windows) - 1):
            w1, w2 = windows[i], windows[i + 1]
            total_consecutive_pairs += 1
            exp1 = w1["teacher_explanation"].lower()
            exp2 = w2["teacher_explanation"].lower()

            # Check for motion contradictions
            # w1 says "stopped" but w2 says "continued walking without stopping"
            if "stationary" in exp1 or "stopped" in exp1 or "standing" in exp1:
                if "continued walking" in exp2 or "maintained" in exp2:
                    # This is OK — it's a transition, not a contradiction
                    pass
            if "no stops" in exp1 and _pedestrian_stop_claimed(exp2):
                # Check if input actually shows a speed change
                if "STANDING" not in w2["input_text"] and "0.0 m/s" not in w2["input_text"]:
                    contradictions.append({
                        "track_id": track_id,
                        "w1": w1["window_id"],
                        "w2": w2["window_id"],
                        "type": "motion_contradiction",
                        "detail": f"W1 says 'no stops' but W2 says 'stopped' without input support",
                    })

            # Check direction contradictions
            if "receding" in exp1 and "approaching" in exp2:
                # Check if vehicle actually changed
                v1_match = re.search(r'V(\d+)', exp1)
                v2_match = re.search(r'V(\d+)', exp2)
                if v1_match and v2_match and v1_match.group(1) == v2_match.group(1):
                    # Same vehicle changed direction — verify in input
                    if "[RECEDING]" in w1["input_text"] and "[APPROACHING" in w2["input_text"]:
                        pass  # legitimate change
                    elif "[RECEDING]" in w1["input_text"] and "[RECEDING]" in w2["input_text"]:
                        contradictions.append({
                            "track_id": track_id,
                            "w1": w1["window_id"],
                            "w2": w2["window_id"],
                            "type": "direction_contradiction",
                            "detail": f"Same vehicle {v1_match.group(0)} described as receding then approaching, but input says receding in both",
                        })

    return {
        "consecutive_pairs_checked": total_consecutive_pairs,
        "contradictions_found": len(contradictions),
        "contradiction_rate": round(len(contradictions) / total_consecutive_pairs, 4) if total_consecutive_pairs > 0 else 0,
        "contradictions": contradictions[:15],
    }


# ============================================================================
# Metric 6: Cross-Model Agreement
# ============================================================================

def evaluate_cross_model(records1: List[Dict], records2: List[Dict],
                         model1_name: str, model2_name: str,
                         embedder=None) -> Dict:
    """Metric 6: Compare explanations from two different teacher models."""
    # Align by track_id + window_id
    map2 = {f"{r['track_id']}_{r['window_id']}": r for r in records2}

    paired = []
    for r1 in records1:
        key = f"{r1['track_id']}_{r1['window_id']}"
        if key in map2:
            paired.append((r1, map2[key]))

    if not paired:
        return {"error": "No matching windows found between models"}

    if embedder is None:
        # Jaccard fallback
        similarities = []
        for r1, r2 in paired:
            w1 = set(r1["teacher_explanation"].lower().split())
            w2 = set(r2["teacher_explanation"].lower().split())
            similarities.append(len(w1 & w2) / len(w1 | w2) if w1 | w2 else 0)
        method = "jaccard"
    else:
        texts1 = [r1["teacher_explanation"] for r1, _ in paired]
        texts2 = [r2["teacher_explanation"] for _, r2 in paired]
        emb1 = embedder.encode(texts1, show_progress_bar=False)
        emb2 = embedder.encode(texts2, show_progress_bar=False)
        similarities = [
            float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
            for e1, e2 in zip(emb1, emb2)
        ]
        method = "cosine"

    inter_model_agreement = float(np.mean(similarities))
    divergence_cases = [
        {
            "track_id": paired[i][0]["track_id"],
            "window_id": paired[i][0]["window_id"],
            "similarity": round(similarities[i], 3),
            f"{model1_name}": paired[i][0]["teacher_explanation"][:100],
            f"{model2_name}": paired[i][1]["teacher_explanation"][:100],
        }
        for i in range(len(similarities)) if similarities[i] < 0.5
    ]

    return {
        "paired_windows": len(paired),
        "inter_model_agreement": round(inter_model_agreement, 3),
        f"{model1_name}_vs_{model2_name}": {
            "min": round(float(np.min(similarities)), 3),
            "median": round(float(np.median(similarities)), 3),
            "max": round(float(np.max(similarities)), 3),
        },
        "divergence_cases": divergence_cases[:10],
        "method": method,
    }


# ============================================================================
# Metric 7: Output Quality
# ============================================================================

def evaluate_output_quality(records: List[Dict]) -> Dict:
    """Metric 7: Format compliance, length, connector diversity."""
    word_counts = []
    sentence_counts = []
    connector_usage = Counter()
    connectors = ['therefore', 'because', 'despite', 'meaning']
    hallucination_words = ['may', 'might', 'could', 'possibly', 'appears to',
                           'seems', 'likely', 'probably', 'safe', 'dangerous',
                           'risky', 'risk level']
    hallucination_hits = []

    for r in records:
        exp = r["teacher_explanation"]
        words = exp.split()
        word_counts.append(len(words))

        # Count sentences (split on period followed by space or end)
        sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', exp) if len(s.strip()) > 10]
        sentence_counts.append(len(sents))

        # Count connectors
        for c in connectors:
            if c in exp.lower():
                connector_usage[c] += 1

        # Check for forbidden words
        for h in hallucination_words:
            if h in exp.lower():
                hallucination_hits.append({
                    "track_id": r["track_id"],
                    "window_id": r["window_id"],
                    "word": h,
                })

    wc = np.array(word_counts)
    sc = np.array(sentence_counts)

    return {
        "word_count": {
            "min": int(np.min(wc)), "avg": int(np.mean(wc)),
            "median": int(np.median(wc)), "max": int(np.max(wc)),
        },
        "sentence_count": {
            "target": "2-3",
            "within_target": int(np.sum((sc >= 2) & (sc <= 3))),
            "total": len(sc),
            "compliance_rate": round(float(np.mean((sc >= 2) & (sc <= 3))), 3),
        },
        "connector_diversity": {
            "types_used": sum(1 for v in connector_usage.values() if v > 0),
            "distribution": dict(connector_usage),
        },
        "hallucination_word_violations": len(hallucination_hits),
        "hallucination_details": hallucination_hits[:10],
    }


# ============================================================================
# Metric 8 & 9: Student Fidelity (RQ2 — Phase 5)
# ============================================================================

def evaluate_student_fidelity(teacher_records: List[Dict],
                              student_records: List[Dict],
                              embedder=None) -> Dict:
    """Metrics 8-9: BERTScore, ROUGE-L, cosine similarity, grounding preservation."""
    # Align by key
    student_map = {f"{r['track_id']}_{r['window_id']}": r for r in student_records}
    paired = []
    for t in teacher_records:
        key = f"{t['track_id']}_{t['window_id']}"
        if key in student_map:
            paired.append((t, student_map[key]))

    if not paired:
        return {"error": "No matching windows between teacher and student"}

    results = {"paired_windows": len(paired)}

    # --- ROUGE-L ---
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        rouge_scores = []
        for t, s in paired:
            score = scorer.score(t["teacher_explanation"], s["teacher_explanation"])
            rouge_scores.append(score['rougeL'].fmeasure)
        results["rouge_l"] = {
            "mean": round(float(np.mean(rouge_scores)), 3),
            "median": round(float(np.median(rouge_scores)), 3),
            "min": round(float(np.min(rouge_scores)), 3),
        }
    except ImportError:
        results["rouge_l"] = {"error": "pip install rouge-score"}

    # --- BERTScore ---
    try:
        from bert_score import score as bert_score
        refs = [t["teacher_explanation"] for t, _ in paired]
        hyps = [s["teacher_explanation"] for _, s in paired]
        P, R, F1 = bert_score(hyps, refs, lang="en", verbose=False)
        results["bert_score"] = {
            "precision": round(float(P.mean()), 3),
            "recall": round(float(R.mean()), 3),
            "f1": round(float(F1.mean()), 3),
        }
    except ImportError:
        results["bert_score"] = {"error": "pip install bert-score"}

    # --- Cosine similarity ---
    if embedder:
        teacher_texts = [t["teacher_explanation"] for t, _ in paired]
        student_texts = [s["teacher_explanation"] for _, s in paired]
        t_emb = embedder.encode(teacher_texts, show_progress_bar=False)
        s_emb = embedder.encode(student_texts, show_progress_bar=False)
        cosines = [
            float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
            for e1, e2 in zip(t_emb, s_emb)
        ]
        results["cosine_similarity"] = {
            "mean": round(float(np.mean(cosines)), 3),
            "median": round(float(np.median(cosines)), 3),
            "min": round(float(np.min(cosines)), 3),
        }

    # --- Grounding Preservation ---
    teacher_grounding = evaluate_grounding([t for t, _ in paired])
    student_grounding = evaluate_grounding([s for _, s in paired])
    results["grounding_preservation"] = {
        "teacher_grounding_rate": teacher_grounding["grounding_rate"],
        "student_grounding_rate": student_grounding["grounding_rate"],
        "distillation_hallucination_delta": round(
            student_grounding["hallucination_rate"] - teacher_grounding["hallucination_rate"], 4
        ),
    }

    return results


# ============================================================================
# Report generation
# ============================================================================

def print_report(metrics: Dict, title: str = "Phase 4 Evaluation"):
    """Print a formatted evaluation report."""
    print(f"\n{'=' * 75}")
    print(f"  {title}")
    print(f"{'=' * 75}")

    # Metric 1: Grounding
    g = metrics.get("grounding", {})
    print(f"\n--- 1. Motion Grounding ---")
    print(f"  Total claims extracted: {g.get('total_claims', 0)}")
    print(f"  Supported claims:       {g.get('supported_claims', 0)}")
    print(f"  Grounding rate:         {g.get('grounding_rate', 0):.1%}")
    print(f"  Hallucination rate:     {g.get('hallucination_rate', 0):.1%}")
    if g.get("unsupported_details"):
        print(f"  Sample unsupported claims:")
        for d in g["unsupported_details"][:5]:
            print(f"    {d['track_id']} {d['window_id']}: {d['type']}={d['value']} ({d['claim']})")

    # Metric 2: Consistency
    c = metrics.get("consistency", {})
    print(f"\n--- 2. Semantic Consistency ---")
    print(f"  Stable pairs found:     {c.get('stable_pairs_found', 0)}")
    print(f"  Consistency score:      {c.get('consistency_score', 'N/A')}")
    print(f"  Instability count:      {c.get('instability_count', 'N/A')} (similarity < 0.7)")
    print(f"  Method:                 {c.get('method', 'N/A')}")
    if c.get("similarity_stats"):
        s = c["similarity_stats"]
        print(f"  Distribution: min={s['min']} p25={s['p25']} med={s['median']} p75={s['p75']} max={s['max']}")

    # Metric 3: Safety Relevance
    sr = metrics.get("safety_relevance", {})
    print(f"\n--- 3. Safety Relevance ---")
    print(f"  Safety coverage:        {sr.get('safety_coverage', 0):.1%}")
    if sr.get("per_feature"):
        for feat, data in sorted(sr["per_feature"].items(), key=lambda x: x[1]["coverage"]):
            status = "✓" if data["coverage"] >= 0.9 else "⚠" if data["coverage"] >= 0.7 else "✗"
            print(f"    {status} {feat:25s} {data['mentioned']}/{data['total']} ({data['coverage']:.0%})")

    # Metric 4: Completeness
    comp = metrics.get("completeness", {})
    print(f"\n--- 4. Completeness ---")
    print(f"  Mean field coverage:    {comp.get('mean_field_coverage', 0):.1%}")
    print(f"  Full coverage windows:  {comp.get('windows_with_full_coverage', 0)}/{len(metrics.get('records', []))}")
    if comp.get("per_field"):
        for field, data in sorted(comp["per_field"].items(), key=lambda x: x[1]["coverage"]):
            status = "✓" if data["coverage"] >= 0.9 else "⚠" if data["coverage"] >= 0.7 else "✗"
            print(f"    {status} {field:15s} {data['covered']}/{data['total']} ({data['coverage']:.0%})")

    # Metric 5: Temporal Coherence
    tc = metrics.get("temporal_coherence", {})
    print(f"\n--- 5. Temporal Coherence ---")
    print(f"  Consecutive pairs:      {tc.get('consecutive_pairs_checked', 0)}")
    print(f"  Contradictions found:   {tc.get('contradictions_found', 0)}")
    print(f"  Contradiction rate:     {tc.get('contradiction_rate', 0):.2%}")
    if tc.get("contradictions"):
        for c in tc["contradictions"][:3]:
            print(f"    {c['track_id']} {c['w1']}→{c['w2']}: {c['type']} — {c['detail'][:80]}")

    # Metric 6: Cross-Model Agreement
    if "cross_model" in metrics:
        cm = metrics["cross_model"]
        print(f"\n--- 6. Cross-Model Agreement ---")
        print(f"  Paired windows:         {cm.get('paired_windows', 0)}")
        print(f"  Inter-model agreement:  {cm.get('inter_model_agreement', 'N/A')}")
        print(f"  Method:                 {cm.get('method', 'N/A')}")
        if cm.get("divergence_cases"):
            print(f"  Divergence cases ({len(cm['divergence_cases'])} found):")
            for d in cm["divergence_cases"][:3]:
                print(f"    {d['track_id']} {d['window_id']}: sim={d['similarity']}")

    # Metric 7: Output Quality
    oq = metrics.get("output_quality", {})
    print(f"\n--- 7. Output Quality ---")
    if oq.get("word_count"):
        wc = oq["word_count"]
        print(f"  Words per window:       min={wc['min']} avg={wc['avg']} med={wc['median']} max={wc['max']}")
    if oq.get("sentence_count"):
        sc = oq["sentence_count"]
        print(f"  Sentence compliance:    {sc['within_target']}/{sc['total']} within 2-3 ({sc['compliance_rate']:.0%})")
    if oq.get("connector_diversity"):
        cd = oq["connector_diversity"]
        print(f"  Connector types used:   {cd['types_used']}/4")
        print(f"  Distribution:           {cd['distribution']}")
    print(f"  Hallucination words:    {oq.get('hallucination_word_violations', 0)} violations")

    # Student fidelity (Phase 5)
    if "student_fidelity" in metrics:
        sf = metrics["student_fidelity"]
        print(f"\n--- 8-9. Student Fidelity (RQ2) ---")
        for key in ["rouge_l", "bert_score", "cosine_similarity"]:
            if key in sf and "error" not in sf[key]:
                print(f"  {key}: {sf[key]}")
        if "grounding_preservation" in sf:
            gp = sf["grounding_preservation"]
            print(f"  Teacher grounding:      {gp['teacher_grounding_rate']:.1%}")
            print(f"  Student grounding:      {gp['student_grounding_rate']:.1%}")
            print(f"  Hallucination delta:    {gp['distillation_hallucination_delta']:+.2%}")

    print(f"\n{'=' * 75}")


# ============================================================================
# Main
# ============================================================================

def load_records(path: str) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def parse_args():
    p = argparse.ArgumentParser(description="Phase 4: Evaluate teacher explanations")
    p.add_argument("--explanations", required=True, help="Path to teacher_explanations.jsonl")
    p.add_argument("--compare", default=None, help="Path to second model's explanations (cross-model)")
    p.add_argument("--student", default=None, help="Path to student explanations (Phase 5)")
    p.add_argument("--use-embeddings", action="store_true", help="Use sentence-transformers for similarity (slower, more accurate)")
    p.add_argument("--output", default=None, help="Save JSON report to file")
    return p.parse_args()


def main():
    args = parse_args()

    # Load records
    records = load_records(args.explanations)
    valid = [r for r in records if r.get("teacher_explanation") and len(r["teacher_explanation"]) > 10]
    print(f"Loaded {len(records)} records ({len(valid)} with valid explanations)")

    if len(valid) == 0:
        print("ERROR: No valid explanations found")
        return

    # Optional: load sentence-transformers
    embedder = None
    if args.use_embeddings:
        try:
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer("all-MiniLM-L6-v2")
            print("Using sentence-transformers for embedding-based metrics")
        except ImportError:
            print("WARNING: sentence-transformers not installed, falling back to Jaccard similarity")
            print("  Install with: pip install sentence-transformers --break-system-packages")

    # Run metrics
    metrics = {"records": valid}

    print("\nRunning Metric 1: Motion Grounding...")
    metrics["grounding"] = evaluate_grounding(valid)

    print("Running Metric 2: Semantic Consistency...")
    metrics["consistency"] = evaluate_consistency(valid, embedder)

    print("Running Metric 3: Safety Relevance...")
    metrics["safety_relevance"] = evaluate_safety_relevance(valid)

    print("Running Metric 4: Completeness...")
    metrics["completeness"] = evaluate_completeness(valid)

    print("Running Metric 5: Temporal Coherence...")
    metrics["temporal_coherence"] = evaluate_temporal_coherence(valid)

    print("Running Metric 7: Output Quality...")
    metrics["output_quality"] = evaluate_output_quality(valid)

    # Cross-model comparison
    if args.compare:
        records2 = load_records(args.compare)
        valid2 = [r for r in records2 if r.get("teacher_explanation") and len(r["teacher_explanation"]) > 10]
        model1 = valid[0].get("model", "model1")
        model2 = valid2[0].get("model", "model2")
        print(f"Running Metric 6: Cross-Model Agreement ({model1} vs {model2})...")
        metrics["cross_model"] = evaluate_cross_model(valid, valid2, model1, model2, embedder)

    # Student fidelity
    if args.student:
        student_records = load_records(args.student)
        valid_s = [r for r in student_records if r.get("teacher_explanation") and len(r["teacher_explanation"]) > 10]
        print("Running Metrics 8-9: Student Fidelity...")
        metrics["student_fidelity"] = evaluate_student_fidelity(valid, valid_s, embedder)

    # Print report
    clip_id = valid[0].get("video_id", "unknown")
    print_report(metrics, title=f"Phase 4 Teacher Evaluation — {clip_id} ({len(valid)} windows)")

    # Save JSON report
    if args.output:
        report = {k: v for k, v in metrics.items() if k != "records"}
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print(f"\nJSON report saved to: {args.output}")


if __name__ == "__main__":
    main()
