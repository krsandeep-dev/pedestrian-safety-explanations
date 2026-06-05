"""
10_automated_annotation.py — Automated window-level annotation for Phase 4.

Applies the 7 manual evaluation criteria automatically to every window.
This produces a defensible, reproducible quality assessment for the entire
dataset rather than relying on a 50-window manual sample.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


# ============================================================================
# C1: HALLUCINATION DETECTION
# ============================================================================

def extract_input_facts(input_text):
    """Extract verifiable facts from serialized input."""
    facts = {
        "speeds_ms": set(),       # m/s values
        "distances_m": set(),      # distance values in meters
        "speeds_kmh": set(),       # km/h values
        "vehicle_ids": set(),      # V<num>
        "vehicle_classes": set(),  # car, truck, bus, etc.
        "torso_angles": set(),     # degree values
        "durations": set(),        # prior duration "for Xs"
        "closing_rates": set(),    # closing rate
        "directions": set(),       # APPROACHING, RECEDING, PASSING
        "zones": set(),            # crosswalk, sidewalk, roadway
        "social": set(),           # ALONE, WITH_OTHERS
    }

    # Speeds in m/s (handle ranges like 1.0->1.4)
    for m in re.finditer(r'(\d+\.\d+|\d+)\s*m/s(?!\s*clos)', input_text):
        facts["speeds_ms"].add(m.group(1))
    for m in re.finditer(r'(\d+\.\d+)\s*[\u2192\u2013\->]\s*(\d+\.\d+)\s*m/s', input_text):
        facts["speeds_ms"].add(m.group(1))
        facts["speeds_ms"].add(m.group(2))

    # Closing rates
    for m in re.finditer(r'(\d+\.\d+|\d+)\s*m/s\s*clos', input_text):
        facts["closing_rates"].add(m.group(1))

    # km/h
    for m in re.finditer(r'(\d+)\s*km/h', input_text):
        facts["speeds_kmh"].add(m.group(1))

    # Distances (handle X.Xm and ranges)
    for m in re.finditer(r'(\d+\.\d+|\d+)m(?:[\s\]\,]|$)', input_text):
        facts["distances_m"].add(m.group(1))
    for m in re.finditer(r'(\d+\.\d+)\s*[\u2192\u2013\->]\s*(\d+\.\d+)m', input_text):
        facts["distances_m"].add(m.group(1))
        facts["distances_m"].add(m.group(2))

    # Vehicle IDs and classes
    for m in re.finditer(r'V(\d+)', input_text):
        facts["vehicle_ids"].add(f"V{m.group(1)}")
    for cls in ['car', 'truck', 'bus', 'motorcycle', 'bicycle']:
        if f"({cls})" in input_text.lower():
            facts["vehicle_classes"].add(cls)

    # Torso angles
    for m in re.finditer(r'\((\d+)\s*\u00b0\)', input_text):
        facts["torso_angles"].add(m.group(1))
    for m in re.finditer(r'(\d+)\s*\u00b0', input_text):
        facts["torso_angles"].add(m.group(1))

    # Durations (prior + time spans)
    for m in re.finditer(r'for\s+(\d+\.\d+|\d+)\s*s\b', input_text):
        facts["durations"].add(m.group(1))
    # Time span: "27.9-28.9s" -> duration = 1.0
    for m in re.finditer(r'(\d+\.\d+)\s*[\u2013\u2014\-]\s*(\d+\.\d+)\s*s', input_text):
        try:
            d = float(m.group(2)) - float(m.group(1))
            facts["durations"].add(f"{d:.1f}")
            facts["durations"].add(f"{d:.0f}")
        except ValueError:
            pass

    # Direction
    if "[APPROACHING" in input_text:
        facts["directions"].add("approaching")
    if "[RECEDING]" in input_text:
        facts["directions"].add("receding")
    if "[PASSING]" in input_text:
        facts["directions"].add("passing")

    # Zone
    text_lower = input_text.lower()
    if "crosswalk" in text_lower:
        facts["zones"].add("crosswalk")
    if "sidewalk" in text_lower:
        facts["zones"].add("sidewalk")
    if "roadway" in text_lower or "[ON_ROAD]" in input_text:
        facts["zones"].add("roadway")

    # Social
    if "[ALONE]" in input_text:
        facts["social"].add("alone")
    if "[WITH_OTHERS]" in input_text:
        facts["social"].add("with_others")

    return facts


def check_numeric_grounding(explanation, input_facts):
    """Check every numeric claim in explanation against input facts."""
    issues = []
    exp_lower = explanation.lower()

    # Build context windows for each numeric occurrence to identify computed values
    def is_computed_value(start_pos, text=explanation):
        """Check if this number is a derived/computed value (delta, drop, shift)."""
        ctx_before = text[max(0, start_pos - 60):start_pos].lower()
        ctx_after = text[start_pos:min(len(text), start_pos + 60)].lower()
        ctx = ctx_before + " " + ctx_after
        # Patterns indicating derivation
        patterns = [
            'speed drop', 'speed change', 'speed difference', 'shifted',
            'shifting', 'drifted', 'shift of', 'drop', 'reduction', 'increase by',
            'closer to', 'further from', 'farther from', 'lateral', 'change of',
            'gap', 'difference', 'delta', 'over a', 'within a',
        ]
        return any(p in ctx for p in patterns)

    # Check speeds in m/s
    for m in re.finditer(r'(\d+\.\d+|\d+)\s*m/s(?!\s*clos)', explanation):
        val = m.group(1)
        if val not in input_facts["speeds_ms"] and val not in input_facts["closing_rates"]:
            if not is_computed_value(m.start()):
                issues.append(f"speed '{val} m/s' not in input")

    # Check closing rates
    for m in re.finditer(r'(\d+\.\d+|\d+)\s*m/s\s*clos', explanation):
        val = m.group(1)
        if val not in input_facts["closing_rates"]:
            if not is_computed_value(m.start()):
                issues.append(f"closing rate '{val} m/s closing' not in input")

    # Check km/h
    for m in re.finditer(r'(\d+)\s*km/h', explanation):
        val = m.group(1)
        if val not in input_facts["speeds_kmh"]:
            issues.append(f"speed '{val} km/h' not in input")

    # Check distances
    for m in re.finditer(r'(\d+\.\d+|\d+)\s*m(?:[\s\]\,\.]|\s+(?:from|away))', explanation):
        val = m.group(1)
        if 'm/s' in explanation[m.start():m.start()+10]:
            continue
        if val not in input_facts["distances_m"]:
            try:
                num = float(val)
                close = any(abs(num - float(d)) < 0.15 for d in input_facts["distances_m"]
                           if re.match(r'^\d+\.?\d*$', d))
                if not close and not is_computed_value(m.start()):
                    issues.append(f"distance '{val}m' not in input")
            except ValueError:
                pass

    # Check vehicle IDs
    for m in re.finditer(r'V(\d+)', explanation):
        vid = f"V{m.group(1)}"
        if vid not in input_facts["vehicle_ids"]:
            issues.append(f"vehicle ID '{vid}' not in input (input has: {input_facts['vehicle_ids']})")

    # Check vehicle classes
    for cls in ['car', 'truck', 'bus', 'motorcycle', 'bicycle']:
        if re.search(r'\b' + cls + r'\b', exp_lower):
            if input_facts["vehicle_classes"] and cls not in input_facts["vehicle_classes"]:
                issues.append(f"vehicle class '{cls}' not in input (input has: {input_facts['vehicle_classes']})")

    # Check torso angles
    for m in re.finditer(r'(\d+)\s*\u00b0', explanation):
        val = m.group(1)
        if val not in input_facts["torso_angles"]:
            issues.append(f"torso angle '{val}\u00b0' not in input")

    return issues


def check_direction_match(explanation, input_facts):
    """Check vehicle direction matches input. Only flags when the SUBJECT is a vehicle."""
    issues = []
    exp_lower = explanation.lower()

    # Only check if input has any vehicle direction
    if not input_facts["directions"]:
        return issues

    # Look for vehicle-subject claims about direction
    # Pattern: <vehicle reference> ... is/was approaching/receding
    # Vehicle reference: V<num>, "car", "truck", "bus", "vehicle", "bicycle", "motorcycle"

    # Build a regex that finds a vehicle subject followed by direction language
    vehicle_pattern = r'(?:V\d+|car\s+\w*|truck\s+\w*|bus\s+\w*|vehicle\s+\w*|bicycle\s+\w*|motorcycle\s+\w*)'

    # Strip negation contexts first
    cleaned = exp_lower
    negation_patterns = [
        r'rather than approaching', r'not approaching', r'no\s+approaching',
        r'rather than receding', r'not receding', r'no\s+receding',
        r'rather than passing', r'not passing',
        r'no closing threat', r'no immediate', r'pose[s]?\s+no',
        r'no vehicles\s+\w+\s+approach',  # "no vehicles on an approaching trajectory"
    ]
    for pat in negation_patterns:
        cleaned = re.sub(pat, '', cleaned)

    # Look for vehicle-subject + direction claim
    # Approaching claim: "<vehicle> ... is/was/and approaching" or "<vehicle> ... closing at"
    veh_approaching = re.search(
        r'(V\d+|\bcar\b|\btruck\b|\bbus\b|\bbicycle\b|\bmotorcycle\b)\s+(?:is\s+|was\s+|and\s+)?(?:[\w\s]{0,40}\s+)?(?:approaching|closing\s+at)',
        cleaned
    )
    if veh_approaching:
        if 'approaching' not in input_facts["directions"]:
            issues.append(f"vehicle described as approaching but input direction is {input_facts['directions']}")

    # Receding claim
    veh_receding = re.search(
        r'(V\d+|\bcar\b|\btruck\b|\bbus\b|\bbicycle\b|\bmotorcycle\b)\s+(?:is\s+|was\s+|and\s+)?(?:[\w\s]{0,40}\s+)?receding',
        cleaned
    )
    if veh_receding:
        if 'receding' not in input_facts["directions"]:
            if 'approaching' in input_facts["directions"]:
                issues.append(f"vehicle described as receding but input says approaching")
            elif 'passing' in input_facts["directions"]:
                # "passing" mistakenly described as "receding" is technically a minor issue
                # Don't flag — they're close in safety meaning
                pass

    # Passing claim
    veh_passing = re.search(
        r'(V\d+|\bcar\b|\btruck\b|\bbus\b|\bbicycle\b|\bmotorcycle\b)\s+(?:is\s+|was\s+|and\s+)?(?:[\w\s]{0,40}\s+)?passing',
        cleaned
    )
    if veh_passing:
        if 'passing' not in input_facts["directions"]:
            if 'approaching' in input_facts["directions"]:
                issues.append(f"vehicle described as passing but input says approaching")

    return issues


# ============================================================================
# C5: PRIOR CONTEXT
# ============================================================================

def check_prior_context(explanation, input_text):
    """Does the explanation reference prior context?

    Three signals:
      (1) the explanation opens with a prior-referencing construction;
      (2) the explanation restates the prior-duration figure from the input;
      (3) when the input indicates a track-start / zero-prior state, the
          explanation acknowledges the absence of prior history (which is
          itself a correct treatment of prior context).
    """
    sentences = re.split(r'(?<=[.!?])\s+', explanation)
    if not sentences:
        return False
    first = sentences[0].lower()
    exp_lower = explanation.lower()

    # --- Signal 1: prior-referencing opener -------------------------------
    patterns = [
        r'^after\s', r'^following\s', r'^continuing\s', r'^building\s+on',
        r'^having\s+(been\s+)?', r'^at\s+(the\s+)?(start|beginning|track)',
        r'^starting\s+from', r'^the\s+pedestrian\s+has\s+(remained|been)',
        r'^from\s+the\s+prior', r'^despite\s', r'^throughout\s', r'^since\s',
        r'^over\s+the\s+(prior|previous|past|preceding)',
        r'^for\s+the\s+(prior|previous|past)', r'^persisting\s',
        r'^maintaining\s', r'^unchanged\s',
        r'^with\s+no\s+(prior|preceding|recorded)',
        r'^with\s+(only\s+)?(\d|a\s)',          # "With only a 0.0-second..." / "With 3 ..."
        r'^this\s+observation\s+marks', r'^this\s+(window|marks)',
        r'^this\s+is\s+the\s+(start|first|beginning|opening|initial)',  # "This is the start of..."
    ]
    if any(re.search(p, first) for p in patterns):
        return True

    # --- Signal 2: explanation restates the prior-duration figure ---------
    prior_match = re.search(r'prior:[^|]*?for\s+(\d+\.\d+|\d+)\s*s', input_text)
    if prior_match:
        prior_dur = prior_match.group(1)
        if re.search(r'\b' + re.escape(prior_dur) + r'\s*(seconds?|s\b)',
                     exp_lower):
            return True

    # --- Signal 3: input is track-start / zero-prior, and the explanation
    #     acknowledges the absence of prior history --------------------------
    is_zero_prior = (
        'prior: track start' in input_text.lower()
        or re.search(r'prior:[^|]*?for\s+0\.0\s*s', input_text.lower())
    )
    if is_zero_prior:
        ack_phrases = [
            'no prior', 'no preceding', 'no recorded prior',
            'track start', 'first recorded', 'first observed',
            'initial state', 'opening moment', 'marks the',
            'no prior movement', 'no movement history',
            'no preceding standing', 'with no prior',
            'beginning of', 'onset of', 'no prior crossing',
        ]
        if any(ph in exp_lower for ph in ack_phrases):
            return True

    return False


# ============================================================================
# C6: TIME-TO-ARRIVAL
# ============================================================================

def _extract_stated_tta(explanation):
    """Extract the *vehicle* time-to-arrival figure from an explanation.

    Explanations state several "N seconds" values (crossing time, posture
    transition duration, vehicle TTA). C6 measures only the vehicle TTA.
    Strategy: prefer explicitly TTA-labelled phrasings, then vehicle-motion
    phrasings ("reach ... in N seconds", "cover the gap in N seconds"),
    then a context-filtered generic fallback.

    Returns a float, or None if no vehicle-TTA figure can be identified.
    """
    exp = explanation.lower()

    # ----- Tier 1: explicitly TTA-labelled phrasings ------------------------
    tta_labelled = [
        r'time[\-\s]to[\-\s]arrival\s+of\s+(?:approximately\s+)?(\d+\.\d+|\d+)',
        r'(\d+\.\d+|\d+)[\-\s]second[s]?[\-\s](?:time[\-\s]to[\-\s]arrival|arrival[\-\s]time)',
        r'\btta\s+of\s+(?:approximately\s+)?(\d+\.\d+|\d+)',
        r'arrival\s+(?:time\s+)?of\s+(?:approximately\s+)?(\d+\.\d+|\d+)\s*seconds?',
    ]
    for pat in tta_labelled:
        m = re.search(pat, exp)
        if m:
            return float(m.group(1))

    # ----- Tier 2: vehicle-motion phrasings ---------------------------------
    # "reach/reaching ... in/within N seconds"  and
    # "cover/close ... gap/distance ... in N seconds"
    # The character class now includes apostrophes (straight and curly) so
    # phrases like "reach the pedestrian's position in ..." are not broken.
    tier2 = [
        r"(?:reach|reaching)\b[\w\s,'’\-]{0,90}?\b(?:in|within)\s+"
        r'(?:approximately\s+)?(\d+\.\d+|\d+)\s+seconds?',
        r"(?:cover|covering|close|closing|traverse|traversing|bridge)\b"
        r"[\w\s,'’\-]{0,90}?\b(?:gap|distance|separation)?[\w\s,'’\-]{0,30}?"
        r'\b(?:in|within)\s+(?:approximately\s+)?(\d+\.\d+|\d+)\s+seconds?',
    ]
    for pat in tier2:
        for m in re.finditer(pat, exp):
            clause = m.group(0)
            if 'crossing' in clause or 'crosswalk edge' in clause:
                continue  # pedestrian crossing time, not vehicle TTA
            return float(m.group(1))

    # ----- Tier 3: generic "approximately/in/within N seconds" --------------
    # Prefer a match whose context references the vehicle. Skip matches whose
    # context is about pedestrian crossing or a posture-transition DURATION.
    crossing_cues = [
        'crossing time', 'crossing distance', 'of crossing', 'to cross',
        'clears the', 'crossing completion', 'crossing remains',
        'to finish crossing', 'to complete the crossing',
    ]
    skip_cues = crossing_cues + [
        'standing within', 'walking within', 'transitioned from',
        'transition from', 'within 0.', 'within 1.', 'within 2.',
    ]
    candidates = []
    for m in re.finditer(
        r'(?:approximately|in|within)\s+(\d+\.\d+|\d+)\s+seconds?', exp
    ):
        ctx = exp[max(0, m.start() - 70):min(len(exp), m.end() + 30)]
        if any(c in ctx for c in skip_cues):
            continue
        vehicle_ctx = bool(re.search(
            r'\breach|clos|approach|cover|[vV]\d+|car |truck |bus |'
            r'bicycle|motorcycle|vehicle|gap',
            ctx,
        ))
        candidates.append((vehicle_ctx, float(m.group(1))))

    for is_vehicle, val in candidates:
        if is_vehicle:
            return val
    if candidates:
        return candidates[0][1]

    return None


def check_tta(explanation, input_text):
    """Verify time-to-arrival computation accuracy.

    Applicability: a window is TTA-applicable only when the input describes
    an APPROACHING vehicle with a stated closing rate and a usable distance.

    Scoring:
      - correct = True   : teacher stated a TTA figure within 0.5s of expected
      - correct = False  : teacher stated a TTA figure that is wrong (>0.5s off)
      - correct = None   : window is TTA-applicable but the teacher stated no
                           identifiable TTA figure. This is NOT a computation
                           error and must not be counted as a failure; if
                           desired it can be treated as a C3 completeness
                           matter instead.
    """
    result = {"applicable": False, "expected": None, "stated": None,
              "correct": None}

    # --- Closing rate must be present in the input -------------------------
    closing_match = re.search(r'(\d+\.\d+|\d+)\s*m/s\s*clos', input_text)
    if not closing_match:
        return result

    # --- An APPROACHING vehicle tag must be present ------------------------
    approach_idx = input_text.find("[APPROACHING")
    if approach_idx == -1:
        return result

    # --- Vehicle distance: last proximity-bracketed distance before the
    #     [APPROACHING tag. Curb distances carry [AT_CURB]/[NEAR_CURB] etc.
    #     and are correctly excluded by the bracket alternation below. ------
    pre = input_text[:approach_idx]
    dist_matches = re.findall(
        r'(\d+\.\d+|\d+)m\s*\[(?:VERY_CLOSE|CLOSE|MODERATE|FAR|ADJACENT|OVERLAPPING)',
        pre,
    )
    if not dist_matches:
        return result

    distance = float(dist_matches[-1])
    closing = float(closing_match.group(1))

    if closing < 0.01:
        return result

    expected = distance / closing
    result["applicable"] = True
    result["expected"] = round(expected, 2)

    # --- Stated TTA: prefer the vehicle TTA, not pedestrian crossing time --
    stated = _extract_stated_tta(explanation)
    if stated is not None:
        result["stated"] = stated
        result["correct"] = abs(stated - expected) < 0.5
    else:
        # TTA-applicable but no identifiable TTA figure stated.
        # Not a computation error -> leave correct as None.
        result["correct"] = None

    return result


# ============================================================================
# C2: AMBIGUITY (heuristic)
# ============================================================================

def check_ambiguity(explanation):
    """Heuristic ambiguity detection."""
    issues = []
    sentences = re.split(r'(?<=[.!?])\s+', explanation)

    for sent in sentences:
        # Subjectless gerunds
        if re.match(r'^(Accelerating|Decelerating)\s', sent):
            issues.append("subjectless gerund start")
        # Ambiguous "it" with multiple potential antecedents
        # Ambiguous "it" — only flag when there are 2+ plausible antecedents
        # *before* the pronoun, excluding entities that appear only inside a
        # possessive/object phrase that the pronoun cannot bind to.
        m = re.search(r'\bit\s+(is|will|moves?|approaches?|reach)', sent.lower())
        if m:
            pre = sent.lower()[:m.start()]   # only text before the pronoun
            # Count entities that appear BEFORE "it" and are not possessives
            candidates = []
            for e in ['pedestrian', 'individual', 'car', 'truck', 'bus', 'vehicle',
                    'bicycle', 'motorcycle', 'group']:
                for em in re.finditer(r'\b' + e + r"\b('s)?", pre):
                    # skip possessive form ("pedestrian's") — cannot be the actor
                    if em.group(1) == "'s":
                        continue
                    candidates.append(e)
            if len(set(candidates)) >= 2:
                issues.append("ambiguous 'it' with multiple antecedents")

    score = min(2, len(issues))
    return score, issues


# ============================================================================
# C3: MISSING SAFETY INFO
# ============================================================================

def check_missing_safety(explanation, input_text):
    """Check coverage of priority safety features.

    A teacher explanation should mention the safety-relevant facts present
    in the input. This check uses keyword heuristics; the keyword lists are
    deliberately broad to accept the synonymous phrasings the teacher uses
    (e.g. "lone"/"solo" for ALONE, "speed dropped" for DECELERATING).

    Priority tiers:
      P1-P3 : critical (approaching vehicle, crosswalk status)  -> score 2 if missing
      P4-P5 : secondary (speed change, social context)          -> score 1 if missing
    """
    missing = []
    exp_lower = explanation.lower()

    # --- P1: approaching vehicle with closing rate -------------------------
    if "[APPROACHING" in input_text:
        closing = re.search(r'\d+\.\d+\s*m/s\s*clos', input_text)
        if closing:
            has_vehicle = bool(re.search(r'[vV]\d+|car|truck|bus|vehicle|'
                                         r'motorcycle|bicycle', exp_lower))
            has_threat = (
                'closing' in exp_lower
                or ('approximately' in exp_lower and 'second' in exp_lower)
                or 'approach' in exp_lower
                or 'time-to-arrival' in exp_lower
                or 'time to arrival' in exp_lower
                or 'reach' in exp_lower
            )
            if not (has_vehicle and has_threat):
                missing.append("P1_approaching_vehicle")

    # --- P2: crosswalk status ---------------------------------------------
    if "[ON_CROSSWALK]" in input_text or "entering crosswalk" in input_text.lower():
        if 'crosswalk' not in exp_lower and 'crossing' not in exp_lower:
            missing.append("P2_crosswalk_status")

    # --- P4: speed change --------------------------------------------------
    # Accept the full range of phrasings the teacher uses for acceleration
    # and deceleration, not just the literal "accelerat"/"decelerat" stems.
    if "ACCELERATING" in input_text:
        accel_terms = [
            'accelerat', 'increas', 'sped up', 'speeding up', 'picked up',
            'pick up', 'rose', 'rising', 'gained speed', 'gaining speed',
            'faster', 'quickened', 'ramp', 'sped from',
        ]
        if not any(w in exp_lower for w in accel_terms):
            missing.append("P4_acceleration")

    if "DECELERATING" in input_text:
        decel_terms = [
            'decelerat', 'slow', 'decreas', 'dropped', 'drop ', 'drop of',
            'reduc', 'fell', 'falling', 'eased', 'easing', 'lost speed',
            'nearly stop', 'nearly stationary', 'coming to a stop',
            'came to a stop', 'ceased', 'ceasing', 'tapering', 'tapered',
            'speed drop',
        ]
        if not any(w in exp_lower for w in decel_terms):
            missing.append("P4_deceleration")

    # --- P5: social context ------------------------------------------------
    # ALONE: accept synonyms for solo status ("lone", "solo", "solitary").
    # Note: 'individual' is NOT included — it is used generically by the
    # teacher and does not reliably assert solo status.
    if "[ALONE]" in input_text:
        alone_terms = [
            'alone', 'lone ', 'lone,', 'lone.', 'solo', 'solitary',
            'single pedestrian', 'sole pedestrian', 'by themselves',
            'on their own', 'unaccompanied', 'no companions',
            'without companions', 'no others',
        ]
        if not any(w in exp_lower for w in alone_terms):
            missing.append("P5_alone")
    elif "[WITH_OTHERS]" in input_text:
        # 'with' alone is too broad (matches "with a torso lean"); require a
        # phrase that actually denotes companionship.
        others_terms = [
            'others', 'group', 'companion', 'accompanied', 'together',
            'alongside', 'with a group', 'with other', 'fellow pedestrian',
            'in a pair', 'in a cluster',
            # additions — teacher uses these for small groups:
            'the pair', 'a pair', 'the two pedestrians', 'two pedestrians',
            'the two ', 'both pedestrians', 'the trio', 'three pedestrians',
            'the group of',
        ]
        if not any(w in exp_lower for w in others_terms):
            missing.append("P5_with_others")

    # --- Score: 2 if any P1-P3 missing, 1 if any P4-P5 missing, else 0 -----
    p1_3 = any(m.startswith('P1') or m.startswith('P2') or m.startswith('P3')
               for m in missing)
    score = 2 if p1_3 else (1 if missing else 0)

    return score, missing


# ============================================================================
# COMPOSITE SCORING
# ============================================================================

def annotate_window(record):
    """Apply all criteria to one window."""
    explanation = record["teacher_explanation"]
    input_text = record["input_text"]

    input_facts = extract_input_facts(input_text)

    # C1: hallucination
    numeric_issues = check_numeric_grounding(explanation, input_facts)
    direction_issues = check_direction_match(explanation, input_facts)
    all_hall_issues = numeric_issues + direction_issues

    # Filter TTA-derived numbers from numeric issues (handled by C6)
    real_numeric_issues = []
    for issue in numeric_issues:
        # If it's a duration that's near a TTA computation, skip
        if 'distance' in issue or 'speed' in issue or 'class' in issue or 'ID' in issue or 'angle' in issue:
            real_numeric_issues.append(issue)
        elif 'closing rate' in issue:
            real_numeric_issues.append(issue)

    # Score C1
    if direction_issues:
        c1_score = 2  # major
    elif len(real_numeric_issues) >= 3:
        c1_score = 2
    elif len(real_numeric_issues) >= 1:
        c1_score = 1
    else:
        c1_score = 0

    # C2: ambiguity
    c2_score, c2_issues = check_ambiguity(explanation)

    # C3: missing safety
    c3_score, c3_missing = check_missing_safety(explanation, input_text)

    # C4: numeric accuracy = % numeric claims supported
    total_numeric_claims = (
        len(re.findall(r'\d+\.\d+|\d+', explanation))
    )
    numeric_correct = total_numeric_claims - len(real_numeric_issues)
    c4_pct = 100.0 * numeric_correct / max(1, total_numeric_claims)

    # C5: prior context
    c5_referenced = check_prior_context(explanation, input_text)

    # C6: TTA
    tta = check_tta(explanation, input_text)

    # C7: composite quality (1-5)
    quality = 5
    if c1_score == 2: quality -= 2
    elif c1_score == 1: quality -= 1
    if c2_score == 2: quality -= 1
    if c3_score == 2: quality -= 2
    elif c3_score == 1: quality -= 1
    if not c5_referenced: quality -= 1
    if tta["applicable"] and tta["correct"] is False: quality -= 1
    quality = max(1, min(5, quality))

    return {
        "c1_hallucination_score": c1_score,
        "c1_numeric_issues": real_numeric_issues,
        "c1_direction_issues": direction_issues,
        "c2_ambiguity_score": c2_score,
        "c2_issues": c2_issues,
        "c3_missing_score": c3_score,
        "c3_missing_items": c3_missing,
        "c4_numeric_accuracy_pct": round(c4_pct, 1),
        "c5_prior_context": c5_referenced,
        "c6_tta_applicable": tta["applicable"],
        "c6_tta_expected": tta["expected"],
        "c6_tta_stated": tta["stated"],
        "c6_tta_correct": tta["correct"],
        "c7_overall_quality": quality,
    }


def aggregate(annotations):
    n = len(annotations)
    if n == 0:
        return {}

    c1_clean = sum(1 for a in annotations if a["c1_hallucination_score"] == 0)
    c1_minor = sum(1 for a in annotations if a["c1_hallucination_score"] == 1)
    c1_major = sum(1 for a in annotations if a["c1_hallucination_score"] == 2)

    c2_clear = sum(1 for a in annotations if a["c2_ambiguity_score"] == 0)
    c2_minor = sum(1 for a in annotations if a["c2_ambiguity_score"] == 1)
    c2_major = sum(1 for a in annotations if a["c2_ambiguity_score"] == 2)

    #c2_clear = sum(1 for a in annotations if a["c2_ambiguity_score"] == 0)
    c3_complete = sum(1 for a in annotations if a["c3_missing_score"] == 0)
    c3_minor = sum(1 for a in annotations if a["c3_missing_score"] == 1)
    c3_major = sum(1 for a in annotations if a["c3_missing_score"] == 2)

    c4_pcts = [a["c4_numeric_accuracy_pct"] for a in annotations]
    c5_referenced = sum(1 for a in annotations if a["c5_prior_context"])

    c6_app = [a for a in annotations if a["c6_tta_applicable"]]
    c6_correct = sum(1 for a in c6_app if a["c6_tta_correct"] is True)
    c6_wrong   = sum(1 for a in c6_app if a["c6_tta_correct"] is False)
    c6_unstated = sum(1 for a in c6_app if a["c6_tta_correct"] is None)

    c7_scores = [a["c7_overall_quality"] for a in annotations]
    c7_dist = Counter(c7_scores)

    return {
        "total_windows": n,
        "c1_hallucination": {
            "clean_pct": round(100.0 * c1_clean / n, 1),
            "minor_pct": round(100.0 * c1_minor / n, 1),
            "major_pct": round(100.0 * c1_major / n, 1),
            "clean_count": c1_clean, "minor_count": c1_minor, "major_count": c1_major,
        },
        "c2_ambiguity": {
            "clear_pct": round(100.0 * c2_clear / n, 1),
            "minor_pct": round(100.0 * c2_minor / n, 1),
            "major_pct": round(100.0 * c2_major / n, 1),
            "clear_count": c2_clear,
            "minor_count": c2_minor,
            "major_count": c2_major,
        },
        #"c2_ambiguity_clear_pct": round(100.0 * c2_clear / n, 1),
        "c3_missing_safety": {
            "complete_pct": round(100.0 * c3_complete / n, 1),
            "minor_pct": round(100.0 * c3_minor / n, 1),
            "major_pct": round(100.0 * c3_major / n, 1),
        },
        "c4_numeric_accuracy_mean_pct": round(float(np.mean(c4_pcts)), 1),
        "c4_numeric_accuracy_median_pct": round(float(np.median(c4_pcts)), 1),
        "c4_perfect_count": sum(1 for p in c4_pcts if p >= 99.99),
        "c5_prior_context_referenced_pct": round(100.0 * c5_referenced / n, 1),
        "c6_tta": {
            "applicable_count": len(c6_app),
            "correct_count": c6_correct,
            "wrong_count": c6_wrong,
            "unstated_count": c6_unstated,
            "correct_pct": round(100.0 * c6_correct / max(1, c6_correct + c6_wrong), 1),
            "correct_pct_of_applicable": round(100.0 * c6_correct / max(1, len(c6_app)), 1),
        },
        "c7_overall_quality": {
            "mean": round(float(np.mean(c7_scores)), 2),
            "median": int(np.median(c7_scores)),
            "distribution": dict(c7_dist),
            "score_5_pct": round(100.0 * c7_dist[5] / n, 1),
            "score_4_or_5_pct": round(100.0 * (c7_dist[5] + c7_dist[4]) / n, 1),
        },
    }


def print_report(stats, label="Teacher"):
    n = stats["total_windows"]
    print(f"\n{'='*72}")
    print(f"  Automated Annotation Report — {label} ({n} windows)")
    print(f"{'='*72}")

    h = stats["c1_hallucination"]
    print(f"\n--- C1: Hallucination ---")
    print(f"  Clean:    {h['clean_count']:>5}/{n} ({h['clean_pct']}%)")
    print(f"  Minor:    {h['minor_count']:>5}/{n} ({h['minor_pct']}%)")
    print(f"  Major:    {h['major_count']:>5}/{n} ({h['major_pct']}%)")

    print(f"\n--- C2: Ambiguity (heuristic) ---")
    a = stats["c2_ambiguity"]
    print(f"  Clear:    {a['clear_pct']}%")
    print(f"  Minor:    {a['minor_pct']}%")
    print(f"  Major:    {a['major_pct']}%")

    m = stats["c3_missing_safety"]
    print(f"\n--- C3: Missing Safety Info ---")
    print(f"  Complete:        {m['complete_pct']}%")
    print(f"  Minor omission:  {m['minor_pct']}%")
    print(f"  Major omission:  {m['major_pct']}%")

    print(f"\n--- C4: Numeric Accuracy ---")
    print(f"  Mean:     {stats['c4_numeric_accuracy_mean_pct']}%")
    print(f"  Median:   {stats['c4_numeric_accuracy_median_pct']}%")
    print(f"  Perfect:  {stats['c4_perfect_count']}/{n}")

    print(f"\n--- C5: Prior Context Referenced ---")
    print(f"  {stats['c5_prior_context_referenced_pct']}%")

    t = stats["c6_tta"]
    print(f"\n--- C6: TTA Accuracy ---")
    print(f"  Applicable: {t['applicable_count']}")
    print(f"  Correct:    {t['correct_count']}/{t['applicable_count']} ({t['correct_pct']}%)")

    q = stats["c7_overall_quality"]
    print(f"\n--- C7: Overall Quality (1-5) ---")
    print(f"  Mean:        {q['mean']}")
    print(f"  Distribution: {q['distribution']}")
    print(f"  >= 4:        {q['score_4_or_5_pct']}%")
    print(f"  = 5:         {q['score_5_pct']}%")
    print(f"\n{'='*72}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--explanations", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary", default=None)
    args = p.parse_args()

    records = []
    with open(args.explanations, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    valid = [r for r in records if r.get("teacher_explanation") and len(r["teacher_explanation"]) > 10]
    print(f"Loaded {len(valid)} valid records")

    print(f"Annotating...")
    annotations = []
    for i, r in enumerate(valid):
        scores = annotate_window(r)
        annotations.append({
            "window_id": r["window_id"],
            "track_id": r["track_id"],
            "video_id": r.get("video_id"),
            "trigger": r["trigger"],
            "input_text": r["input_text"],
            "teacher_explanation": r["teacher_explanation"],
            "annotation": scores,
        })
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(valid)}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for a in annotations:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"Per-window: {args.output}")

    stats = aggregate([a["annotation"] for a in annotations])
    model = valid[0].get("model", "unknown")
    clip = valid[0].get("video_id", "unknown")
    print_report(stats, f"{model} on {clip}")

    summary_path = args.summary or args.output.replace(".jsonl", "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": model, "video_id": clip,
            "source": args.explanations,
            "stats": stats,
        }, f, indent=2, default=str)
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()