#!/usr/bin/env python3
"""
11_cross_model_floor.py - reference floor for the cross-model agreement metric (Table 5.5).

WHY
---
Table 5.5 reports Claude-Gemini cosine agreement of 0.89-0.90 on identical inputs
(per clip: 0.890 / 0.901 / 0.890). On its own that number has no scale. This script
adds the missing reference: the cosine the SAME encoder produces when the two models
describe DIFFERENT windows. The floor is the mean cosine over ALL mismatched window
pairs (every window vs every OTHER window) - the exact expected value of a random
"deranged" pairing, so it carries no seed and cannot be cherry-picked. The gap between
the aligned value and that floor is what makes 0.89-0.90 interpretable rather than asserted.

It reuses all-MiniLM-L6-v2 (the encoder behind Metric 2 / Metric 6) and is fully
deterministic (no randomness). The per-clip ALIGNED column is a built-in sanity check: it
must reproduce the Table 5.5 values. If it does not, the id/text field mapping is wrong
and the floor should not be trusted until that is fixed.

Reads the same files used by 08_evaluate_teacher.py:
  data/output_batch/<clip>/features/teacher_explanations.jsonl   (Claude)
  data/output_batch/<clip>/features/gemini_explanations.jsonl    (Gemini)

USAGE
-----
  python src/11_cross_model_floor.py
  python src/11_cross_model_floor.py --base data/output_batch --clips clip_01 clip_02 clip_03
"""
import argparse
import json
import os

# Field auto-detection. The ALIGNED sanity check confirms the mapping; if a clip's
# aligned value does not match Table 5.5, hardcode the right keys here.
#
# NOTE: window_id is only a PER-TRACK sequence (W000, W001, ... restarting for every
# track), so it is NOT unique on its own - the same window_id is reused by hundreds of
# tracks. Keying solely on window_id collapses ~1400 windows to ~60 (one survivor per
# id) AND mis-pairs them across tracks, which drags aligned cosine from ~0.89 to ~0.83.
# The unique window identity is track_id + window_id (matches 08_evaluate_teacher.py).
TRACK_KEYS = ["track_id", "track", "trackId", "tid"]
ID_KEYS = ["window_id", "window", "win_id", "windowId", "id", "window_idx"]
TEXT_KEYS = ["teacher_explanation", "explanation", "text", "output", "completion", "response", "generation", "narrative"]

# Drop windows whose explanation is missing or trivially short, so aligned/floor are
# computed on the exact same valid population 08_evaluate_teacher.py used for Table 5.5
# (08 keeps only records with len(teacher_explanation) > 10). On the current clips this
# removes nothing, but it stops an empty/truncated model output from corrupting a pair.
MIN_EXP_LEN = 10
EXPECTED = {"clip_01": 0.890, "clip_02": 0.901, "clip_03": 0.890}  # Table 5.5


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def key_of(d, keys):
    low = {k.lower(): k for k in d}
    for k in keys:
        if k.lower() in low and d[low[k.lower()]] not in (None, ""):
            return low[k.lower()]
    return None


def load_map(path):
    """Return {(track_id, window_id): explanation_text}, plus detected field names.

    The key is the COMPOSITE (track_id, window_id) because window_id alone is not
    unique (see the note above TRACK_KEYS). If no track field is present, falls back
    to (None, window_id) so single-track inputs still work.
    """
    rows = read_jsonl(path)
    if not rows:
        return {}, None, None, None
    trk = key_of(rows[0], TRACK_KEYS)
    wk = key_of(rows[0], ID_KEYS)
    tk = key_of(rows[0], TEXT_KEYS)
    m = {}
    for r in rows:
        rtrk = trk or key_of(r, TRACK_KEYS)
        rwk = wk or key_of(r, ID_KEYS)
        rtk = tk or key_of(r, TEXT_KEYS)
        if rwk and rtk and r.get(rtk) and len(r[rtk]) > MIN_EXP_LEN:
            m[(r[rtrk] if rtrk else None, r[rwk])] = r[rtk]
    return m, trk, wk, tk


def offdiag_mean(S):
    """Mean of all off-diagonal entries of a square similarity matrix.

    This is the EXACT expected cosine of a mismatched window pair (every window
    compared against every OTHER window). It is the deterministic limit of a random
    deranged pairing - so the floor needs no seed and cannot be cherry-picked. For the
    cross-model matrix the diagonal is the aligned pairs; for the within-model matrix it
    is 1.0 (self-similarity); subtracting the diagonal removes both correctly.
    """
    n = S.shape[0]
    if n < 2:
        return float("nan")
    return ((S.sum() - S.diagonal().sum()) / (n * n - n)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/output_batch")
    ap.add_argument("--clips", nargs="*", default=["clip_01", "clip_02", "clip_03"])
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer, util
    enc = SentenceTransformer(a.model)

    all_c, all_g = [], []
    ctrk = cwk = ctk = None
    print(f"{'clip':10} {'n':>5} {'aligned':>9} {'expected':>9} {'floor_xm':>9} {'floor_wm':>9}")
    print("-" * 56)

    for clip in a.clips:
        cpath = os.path.join(a.base, clip, "features", "teacher_explanations.jsonl")
        gpath = os.path.join(a.base, clip, "features", "gemini_explanations.jsonl")
        try:
            cmap, ctrk, cwk, ctk = load_map(cpath)
            gmap, _, _, _ = load_map(gpath)
        except FileNotFoundError as e:
            print(f"{clip:10}  missing file: {e.filename}")
            continue

        ids = sorted(set(cmap) & set(gmap))
        if not ids:
            print(f"{clip:10} {0:>5}   (no shared window ids - check the two files)")
            continue

        c_txt = [cmap[i] for i in ids]
        g_txt = [gmap[i] for i in ids]
        all_c += c_txt
        all_g += g_txt

        C = enc.encode(c_txt, convert_to_tensor=True, normalize_embeddings=True)
        G = enc.encode(g_txt, convert_to_tensor=True, normalize_embeddings=True)

        aligned = util.cos_sim(C, G).diagonal().mean().item()
        floor_xm = offdiag_mean(util.cos_sim(C, G))   # cross-model, all mismatched pairs
        floor_wm = offdiag_mean(util.cos_sim(C, C))   # within-model, all mismatched pairs
        exp = EXPECTED.get(clip, float("nan"))
        print(f"{clip:10} {len(ids):>5} {aligned:>9.3f} {exp:>9.3f} {floor_xm:>9.3f} {floor_wm:>9.3f}")

    if not all_c:
        print("\nNo aligned windows loaded. Check --base, the file names, or the id/text fields.")
        return

    # Corpus level (all clips pooled) - matches the 0.89-0.90 corpus figure in Table 5.5.
    C = enc.encode(all_c, convert_to_tensor=True, normalize_embeddings=True)
    G = enc.encode(all_g, convert_to_tensor=True, normalize_embeddings=True)
    aligned = util.cos_sim(C, G).diagonal().mean().item()
    floor_xm = offdiag_mean(util.cos_sim(C, G))
    floor_wm = offdiag_mean(util.cos_sim(C, C))

    print("-" * 56)
    print(f"{'CORPUS':10} {len(all_c):>5} {aligned:>9.3f} {'0.89-0.90':>9} {floor_xm:>9.3f} {floor_wm:>9.3f}")
    print(f"\nfields detected : key=('{ctrk}','{cwk}'), text='{ctk}'")
    print(f"aligned cross-model (corpus)      : {aligned:.3f}   <- should be ~0.89-0.90 (sanity)")
    print(f"FLOOR  cross-model (all mismatched): {floor_xm:.3f}  <- the number for section 5.3.2")
    print(f"FLOOR  within-model (Claude)      : {floor_wm:.3f}")
    print(f"GAP    aligned - cross-model floor: {aligned - floor_xm:.3f}")


if __name__ == "__main__":
    main()
