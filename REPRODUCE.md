# Reproducing the Evaluations

Step-by-step instructions to reproduce every evaluation result in the thesis from the
included scripts and data files. No source video, no extraction weights, and no paid API
calls are required: the pipeline starts from the **teacher explanations** and runs the
annotation, cross-model floor, and Phase-5 distillation evaluations locally.

All paths below are relative to the submission root, so run every command from that
directory.

---

## 0. Environment

Create an environment from the pinned `requirements.txt` (exported from the `poseextraction`
conda env used for the thesis). Python 3.9–3.11.

```bash
# conda (recommended)
conda create -n thesis-eval python=3.10 -y
conda activate thesis-eval
pip install -r requirements.txt

# or plain venv
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Key packages this pulls in: `sentence-transformers==2.7.0` (cross-model cosine, Metric 6),
`bert-score==0.3.13`, `nltk` / `sacrebleu` (ROUGE-L, BLEU), `transformers==4.40.2`,
`scikit-learn`, `numpy==1.26.4`, `pandas`, `PyYAML`.

> First run downloads the `all-MiniLM-L6-v2` encoder (~90 MB) from Hugging Face. After that
> it runs fully offline.

---

## 1. Teacher evaluation — Metrics 1–7 + cross-model agreement (Table 5.5)

Per clip, compare the Claude teacher against the Gemini cross-model outputs:

```bash
python src/08_evaluate_teacher.py \
    --explanations data/output_batch/clip_01/features/teacher_explanations.jsonl \
    --compare data/output_batch/clip_03/features/gemini_explanations.jsonl \
    --use-embeddings

# repeat for clip_02 and clip_03

# Evaluate claude explanation alone
python src/08_evaluate_teacher.py \
  --explanations data/output_batch/clip_01/features/teacher_explanations.jsonl \
  --use-embeddings

# Evaluate gemini explanations alone
python src/08_evaluate_teacher.py \
    --explanations data/output_batch/clip_01/features/gemini_explanations.jsonl \
	--use-embeddings

# repeat for clip_02 and clip_03 console_output_08_evaluate_teacher_claude_and_gemini.txt contains console output of the same

Reproduces the per-clip cross-model agreement (`inter_model_agreement`) of **0.890 / 0.901 /
0.890** reported in Table 5.5, plus grounding, consistency, safety, completeness, temporal,
and output-quality metrics.

---

## 2. Cross-model agreement floor (§5.3.2)

```bash
python src/11_cross_model_floor.py
```

Deterministic (no seed). Prints the per-clip ALIGNED sanity check (must reproduce
0.890 / 0.901 / 0.890), the cross-model **floor 0.738**, and the aligned−floor **gap 0.154**.
Reads `teacher_explanations.jsonl` + `gemini_explanations.jsonl` for all three clips.

---

## 3. Aggregate the teacher Phase-4 reference

Builds the teacher baseline that every student is scored against:

```bash
python phase5_pipeline/scripts/aggregate_teacher_summaries.py \
    --summaries data/output_batch/clip_01/features/annotations01_summary.json \
                data/output_batch/clip_02/features/annotations02_summary.json \
                data/output_batch/clip_03/features/annotations03_summary.json \
    --output data/phase5/teacher_phase4_aggregated.json
```

(`teacher_phase4_aggregated.json` is already included; this regenerates it.)

---

## 4. Student & baseline evaluation (the Phase-5 headline numbers)

Each run re-annotates the model's predictions with the **same** C1–C7 annotator used for the
teacher (`src/10_automated_annotation.py`) and compares against the aggregated teacher
reference. Outputs an `*_evaluation_summary.json` + `student_annotations.jsonl` in the
`--output-dir`.

### 4a. Phi-4-mini — distilled student (main result)
```bash
python phase5_pipeline/scripts/15_evaluate_local.py \
    --predictions data/phase5/student_predictions.jsonl \
    --annotation-script src/10_automated_annotation.py \
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \
    --output-dir data/phase5/phi/evaluation
```

### 4b. Phi-4-mini — zero-shot baseline
```bash
python phase5_pipeline/scripts/15_evaluate_local.py \
    --predictions data/phase5/phi_baselines/zero_shot_predictions.jsonl \
    --annotation-script src/10_automated_annotation.py \
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \
    --output-dir data/phase5/phi/zero_shot_evaluation
```

### 4c. Phi-4-mini — few-shot baseline
```bash
python phase5_pipeline/scripts/15_evaluate_local.py \
    --predictions data/phase5/phi_baselines/few_shot_predictions.jsonl \
    --annotation-script src/10_automated_annotation.py \
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \
    --output-dir data/phase5/phi/few_shot_evaluation
```

### 4d. Qwen2.5-3B — distilled student (comparison main result)
```bash
python phase5_pipeline/scripts/15_evaluate_local.py \
    --predictions data/phase5/qwen/qwen_student_predictions.jsonl \
    --annotation-script src/10_automated_annotation.py \
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \
    --output-dir data/phase5/qwen/evaluation
```

### 4e. Qwen2.5-3B — zero-shot baseline
```bash
python phase5_pipeline/scripts/15_evaluate_local.py \
    --predictions data/phase5/qwen/qwen_zero_shot_predictions.jsonl \
    --annotation-script src/10_automated_annotation.py \
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \
    --output-dir data/phase5/qwen/zero_shot_evaluation
```

### 4f. Qwen2.5-3B — few-shot baseline
```bash
python phase5_pipeline/scripts/15_evaluate_local.py \
    --predictions data/phase5/qwen/qwen_few_shot_predictions.jsonl \
    --annotation-script src/10_automated_annotation.py \
    --teacher-phase4-summary data/phase5/teacher_phase4_aggregated.json \
    --output-dir data/phase5/qwen/few_shot_evaluation
```

---

## 6. What you can and cannot re-run here

| Stage | Reproducible from this bundle? |
|---|---|
| Teacher metrics, cross-model floor, annotation, all Phase-5 evaluations (§1–5) | **Yes** — included data + `requirements.txt` |
| Teacher generation (`src/07_*`), Gemini generation (`src/09_*`) | No — needs Anthropic / Google API keys; outputs already provided |
| LoRA training (`phase5_pipeline/scripts/13_*`) | No — ran on Colab GPU (notebooks not bundled); trained predictions already provided |
| Extraction (`src/01`–`06`, `run_all_videos.py`) | No — source video and detector/pose weights are excluded by design; code included for review |

## 7. Notes on determinism
- §1, §2 and §4 are deterministic given the included inputs (the encoder and the C1–C7 rules are fixed).
- The cross-model floor (§2) carries no random seed — it is the exact mean over all mismatched window pairs.
- Numbers may differ in the last decimal only if a different `sentence-transformers` / `torch` build is used; pin via `requirements.txt` to match the thesis exactly.
