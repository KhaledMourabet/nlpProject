# Automatic Short Answer Grading — Numerical Grade Prediction (Regression)

NLP final project. Predict a 0–5 grade from a student's short answer and compare a lightweight Transformer regressor with LLM-based grading.

## Contents
- `ASAG_short_answer_grading.ipynb` — the whole project (data, baselines, BERT-Tiny regression, LLM grading, error analysis, robustness test).
- `outputs/` — created when the notebook runs (results tables, figures, test predictions).

## Dataset
Mohler et al. (2011), introductory data-structures course (UNT). 2,273 open-ended English answers, 81 questions, two graders, score 0–5.
Downloaded automatically from Hugging Face: `nkazi/MohlerASAG`, config `raw`, split `open_ended` (CC-BY-4.0).
Paper: https://aclanthology.org/P11-1076/ . Fallback: put a CSV with the same columns at `mohler_open_ended.csv`.

## Models
1. Mean predictor, similarity-features Ridge, TF-IDF + similarity Ridge.
2. BERT-Tiny (`bert_tiny_en_uncased`, KerasHub) with a 1-unit sigmoid regression head; 3 configurations (answer only / question+reference pair; lr 5e-5, 1e-4).
3. Qwen2.5-0.5B-Instruct and 1.5B-Instruct, zero-shot and few-shot; grade read from digit-token probabilities (expected value), plus a validation-fitted linear calibration.

## Evaluation
MAE, RMSE, QWK (grades rounded to 0.5), Pearson (supplementary), bootstrap 95% CIs; human grader-vs-grader reference; two splits:
A = random (seen questions), B = unseen questions (robustness component). Model selection uses validation only; test is used once.

## Run
1. Open the notebook in Google Colab (GPU optional) or locally; run all cells top to bottom (first cell installs dependencies).
2. `QUICK_RUN = True` in the config cell = ~10-minute smoke test; `False` for the real run.
3. CPU only: works, but the 1.5B LLM few-shot runs are slow (expect tens of minutes); use `LLM_MAX_TEST` (e.g. 200) to evaluate all models on the same smaller test subset, or keep only the 0.5B model in `LLM_NAMES`.
4. Seed: 42. Dependencies: keras-hub, transformers, datasets, scikit-learn, scipy, matplotlib.

## Presentation outline (8–12 slides)
1. Problem & motivation 2. Dataset (source, size, score distribution, license) 3. Preprocessing & splits (A and B, leakage checks)
4. Baselines 5. BERT-Tiny regression (pair input, sigmoid head, MSE) 6. LLM grading (prompt, digit probabilities, few-shot, calibration)
7. Experimental setup (hyperparameters, runtime) 8. Results table with CIs + human ceiling 9. Robustness: unseen questions
10. Error analysis (bands, confusion matrices, examples) 11. Limitations 12. Conclusions

## Academic integrity
Disclose AI assistance in the notebook intro. No metrics are hard-coded: every number comes from running the notebook.
