# Synthetic cognitive-load calibration model

This repository now includes a reproducible 500-row calibration fixture:

- `data/synthetic_cognitive_load_500.csv` contains question-level aggregates for eye, facial, keyboard, mouse, AI-interaction, data-quality, timing, and NASA-TLX-style self-report parameters.
- `data/normalization_profile_v1.json` is calculated from the first 400 rows only. The remaining 100 rows are a deterministic holdout.
- `data/synthetic_model_validation.json` records readiness and holdout error against the generator's synthetic reference signal.
- `scripts/generate_synthetic_cognitive_load_dataset.py` regenerates all three artifacts with seed `20260812`.

## Formula

For each question, every component is normalized to `[0, 1]` using the training profile. Range features use:

`R(x) = clip((x - P05) / (P95 - P05), 0, 1)`

Deviation features use:

`D(x) = clip(abs(x - median) / P95_absolute_deviation, 0, 1)`

The final score is:

`cognitive_load = 100 * (0.25E + 0.10F + 0.15K + 0.10M + 0.15A + 0.25N)`

Where `E` is eye, `F` facial, `K` keyboard, `M` mouse, `A` AI interaction, and `N` is the adapted NASA-TLX score:

`N = clip((NASA_TLX - 1) / 9, 0, 1)`

The score is emitted only when all six top-level components are available. The response also carries `data_quality_score`, `formula_version`, `normalization_version`, and `formula_status` so a consumer can distinguish a score from an unavailable or low-quality measurement.

## Interpretation boundary

The synthetic reference load is a known signal created by the generator so that the implementation can be regression-tested. It is not ground truth. A synthetic holdout metric cannot establish that the score is accurate for people, diagnose a person, or support high-stakes decisions. Production calibration requires consented real sessions, validated labels, subgroup checks, missing-sensor checks, and a separately held-out human dataset.
