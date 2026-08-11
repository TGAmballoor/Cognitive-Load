# Phase-1 Multimodal Cognitive Load Index — Formula V1.0

## Overview & Architecture

The **Phase-1 Multimodal Cognitive Load Index (Formula V1.0)** is a deterministic engineering formula designed for the CogniTrack AI platform to compute a standardized cognitive load score (0–100) and a separate data quality score (0–100) per completed question and session.

> [!IMPORTANT]
> - **Engineering Index**: Formula V1.0 is a project-specific engineering index derived from observable software, camera, and subjective signals; it is not a direct invasive physiological brain measurement.
> - **Static Weights**: Top-level and internal weights are static in V1.0 (`FORMULA_VERSION = "V1.0"`) and do not dynamically adapt across participants or sessions.
> - **Raw Data Preservation**: `question_level_features.csv` remains the raw source dataset. `cognitive_load = nasa_tlx_score` direct mapping has been removed.
> - **Adapted Raw NASA-TLX**: The subjective NASA component is computed from the 6 per-question 1–10 dimensions using unweighted arithmetic mean, converted to a 0–1 scale.

---

## 1. Top-Level Multimodal Cognitive Load Fusion (V1.0)

$$\text{COGNITIVE\_LOAD} = 100 \times \left( 0.25 E + 0.10 F + 0.15 K + 0.10 M + 0.15 A + 0.25 N \right)$$

Where:
- $E \in [0, 1]$: Eye Tracking Component
- $F \in [0, 1]$: Facial Expression Component
- $K \in [0, 1]$: Keyboard Component
- $M \in [0, 1]$: Mouse Component
- $A \in [0, 1]$: AI Interaction Component
- $N \in [0, 1]$: Adapted Raw NASA-TLX Component

$$\text{Sum of top-level weights} = 0.25 + 0.10 + 0.15 + 0.10 + 0.15 + 0.25 = 1.00$$

---

## 2. Component Formulas & Normalization

All raw features are first duration-normalized into per-minute rates (or per-second rates for cursor distance):
- $\text{duration\_minutes} = \frac{\text{duration\_seconds}}{60.0}$
- $\text{blink\_rate\_per\_min} = \frac{\text{total\_blink\_events}}{\text{duration\_minutes}}$
- $\text{cursor\_distance\_rate\_px\_per\_sec} = \frac{\text{total\_cursor\_distance\_px}}{\text{duration\_seconds}}$
- $\text{prompt\_rate\_per\_min} = \frac{\text{total\_prompts}}{\text{duration\_minutes}}$
- $\text{reprompt\_rate\_per\_min} = \frac{\max(\text{total\_prompts} - 1, 0)}{\text{duration\_minutes}}$

### Normalization Operators
1. **Range Normalization $R(x)$**:
   $$R(x) = \text{clip}\left( \frac{x - P_{05}}{P_{95} - P_{05}}, 0, 1 \right)$$
   *If $P_{95} == P_{05}$, the subfeature is non-informative/unavailable and excluded from internal weight re-normalization.*

2. **Deviation Normalization $D(x)$**:
   $$D(x) = \text{clip}\left( \frac{|x - \text{MEDIAN\_REF}|}{P_{95\_ABS\_DEV}}, 0, 1 \right)$$
   *Used for non-monotonic metrics (`blink_rate_per_min`, `saccade_rate_per_min`, `gaze_change_rate_per_min`).*

---

## 3. Five Behavioral & Objective Components

### Eye Component $E$ (Internal Weights = 1.0)
- $0.25 \times (1 - R(\text{mean\_ear}))$
- $0.20 \times R(\text{mean\_perclos})$
- $0.15 \times D(\text{blink\_rate\_per\_min})$
- $0.15 \times R(\text{mean\_blink\_latency\_ms})$ *(Unavailable if `total_blink_events == 0`)*
- $0.15 \times D(\text{saccade\_rate\_per\_min})$
- $0.10 \times D(\text{gaze\_change\_rate\_per\_min})$

### Facial Component $F$ (Internal Weights = 1.0)
- $0.40 \times R(\text{emotion\_change\_rate\_per\_min})$
- $0.30 \times R(\text{emotion\_transition\_rate\_per\_min})$
- $0.20 \times R(\text{non\_neutral\_ratio})$
- $0.10 \times R(\text{negative\_affect\_ratio})$

### Keyboard Component $K$ (Internal Weights = 1.0)
- $0.35 \times R(\text{backspace\_rate})$
- $0.30 \times R(\text{thinking\_pause\_rate\_per\_min})$
- $0.20 \times R(\text{mean\_thinking\_pause\_seconds})$
- $0.15 \times R(\text{max\_thinking\_pause\_seconds})$

### Mouse Component $M$ (Internal Weights = 1.0)
- $0.30 \times R(\text{scroll\_rate\_per\_min})$
- $0.25 \times R(\text{cursor\_distance\_rate\_px\_per\_sec})$
- $0.20 \times R(\text{mouse\_move\_rate\_per\_min})$
- $0.25 \times \text{clip}(1 - \text{mouse\_active\_ratio}, 0, 1)$

### AI Interaction Component $A$ (Internal Weights = 1.0)
- $0.30 \times R(\text{prompt\_rate\_per\_min})$
- $0.25 \times R(\text{reprompt\_rate\_per\_min})$
- $0.20 \times R(\text{average\_prompt\_length\_words})$
- $0.15 \times R(\text{max\_prompt\_length\_words})$
- $0.10 \times R(\text{prompt\_active\_ratio})$

---

## 4. Subjective Workload Component $N$

$$\text{nasa\_tlx\_score} = \frac{\text{mental} + \text{physical} + \text{temporal} + \text{performance} + \text{effort} + \text{frustration}}{6}$$

$$N = \text{clip}\left( \frac{\text{nasa\_tlx\_score} - 1}{9}, 0, 1 \right)$$

*Performance direction: 1 = Excellent / successful (low workload contribution), 10 = Poor / unsuccessful (high workload contribution).*

---

## 5. Independent Data Quality Score

$$\text{valid\_eye\_ratio} = \frac{\text{valid\_eye\_metric\_samples}}{\text{total\_eye\_samples}} \quad (\text{or } 0 \text{ if no samples})$$

$$Q = 0.30 \cdot \text{camera\_available\_ratio} + 0.20 \cdot \text{behavior\_available\_ratio} + 0.20 \cdot \text{mean\_tracking\_confidence} + 0.20 \cdot \text{face\_detected\_ratio} + 0.10 \cdot \text{valid\_eye\_ratio}$$

$$\text{data\_quality\_score} = 100 \times \text{clip}(Q, 0, 1)$$

---

## 6. Derived Export Datasets

1. **`question_level_component_scores.csv`**:
   Contains rate diagnostics, component scores ($E, F, K, M, A, N$), component contributions ($100 \times w \times \text{score}$), `data_quality_score`, `cognitive_load`, `formula_version`, `normalization_version`, `formula_status`, `received_at`.
2. **`session_cognitive_load.csv`**:
   Contains `questions_completed`, `total_session_duration_seconds`, mean component scores, `mean_cognitive_load`, `duration_weighted_cognitive_load`, `min_cognitive_load`, `max_cognitive_load`, `cognitive_load_std`, `highest_load_question`, `lowest_load_question`, `mean_data_quality_score`.
