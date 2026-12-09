# Math Notebook (`docs/math/`) — Batch AIML-A3

**Project Title:** Explainable Multimodal Foundation Model for Early Breast Cancer Diagnosis through Mammography, Ultrasound and Clinical Metadata using Vision Foundation Models and Mixture of Experts  
**Review 2 Active Pipeline Focus:** RSNA-Pretrained Bilateral Multi-View (`CC+MLO`, Zero-Bias `|L-R|`) & Clinical Metadata Fusion with 6-Concept Bottleneck on EMBED 15k  
**Batch ID:** `AIML-A3` | **Guide:** Dr. N. Balayesu (`Associate Professor, CSM, VVIT`) | **Date:** `09-12-2026`

---

## Section Index & Team Ownership (Matches Review 2 Slide 23)

Each team member owns the full Level 1 & Level 2 derivation (equations, tensor shapes, parameter counts, and worked numerical checks) for their assigned section and can present it unaided at the whiteboard.

| Section File | Covers | Review 2 Deck Slides | Primary Owner (Regd. No.) |
| :--- | :--- | :--- | :--- |
| [01_notation_and_formal_problem.md](./01_notation_and_formal_problem.md) | Master symbol table, tensor shapes, formal problem specification, falsifiable hypothesis | Slide 10 | **Dalveer Singh (`23BQ1A6126`, TL)** |
| [02_stage1_data_and_cohort.md](./02_stage1_data_and_cohort.md) | Stage 1 (Baseline): Image normalization, patient-grouped splits, class balance & `1:4.23` prior weighting | Slide 11 | **Chakrala Venkat (`23BQ1A6119`)** |
| [03_stage2_backbone_and_gem.md](./03_stage2_backbone_and_gem.md) | Stage 2 (Baseline): `tf_efficientnetv2_s` spatial feature extraction (`stride 32`) & Generalized Mean (`GeM`) pooling | Slide 12 | **Chinthala Lavanya (`24BQ5A6122`)** |
| [04_stage3_loss_and_optimization.md](./04_stage3_loss_and_optimization.md) | Stage 3 (Baseline): Decoupled cancer + 6-concept logits, Weighted BCE objective, AdamW + Cosine LR update | Slide 13 | **Ettela Maneesh (`23BQ1A6134`)** |
| [05_stage4_calibration_eval_xai.md](./05_stage4_calibration_eval_xai.md) | Stage 4 (Baseline): Isotonic probability calibration, image/breast/exam pooling, AUROC/AUPRC/Brier & Grad-CAM++ | Slide 14 | **Dalveer Singh (`23BQ1A6126`, TL)** |
| [06_delta_mechanism_cost_carryover.md](./06_delta_mechanism_cost_carryover.md) | Checkpoints 1–4: Exact Delta equation, ablation isolation, 2-step mechanism + dated prediction, hand-derived Cost, & X→Y carry-over audit | Slides 15–21 | **All 4 Members** *(Delta/Cost: Dalveer & Lavanya; Mechanism/Prediction/Carry-over: Venkat & Maneesh)* |

---

## Color & Notation Convention
* **One notation for the whole pipeline:** Every symbol keeps the exact same definition and tensor shape across Slides 9–23 and Files `01`–`06`.
* **Baseline First:** Files `02`–`05` document the leak-free single-view baseline (`EXP-04` / base method equivalents) without mixing in proposed `PLANB-01B` changes.
* **Change Isolation (File `06`):** Our proposed additions are isolated explicitly from prior-work components so setting $\text{Delta} \to 0$ recovers the exact single-view baseline equation.
