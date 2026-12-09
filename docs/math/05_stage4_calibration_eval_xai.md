# Stage 4 (Baseline): Breast Pooling & AUROC / AUPRC Evaluation

**Owner:** Dalveer Singh (`23BQ1A6126`) | **Slide:** 14  
*Focused directly on intuitive view-to-breast pooling and AUROC / AUPRC ranking metrics.*

---

## Role & Tensor Shapes
* **Role:** Combines single-view risk probabilities $p_v$ into a per-breast score $p_b$, then evaluates model discrimination threshold-independently using **AUROC** and **AUPRC**.
* **Shapes:** $\{p_v\}_{v \in \text{breast}} \in [0,1]^{|\mathcal{V}|} \;\longrightarrow\; p_b \in [0,1] \;\longrightarrow\; (\operatorname{AUROC},\; \operatorname{AUPRC}) \in [0,1]^2$.

---

## Core Baseline Equations (AUROC & AUPRC Focus)

1. **Single-View Breast Pooling (& Test-Time Averaging):**
   $$p_b^{\text{base}} = \max_{v \in \mathcal{V}_{\text{ipsi}}} p_v, \qquad p_e^{\text{base}} = \max_{\ell \in \{L, R\}} p_{(e,\ell)}^{\text{base}}$$
   *(Note: Taking `max` across Left + Right exams leaks `92.4%` bilateral Normal vs `45.8%` unilateral Malignant view counts, motivating our Review 2 laterality fix.)*

2. **AUROC (Area Under ROC Curve — Pairwise Ranking Probability):**
   $$\operatorname{AUROC} = \int_0^1 \operatorname{TPR}(\operatorname{FPR})\,d(\operatorname{FPR}) = P\big(p^+ > p^-\big)$$
   Measures the probability that a randomly chosen malignant scan scores higher than a random non-cancer scan (`0.50` = random guess, `1.00` = perfect separation).

3. **AUPRC (Area Under Precision–Recall Curve — Class-Skew Sensitive):**
   $$\operatorname{AUPRC} = \sum_n (R_n - R_{n-1})\,P_n$$
   where $R_n$ is Recall and $P_n$ is Precision at threshold $n$. Under `1:4` EMBED test skew (`19.8%` positives), random guessing achieves only `AUPRC ≈ 0.20`, so AUPRC penalizes false positives far more sharply than AUROC.

---

## Worked Number Check (`4` Ranked Scans)
Suppose 4 scans sorted by predicted risk are **`[0.90 (Pos), 0.70 (Neg), 0.60 (Pos), 0.20 (Neg)]`**:
* **AUROC:** There are $2 \times 2 = 4$ `(Pos, Neg)` pairs:
  1. `(0.90, 0.70)` ✓
  2. `(0.90, 0.20)` ✓
  3. `(0.60, 0.70)` ✗ *(inverted)*
  4. `(0.60, 0.20)` ✓  
  $\Longrightarrow\; \operatorname{AUROC} = 3 / 4 = \mathbf{0.750}$
* **AUPRC:**
  * At top-1 (`R = 0.50`, `1 TP / 1 pred`): Precision $P_1 = \mathbf{1.00}$
  * At top-3 (`R = 1.00`, `2 TP / 3 preds`): Precision $P_2 = 2/3 = \mathbf{0.667}$  
  $\Longrightarrow\; \operatorname{AUPRC} = (0.50 - 0)\times 1.00 + (1.00 - 0.50)\times 0.667 = \mathbf{0.833}$

*(Optional visual explainability maps and probability calibration curves are retained as engineering visualization utilities in the notebooks; core Review 2 quantitative evaluation tracks AUROC & AUPRC.)*

---

## Sources
1. Hanley, J. A., & McNeil, B. J. (1982), *The Meaning and Use of the Area under a ROC Curve*, *Radiology* 143(1).
2. Davis, J., & Goadrich, M. (2006), *The Relationship Between Precision–Recall and ROC Curves*, ICML.
3. Murphy, K. P. (2022), *Probabilistic Machine Learning: An Introduction*, Ch. 5.
