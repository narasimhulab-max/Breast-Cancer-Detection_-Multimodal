# Stage 4 (Baseline): Probability Calibration, Hierarchical Pooling, Metrics & Grad-CAM++

**Owner:** Dalveer Singh (`23BQ1A6126`) | **Slide:** 14  
*Baseline mathematics only — no Review 2 delta is included here.*

---

## Role & Tensor Shapes
* **Role:** Converts raw logit $z_v$ (with multi-scale $1.0\times$ / $1.03\times$ Test-Time Augmentation) into calibrated malignancy probability $\hat{y}_v \in [0, 1]$, aggregates views into laterality-breast and exam risk scores, quantifies calibration (`Brier`), discrimination (`AUROC`, `AUPRC`), and generates spatial saliency $L_v \in [0,1]^{H \times W}$.
* **Shapes:** $(z_v \in \mathbb{R},\; F_v \in \mathbb{R}^{1280 \times H' \times W'}) \;\longrightarrow\; (\hat{y}_b \in [0,1],\; L_v \in [0,1]^{H \times W})$.

---

## Core Baseline Equations

1. **Test-Time Augmentation & Non-Parametric Isotonic Calibration:**
   $$\hat{p}_v = \frac{1}{2}\Big(\sigma(z_v^{(1.0\times)}) + \sigma(z_v^{(1.03\times)})\Big), \qquad \hat{y}_v = g_{\text{iso}}(\hat{p}_v) = \arg\min_{g:\,\text{monotone}} \sum_{i \in \mathcal{D}_{\text{val}}} \big(g(\hat{p}_i) - y_i\big)^2$$
   where $g_{\text{iso}}:[0,1]\!\to\![0,1]$ is fit strictly on the validation cohort (undoing positive-weight logit shift from $w_+$) before freezing for held-out test evaluation.

2. **Baseline Naive Breast / Exam Max-Pooling & Brier Score:**
   $$\hat{y}_b^{\text{base}} = \max_{v \in \mathcal{V}_b^{\text{ipsi}}} \hat{y}_v, \qquad \hat{y}_e^{\text{base}} = \max_{\ell \in \{L, R\}} \hat{y}_{(e,\ell)}^{\text{base}}, \qquad \operatorname{Brier} = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2$$

3. **Grad-CAM++ Positive-Curvature Spatial Localization** (`Nantogmah et al., 2025` Eqs. 16–17 extended to `Chattopadhyay et al., 2018`):
   $$L_v^{\text{CAM++}} = \operatorname{ReLU}\!\left(\sum_{k=1}^{1280} w_k^c A^k\right), \qquad w_k^c = \sum_{i,j} \alpha_{ij}^{kc}\,\operatorname{ReLU}\!\left(\frac{\partial z_v}{\partial A_{ij}^k}\right)$$
   where $\alpha_{ij}^{kc} = \frac{\partial^2 z_v / (\partial A_{ij}^k)^2}{2\,\partial^2 z_v / (\partial A_{ij}^k)^2 + \sum_{a,b} A_{ab}^k\,\partial^3 z_v / (\partial A_{ij}^k)^3}$ upweights focal calcification clusters and indistinct mass boundaries inside the final `conv_head` tensor $A^k \in \mathbb{R}^{H' \times W'}$.

---

## Symbol Glossary (`WHERE`)
* $g_{\text{iso}}$: Pool-Adjacent-Violators isotonic regressor fitted solely on `val_df` to keep held-out `test_df` leak-free.
* $\hat{y}_b^{\text{base}}, \hat{y}_e^{\text{base}} \in [0, 1]$: Laterality-separated breast score vs. patient-exam score across left and right breasts.
* $A^k \in \mathbb{R}^{H' \times W'}$: Channel-$k$ activation map at `model.backbone.conv_head` ($1280$ channels).
* $\alpha_{ij}^{kc}$: Second/third-order pixel gradient weighting coefficients for Grad-CAM++.

---

## Worked Number Check
* **Real Held-Out Test Calibration Effect (`EXP-10B`, $2{,}127$ images):**
  * Weighted BCE ($w_+ = 1.50$) inflates probabilities upward, yielding raw $\operatorname{Brier}_{\text{pre}} = \mathbf{0.1356}$ (`EXP-06`: `0.1843`).
  * Applying validation-fit Isotonic Regression $g_{\text{iso}}$ on held-out Test lowers $\operatorname{Brier}_{\text{post}} = \mathbf{0.1193}$ ($-12.0\%$ squared probability error) without changing rank-order AUROC (`0.8171`).
* **Worked Naive Pooling Trap on Real Malignant Exam `6492645234709885` (`EXP-10B` Cell 7):**
  * Observed single-view risk: `R-CC` $= 0.816$, `R-MLO` $= 0.184$ (lesion obscured on MLO view by overlapping parenchyma!).
  * Naive `max`: $\max(0.816, 0.184) = \mathbf{0.816}$; Naive `Top-2 Avg`: $\frac{0.816+0.184}{2} = \mathbf{0.500}$ (drops risk $-31.6\%$!).
  * **Check on 4 Evaluated Test Views** (`[0.816, 0.184, 0.135, 0.059]` with labels `[1, 1, 0, 0]`):
    $$\operatorname{Brier}_{4} = \frac{(0.816-1)^2 + (0.184-1)^2 + (0.135-0)^2 + (0.059-0)^2}{4} = \frac{0.0339 + 0.6659 + 0.0182 + 0.0035}{4} = \mathbf{0.1804}$$
    Notice **`0.6659` (`92.3%` of total error)** comes from the occluded `R-MLO` view alone because it could not see `R-CC`!

---

## Sources
1. Nantogmah, M. T., Alhassan, A.-B., & Alhassan, S. (2025), *Cross-Attention Multimodal Fusion for Breast Cancer Diagnosis*, `arXiv:2508.16000`, Eqs. (16)–(17) (Grad-CAM & attribution).
2. Chattopadhyay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018), *Grad-CAM++*, IEEE WACV, Eq. (19).
3. Zadrozny, B., & Elkan, C. (2002), *Transforming Classifier Scores into Accurate Multiclass Probability Estimates*, ACM KDD (Isotonic calibration).
4. Murphy, K. P. (2022), *Probabilistic Machine Learning: An Introduction*, Ch. 5 & 6 (ROC, PR, and Brier proper scoring rule).
