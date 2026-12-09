# §1–2 Notation and Formal Problem Statement

**Owner:** Dalveer Singh (`23BQ1A6126`) | **Slide:** 10

---

## 1. Master Symbol & Shape Table

| Symbol | Meaning | Shape / Domain |
| :--- | :--- | :--- |
| $I_v$ | Normalized 3-channel mammogram tensor (grayscale replicated) | $\mathbb{R}^{3 \times H \times W}$, $(H,W) \in \{(512,344),(1024,680),(1536,1024)\}$ |
| $v \in \mathcal{V}_b$ | View slot index for breast $b=(e,\ell)$, $\ell \in \{L,R\}$ | $\{\text{iCC}, \text{iMLO}, \text{cCC}, \text{cMLO}\}$ ($V=4$) |
| $m_b$ | Binary view availability mask (missing slot $\Rightarrow 0$) | $\{0, 1\}^4$ |
| $t_b$ | Standardized clinical vector $[z_{\text{age}}, \mathbb{I}_{\text{age}}, z_{\text{den}}, \mathbb{I}_{\text{den}}]^\top$ | $\mathbb{R}^4$ |
| $X_b$ | Multi-view bilateral + tabular sample for breast $b$ | $(\{I_v\}_{v=1}^4,\, m_b,\, t_b)$ |
| $y_v, y_b, y_e$ | Malignancy label at view, laterality-breast, and exam levels | $\{0, 1\}$ |
| $c_v$ | Six binary clinical radiologist concepts (`mass`, `susp_mass`, `calc`, `susp_calc`, `arch_dist`, `dense`) | $\{0, 1\}^6$ |
| $\phi_\theta(\cdot)$ | Shared `tf_efficientnetv2_s` vision backbone ($20{,}177{,}488$ params) | $I_v \mapsto F_v \in \mathbb{R}^{d \times H' \times W'}$, $d=1280$ |
| $e_v$ | Generalized Mean ($\operatorname{GeM}_p$) pooled view embedding | $\mathbb{R}^{d}$, $d=1280$, trainable $p \in \mathbb{R}_{>0}$ |
| $e_{\text{ipsi}}, e_{\text{contra}}$ | Masked gated-attention pooled ipsilateral / contralateral features | $\mathbb{R}^{1280}$ |
| $a_b$ | Zero-bias bilateral asymmetry vector | $\mathbb{R}^{256}$ |
| $u_b$ | Missingness-aware tabular clinical MLP representation | $\mathbb{R}^{128}$ |
| $z_b, \hat{p}_b, \hat{y}_b$ | Raw breast logit, raw probability $\sigma(z_b)$, and calibrated score | $z_b \in \mathbb{R}$; $\hat{p}_b, \hat{y}_b \in [0,1]$ |
| $w_+$ | Positive class weight in BCE ($\text{Neg} / \text{Pos}$) | $4.2347$ (full pool) or $1.5000$ (`2:3` cohort) |

---

## 2. Formal Problem Statement

* **Task:** Given a breast screening/diagnostic study $X_b = (\{I_v\}_{v=1}^4, m_b, t_b)$ (or single view $I_v$ in the baseline), predict calibrated breast-level malignancy probability $\hat{y}_b \in [0, 1]$ alongside six auxiliary radiological findings $\hat{c}_v \in [0, 1]^6$ and pixel-level spatial attribution maps $L_v \in [0, 1]^{H \times W}$.
* **Data & Independence Assumptions:**
  * Views within an exam $e$ are **not** i.i.d. (same patient shares parenchyma, age, breast density, and scanner).
  * Therefore, all splits on EMBED (`15,034` images, `1,968` patients, `3,435` exams, `5,848` breasts: `1,378` Train / `291` Val / `299` Test) and RSNA (`54,706` images, `11,913` patients: `90%` Train / `10%` Val) are **strictly patient-disjoint**. No two splits share a patient ID (`empi_anon` / `patient_id`).
  * Validation and Test sets preserve clinical diagnostic mix: held-out EMBED Test has `490` exams (`185` normal screening, `161` benign biopsy, `144` malignant), with `91.7%` of breasts having both `CC` and `MLO` and `81.9%` having a contralateral breast.
* **Training Objective (Multi-Task Risk Minimization):**
  $$\min_{\Theta} \; \frac{1}{|\mathcal{D}^{(t)}|} \sum_{b \in \mathcal{D}^{(t)}} \Big[\, \mathcal{L}_{\text{breast}}\!\big(z_b,\, y_b;\, w_+\big) + \lambda_{\text{view}} \bar{\mathcal{L}}_{\text{view}}\!\big(z_{b,\text{ipsi}},\, y_b;\, w_+\big) + \lambda_c \bar{\mathcal{L}}_{\text{concept}}\!\big(\hat{c}_v,\, c_v\big) \,\Big]$$
* **Primary & Diagnostic Metrics:**
  1. **Breast-Level AUROC & AUPRC** (laterality-separated $(e,\ell)$ to remove `92.4%` bilateral Normal vs `45.8%` unilateral Malignant cardinality bias) on both Full Held-Out Test (`830` breasts) and Exact `2:3` Subset (`367` breasts / `1,055` images).
  2. **Subgroup AUROC:** `Malignant vs Normal Screening` and **`Malignant vs Benign Biopsy`** (primary diagnostic bottleneck: `0.7247` on `EXP-10B`).
  3. **Brier Score** before & after validation-fit Isotonic Regression + Concept-level AUROC/AUPRC.
* **Falsifiable Hypothesis:**  
  Replacing single-view ImageNet risk aggregation with **RSNA (`54.7k`) 4-task pretraining + orthogonal `CC/MLO` attention + zero-bias contralateral asymmetry (`bias=False`, `40%` dropout) + missingness-aware `age`/`tissueden` MLP** (`PLANB-01B`) under Rotating `2:3` sampling will increase Held-Out Test `Malignant vs Benign Biopsy` AUROC and Overall Full-Test Breast AUROC over single-view ImageNet `EXP-10B` (`0.7247` Biopsy / `0.8171` Full Breast / `0.8703` `2:3` Breast) by at least $+0.03$ to $+0.06$ AUROC across seeds (`> 3×` seed-to-seed spread), without triggering unilateral workflow shortcut leakage (`|AUROC_all - AUROC_unilat_only| < 0.02`).
