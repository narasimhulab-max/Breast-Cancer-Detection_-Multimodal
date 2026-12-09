# Stage 1 (Baseline): Data Preparation, Normalization & Cohort Split

**Owner:** Chakrala Venkat (`23BQ1A6119`) | **Slide:** 11  
*Baseline mathematics only — no Review 2 delta is included here.*

---

## Role & Tensor Shapes
* **Role:** Maps variable-aspect single-channel mammogram arrays and unaligned exam tables into standardized 3-channel tensors $I_v$ over patient-disjoint Train / Validation / Test partitions, and derives the inverse-prevalence BCE positive weight $w_+$.
* **Shapes:** Raw PNG image $I^{\text{raw}} \in \{0,\dots,255\}^{H_0 \times W_0}$ $\;\longrightarrow\;$ $I_v \in \mathbb{R}^{3 \times H \times W}$ with $(H,W) = (1024, 680)$ in the baseline (`EXP-04`), split strictly on `empi_anon` ($10{,}752$ Train / $2{,}155$ Val / $2{,}127$ Test).

---

## Core Baseline Equations

1. **Aspect Resize & ImageNet Channel Standardization** (Gonzalez & Woods, Ch. 2; Mammo-FM §2.1):
   $$I_v[c, r, s] = \frac{\tilde{I}[r, s] / 255.0 - \mu_c}{\sigma_c}, \qquad c \in \{1, 2, 3\}$$
   where $\tilde{I} = \operatorname{Resize}_{H \times W}(I^{\text{raw}})$, $\mu = (0.485, 0.456, 0.406)$, and $\sigma = (0.229, 0.224, 0.225)$.

2. **Patient-Disjoint Partition Constraint:**
   $$P_{\text{train}} \cap P_{\text{val}} = \emptyset, \quad P_{\text{train}} \cap P_{\text{test}} = \emptyset, \quad P_{\text{val}} \cap P_{\text{test}} = \emptyset$$
   where $P_s = \{\operatorname{empi}(i) : i \in \mathcal{D}_s\}$ denotes unique patient identifiers across Train ($1{,}378$), Val ($291$), and Test ($299$) cohorts ($1{,}968$ total patients, $3{,}435$ exams).

3. **Inverse-Prevalence Positive Class Weight** (Baseline static pool `EXP-04`):
   $$w_+ = \frac{N_-}{N_+}$$
   where $N_+$ and $N_-$ are counts of malignant ($y_v=1$) and non-cancer ($y_v=0$) images in $\mathcal{D}_{\text{train}}$.

---

## Symbol Glossary (`WHERE`)
* $I^{\text{raw}} \in [0, 255]^{H_0 \times W_0}$: 8-bit PNG intensity array (converted 3-channel RGB-replicated).
* $\mu_c, \sigma_c \in \mathbb{R}$: ImageNet-21k per-channel mean and standard deviation constants.
* $\operatorname{empi}(i)$: Anonymized EMBED patient identifier (`empi_anon`).
* $N_+, N_- \in \mathbb{Z}_{>0}$: Malignant and non-cancer image counts in the training partition.

---

## Worked Number Check (`EXP-04` Full Train Pool)
* On `embed_breast_cancer_preprocessed/train.csv` ($10{,}752$ images across $1{,}378$ patients):
  * $N_+ = 2{,}054$ malignant images (`19.10%`)
  * $N_- = 8{,}698$ non-cancer images (`80.90%` — `4,902` normal screening, `2,893` benign biopsy, `903` contralateral negative views)
  * **Computed positive class weight:**
    $$w_+ = \frac{8{,}698}{2{,}054} = \mathbf{4.2347} \;\; (\approx 4.23)$$
* **Pixel Intensity Normalization Check:** A dense pixel $\tilde{I}[r,s] = 190$ in channel $c=1$ ($\mu_1 = 0.485, \sigma_1 = 0.229$) maps to:
  $$I_v[1,r,s] = \frac{190 / 255.0 - 0.485}{0.229} = \frac{0.7451 - 0.485}{0.229} = \mathbf{+1.1358}$$

---

## Sources
1. Ghosh et al. (2025/2026), *Mammo-FM*, `arXiv:2512.00198v3`, §2.1 & §2.3 (High-resolution mammogram scaling & patient-disjoint cohort construction).
2. Jeong et al. (2023), *The EMory BrEast imaging Dataset (EMBED)*, *Radiology: Artificial Intelligence*, `5(3)`.
3. Gonzalez, R. C., & Woods, R. E. (2018), *Digital Image Processing*, 4th Ed., Ch. 2–3 (Grayscale intensity rescaling & interpolation).
