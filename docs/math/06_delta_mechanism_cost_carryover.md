# Checkpoints 1–4: The Exact Delta, Mechanism, Dated Prediction, Derived Cost & Carry-Over

**Owners (Slide 23):** Dalveer Singh (`23BQ1A6126`) & Chinthala Lavanya (`24BQ5A6122`) [Delta + Cost] · Chakrala Venkat (`23BQ1A6119`) & Ettela Maneesh (`23BQ1A6134`) [Mechanism, Prediction + Carry-over]  
**Slides:** 15–21

---

## Checkpoint 1 · Exact Mathematical Delta (`Slides 15–16`)

### 1.1 Baseline Equation (Nantogmah et al., 2025 Single-View Equivalent / `EXP-10B` Baseline)
$$z_b^{\text{base}} = \max_{v \in \mathcal{V}_b^{\text{ipsi}}} \Big( w_c^\top \operatorname{GeM}_p\!\big(\phi_{\theta_{\text{ImgNet}}}(I_v)\big) + b_c \Big)$$

### 1.2 Proposed Equation (`PLANB-01B`)
* **`BLUE` = Known prior-work adaptations:** RSNA 4-task backbone pretraining ($\theta_{\text{RSNA}}$ over $54{,}706$ mammograms), Masked Gated-Attention CC/MLO view pooling $e_{\text{ipsi}}$ (Ilse et al., 2018), and Missingness-Aware Tabular MLP $u_b = \operatorname{MLP}_{\text{tab}}(t_b)$ (Nantogmah et al., 2025).
* **`ORANGE` = Our exact structural + sampling additions:**
  1. **Zero-Bias Gated Contralateral Discrepancy Block:**
     $$a_b = \operatorname{GELU}\!\Big(W_{\text{asym}} \cdot g_{\text{drop}}\,\mathbb{I}_{\text{con}}\,\big|e_{\text{ipsi}} - e_{\text{contra}}\big|\Big), \qquad W_{\text{asym}} \in \mathbb{R}^{256 \times 1280} \;\text{(`bias=False`)}$$
     where $g_{\text{drop}} \sim \operatorname{Bernoulli}(0.60)$ during training (`contra_drop_p = 0.40`, `1.0` at evaluation) and $\mathbb{I}_{\text{con}} \in \{0, 1\}$ indicates whether valid contralateral images exist in $m_b$.
  2. **Epoch-Wise Rotating `2:3` Hard-Negative Pool $\mathcal{D}_b^{(t)}$ (`pos_weight = 1.50`):** Every epoch keeps 100% of positive (`742`) and contralateral negative (`362`) breasts while sliding a permutation pointer across all `1,124` benign-biopsy (`275`/ep) and `1,946` normal-screening (`476`/ep) breasts ($\frac{3070}{751} = 4.09$ epochs per full cycle; image level $\frac{7795}{2178} = 3.58$ epochs/cycle).
  3. **Fused Breast Logit (`PLANB-01B`):**
     $$z_b^{\text{ours}} = w_b^\top \Big[\, \underbrace{e_{\text{ipsi}}^{\text{RSNA}}}_{\text{blue}} \;\Big\|\; \underbrace{\operatorname{GELU}\!\big(W_{\text{asym}}\,g_{\text{drop}}\,\mathbb{I}_{\text{con}}\,|e_{\text{ipsi}}^{\text{RSNA}} - e_{\text{contra}}^{\text{RSNA}}|\big)}_{\text{orange}} \;\Big\|\; \underbrace{\operatorname{MLP}_{\text{tab}}(t_b)}_{\text{blue}} \,\Big] + b_b$$

* **Level 2 Check ("Remove the change $\rightarrow$ exact baseline"):**
  * Setting $W_{\text{asym}} \to 0$ removes the contralateral asymmetry pathway (guaranteed exact zero vector $a_b = 0$ even without dropout because `bias=False` and $\operatorname{GELU}(0) = 0$!).
  * Setting $w_{\text{attn}} \to \max$, $u_b \to 0$, $\theta_{\text{RSNA}} \to \theta_{\text{ImgNet}}$, and $\mathcal{D}_b^{(t)} \to \mathcal{D}_{\text{static}}$ returns identically to $z_b^{\text{base}}$.

### 1.3 Why Every Unchanged Part Stays & Single-Variable Ablation Map
* **`tf_efficientnetv2_s` (`20.18M`) stays:** Scaling to `V2-M` (`52.87M`) in `EXP-06` dropped `2:3` Breast (`0.8484` vs `0.8703`), worsened raw Brier (`0.1843` vs `0.1356`), and lowered `Benign Biopsy` AUROC (`0.7143` vs `0.7247`).
* **`GeM (p=3.0)` stays:** Raised Ep-1 Val AUROC from `0.755` (`Avg`) to `0.782` (`EXP-03A`) while isolating sparse microcalcifications.
* **6-Concept + Weighted BCE stays:** Focal loss (`EXP-05/05B`) trailed Weighted BCE (`0.795` vs `0.819`), while the 6-concept head delivers validated radiological rationales (`dense_breast 0.948`, `suspicious_mass 0.856`, `suspicious_calc 0.848`).

| Ablation Row | Isolated Factor | Tested Metric Target | Status (Review 2 $\rightarrow$ Review 3) |
| :--- | :--- | :--- | :--- |
| Baseline (`EXP-09B`) | Static `2:3` `V2-S` (`1536×1024`) | `0.8057` Full Img / `0.8350` `2:3` Breast | Completed |
| + Rotating `2:3` Pool (`EXP-10B`) | Removes discarded `5,617` negatives | `0.8171` Full / `0.8703` `2:3` Breast / `0.7247` Biopsy | Completed |
| + RSNA 54.7k Stage-1 (`PLANB-01A`) | Isolates mammography pretrain vs ImageNet | Compare vs `EXP-10B` (`3` seeds) | Ready for Review 3 run |
| + `CC/MLO` Attn + Zero-Bias `|L-R|` + `Age/Den` (`PLANB-01B`) | Isolates bilateral & clinical fusion | Bilateral vs Unilateral & Benign Biopsy (`3` seeds) | Ready for Review 3 run |

---

## Checkpoint 2 · Mechanism & Dated Prediction (`Slides 17–18`)

* **What Is Wrong With the Baseline:**
  1. Single-view $\max$ ignores orthogonal confirmation when a mass is clear on `CC` (`81.6%`) yet glandularly masked on `MLO` (`18.4%`, Case `6492645234709885`).
  2. ImageNet representations score `0.8857` on `Malignant vs Normal`, yet stall at **`0.7247`** on **`Malignant vs Benign Biopsy`** (`60.3%` of `2:3` negatives are hard `benign_biopsy` + contralateral views!).
  3. Standard concatenated bilateral blocks (`[e_ipsi || e_contra]`) leak unilateral missingness ($45.8\%$ malignant exams are unilateral vs only $7.6\%$ of normal screening exams!).
* **Two-Step Mathematical Mechanism:**
  1. Masked view attention $w_v = \frac{\exp(s_v) m_v}{\sum_j \exp(s_j) m_j}$ prioritizes clear `CC`/`MLO` views (`w_CC = 0.818`, `w_MLO = 0.182` for scores `[1.2, -0.3]`) while safely collapsing to single-view identity when one view is missing.
  2. Because `asym_proj` has `bias=False` and $\operatorname{GELU}(0)=0.0$, unilateral exams satisfy $\mathbb{I}_{\text{con}}=0 \Rightarrow a_b \equiv \mathbf{0} \in \mathbb{R}^{256}$, **provably contributing zero shift** when bilateral symmetry is absent, while amplifying genuine focal asymmetry $|e_{\text{ipsi}} - e_{\text{contra}}|$ when bilateral views exist (`81.9%` of test breasts) alongside the $+6.16$-year `malignant` vs `benign_biopsy` age prior (`60.23` vs `54.07` yrs).
* **Dated Pre-Registration Prediction (`09-12-2026`, GitHub Issue #[pending creation]):**
  1. **`PLANB-01B` raises `Malignant vs Benign Biopsy` AUROC** from `0.7247` (`EXP-10B`) by `$+0.04$ to $+0.07$` (`0.765–0.795`).
  2. **Overall Full-Test Breast AUROC rises** from `0.8171` to `$0.855–0.885$` (`2:3` Breast `$0.8703 \to 0.90+$`), with largest lift on **bilateral breasts with both `CC+MLO`** (`81.9%` of test breasts).
  3. **We Doubt the Mechanism If:** (a) bilateral-masked AUROC drops back below `EXP-10B` (`< 0.817`), OR (b) unilateral-only performance spikes via workflow leakage while masked contralateral ablation (`contra_drop=1.0`) collapses below ImageNet baseline (`< 0.80`).

---

## Checkpoint 3 · Derived Cost (`Slide 19`, Verified Exact via PyTorch Profiling)

### Exact Parameter Derivation
* Backbone `φ_θ` (`tf_efficientnetv2_s`): `20,177,488`
* GeM (`p`): `1`
* Aux heads (`concept_head`: $1280\times 6 + 6 = 7{,}686$; `view_cancer_head`: $1280\times 1 + 1 = 1{,}281$): `8,967`
  $\Rightarrow$ **Baseline (`EXP-10B`):** **`20,186,456`** params (`80.75 MB` FP32).
* Added Fusion Heads (`PLANB-01B`):
  * `view_attn` ($1280\to 128\to 1$): $(1280\times 128 + 128) + (128\times 1 + 1) = \mathbf{164{,}097}$
  * `asym_proj` ($1280\to 256$, `bias=False`): $1280 \times 256 = \mathbf{327{,}680}$
  * `tab_mlp` ($4\to 64 \to \text{LN} \to 128$): $(4\times 64+64) + (64+64) + (64\times 128+128) = \mathbf{8{,}768}$
  * `breast_head` ($1664\to 1$): $1664 + 1 = \mathbf{1{,}665}$
  * **Total Delta Params:** **`+502,210`** (`+2.49%`) $\Rightarrow$ **Total `PLANB-01B`:** **`20,688,666`** params (`82.75 MB` FP32).

### Exact Compute & Memory Derivation
* `Conv2d + Linear` MACs scale linearly with the number of active input views $V_{\text{valid}} \le 4$:
  $$\text{Exam MACs} = V_{\text{valid}} \times \text{MACs}_{\text{backbone}}(H \times W) + \text{MACs}_{\text{fusion\_heads}}$$
* Per-view `V2-S` at $1024\times 680$: `39.883 G-MACs` (`79.77 G-FLOPs`, `492.3M` act. elems = `984.55 MB` FP16); at $1536\times 1024$ (`EXP-10B`): `89.184 G-MACs` (`178.37 G-FLOPs`, `2,197.56 MB` FP16).
* Fusion head overhead per breast: only `~0.99 M-MACs` (`< 0.003%` of backbone!).
* Full 4-view exam (`V = 4` @ $1024\times 680$): `4 × 39.883G + 0.001G = 159.535 G-MACs` (`319.07 G-FLOPs`), **which is $2.24\times$ cheaper per 4-view exam than evaluating `EXP-10B` (`1536×1024`) over 4 separate views (`356.74 G-MACs`)!**
* Raw FP16 activations without checkpointing (`bs = 2` breasts $\times 4$ views): `7.88 GB` FP16; enabling `grad_checkpointing` reduces stored activations to $O(\sqrt{L})$ to fit Kaggle T4 `16 GB` VRAM safely.
* **Wall-Clock Latency:** To be benchmarked on Kaggle T4 (both ms/exam and throughput; note FLOPs and wall-clock time can diverge due to valid-view dynamic batching and PyTorch activation checkpoint recomputation).

---

## Checkpoint 4 · Domain Carry-Over & Computed Finding (`Slides 20–21`)

| Source Paper Setting Assumed ($X$: Natural / Single-View CBIS-DDSM / Prior-Screen FM) | Our EMBED + RSNA Diagnostic Setting Has ($Y$, Measured Numbers) | Consequence & Design Modification |
| :--- | :--- | :--- |
| Equal view counts & single-ROI crops (no unilateral vs bilateral workflow asymmetry) | On `test.csv` (`490` exams), `92.4%` (`171/185`) of `normal_screening` exams are bilateral vs **`45.8%` (`66/144`) of `malignant` exams unilateral**! | Naive exam `max` leaks workflow cardinality (`EXP-05` drops **-0.0912 AUROC**, `0.7946 -> 0.7034`). **Fix:** Evaluate & train on laterality breasts (`PLANB-01B`) + `bias=False` asymmetry. |
| Negatives are predominantly healthy tissue; `50/50` balanced (`CBIS`) | `1:4.23` raw skew, yet **`48.9%` Full (`834/1705`)** and **`60.3%` `2:3` (`382/633`)** of test negatives are **hard `benign_biopsy` or contralateral breasts**! | Models trained on ImageNet score `0.8857` Malig vs Normal yet drop to **`0.7247`** on `Malig vs Benign Biopsy`. **Fix:** Rotating `2:3` sampler + RSNA `4`-task pretrain (`1,811` benign biopsies) + `age`/`tissueden` MLP. |
| Single-image sufficiency without orthogonal projection pairing | Malignant case `6492645234709885` (`EXP-10B`): `R-CC = 81.6%` (`has_mass 93.7%`) vs `R-MLO = 18.4%` (`NEGATIVE`). Overall `91.6%–91.7%` of EMBED breasts have both `CC+MLO`. | Single-view pooling fails when dense parenchyma hides a lesion in 1 view. **Fix:** Masked gated-attention `CC+MLO` fusion (`view_attn`). |
| General ImageNet filters / Uniform clinical covariates | Benign biopsy patients mean **`54.07` yrs** vs Malignant **`60.23` yrs** (`+6.16` yrs gap; Age-only Test Breast AUROC = `0.5715`). | Combining demographic priors (`age_z`, `td_z`) with missingness indicators disambiguates benign proliferative changes from older-onset malignancies without crashing on missing values. |
