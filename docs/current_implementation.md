# Current Implementation & Review 2 Progress Status (`docs/current_implementation.md`)

**Last Updated:** `09-12-2026`  
**Batch:** `AIML-A3` (`Dalveer Singh 23BQ1A6126`, `Chakrala Venkat 23BQ1A6119`, `Chinthala Lavanya 24BQ5A6122`, `Ettela Maneesh 23BQ1A6134`)  
**Guide:** Dr. N. Balayesu, Associate Professor, CSM, VVIT  

---

## 1. Scope Evolution Since Review 1 (`16-09-2026` $\rightarrow$ `09-12-2026`)
At Review 1, our registration abstract targeted an Adaptive Cross-Modal Foundation Transformer (ACMFT) spanning **unpaired mammography + ultrasound (BUSI) + clinical metadata**, modeled after Iniyan et al. (*Sci. Rep.*, 2024). While auditing our early pipelines and data splits between Review 1 and Review 2, we discovered two critical engineering blockers:
1. Pairing unpaired external datasets (e.g., matching unrelated BUSI ultrasound patients to mammography patients) creates synthetic multimodal inputs susceptible to dataset-source shortcuts rather than genuine intra-patient pathology correlation.
2. Within true single-source clinical mammography (**EMBED 15k**), standard single-view CNN baselines (`EXP-00`–`03`) plateaued at `~0.758–0.782` Val AUROC and collapsed under duplicate oversampling or uniform learning rates.

**Review 2 Active Engineering & Mathematical Scope:**  
We therefore tightened our core quantitative contribution on real **paired intra-patient imaging + clinical metadata**:
* **Curated 15,034-image EMBED Cohort** (`1,968` patients, `3,435` exams, patient-disjoint `Train/Val/Test`), enriched with **6 radiologist BI-RADS concepts** (`has_mass`, `suspicious_mass`, `has_calc`, `suspicious_calc`, `arch_distortion`, `dense_breast`), **age**, and **tissue density**.
* **RSNA (`54,706` images, `11,913` patients) Stage-1 4-task pretraining** (`cancer`, `biopsy`, `BIRADS==0`, `dense`).
* **Unilateral-Safe 4-View Bilateral + Metadata Fusion (`PLANB-01B`)** with gated `CC+MLO` attention and **zero-bias** (`bias=False`) contralateral asymmetry projection.

*(Cross-modal ultrasound fusion remains scoped cleanly as a clinically paired Phase-3 / future MoE extension only after completing rigorous within-patient mammography fusion.)*

---

## 2. Implemented & Verified Baseline Experiments (`EXP-00` through `EXP-10B` + `EXP-06`)

All baseline experiments below have completed end-to-end training on Kaggle GPUs (`T4`/`P100`) and held-out EMBED Test evaluation (`2,127` images / `490` exams / `830` breasts):

| Experiment | Configuration Summary | Peak Val Breast/Img AUROC | Held-Out Test Img / Breast AUROC (Full) | Held-Out `2:3` Breast AUROC | Subgroup (`Malig vs Normal` / `Malig vs Benign Biopsy`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `EXP-00..03B` | Uniform LR, AvgPool, CoarseDropout, ConvNeXtV2-Tiny (`2e-4`) | `0.5014 – 0.7823` | — | — | — | Diagnosed oversampling / lesion-erasure / GRN collapse |
| **`EXP-04`** | **True Shuffle + Weighted BCE (`4.23`) + `GeM(3.0)` + Cosine `1e-4` + TTA (`1024×680`)** | `0.7897` | **`0.8190`** (Exam `0.7287`, Brier `0.1186`) | — | — | **Master Full-Pool Baseline** |
| `EXP-05 / 05B` | Unscaled & Balanced `12×` Binary Focal Loss (`V2-S`, `1024×680`) | `0.7710` / `0.7814` | `0.7947` / `0.7954` | — | — | Retired (Weighted BCE superior; `EXP-05` exposed `-0.0912` unilateral exam drop) |
| `EXP-08` | `convnext_small` (`49.5M`, LayerNorm, `1024×680`) | `0.7693` | `0.7951` (ArchDist `0.8105`) | — | — | Completed (`arch_distortion` record, ensemble candidate) |
| `EXP-09A / 09B` | Static `2:3` Cohort (`5,135` imgs) @ `1024×680` / `1536×1024` | `0.7591` / `0.7648` | `0.7956` / `0.8057` | `0.8169` / `0.8350` | — | Proved `1536×1024` gain; exposed `-5,617` lost negatives |
| `EXP-10A` | **Rotating `2:3` Pool (`10,752` total)** @ `1024×680` (`V2-S`) | `0.7860` | `0.8132` (Exam `0.7215`) | `0.8508` (`2:3` Exam `0.8208`) | — | Cured Ep-2 overfit |
| **`EXP-10B`** | **Rotating `2:3` + Native `1536×1024` (`V2-S`, `grad_ckpt`)** | **`0.7927` (`0.7926` Br)** | **`0.8171` (Pre-Brier `0.1356`→`0.1193`)** | **`0.8703` (`2:3` Exam `0.8532`)** | **`0.8857`** / **`0.7247`** | **Adopted Single-View Winner** |
| `EXP-06` | Rotating `2:3` + `tf_efficientnetv2_m` (`52.87M`) @ `1024×680` | `0.7713` | `0.8143` (Pre-Brier `0.1843`) | `0.8484` | **`0.8863`** / **`0.7143`** | Proved parameter scaling alone is saturated |

---

## 3. Ready for Review 3 Execution (Pre-Registered in Review 2)
* **`PLANB-01A`:** Stage-1 RSNA (`54,706` mammograms, `512×344`, 4-task loss) $\rightarrow$ Stage-2 EMBED `EXP-10B` (`1536×1024`). Isolates pure domain pretraining gain over ImageNet (`0.7247` Biopsy baseline).
* **`PLANB-01B`:** Stage-1 RSNA $\rightarrow$ Stage-2 `BilateralBreastFusionNet` (`20,688,666` params, `1024×680`, `CC+MLO` attention + zero-bias `|L-R|` + `age`/`tissueden` MLP). Evaluates full Review 2 delta across 3 seeds against `EXP-10B`.
