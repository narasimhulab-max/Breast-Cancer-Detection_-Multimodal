# Novelty & Prior-Art Search Log (`docs/novelty_search.md`)

**Date of Fresh Targeted Search:** `09-12-2026`  
**Project Track (Review 2 Active Pipeline):** Explainable Bilateral Multi-View & Clinical Metadata Fusion for Breast Cancer Classification on EMBED (with RSNA 54.7k Domain Pretraining)  
**Repositories & Search Engines Queried:** arXiv (cs.CV / eess.IV), Google Scholar / Web Academic Index, Nature Scientific Reports / Scientific Data  

---

## 1. Exact Search Queries Executed (`09-12-2026`)

1. **Query 1 (Concept Bottleneck + Bilateral + Sampling on EMBED):**  
   `"EMBED" mammography "concept bottleneck" OR "rotating" OR "negative sampling" "bilateral" 2024 2025 2026`
2. **Query 2 (RSNA Pretraining -> EMBED Multi-View & Metadata Fusion):**  
   `"RSNA" pretraining "EMBED" mammography bilateral multi-view metadata fusion AUROC arXiv 2024 2025 2026`
3. **Query 3 (Benign Biopsy vs. Malignant Discrimination + Multimodal XAI):**  
   `mammography "benign biopsy" vs "malignant" classification bilateral multi-view metadata fusion arXiv 2024 2025 2026`

---

## 2. Closest Prior Works Examined

| Paper / Source | Venue / Identifier & Year | What It Does | Dataset & Evaluation Setup | What It Leaves Open for Our Work |
| :--- | :--- | :--- | :--- | :--- |
| **Nantogmah, Alhassan & Alhassan** (Closest Comparison Paper) | *Cross-Attention Multimodal Fusion for Breast Cancer Diagnosis: Integrating Mammography and Clinical Data with Explainability*, `arXiv:2508.16000`, 2025 | Fuses single-view ResNet-50 mammogram ROI embeddings with categorical clinical attributes via bidirectional Co-Attention / Cross-Attention, modality dropout, Grad-CAM, SHAP, and LIME. | CBIS-DDSM curated mass (`1,231/361`) and calcification (`1,227/284`) ROI crops; reports standard ROC-AUC / F1 on pre-cropped ROIs. | Operates strictly on cropped single-view ROIs (loses full-field parenchymal context); has **no** ipsilateral `CC+MLO` attention pooling, **no** zero-bias bilateral contralateral asymmetry `|L-R|`, **no** 54.7k RSNA domain pretraining, and **no** BI-RADS 6-concept bottleneck. |
| **Ghosh et al. (`Mammo-FM`)** | *Mammo-FM: Breast-specific foundational model for Integrated Mammographic Diagnosis, Prognosis, and Reporting*, `arXiv:2512.00198v3`, 2025/2026 | Contrasts high-resolution (`1520x912`) EfficientNet-B5 mammogram views with ModernBERT radiology reports across EMBED, UPMC, BU, and Mayo Clinic; evaluates frozen representations with MIRAI / AsymMIRAI distillation. | EMBED prior-screening cohort (BI-RADS 4/5/6 180-day prior vs BI-RADS 1/2), VinDr-Mammo (`N=5,000`), RSNA (`N=11,913`). | Excludes diagnostic `benign_biopsy` cohorts and structured clinical age/density tabular covariates; relies on large private paired report corpora (UPMC/Mayo Clinic) rather than public RSNA 4-task supervision; freezes image encoder for downstream risk aggregation instead of end-to-end zero-bias bilateral + concept fusion. |
| **Du, Onofrey & Dvornek (`MaMA`)** | *Multi-View and Multi-Scale Alignment for Contrastive Language-Image Pre-training in Mammography*, `arXiv / IPMI`, 2024/2025 | Aligns multi-view (`CC`, `MLO`) and multi-scale visual features with text reports via vision-language contrastive learning. | Evaluated on EMBED and RSNA-Mammo (`N=11,913`). | Uses image-report contrastive pretraining rather than supervised RSNA 4-task pretraining (`cancer`, `biopsy`, `BIRADS_0`, `dense`); does not combine a 6-concept bottleneck, rotating `2:3` hard-negative sampling, or unilateral-safe zero-bias asymmetry projection. |
| **Iniyan et al. (`CVFBJTL-BCD`)** (Review 1 Registered Base) | *Enhanced breast cancer diagnosis through integration of computer vision with fusion based joint transfer learning using multi modality medical images*, *Scientific Reports* `14:28376`, 2024 | Integrates ResNet-50 / VGG-16 / Stacked Autoencoder with Horse Herd Optimization across BreakHis histopathology and BUSI ultrasound images. | Unpaired public histopathology (BreakHis) + ultrasound (BUSI). | Contains **no mammography**, pairs unpaired cohorts across separate patients (high shortcut/source-leakage risk, flagged and dropped in our Review 2 scope refinement), and provides no concept bottleneck or bilateral asymmetry model. |

---

## 3. Search Verdict (`09-12-2026`)

No retrieved paper combines:
1. **Unpaired-leakage-free patient-grouped EMBED 15k cohort (`15,034` images, `1,968` patients)** with an **Epoch-wise Rotating `2:3` Negative-Pool Cohort Builder** (retaining 100% malignant and contralateral views while rotating unseen `benign_biopsy` and `normal_screening` controls every ~3.6–4.1 epochs),
2. **Public 4-task RSNA (`54,706` images) domain pretraining** (`cancer`, `biopsy`, `BIRADS==0`, `dense`),
3. **Gated `CC+MLO` orthogonal attention + Zero-Bias Contralateral Asymmetry (`bias=False` with `40%` contralateral dropout — mathematically zero when unilateral to eliminate workflow cardinality leakage)** + missingness-aware `age`/`tissueden` MLP, and
4. **Joint 6-concept radiologist bottleneck supervision + Grad-CAM++ + Isotonic calibration** explicitly audited against `Malignant vs Normal Screening` and `Malignant vs Benign Biopsy` subgroups.

Not finding an exact match in public literature is **not** proof of global novelty; this dated search log documents what we compared against before locking Review 2 hypotheses and experiments.
