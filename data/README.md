# Dataset Documentation & Privacy Protocol (`data/README.md`)

Raw clinical mammography images, DICOM headers, and patient CSV splits are **excluded from version control** (`.gitignore`: `data/raw/`, `data/processed/`, `*.zip`) to strictly honor dataset institutional data-use agreements (DUAs) and patient privacy. This file documents the exact reproducible schemas, splits, and preprocessing rules used in Review 2.

---

## 1. Primary Target Cohort — Curated EMBED 15k (`embed_breast_cancer_preprocessed`)

* **Source:** Emory Breast Imaging Dataset (EMBED) — Jeong et al. (*Radiology: Artificial Intelligence*, `5(3)`, 2023).
* **Size & Image Format:** `15,034` 8-bit lossless PNGs normalized with chest-wall orientation alignment; native evaluation/training resolutions `(1024 × 680)` and `(1536 × 1024)`.
* **Strict Patient-Disjoint Partition Counts (`empi_anon` disjoint across Train / Val / Test):**

| Partition | Patients (`empi_anon`) | Exams (`acc_anon`) | Breasts `(acc, lat)` | Images (Total) | Positive Imgs (`y=1`) | Negative Imgs (`y=0`) | Class Skew (`Pos : Neg`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `1,378` | `2,444` | `4,174` (`742` pos) | `10,752` | `2,054` | `8,698` (`4,902` norm, `2,893` ben, `903` con) | `1 : 4.23` (`2:3` rotating = `5,135` imgs / `1,855` br per ep) |
| **Validation** | `291` | `501` | `844` (`155` pos) | `2,155` | `425` | `1,730` | `1 : 4.07` |
| **Held-Out Test** | `299` | `490` | `830` (`147` pos) | `2,127` | `422` | `1,705` (`871` norm, `634` ben, `200` con) | `1 : 4.04` (`2:3` subset = `1,055` imgs / `367` br) |
| **Total** | **`1,968`** | **`3,435`** | **`5,848`** | **`15,034`** | **`2,901`** | **`12,133`** | `1 : 4.18` |

* **Extracted 6 Radiologist Clinical Concepts:** `has_mass`, `suspicious_mass`, `has_calc`, `suspicious_calc`, `arch_distortion`, `dense_breast`.
* **Tabular Clinical Covariates (Train-Split Statistics Only):** `age_at_study` (train median `58.21` yrs, std `13.12` yrs), `tissueden` (BI-RADS density 1–4), each paired with explicit missingness indicator flags in `PLANB-01B`.
* **Cohort Structural Properties Verified on Held-Out `test.csv` (`490` exams):**
  * **Laterality Asymmetry:** `92.4%` (`171/185`) of `normal_screening` exams are bilateral (`mean 4.71` imgs), whereas `45.8%` (`66/144`) of `malignant` exams are unilateral (`mean 4.32` imgs) and `43.5%` (`70/161`) of `benign_biopsy` exams are unilateral.
  * **Orthogonal & Contralateral Coverage:** `91.6%–91.7%` of breasts include both `CC` and `MLO` views; `81.3%–82.9%` include the contralateral breast.

---

## 2. Stage-1 Domain Pretraining Dataset — RSNA Screening Mammography (`rsna_512p` + `rsna_train.csv`)

* **Source:** RSNA Screening Mammography Breast Cancer Detection Challenge (Carr et al., 2022/2023).
* **Size:** `54,706` screening mammograms across `11,913` patients (`1,158` cancers, `2,969` biopsies including `1,811` benign biopsies, `26,286` BI-RADS labels, `29,470` density grades, mean age `58.54` yrs).
* **Split:** Patient-disjoint `90% / 10%` stratified by patient cancer status (`49,226` Train / `1,045` Pos vs `5,480` Val / `113` Pos).
* **Tight Chest-Wall Auto-Alignment (`crop_align_mammogram`):** Intensity comparison between left and right halves automatically flips right-wall scans to left-wall alignment, crops background margins (`intensity > 5`), and aspect-resizes onto a `512 × 344` (`~3:2`) canvas matching EMBED orientation.
