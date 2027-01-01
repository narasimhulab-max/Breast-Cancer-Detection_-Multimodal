# Explainable Multimodal Foundation Model for Early Breast Cancer Diagnosis

**Project title:** Explainable Multimodal Foundation Model for Early Breast Cancer Diagnosis through Mammography, Ultrasound and Clinical Metadata using Vision Foundation Models and Mixture of Experts.  

**Batch:** AIML-A3 (`VVIT`, Dept. of CSE – AI&ML)  
**Project guide:** Dr. N. Balayesu, Associate Professor, CSM, VVIT  
**Team Members & Math Ownership:**
| Member | Regd. No. | Review 2 Owned Stages & Documentation |
| :--- | :--- | :--- |
| **Dalveer Singh** *(Team Lead)* | `23BQ1A6126` | Stage 4 (`Calib/Pool/XAI`), Notation (§1–2), Delta & Cost (`05_stage4...`, `06_delta...`) |
| **Chakrala Venkat** | `23BQ1A6119` | Stage 1 (`Data & Split`), Mechanism, Prediction & Carry-Over (`02_stage1...`, `06_delta...`) |
| **Chinthala Lavanya** | `24BQ5A6122` | Stage 2 (`Backbone & GeM`), Delta & Hand-Derived Cost (`03_stage2...`, `06_delta...`) |
| **Ettela Maneesh** | `23BQ1A6134` | Stage 3 (`Heads, Loss & AdamW`), Mechanism & Carry-Over (`04_stage3...`, `06_delta...`) |

## Overview & Review 2 Scope Evolution (`09-12-2026`)

Between Review 1 and Review 2, cohort integrity auditing showed that pairing external unpaired ultrasound datasets (`BUSI`) with mammography risks synthetic dataset-source shortcuts rather than genuine patient-level fusion. We therefore isolated unpaired ultrasound cross-modal MoE as a future paired clinical phase and focused our **Review 2 quantitative pipeline** on real **paired intra-patient imaging + clinical metadata**:

* **Patient-Disjoint Curated EMBED 15k Cohort:** `15,034` images across `1,968` patients (`3,435` exams, `5,848` breasts) with 6 radiologist BI-RADS concepts (`has_mass`, `suspicious_mass`, `has_calc`, `suspicious_calc`, `arch_distortion`, `dense_breast`), patient age, and breast tissue density.
* **RSNA Screening Pretraining (`54.7k`):** `54,706` mammograms (`11,913` patients, `1,158` cancers, `1,811` benign biopsies) for 4-task Stage-1 domain pretraining (`cancer`, `biopsy`, `BIRADS==0`, `dense`).
* **Review 2 Proposed Architecture (`PLANB-01B`):** Masked gated attention across orthogonal `CC+MLO` views + **Zero-Bias Gated Contralateral Asymmetry** (`W_asym` with `bias=False` + `40%` contralateral dropout, provably yielding `0` shift on unilateral exams) + missingness-aware `age`/`tissueden` MLP under **Epoch-wise Rotating `2:3` Negative-Pool Sampling**.

## Verified EMBED Held-Out Baseline Results (`EXP-04` to `EXP-10B` + `EXP-06`)

All experiments below were trained and evaluated on strictly patient-disjoint EMBED Test (`2,127` images / `490` exams / `830` breasts; `1,055`-image exact `2:3` subset):

| Experiment | Configuration Summary | Val Breast / Img AUROC | Full Test Img / Breast AUROC | `2:3` Breast AUROC | Subgroup (`Malig vs Normal` / `Malig vs Benign Biopsy`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`EXP-04`** | True Shuffle + Weighted BCE (`4.23`) + `GeM(3.0)` + Cosine `1e-4` + TTA (`1024×680`) | `0.7897` | **`0.8190`** (Exam `0.7287`, Brier `0.1186`) | — | — | Master Full-Pool Baseline |
| `EXP-05 / 05B` | Binary Focal Loss (`V2-S`, `1024×680`) | `0.7710` / `0.7814` | `0.7947` / `0.7954` | — | — | Retired (`EXP-05` exposed `-0.0912` exam drop) |
| `EXP-08` | `convnext_small` (`49.5M`, LayerNorm, `1024×680`) | `0.7693` | `0.7951` (ArchDist `0.8105`) | — | — | Completed ensemble asset |
| `EXP-09A / 09B` | Static `2:3` Cohort (`5,135` imgs) @ `1024×680` / `1536×1024` | `0.7591` / `0.7648` | `0.7956` / `0.8057` | `0.8169` / `0.8350` | — | Proved `1536×1024` benefit |
| `EXP-10A` | **Rotating `2:3` Pool (`10,752` total)** @ `1024×680` (`V2-S`) | `0.7860` | `0.8132` (Exam `0.7215`) | `0.8508` (`2:3` Exam `0.8208`) | — | Cured Ep-2 overfitting |
| **`EXP-10B`** | **Rotating `2:3` + Native `1536×1024` (`V2-S`, `grad_ckpt`)** | **`0.7926` / `0.7927`** | **`0.8171`** (Pre-Brier `0.1356` → `0.1193`) | **`0.8703`** (`2:3` Exam `0.8532`) | **`0.8857`** / **`0.7247`** | **Adopted Single-View Winner** |
| `EXP-06` | Rotating `2:3` + `tf_efficientnetv2_m` (`52.87M`) @ `1024×680` | `0.7713` | `0.8143` (Pre-Brier `0.1843`) | `0.8484` | **`0.8863`** / **`0.7143`** | Capacity scaling saturated (`V2-S` locked) |
| `PLANB-01A` | Stage-1 RSNA (`54.7k`) $\to$ `EXP-10B` (`1536×1024`) | *Pre-registered* | *To run at Review 3 (3 seeds)* | — | Evaluates pure RSNA domain lift | Ready in `notebooks/embed_pipeline/` |
| `PLANB-01B` | Stage-1 RSNA $\to$ `4`-View Bilateral (`CC+MLO`, zero-bias `\|L-R\|`) + `age`/`tissueden` | *Pre-registered* | *To run at Review 3 (3 seeds)* | — | Targets `+0.04–0.07` Biopsy AUROC (`20.69M` params) | Ready in `notebooks/embed_pipeline/` |

## Criterion 3 Documentation (`Review 2`)
* **Math Notebook:** [`docs/math/README.md`](docs/math/README.md) (Notation, Stages 1–4 Baseline Derivations with Number Checks, Delta, Mechanism, Dated Prediction, Hand-Derived Cost, and Domain Carry-Over)
* **Fresh Prior-Art Log (`09-12-2026`):** [`docs/novelty_search.md`](docs/novelty_search.md)
* **Implementation & Dataset Registry:** [`docs/current_implementation.md`](docs/current_implementation.md) & [`data/README.md`](data/README.md)

## Early Phase 1 Baseline (`VinDr-Mammo` EDA & ConvNeXtV2)

Earlier exploratory work preserved in `notebooks/`:

This repository is under active development. The implemented components and planned components are distinguished below.

## Current implementation

The notebooks currently shared by the team cover:

- Exploratory data analysis of the VinDr-Mammo dataset.
- Mammography data preparation and patient-grouped train/validation splitting.
- A mammography classification baseline called `MammoNet`.
- A pretrained ConvNeXtV2 image backbone with embeddings for mammography laterality, view, and breast density.
- A three-class prediction task: normal, benign, and malignant.
- Training utilities including class-weighted loss, AdamW, layer-wise learning-rate decay, mixed precision, exponential moving average (EMA), and validation metrics.

The ConvNeXtV2 notebook is configured with `MODALITY = "mammography"`. Its data-loading function contains an ultrasound branch, but that alone does not mean an ultrasound model has been trained.

## Reported mammography validation result

The uploaded ConvNeXtV2 notebook records the following final validation metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.7526 |
| Balanced accuracy | 0.7569 |
| Macro AUROC | 0.9038 |
| Macro AUPRC | 0.8323 |

These are notebook-reported validation results, not independent external-test results. Reproduce the experiment with the documented data and environment before treating the numbers as independently verified.

## Proposed architecture

The registration abstract proposes an Adaptive Cross-Modal Foundation Transformer (ACMFT) with:

1. A pretrained vision encoder for mammography.
2. A pretrained vision encoder for ultrasound.
3. A dedicated encoder for structured clinical metadata.
4. Cross-modal attention to align and fuse the modality representations.
5. A multi-task prediction head for benign-versus-malignant classification.
6. Visual explanations (including Grad-CAM / attention-based explanations) and calibrated uncertainty.

These are project goals; they should only be marked as implemented after the corresponding code and experiments are added.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── docs/
│   ├── current_implementation.md
│   ├── novelty_search.md
│   └── math/
│       ├── README.md
│       ├── 01_notation_and_formal_problem.md
│       ├── 02_stage1_data_and_cohort.md
│       ├── 03_stage2_backbone_and_gem.md
│       ├── 04_stage3_loss_and_optimization.md
│       ├── 05_stage4_calibration_eval_xai.md
│       └── 06_delta_mechanism_cost_carryover.md
└── notebooks/
    ├── vindr-eda.ipynb
    ├── oct3-convnextv2-mammo-bench-512-tfl(1).ipynb
    └── embed_pipeline/
        ├── exp-10b-trained.ipynb
        ├── exp-6-trained.ipynb
        ├── planb_01a_rsna_to_embed_single.ipynb
        └── planb_01b_rsna_multiview_fusion.ipynb
```

Keep the team's existing notebooks and repository structure if they are already present. Do not overwrite teammates' work.

## Environment setup

The current mammography notebook uses Python with PyTorch and the libraries listed in `requirements.txt`.

Create and activate a virtual environment:

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the machine's CUDA driver using the official PyTorch installation selector. The notebook can run on CPU, but training a large ConvNeXtV2 model at 512-pixel resolution is likely to be slow.

## Dataset setup

The uploaded training notebook was configured for a Kaggle dataset path:

```python
DATA_ROOT = "/kaggle/input/datasets/dhruvkarani22/mammobench-v2"
```

Change `DATA_ROOT` to the actual local dataset directory when running outside Kaggle. See [`data/README.md`](data/README.md) for data-handling notes.

Do not commit patient-level medical images, clinical records, private dataset credentials, or large downloaded archives. Follow each dataset's licence and access terms.

## Running the notebooks

Start Jupyter:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory. Update dataset paths and confirm that the expected CSV and image files are available before running cells.

## Development roadmap

- [x] VinDr-Mammo exploratory data analysis notebook shared by the team.
- [x] Mammography ConvNeXtV2 baseline notebook shared by the team.
- [x] Reproducible EMBED 15k & RSNA 54.7k preprocessing/cohort documentation (`data/README.md`).
- [x] Leak-free patient-disjoint EMBED baselines (`EXP-04` through `EXP-10B` + `EXP-06`) & Calibration/Grad-CAM++ audit.
- [x] Review 2 Criterion 3 Math Notebook (`docs/math/`), dated novelty check (`docs/novelty_search.md`), and hand-derived Cost analysis.
- [ ] Review 3: Execute Stage-1 RSNA pretrain + 3-seed paired `PLANB-01A` / `PLANB-01B` bilateral + `age`/`tissueden` runs (`+0.04–0.07` Biopsy target).
- [ ] Quantitative Grad-CAM++ Pointing Game ROI audit & Kaggle T4 wall-clock latency benchmark (`Review 4`).
- [ ] Future clinically paired Ultrasound + Cross-Modal MoE extension.

## Evaluation

The current mammography notebook reports accuracy, balanced accuracy, class-wise accuracy, macro AUROC, macro AUPRC, and a confusion matrix. Future multimodal experiments should use patient-level splits and report appropriate per-class and aggregate metrics. Comparisons should use consistent data splits and clearly identify validation versus independent test results.

## Medical-use disclaimer

This is an academic research project and is not a medical device. Its outputs must not be used as a substitute for assessment by qualified healthcare professionals.
