# Stage 2 (Baseline): CNN Vision Backbone (`φ_θ`) & Generalized Mean (`GeM`) Pooling

**Owner:** Chinthala Lavanya (`24BQ5A6122`) | **Slide:** 12  
*Baseline mathematics only — no Review 2 delta is included here.*

---

## Role & Tensor Shapes
* **Role:** Encodes an aspect-preserved high-resolution mammogram $I_v$ into deep spatial feature activations $F_v$, then aggregates focal micro-lesions into a fixed-length vector $e_v$ without diluting small lesions across healthy breast background.
* **Shapes:** $I_v \in \mathbb{R}^{3 \times 1024 \times 680} \xrightarrow{\;\phi_\theta\;} F_v \in \mathbb{R}^{1280 \times 32 \times 22} \xrightarrow{\;\operatorname{GeM}_p\;} e_v \in \mathbb{R}^{1280}$ (or $F_v \in \mathbb{R}^{1280 \times 48 \times 32}$ at $1536 \times 1024$).

---

## Core Baseline Equations

1. **Convolutional Spatial Representation (`tf_efficientnetv2_s`, stride $S = 32$):**
   $$F_v = \phi_\theta(I_v) \in \mathbb{R}^{d \times H' \times W'}, \qquad H' = \left\lceil \frac{H}{32} \right\rceil, \quad W' = \left\lceil \frac{W}{32} \right\rceil$$
   where Stage 1–7 fused-MBConv / MBConv blocks downsample spatially by $32\times$ and expand channels to $d = 1280$ (ImageNet-21k pretrained $\theta_{\text{ImgNet}}$ in baseline, $20{,}177{,}488$ parameters).

2. **Generalized Mean ($\operatorname{GeM}$) Spatial Pooling:**
   $$\operatorname{GeM}_p(F_v)_c = \left( \frac{1}{H' W'} \sum_{i=1}^{H'} \sum_{j=1}^{W'} \big(\max(F_v[c,i,j],\, \epsilon)\big)^p \right)^{1/p}, \qquad e_v \in \mathbb{R}^{d}$$
   with clamped floor $\epsilon = 10^{-6}$ (for numerical stability in $x^p$ gradient backprop) and trainable sharpness scalar $p \in \mathbb{R}_{>0}$ initialized at $p = 3.0$.

3. **Limit Special Cases Explaining Focal Amplification:**
   $$\lim_{p \to 1} \operatorname{GeM}_p(F_v) = \operatorname{AvgPool}(F_v), \qquad \lim_{p \to \infty} \operatorname{GeM}_p(F_v) = \operatorname{MaxPool}(F_v)$$
   Intermediate $p \approx 3.0$ bridges sparse small-lesion localization (`calcifications`, `masses`) and smooth gradient propagation across the whole grid.

---

## Symbol Glossary (`WHERE`)
* $\phi_\theta$: Backbone mapping (`tf_efficientnetv2_s.in21k_ft_in1k`, $20{,}177{,}488$ params, output channels $d = 1280$).
* $F_v[c,i,j]$: Spatial activation at channel $c \in \{1,\dots,1280\}$, grid location $(i,j) \in \{1,\dots,H'\}\times\{1,\dots,W'\}$.
* $p \in \mathbb{R}_{>0}$: Trainable $\operatorname{GeM}$ exponent (`nn.Parameter(torch.ones(1)*3.0)`, $1$ param).
* $\epsilon = 10^{-6}$: Clamping constant avoiding zero-base fractional power `NaN` in `FP16`.

---

## Worked Number Check
* **Spatial Grid & Compression Ratio (`1024 × 680`):**
  $$H' = \frac{1024}{32} = 32, \qquad W' = \left\lceil \frac{680}{32} \right\rceil = 22 \quad \Longrightarrow \quad H'\!\cdot\!W' = 32 \times 22 = \mathbf{704}\text{ spatial tokens}$$
  At $1536 \times 1024$: $H' = 48, W' = 32 \Rightarrow 1{,}536$ tokens (`2.18×` finer grid).
* **$\operatorname{GeM}$ vs. Average Pooling on a $2 \times 2$ Patch ($p = 3.0$):**  
  Suppose a focal lesion occupies 1 of 4 cells with feature values $a = [0.20, 0.40, 0.60, \mathbf{2.00}]$:
  * Standard `AvgPool` ($p=1$): $\frac{0.20+0.40+0.60+2.00}{4} = \mathbf{0.8000}$ (focal peak diluted by $2.5\times$)
  * $\operatorname{GeM}_{p=3}$:
    $$\frac{0.2^3 + 0.4^3 + 0.6^3 + 2.0^3}{4} = \frac{0.008 + 0.064 + 0.216 + 8.000}{4} = 2.0720 \;\Longrightarrow\; (2.0720)^{1/3} = \mathbf{1.2749}$$
  $\operatorname{GeM}_3$ amplifies the lesion response by $+59.4\%$ relative to `AvgPool` while staying fully differentiable across all 4 cells.

---

## Sources
1. Tan, M., & Le, Q. (2021), *EfficientNetV2: Smaller Models and Faster Training*, ICML (`arXiv:2104.00298`, §3–4).
2. Radenović, F., Tolias, G., & Chum, O. (2019), *Fine-tuning CNN Image Retrieval with No Human Annotation*, *IEEE TPAMI*, Eq. (2)–(4) (Generalized Mean Pooling).
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016), *Deep Learning*, Ch. 9 (Convolutional networks & spatial pooling).
