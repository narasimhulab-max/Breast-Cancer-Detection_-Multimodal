# Stage 3 (Baseline): Decoupled Heads, Weighted Loss & Gradient Update

**Owner:** Ettela Maneesh (`23BQ1A6134`) | **Slide:** 13  
*Simple, whiteboard-ready baseline mathematics (no Review 2 delta included here).*

---

## Role & Tensor Shapes
* **Role:** Converts pooled view embedding $e_v \in \mathbb{R}^{1280}$ into malignancy probability $p_v \in (0,1)$ and 6 clinical concept predictions, computes class-weighted Binary Cross-Entropy (BCE) loss, and updates network weights via gradient descent.
* **Shapes:** $e_v \in \mathbb{R}^{1280} \xrightarrow{\text{linear heads}} (p_v \in (0,1),\; \hat{c}_v \in (0,1)^6) \xrightarrow{\text{loss}} \mathcal{L} \in \mathbb{R}_{\ge 0}$.

---

## Core Baseline Equations (Whiteboard-Ready)

1. **Decoupled Linear Cancer & 6-Concept Predictions:**
   $$z_v = w_c^\top e_v + b_c, \qquad p_v = \sigma(z_v) = \frac{1}{1 + e^{-z_v}}, \qquad \hat{c}_{v,j} = \sigma(w_j^\top e_v + b_j) \;\; (j=1\dots 6)$$
   where separate dropout heads (`0.4` for malignancy, `0.3` for concepts) prevent concept noise from corrupting cancer classification.

2. **Weighted Binary Cross-Entropy + Auxiliary Concept Loss:**
   $$\mathcal{L} = -\big[\, w_+ y_v \log(p_v) + (1 - y_v)\log(1 - p_v) \,\big] + 0.5\,\mathcal{L}_{\text{concepts}}$$
   with inverse class weight $w_+ = N_- / N_+ = 4.2347$ in `EXP-04` so missed rare cancers cost $4.23\times$ more than false alarms.

3. **Gradient Weight Update Step (AdamW + Cosine Decay):**
   $$\Theta_{\text{new}} = \Theta_{\text{old}} - \eta\,\nabla_\Theta \mathcal{L}, \qquad \eta: 10^{-4} \xrightarrow{\text{cosine}} 10^{-6}$$
   where AdamW smoothly shrinks learning rate $\eta$ over epochs with decoupled weight decay (`1e-2`).

---

## Worked Number Check (Whiteboard Ready)
* Suppose the model outputs `50/50` uncertainty ($z_v = 0 \Rightarrow p_v = 0.5$, where $-\ln(0.5) = 0.693$) and $w_+ = 4.23$:
  * **Malignant image ($y_v = 1$):** cancer loss $= 4.23 \times 0.693 = \mathbf{2.93}$
  * **Non-cancer image ($y_v = 0$):** cancer loss $= 1.00 \times 0.693 = \mathbf{0.693}$
  * Every positive example therefore pulls parameters **$4.23\times$ harder** than an individual negative scan.

---

## Sources
1. Koh, P. W., et al. (2020), *Concept Bottleneck Models*, ICML, §2.
2. Loshchilov, I., & Hutter, F. (2019), *Decoupled Weight Decay Regularization (AdamW)*, ICLR.
3. Murphy, K. P. (2022), *Probabilistic Machine Learning: An Introduction*, Ch. 4 & 8.
