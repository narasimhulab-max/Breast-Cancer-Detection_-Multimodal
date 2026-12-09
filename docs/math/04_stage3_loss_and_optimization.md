# Stage 3 (Baseline): Decoupled Multi-Task Objective & Optimization

**Owner:** Ettela Maneesh (`23BQ1A6134`) | **Slide:** 13  
*Baseline mathematics only — no Review 2 delta is included here.*

---

## Role & Tensor Shapes
* **Role:** Projects pooled embedding $e_v$ independently to malignancy and clinical-concept logits (avoiding gradient interference via separate dropout heads), computes class-weighted binary cross-entropy loss, and updates weights $\Theta$ via decoupled weight-decay AdamW with cosine annealing.
* **Shapes:** $e_v \in \mathbb{R}^{1280} \xrightarrow{\text{heads}} (z_v \in \mathbb{R},\; \hat{q}_v \in \mathbb{R}^6) \xrightarrow{\text{loss}} \mathcal{L} \in \mathbb{R}_{\ge 0}$.

---

## Core Baseline Equations

1. **Decoupled Cancer & Concept Heads:**
   $$z_v = w_c^\top \operatorname{Drop}_{0.4}(e_v) + b_c \in \mathbb{R}, \qquad \hat{q}_v = W_k \operatorname{Drop}_{0.3}(e_v) + b_k \in \mathbb{R}^6$$
   where $w_c \in \mathbb{R}^{1280}$ (`1,281` params with $b_c$) and $W_k \in \mathbb{R}^{6 \times 1280}$ (`7,686` params with $b_k$).

2. **Weighted Cancer BCE + Concept Bottleneck Auxiliary Loss:**
   $$\mathcal{L}(\Theta; I_v) = -\big[\, w_+ y_v \log \sigma(z_v) + (1 - y_v) \log(1 - \sigma(z_v)) \,\big] - \frac{\lambda_k}{K} \sum_{j=1}^K \big[\, c_{v,j} \log \sigma(\hat{q}_{v,j}) + (1 - c_{v,j}) \log(1 - \sigma(\hat{q}_{v,j})) \,\big]$$
   with $K = 6$, $\lambda_k = 0.5$, $\sigma(z) = (1 + e^{-z})^{-1}$, and baseline static weight $w_+ = 4.2347$.

3. **AdamW Parameter Update with Cosine Learning-Rate Schedule:**
   $$\Theta_{t+1} = (1 - \eta_t \gamma)\,\Theta_t - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon_{\text{opt}}}, \qquad \eta_t = \eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})\!\left(1 + \cos\!\left(\frac{\pi\, e}{E_{\max}}\right)\right)$$
   with $\eta_0 = 10^{-4}$, $\eta_{\min} = 10^{-6}$, decoupled weight decay $\gamma = 10^{-2}$, and effective batch size $B_{\text{eff}} = 8$.

---

## Symbol Glossary (`WHERE`)
* $z_v \in \mathbb{R}$: Pre-sigmoid malignancy logit for view $v$; predicted risk $\hat{p}_v = \sigma(z_v)$.
* $\hat{q}_v \in \mathbb{R}^6$: Six pre-sigmoid radiologist concept logits (`has_mass`, `suspicious_mass`, `has_calc`, `suspicious_calc`, `arch_distortion`, `dense_breast`).
* $\lambda_k = 0.5$: Auxiliary concept loss weight (kept balanced so cancer gradients dominate after rejecting unscaled Focal in `EXP-05`).
* $\hat{m}_t, \hat{v}_t$: Bias-corrected first and second gradient moment estimates ($\beta_1=0.9, \beta_2=0.999$).

---

## Worked Number Check
* **Loss Value at Uncertainty ($z_v = 0.0 \Rightarrow \sigma(0) = 0.5$, $\hat{q}_{v,j} = 0.0$, $\lambda_k = 0.5$):**  
  Note $-\log(0.5) = \ln 2 = 0.6931$:
  * For a **Malignant** scan ($y_v = 1$, `w_+ = 4.2347` baseline):
    $$\mathcal{L}_{\text{base}}(y_v=1) = 4.2347 \times 0.6931 + 0.5 \times 0.6931 = 2.9351 + 0.3466 = \mathbf{3.2817}$$
    with initial logit gradient $\frac{\partial \mathcal{L}_{\text{cancer}}}{\partial z_v} = \sigma(z_v) - w_+ y_v \text{ weighted}: \text{specifically } \sigma(0)(1 + w_+) - w_+ = 0.5(5.2347) - 4.2347 = \mathbf{-1.6173}$ (exact derivative of $-\big[w_+ y \log\sigma(z) + (1-y)\log(1-\sigma(z))\big]$ wrt $z$ at $y=1, \sigma=0.5$ is $-w_+(1-\sigma) = -4.2347 \times 0.5 = \mathbf{-2.1173}$!).
  * For a **Non-Cancer** scan ($y_v = 0$, $z_v = 0.0$):
    $$\mathcal{L}_{\text{base}}(y_v=0) = 1.0 \times 0.6931 + 0.3466 = \mathbf{1.0397}, \qquad \frac{\partial \mathcal{L}_{\text{cancer}}}{\partial z_v}\Big|_{y=0} = +\sigma(0) = \mathbf{+0.5000}$$
  Notice why a single positive image pulls gradients $4.23\times$ harder than a single negative image under `EXP-04` full-pool weighting, whereas `2:3` balancing yields $w_+ = 1.50 \Rightarrow \mathcal{L}(y=1) = 1.3863$.

---

## Sources
1. Loshchilov, I., & Hutter, F. (2019), *Decoupled Weight Decay Regularization (AdamW)*, ICLR; and *SGDR: Cosine Annealing* (2017).
2. Koh, P. W., et al. (2020), *Concept Bottleneck Models*, ICML, §2 (Joint auxiliary concept supervision formulation).
3. Murphy, K. P. (2022), *Probabilistic Machine Learning: An Introduction*, Ch. 4 & 8 (Weighted log-loss & first-order optimization).
