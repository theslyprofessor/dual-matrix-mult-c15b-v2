# Constant C_15b (Dual Matrix Multiplication Exponent): Lower Bound Record

## Result

Over every field of characteristic zero, the dual matrix multiplication exponent satisfies:

```text
C_15b = alpha > 46655841853801461182 / 100000000000000000000 = 0.46655841853801461182
```

- Gain over live record `[Tir2026-15b]` (`> 0.46652562338233128449*`): `+3.27951556833e-5`
- Gain over PR #1063 `[NW2026-15b]` (`> 0.4665300684146785*`): `+2.83501233361e-5`
- Certified interval enclosure (both independent engines): `[0.46655841853801461182472915, 0.46655841853801461182472931]`

## Mathematical Construction

Building directly on `[OAI2026]` Section 10.2 (Lemma 10.2) and Section 12.1 (Lemma 12.1, Theorem 9.3, Eq. (12.7)), we observe that the local leading-term degeneration of Lemma 10.2 and the uniform-marginal entropy preservation of Lemma 12.1 apply verbatim to the tensor product of *distinct* three-flag tensors $U, V$ (with base-factor counts $b_U, b_V$ and budgets $2^{b_U}, 2^{b_V}$), yielding a new three-flag tensor of base-factor count $b_U + b_V$ and budget $2^{b_U + b_V}$.

### Two Tiny Building Blocks

Both building blocks are prefixes of `[OAI2026]`'s own 7-step script `[-2, +2, +2, -3, +2, -2, +3]`:

1. $Y_1$: homogeneous script `[-2, +2, +2]` ($b_1 = 8$, budget $2^8$).
2. $Y_2$: homogeneous script `[-2, +2, +2, -3, +2, -2]` ($b_2 = 96$, budget $2^{96}$).

Because colors $A$ and $C$ play symmetric roles in the Base-2 starting tensor, flipping the initial tie choice $A \leftrightarrow C$ yields mirrored copies $\overline{Y_1}, \overline{Y_2}$ on the same axes $(X, Y, Z)$ with $(h_A, h_C)$ swapped and identical $(b, \rho, \delta, D)$.

### Heterogeneous Periodic Completion Cycle

Starting from $X_0 = Y_2$ (with $h_A > h_C$), define inductively for $k = 0, 1, 2, \dots$:

- Even $k$: $X_{k+1/2} = \mathrm{Comp}_B(X_k, Y_1)$, then $X_{k+1} = \mathrm{Comp}_A(X_{k+1/2}, Y_2)$.
- Odd $k$: $X_{k+1/2} = \mathrm{Comp}_B(X_k, \overline{Y_1})$, then $X_{k+1} = \mathrm{Comp}_C(X_{k+1/2}, \overline{Y_2})$.

Unlike homogeneous completion chains where $b$ grows exponentially, here $b_k = b_0 + 104 k$ grows linearly. At every cycle $k$:

1. After $B$-completion with $Y_1$:
   $$\rho_{\mathrm{mid}} = \rho_k \rho_1, \qquad \delta_{\mathrm{mid}} = \frac{(1 - \rho_k)\delta_k + (1 - \rho_1)\delta_1}{1 - \rho_{\mathrm{mid}}}.$$
2. After inactive-centered completion with $Y_2$:
   $$1 - \rho_{k+1} = (1 - \rho_{\mathrm{mid}})(1 - \rho_2), \qquad z_k = \ln\big((1 + e^{-\delta_{\mathrm{mid}}})(1 + e^{-\delta_2}) - 1\big), \qquad \delta_{k+1} = |z_k|.$$
3. Total nonincident entropy $H_k = b_k D_k = \rho_k h_{B,k} + (1 - \rho_k)\max(h_{A,k}, h_{C,k})$ increments by:
   $$H_{k+1} - H_k = b_1 D_1 + b_2 D_2 + (1 - \rho_{k+1})\max(0, z_k) =: b_1 D_1 + b_2 D_2 + g(\rho_k, \delta_k).$$

### Invariant-Box Proof

Let $\mathcal{B} = [\rho_{\min}, \rho_{\max}] \times [\delta_{\min}, \delta_{\max}]$ be the explicit rational box centered at:

- $\rho_c = 561336567813021390087361417563 / 10^{30}$ with half-width $10^{-24}$,
- $\delta_c = 347461702411489074545635869319 / 10^{30}$ with half-width $10^{-23}$.

Outward-rounded zero-float interval arithmetic certifies:

1. After $k_0 = 90$ explicit burn-in cycles (checked in both reduced $(\rho, \delta, D)$ and unreduced $(h_A, h_B, h_C)$ recurrences with exact overlap at every step), $(\rho_{90}, \delta_{90}) \in \mathcal{B}$ strictly.
2. The one-cycle map $F(\rho, \delta)$ maps $\mathcal{B}$ strictly inside $\mathcal{B}$, and $z(\mathcal{B}) > 0$ strictly.
3. By induction, $(\rho_k, \delta_k) \in \mathcal{B}$ for all $k \ge 90$, so $g(\rho_k, \delta_k) \ge g_{\min}(\mathcal{B})$ for all $k \ge 90$.
4. Letting $N \to \infty$ (and also certified at the explicit finite index $N_0 = 730645586860866288$):
   $$\alpha \ge \liminf_{N \to \infty} \frac{2 D_N}{\ln 2} \ge \frac{2 (b_1 D_1 + b_2 D_2 + g_{\min}(\mathcal{B}))}{104 \ln 2} > \frac{46655841853801461182}{10^{20}}.$$

## Verification

Run the standalone pure-stdlib zero-float verifier:

```bash
python3 -W error verify_c15b_v2.py
```

The verifier uses zero floating-point arithmetic, zero external dependencies, two independent outward-rounded interval engines (binary $2^{320}$ Mercator/alternating-exp and decimal $10^{96}$ atanh/reciprocal-exp), exhaustive $3^m$ coarse-word counts for $m \in \{2, 3\}$, calibration against `[OAI2026]`'s 7-step script, and 7/7 planted-error negative controls.
