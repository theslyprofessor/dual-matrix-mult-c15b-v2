#!/usr/bin/env python3
"""
Standalone zero-float verifier for Constant C_15b (dual matrix multiplication exponent):
    C_15b > 0.46655841853801461182
    (exact rational 46655841853801461182 / 100000000000000000000)

Improves BOTH:
  - Live record [Tir2026-15b] (> 0.46652562338233128449*) by +3.2795155683e-5
  - PR #1063 [NW2026-15b] (> 0.4665300684146785*) by +2.8350123336e-5

Method:
  Heterogeneous periodic completion cycle under [OAI2026] Section 10.2 (Lemma 10.2)
  and Section 12.1 (Lemma 12.1, Theorem 9.3, Eq. (12.7)) over characteristic zero:
    - Building block Y_1: homogeneous script [-2, +2, +2] (b_1 = 8 base factors)
    - Building block Y_2: homogeneous script [-2, +2, +2, -3, +2, -2] (b_2 = 96 base factors)
    - Alternating A/C mirrored copies Y_1_bar, Y_2_bar (same b, rho, D; h_A <-> h_C)
    - Starting from X_0 = Y_2, inductively form:
        even k: X_{k+1/2} = Comp_B(X_k, Y_1),     X_{k+1} = Comp_A(X_{k+1/2}, Y_2)
        odd  k: X_{k+1/2} = Comp_B(X_k, Y_1_bar), X_{k+1} = Comp_C(X_{k+1/2}, Y_2_bar)
    - Base-factor count grows linearly: b_k = b_0 + 104 * k.
    - Explicit rational invariant box B = [rho_lo, rho_hi] x [delta_lo, delta_hi]:
        (1) Burn-in k_0 = 90 explicit cycles (verified in BOTH reduced and unreduced
            3-entropy (h_A, h_B, h_C) recurrences) lands strictly inside B.
        (2) Outward-rounded interval evaluation certifies F(B) strictly inside B and
            z(B) > 0 strictly, so (rho_k, delta_k) in B for all k >= k_0 by induction.
        (3) Therefore alpha >= lim_{N->inf} 2*D_N/ln(2) >= 2*(b_1*D_1 + b_2*D_2 + g_min(B)) / ((b_1 + b_2)*ln(2))
            > 46655841853801461182 / 10^20, and an explicit finite N_0 is certified.

Pure Python 3 standard library (zero float, zero math module). Uses two
independent outward-rounded fixed-point interval engines:
  - Engine A: Binary 2^320 Mercator ln + alternating exp(-x)
  - Engine B: Decimal 10^96 atanh ln + reciprocal exp(+x)
Includes exhaustive 3^m coarse-word counts (m in {2, 3}), calibration against
[OAI2026] 7-step baseline, and 7/7 planted-error negative controls.
"""
from __future__ import annotations

from fractions import Fraction
import sys
from typing import Any, Dict, List, Tuple

OAI_7STEP_SCRIPT = [-2, 2, 2, -3, 2, -2, 3]
Y1_SCRIPT = [-2, 2, 2]
Y2_SCRIPT = [-2, 2, 2, -3, 2, -2]

CLAIMED_NUM = 46655841853801461182
CLAIMED_DEN = 100000000000000000000

TIR2026_NUM = 46652562338233128449
TIR2026_DEN = 100000000000000000000

NW2026_NUM = 4665300684146785
NW2026_DEN = 10000000000000000

# Explicit rational invariant box B = [rho_lo, rho_hi] x [delta_lo, delta_hi] (scale 10^30)
BOX_SCALE = 10 ** 30
RHO_CENTER = 561336567813021390087361417563
DEL_CENTER = 347461702411489074545635869319
RHO_HALFWIDTH = 10 ** 6   # 10^-24
DEL_HALFWIDTH = 10 ** 7   # 10^-23
BURNIN_STEPS = 90


def ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


# ==============================================================================
# Generic Outward-Rounded Fixed-Point Interval Ops (zero float)
# ==============================================================================

class BaseIntervalEngine:
    S: int
    ln2: Tuple[int, int]

    def iv_add(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        return (a[0] + b[0], a[1] + b[1])

    def iv_sub(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        return (a[0] - b[1], a[1] - b[0])

    def iv_mul_nn(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        if a[0] < 0 or b[0] < 0:
            raise ValueError(f"Negative operand in iv_mul_nn: {a}, {b}")
        return ((a[0] * b[0]) // self.S, ceil_div(a[1] * b[1], self.S))

    def iv_div_pos(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        if a[0] < 0 or b[0] <= 0:
            raise ValueError(f"Invalid operand in iv_div_pos: a={a}, b={b}")
        return ((a[0] * self.S) // b[1], ceil_div(a[1] * self.S, b[0]))

    def iv_pow_nn(self, a: Tuple[int, int], m: int) -> Tuple[int, int]:
        assert a[0] >= 0 and m >= 1
        res = (self.S, self.S)
        base = a
        e = m
        while e > 0:
            if e & 1:
                res = self.iv_mul_nn(res, base)
            e >>= 1
            if e > 0:
                base = self.iv_mul_nn(base, base)
        return res

    def rat_iv(self, num: int, den: int) -> Tuple[int, int]:
        assert den > 0
        return ((num * self.S) // den, ceil_div(num * self.S, den))

    def ln_rat(self, num: int, den: int) -> Tuple[int, int]:
        raise NotImplementedError

    def ln_pos_iv(self, x: Tuple[int, int]) -> Tuple[int, int]:
        assert x[0] > 0 and x[0] <= x[1]

        def ln_single(v: int) -> Tuple[int, int]:
            if v >= self.S:
                return self.ln_rat(v, self.S)
            l, h = self.ln_rat(self.S, v)
            return (-h, -l)

        return (ln_single(x[0])[0], ln_single(x[1])[1])

    def exp_neg_iv(self, x: Tuple[int, int]) -> Tuple[int, int]:
        raise NotImplementedError

    def fmt_dec(self, val: int, digits: int = 32, round_up: bool = False) -> str:
        sc = 10 ** digits
        q = ceil_div(val * sc, self.S) if round_up else (val * sc) // self.S
        sign = "-" if q < 0 else ""
        q = abs(q)
        return f"{sign}{q // sc}.{q % sc:0{digits}d}"


# ==============================================================================
# ENGINE A: Binary-scaled (S = 2^320) Mercator ln + alternating exp(-x)
# ==============================================================================

class BinaryMercatorExpEngine(BaseIntervalEngine):
    def __init__(self, prec_bits: int = 320) -> None:
        self.bits = prec_bits
        self.S = 1 << prec_bits
        self.ln_step: List[Tuple[int, int]] = [(0, 0)] * 21
        for m in range(1, 21):
            two_k = max(2, ((prec_bits + 24) // m) + 2)
            if two_k % 2 == 1:
                two_k += 1
            self.ln_step[m] = self._ln1p_rat(1, 1 << m, two_k)

        prod_check = Fraction(1, 1)
        lo_2, hi_2 = 0, 0
        for j in range(8, 16):
            prod_check *= Fraction(j + 1, j)
            two_k = ((prec_bits + 24) // 3) + 4
            if two_k % 2 == 1:
                two_k += 1
            l, h = self._ln1p_rat(1, j, two_k)
            lo_2 += l
            hi_2 += h
        assert prod_check == Fraction(2, 1)
        self.ln2 = (lo_2, hi_2)

    def _ln1p_rat(self, num: int, den: int, even_terms: int) -> Tuple[int, int]:
        assert 0 <= num < den and even_terms >= 2 and even_terms % 2 == 0
        if num == 0:
            return (0, 0)
        guard = 40
        Sg = self.S << guard
        t_lo = (Sg * num) // den
        t_hi = ceil_div(Sg * num, den)
        lo_sum = 0
        hi_sum = 0
        for k in range(1, even_terms + 1):
            if k % 2 == 1:
                lo_sum += t_lo // k
                hi_sum += ceil_div(t_hi, k)
            else:
                lo_sum -= ceil_div(t_hi, k)
                if k < even_terms:
                    hi_sum -= t_lo // k
            if k < even_terms:
                t_lo = (t_lo * num) // den
                t_hi = ceil_div(t_hi * num, den)
        return (lo_sum >> guard, ceil_div(hi_sum, 1 << guard))

    def ln_rat(self, num: int, den: int) -> Tuple[int, int]:
        assert num >= den > 0
        if num == den:
            return (0, 0)
        e = max(0, num.bit_length() - den.bit_length())
        d_cur = den << e
        while num < d_cur:
            e -= 1
            d_cur >>= 1
        while num >= (d_cur << 1):
            e += 1
            d_cur <<= 1
        lo_acc = e * self.ln2[0]
        hi_acc = e * self.ln2[1]
        r_num, r_den = num, d_cur
        for m in range(1, 21):
            if (r_num << m) >= r_den * ((1 << m) + 1):
                r_num <<= m
                r_den *= (1 << m) + 1
                lo_acc += self.ln_step[m][0]
                hi_acc += self.ln_step[m][1]
        l_rem, h_rem = self._ln1p_rat(r_num - r_den, r_den, 18)
        return (lo_acc + l_rem, hi_acc + h_rem)

    def _exp_neg_small(self, u_lo: int, u_hi: int) -> Tuple[int, int]:
        assert 0 <= u_lo <= u_hi and u_hi * 16 < self.S
        guard = 40
        Sg = self.S << guard

        def eval_at(u_val: int) -> Tuple[int, int]:
            if u_val == 0:
                return (self.S, self.S)
            t_lo = Sg
            t_hi = Sg
            lo_s = Sg
            hi_s = Sg
            k = 1
            while True:
                t_lo = (t_lo * u_val) // (self.S * k)
                t_hi = ceil_div(t_hi * u_val, self.S * k)
                if k % 2 == 1:
                    lo_s -= t_hi
                    hi_s -= t_lo
                else:
                    hi_s += t_hi
                    if t_hi <= 10:
                        break
                    lo_s += t_lo
                k += 1
            return (lo_s >> guard, ceil_div(hi_s, 1 << guard))

        return (eval_at(u_hi)[0], eval_at(u_lo)[1])

    def exp_neg_iv(self, x: Tuple[int, int]) -> Tuple[int, int]:
        assert x[0] >= 0 and x[0] <= x[1]
        if x[1] == 0:
            return (self.S, self.S)
        p = 0
        x_hi = x[1]
        while (x_hi >> p) * 16 >= self.S:
            p += 1
        u_lo = x[0] >> p
        u_hi = ceil_div(x[1], 1 << p)
        e_iv = self._exp_neg_small(u_lo, u_hi)
        for _ in range(p):
            e_iv = self.iv_mul_nn(e_iv, e_iv)
        return e_iv


# ==============================================================================
# ENGINE B: Decimal-scaled (D = 10^96) atanh ln + reciprocal positive-term exp(x)
# ==============================================================================

class DecimalAtanhRecipExpEngine(BaseIntervalEngine):
    def __init__(self, dec_digits: int = 96) -> None:
        self.dec = dec_digits
        self.S = 10 ** dec_digits
        ident = (Fraction(16, 15) ** 7) * (Fraction(25, 24) ** 5) * (Fraction(81, 80) ** 3)
        assert ident == Fraction(2, 1)
        a1 = self._two_atanh_rat(1, 31)
        a2 = self._two_atanh_rat(1, 49)
        a3 = self._two_atanh_rat(1, 161)
        self.ln2 = (
            7 * a1[0] + 5 * a2[0] + 3 * a3[0],
            7 * a1[1] + 5 * a2[1] + 3 * a3[1],
        )
        self.red_factors: List[Tuple[int, int, Tuple[int, int]]] = []
        p3 = 3
        for _ in range(12):
            self.red_factors.append((p3 + 1, p3, self._two_atanh_rat(1, 2 * p3 + 1)))
            p3 *= 3

    def _two_atanh_rat(self, t_num: int, t_den: int) -> Tuple[int, int]:
        assert 0 <= t_num < t_den
        if t_num == 0:
            return (0, 0)
        guard = 10 ** 12
        Dg = self.S * guard
        t2_num = t_num * t_num
        t2_den = t_den * t_den
        one_minus_t2 = t2_den - t2_num
        pow_lo = (2 * Dg * t_num) // t_den
        pow_hi = ceil_div(2 * Dg * t_num, t_den)
        lo_sum = 0
        hi_sum = 0
        k = 0
        while True:
            den_k = 2 * k + 1
            lo_sum += pow_lo // den_k
            hi_sum += ceil_div(pow_hi, den_k)
            pow_lo = (pow_lo * t2_num) // t2_den
            pow_hi = ceil_div(pow_hi * t2_num, t2_den)
            k += 1
            tail_hi = ceil_div(pow_hi * t2_den, (2 * k + 1) * one_minus_t2)
            if tail_hi <= 10:
                hi_sum += tail_hi
                break
        return (lo_sum // guard, ceil_div(hi_sum, guard))

    def ln_rat(self, num: int, den: int) -> Tuple[int, int]:
        assert num >= den > 0
        if num == den:
            return (0, 0)
        e = max(0, num.bit_length() - den.bit_length())
        d_cur = den << e
        while num < d_cur:
            e -= 1
            d_cur >>= 1
        while num >= (d_cur << 1):
            e += 1
            d_cur <<= 1
        lo_acc = e * self.ln2[0]
        hi_acc = e * self.ln2[1]
        r_num, r_den = num, d_cur
        for f_num, f_den, (fl, fh) in self.red_factors:
            while r_num * f_den >= r_den * f_num:
                r_num *= f_den
                r_den *= f_num
                lo_acc += fl
                hi_acc += fh
        l_rem, h_rem = self._two_atanh_rat(r_num - r_den, r_num + r_den)
        return (lo_acc + l_rem, hi_acc + h_rem)

    def _exp_pos_small(self, u_lo: int, u_hi: int) -> Tuple[int, int]:
        assert 0 <= u_lo <= u_hi and u_hi * 10 <= self.S
        guard = 10 ** 12
        Dg = self.S * guard

        def eval_pos(u_val: int) -> Tuple[int, int]:
            if u_val == 0:
                return (self.S, self.S)
            t_lo = Dg
            t_hi = Dg
            lo_s = Dg
            hi_s = Dg
            k = 1
            while True:
                t_lo = (t_lo * u_val) // (self.S * k)
                t_hi = ceil_div(t_hi * u_val, self.S * k)
                lo_s += t_lo
                hi_s += t_hi
                if t_hi <= 10:
                    hi_s += t_hi
                    break
                k += 1
            return (lo_s // guard, ceil_div(hi_s, guard))

        return (eval_pos(u_lo)[0], eval_pos(u_hi)[1])

    def exp_neg_iv(self, x: Tuple[int, int]) -> Tuple[int, int]:
        assert x[0] >= 0 and x[0] <= x[1]
        if x[1] == 0:
            return (self.S, self.S)
        p = 0
        while ceil_div(x[1], 1 << p) * 10 > self.S:
            p += 1
        u_lo = x[0] >> p
        u_hi = ceil_div(x[1], 1 << p)
        ep = self._exp_pos_small(u_lo, u_hi)
        for _ in range(p):
            ep = self.iv_mul_nn(ep, ep)
        return self.iv_div_pos((self.S, self.S), ep)


# ==============================================================================
# Exhaustive Combinatorial Coarse-Word Count Verification
# ==============================================================================

def verify_coarse_word_counts(step_sizes: List[int]) -> Dict[int, int]:
    """
    For each completion size m in step_sizes, exhaustively enumerate all 3^m ternary
    words in {0, 1, 2}^m and verify that for every center color c in {0, 1, 2}, the
    count of surviving words (using at most one noncenter color) is 2 * 2^m - 1.
    """
    out = {}
    for m in sorted(set(step_sizes)):
        if m < 2 or m > 8:
            raise ValueError(f"Step size m={m} out of supported range [2, 8]")
        total = 3 ** m
        counts_per_center = [0, 0, 0]
        for code in range(total):
            x = code
            mask = 0
            for _ in range(m):
                mask |= 1 << (x % 3)
                x //= 3
            for c in range(3):
                other_two = 7 ^ (1 << c)
                if (mask & other_two) != other_two:
                    counts_per_center[c] += 1
        expected = 2 * (1 << m) - 1
        if counts_per_center != [expected, expected, expected]:
            raise ValueError(f"Coarse-word count mismatch for m={m}")
        out[m] = expected
    return out


# ==============================================================================
# Homogeneous Script Evaluation (Reduced + Unreduced Simultaneously)
# ==============================================================================

def eval_homogeneous_script(
    script: List[int],
    eng: BaseIntervalEngine,
    first_tie_is_A: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates a homogeneous completion script under [OAI2026] Lemma 12.1 and
    Eqs. (12.6)-(12.9) in BOTH reduced (rho, delta, D) and unreduced (h_A, h_B, h_C)
    recurrences, verifying strict overlap at every step.
    """
    if not script:
        raise ValueError("Empty completion script")
    S = eng.S
    one = (S, S)
    rho = (S // 2, ceil_div(S, 2))
    b = 1
    delta = (0, 0)
    D = (0, 0)
    hA = (0, 0)
    hB = (0, 0)
    hC = (0, 0)

    for step_idx, k in enumerate(script):
        if not isinstance(k, int) or abs(k) < 2:
            raise ValueError(f"Step {step_idx}: invalid completion step {k}")
        m = abs(k)
        b_next = b * m

        if k < 0:
            rho_next = eng.iv_pow_nn(rho, m)
            geom = one
            p_cur = one
            for _ in range(1, m):
                p_cur = eng.iv_mul_nn(p_cur, rho)
                geom = eng.iv_add(geom, p_cur)
            wI = eng.iv_div_pos(one, geom)
            wB = eng.iv_sub(one, wI)
            if wB[0] < 0:
                wB = (0, wB[1])

            hB_next = (m * hB[0], m * hB[1])
            tB = eng.iv_mul_nn(wB, hB)
            sA = eng.iv_add(tB, eng.iv_mul_nn(wI, hA))
            sC = eng.iv_add(tB, eng.iv_mul_nn(wI, hC))
            hA_next = (m * sA[0], m * sA[1])
            hC_next = (m * sC[0], m * sC[1])

            d_tmp = eng.iv_mul_nn(wI, delta)
            delta_next = (m * d_tmp[0], m * d_tmp[1])
            D_next = D
        else:
            if hA == (0, 0) and hC == (0, 0):
                center_is_A = first_tie_is_A
            elif hA[0] > hC[1]:
                center_is_A = True
            elif hC[0] > hA[1]:
                center_is_A = False
            else:
                raise ValueError(f"Step {step_idx}: ambiguous tie between hA and hC")

            one_m_rho = eng.iv_sub(one, rho)
            one_m_rhon = eng.iv_pow_nn(one_m_rho, m)
            rho_next = eng.iv_sub(one, one_m_rhon)
            geom = one
            p_cur = one
            for _ in range(1, m):
                p_cur = eng.iv_mul_nn(p_cur, one_m_rho)
                geom = eng.iv_add(geom, p_cur)
            wB = eng.iv_div_pos(one, geom)
            wI = eng.iv_sub(one, wB)
            if wI[0] < 0:
                wI = (0, wI[1])

            hi_cur = hA if center_is_A else hC
            hj_cur = hC if center_is_A else hA
            gap_unred = eng.iv_sub(hi_cur, hj_cur)
            if gap_unred[0] < 0:
                gap_unred = (0, gap_unred[1])

            sB = eng.iv_add(eng.iv_mul_nn(wB, hB), eng.iv_mul_nn(wI, hi_cur))
            hB_next = (m * sB[0], m * sB[1])
            hi_next = (m * hi_cur[0], m * hi_cur[1])
            e_gap = eng.exp_neg_iv(gap_unred)
            arg_u = eng.iv_sub(eng.iv_pow_nn(eng.iv_add(one, e_gap), m), one)
            z_unred = eng.ln_pos_iv(arg_u)
            hj_next = eng.iv_add(hi_next, z_unred)
            if center_is_A:
                hA_next, hC_next = hi_next, hj_next
            else:
                hC_next, hA_next = hi_next, hj_next

            e_del = eng.exp_neg_iv(delta)
            arg_r = eng.iv_sub(eng.iv_pow_nn(eng.iv_add(one, e_del), m), one)
            z_red = eng.ln_pos_iv(arg_r)
            if z_red[0] > 0:
                delta_next = z_red
                inc_num = eng.iv_mul_nn(one_m_rhon, z_red)
                inc = (inc_num[0] // b_next, ceil_div(inc_num[1], b_next))
                D_next = eng.iv_add(D, inc)
            elif z_red[1] < 0:
                delta_next = (-z_red[1], -z_red[0])
                D_next = D
            else:
                raise ValueError(f"Step {step_idx}: z_red straddles zero")

        rho, b = rho_next, b_next
        delta, D = delta_next, D_next
        hA, hB, hC = hA_next, hB_next, hC_next

        h_max = (max(hA[0], hC[0]), max(hA[1], hC[1]))
        one_m_r = eng.iv_sub(one, rho)
        D_unred_num = eng.iv_add(eng.iv_mul_nn(rho, hB), eng.iv_mul_nn(one_m_r, h_max))
        D_unred = (D_unred_num[0] // b, ceil_div(D_unred_num[1], b))
        if D_unred[0] > D[1] or D[0] > D_unred[1]:
            raise ValueError(f"Step {step_idx}: reduced D and unreduced D do not overlap")

    alpha_red = eng.iv_div_pos((2 * D[0], 2 * D[1]), eng.ln2)
    return {
        "b": b,
        "rho": rho,
        "delta": delta,
        "D": D,
        "hA": hA,
        "hB": hB,
        "hC": hC,
        "alpha_red": alpha_red,
    }


# ==============================================================================
# Heterogeneous Size-2 Completion Operators (Reduced + Unreduced)
# ==============================================================================

def het2_B_unred(
    u: Dict[str, Any], v: Dict[str, Any], eng: BaseIntervalEngine
) -> Dict[str, Any]:
    """
    Heterogeneous size-2 B-centered completion Comp_B(u, v) on unreduced
    (b, rho, hA, hB, hC) states.
    """
    S = eng.S
    one = (S, S)
    b_new = u["b"] + v["b"]
    rho_new = eng.iv_mul_nn(u["rho"], v["rho"])
    denom = eng.iv_sub(one, rho_new)
    hB_new = eng.iv_add(u["hB"], v["hB"])

    def inactive_slot(color_key: str) -> Tuple[int, int]:
        # sum_{r in {u, v}} [ (rho_r - rho_new)/(1 - rho_new) * hB_r + (1 - rho_r)/(1 - rho_new) * h_c_r ]
        acc = (0, 0)
        for st in (u, v):
            num_B = eng.iv_sub(st["rho"], rho_new)
            if num_B[0] < 0:
                num_B = (0, num_B[1])
            wB = eng.iv_div_pos(num_B, denom)
            wI = eng.iv_div_pos(eng.iv_sub(one, st["rho"]), denom)
            term = eng.iv_add(eng.iv_mul_nn(wB, st["hB"]), eng.iv_mul_nn(wI, st[color_key]))
            acc = eng.iv_add(acc, term)
        return acc

    return {
        "b": b_new,
        "rho": rho_new,
        "hA": inactive_slot("hA"),
        "hB": hB_new,
        "hC": inactive_slot("hC"),
    }


def het2_I_unred(
    u: Dict[str, Any], v: Dict[str, Any], center: str, eng: BaseIntervalEngine
) -> Dict[str, Any]:
    """
    Heterogeneous size-2 inactive-centered completion Comp_center(u, v)
    for center in {'A', 'C'} on unreduced (b, rho, hA, hB, hC) states.
    Requires both u and v to have strictly larger entropy on `center`.
    """
    assert center in ("A", "C")
    other = "C" if center == "A" else "A"
    ci, cj = "h" + center, "h" + other
    S = eng.S
    one = (S, S)

    for st in (u, v):
        if not (st[ci][0] > st[cj][1]):
            raise ValueError(f"Unreduced het2_I({center}): center entropy not strictly larger")

    b_new = u["b"] + v["b"]
    omr_new = eng.iv_mul_nn(eng.iv_sub(one, u["rho"]), eng.iv_sub(one, v["rho"]))
    rho_new = eng.iv_sub(one, omr_new)

    hi_new = eng.iv_add(u[ci], v[ci])

    # hB_new = sum_{r in {u, v}} [ (rho_r / rho_new) * hB_r + ((rho_new - rho_r) / rho_new) * hi_r ]
    hB_new = (0, 0)
    for st in (u, v):
        wB = eng.iv_div_pos(st["rho"], rho_new)
        num_I = eng.iv_sub(rho_new, st["rho"])
        if num_I[0] < 0:
            num_I = (0, num_I[1])
        wI = eng.iv_div_pos(num_I, rho_new)
        term = eng.iv_add(eng.iv_mul_nn(wB, st["hB"]), eng.iv_mul_nn(wI, st[ci]))
        hB_new = eng.iv_add(hB_new, term)

    # hj_new = hi_new + ln( (1 + exp(-(hi_u - hj_u))) * (1 + exp(-(hi_v - hj_v))) - 1 )
    gap_u = eng.iv_sub(u[ci], u[cj])
    gap_v = eng.iv_sub(v[ci], v[cj])
    f_u = eng.iv_add(one, eng.exp_neg_iv(gap_u))
    f_v = eng.iv_add(one, eng.exp_neg_iv(gap_v))
    z_u = eng.ln_pos_iv(eng.iv_sub(eng.iv_mul_nn(f_u, f_v), one))
    hj_new = eng.iv_add(hi_new, z_u)

    res = {"b": b_new, "rho": rho_new, "hB": hB_new}
    res[ci] = hi_new
    res[cj] = hj_new
    return res


def cycle_map_reduced(
    rho: Tuple[int, int],
    delta: Tuple[int, int],
    y1: Dict[str, Any],
    y2: Dict[str, Any],
    eng: BaseIntervalEngine,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """
    One 2-step cycle F(rho, delta) = (rho', delta') and per-cycle entropy gain g(rho, delta):
      Step 1: Comp_B(X, Y_1)
      Step 2: Comp_I(X_mid, Y_2)
    Requires z > 0 strictly on the input interval box.
    """
    S = eng.S
    one = (S, S)

    # Step 1: B-centered with Y_1
    r_mid = eng.iv_mul_nn(rho, y1["rho"])
    num_d = eng.iv_add(
        eng.iv_mul_nn(eng.iv_sub(one, rho), delta),
        eng.iv_mul_nn(eng.iv_sub(one, y1["rho"]), y1["delta"]),
    )
    den_d = eng.iv_sub(one, r_mid)
    d_mid = eng.iv_div_pos(num_d, den_d)

    # Step 2: Inactive-centered with Y_2
    omr_new = eng.iv_mul_nn(eng.iv_sub(one, r_mid), eng.iv_sub(one, y2["rho"]))
    r_new = eng.iv_sub(one, omr_new)
    f1 = eng.iv_add(one, eng.exp_neg_iv(d_mid))
    f2 = eng.iv_add(one, eng.exp_neg_iv(y2["delta"]))
    z = eng.ln_pos_iv(eng.iv_sub(eng.iv_mul_nn(f1, f2), one))
    if not (z[0] > 0):
        raise ValueError(f"Cycle map z is not strictly positive: {z}")
    g = eng.iv_mul_nn(omr_new, z)
    return r_new, z, g


# ==============================================================================
# Full Invariant-Box + Burn-In Certification
# ==============================================================================

def certify_periodic_cycle(
    y1_script: List[int],
    y2_script: List[int],
    eng_a: BaseIntervalEngine,
    eng_b: BaseIntervalEngine,
    box_params: Tuple[int, int, int, int, int],
    burnin_steps: int,
    target_num: int,
    target_den: int,
) -> Dict[str, Any]:
    """
    Certifies the heterogeneous periodic completion cycle in BOTH Engine A and Engine B:
      1. Exhaustive 3^m coarse-word counts for all step sizes in y1_script and y2_script
         (plus m = 2 for the heterogeneous size-2 cycle steps).
      2. Evaluates Y_1, Y_1_bar, Y_2, Y_2_bar in BOTH reduced and unreduced recurrences.
      3. Runs `burnin_steps` explicit cycles from X_0 = Y_2 in BOTH reduced and unreduced
         recurrences (alternating A/C centers), verifying strict overlap at every cycle.
      4. Verifies burn-in lands strictly inside invariant box B, F(B) strictly inside B,
         and z(B) > 0 strictly.
      5. Certifies alpha_lim(B) > target_num / target_den in BOTH engines, and computes
         an explicit finite N_0 such that the finite tree X_{N_0} strictly exceeds the target.
    """
    if not y1_script or not y2_script:
        raise ValueError("Empty building-block script")
    all_ms = [2] + [abs(k) for k in y1_script] + [abs(k) for k in y2_script]
    for k in y1_script + y2_script:
        if not isinstance(k, int) or abs(k) < 2:
            raise ValueError(f"Invalid step magnitude {k}")
    coarse = verify_coarse_word_counts(all_ms)

    box_scale, r_c, d_c, r_hw, d_hw = box_params

    engine_results: List[Dict[str, Any]] = []
    for eng_name, eng in (("Engine A (2^320)", eng_a), ("Engine B (10^96)", eng_b)):
        S = eng.S
        one = (S, S)

        # Build Y_1 (A > C) and Y_1_bar (C > A)
        y1_A = eval_homogeneous_script(y1_script, eng, first_tie_is_A=True)
        y1_C = eval_homogeneous_script(y1_script, eng, first_tie_is_A=False)
        # Ensure Y_1_A has hA > hC (if not, swap which orientation is called A/C)
        if y1_A["hC"][0] > y1_A["hA"][1]:
            y1_A, y1_C = y1_C, y1_A
        if not (y1_A["hA"][0] > y1_A["hC"][1] and y1_C["hC"][0] > y1_C["hA"][1]):
            raise ValueError(f"{eng_name}: Y_1 does not have strict inactive entropy separation")

        # Build Y_2 (A > C) and Y_2_bar (C > A)
        y2_A = eval_homogeneous_script(y2_script, eng, first_tie_is_A=True)
        y2_C = eval_homogeneous_script(y2_script, eng, first_tie_is_A=False)
        if y2_A["hC"][0] > y2_A["hA"][1]:
            y2_A, y2_C = y2_C, y2_A
        if not (y2_A["hA"][0] > y2_A["hC"][1] and y2_C["hC"][0] > y2_C["hA"][1]):
            raise ValueError(f"{eng_name}: Y_2 does not have strict inactive entropy separation")

        b1 = y1_A["b"]
        b2 = y2_A["b"]
        b_cyc = b1 + b2
        H1 = (b1 * y1_A["D"][0], b1 * y1_A["D"][1])
        H2 = (b2 * y2_A["D"][0], b2 * y2_A["D"][1])
        H_blocks = eng.iv_add(H1, H2)

        # Run explicit burn-in in BOTH reduced and unreduced recurrences!
        cur_u = {
            "b": y2_A["b"],
            "rho": y2_A["rho"],
            "hA": y2_A["hA"],
            "hB": y2_A["hB"],
            "hC": y2_A["hC"],
        }
        cur_b = y2_A["b"]
        cur_rho = y2_A["rho"]
        cur_del = y2_A["delta"]
        cur_H = H2

        for step in range(burnin_steps):
            if step % 2 == 0:
                mid_u = het2_B_unred(cur_u, y1_A, eng)
                cur_u = het2_I_unred(mid_u, y2_A, "A", eng)
            else:
                mid_u = het2_B_unred(cur_u, y1_C, eng)
                cur_u = het2_I_unred(mid_u, y2_C, "C", eng)

            cur_rho, cur_del, g_step = cycle_map_reduced(cur_rho, cur_del, y1_A, y2_A, eng)
            cur_b += b_cyc
            cur_H = eng.iv_add(cur_H, eng.iv_add(H_blocks, g_step))

            # Cross-check unreduced vs reduced at EVERY burn-in cycle!
            if cur_u["b"] != cur_b:
                raise ValueError(f"{eng_name}: b mismatch at burn-in step {step}")
            if cur_u["rho"][0] > cur_rho[1] or cur_rho[0] > cur_u["rho"][1]:
                raise ValueError(f"{eng_name}: rho mismatch at burn-in step {step}")
            h_max_u = (max(cur_u["hA"][0], cur_u["hC"][0]), max(cur_u["hA"][1], cur_u["hC"][1]))
            H_u = eng.iv_add(
                eng.iv_mul_nn(cur_u["rho"], cur_u["hB"]),
                eng.iv_mul_nn(eng.iv_sub(one, cur_u["rho"]), h_max_u),
            )
            if H_u[0] > cur_H[1] or cur_H[0] > H_u[1]:
                raise ValueError(f"{eng_name}: H_unred vs H_red do not overlap at step {step}")

        # Construct invariant box B in engine scale S
        box_r = ((r_c - r_hw) * S // box_scale, ceil_div((r_c + r_hw) * S, box_scale))
        box_d = ((d_c - d_hw) * S // box_scale, ceil_div((d_c + d_hw) * S, box_scale))

        # Check 1: Burn-in lands strictly inside B
        if not (cur_rho[0] > box_r[0] and cur_rho[1] < box_r[1]):
            raise ValueError(f"{eng_name}: burn-in rho not strictly inside invariant box B")
        if not (cur_del[0] > box_d[0] and cur_del[1] < box_d[1]):
            raise ValueError(f"{eng_name}: burn-in delta not strictly inside invariant box B")

        # Check 2: F(B) strictly inside B, and z(B) > 0 strictly
        nr, nd, ng = cycle_map_reduced(box_r, box_d, y1_A, y2_A, eng)
        if not (nr[0] > box_r[0] and nr[1] < box_r[1]):
            raise ValueError(f"{eng_name}: F(B)_rho not strictly inside B")
        if not (nd[0] > box_d[0] and nd[1] < box_d[1]):
            raise ValueError(f"{eng_name}: F(B)_delta not strictly inside B")

        # Check 3: Asymptotic lower bound on alpha from per-cycle gain on B
        H_cyc_box = eng.iv_add(H_blocks, ng)
        D_cyc_box = (H_cyc_box[0] // b_cyc, ceil_div(H_cyc_box[1], b_cyc))
        alpha_lim = eng.iv_div_pos((2 * D_cyc_box[0], 2 * D_cyc_box[1]), eng.ln2)

        if not (alpha_lim[0] * target_den > target_num * S):
            raise ValueError(
                f"{eng_name}: alpha_lim lo={eng.fmt_dec(alpha_lim[0], 24)} "
                f"does not strictly exceed {target_num}/{target_den}"
            )

        # Check 4: Compute explicit finite N_0 > burnin_steps where finite tree X_{N_0}
        # already strictly exceeds target_num / target_den:
        #   2 * (cur_H_lo + M * H_cyc_lo) / ((cur_b + M * b_cyc) * ln2_hi) > target_num / target_den
        #   <=> M * (2 * H_cyc_lo * target_den - b_cyc * target_num * ln2_hi)
        #         > cur_b * target_num * ln2_hi - 2 * cur_H_lo * target_den
        lhs_coeff = 2 * H_cyc_box[0] * target_den - b_cyc * target_num * eng.ln2[1]
        rhs_const = cur_b * target_num * eng.ln2[1] - 2 * cur_H[0] * target_den
        if lhs_coeff <= 0:
            raise ValueError(f"{eng_name}: non-positive finite N_0 margin")
        M_needed = 1 if rhs_const < 0 else (rhs_const // lhs_coeff) + 1
        N0 = burnin_steps + M_needed
        # Verify the exact integer inequality at M_needed
        assert M_needed * lhs_coeff > rhs_const

        engine_results.append({
            "name": eng_name,
            "b1": b1,
            "b2": b2,
            "b_cyc": b_cyc,
            "burnin_b": cur_b,
            "alpha_lo_26d": eng.fmt_dec(alpha_lim[0], 26, round_up=False),
            "alpha_hi_26d": eng.fmt_dec(alpha_lim[1], 26, round_up=True),
            "raw_alpha": (alpha_lim[0], alpha_lim[1], S),
            "N0": N0,
        })

    # Cross-engine overlap check
    al, ah, sa = engine_results[0]["raw_alpha"]
    bl, bh, sb = engine_results[1]["raw_alpha"]
    if not ((al * sb <= bh * sa) and (bl * sa <= ah * sb)):
        raise ValueError("Engine A and Engine B alpha_lim intervals do not overlap")

    return {
        "coarse": coarse,
        "engine_a": engine_results[0],
        "engine_b": engine_results[1],
    }


# ==============================================================================
# Planted-Error Negative Controls (7/7 must be rejected)
# ==============================================================================

def run_negative_controls(
    eng_a: BaseIntervalEngine, eng_b: BaseIntervalEngine
) -> Tuple[int, int]:
    good_box = (BOX_SCALE, RHO_CENTER, DEL_CENTER, RHO_HALFWIDTH, DEL_HALFWIDTH)
    # Contains burn-in point (within 10^-27 of center), but r_hw >> d_hw so F(B)_delta escapes B!
    non_invariant_box = (BOX_SCALE, RHO_CENTER, DEL_CENTER, 10 ** 8, 10 ** 6)

    def check_oai_against_nw() -> None:
        oai = eval_homogeneous_script(OAI_7STEP_SCRIPT, eng_a)
        lo_v, _, sc_v = oai["alpha_red"][0], oai["alpha_red"][1], eng_a.S
        if not (lo_v * NW2026_DEN > NW2026_NUM * sc_v):
            raise ValueError("OAI 7-step baseline does not exceed NW2026 bound")

    controls = [
        (
            "NC1: overclaimed bound (+1e-20) exceeds invariant-box enclosure",
            lambda: certify_periodic_cycle(
                Y1_SCRIPT, Y2_SCRIPT, eng_a, eng_b, good_box, BURNIN_STEPS, CLAIMED_NUM + 1, CLAIMED_DEN
            ),
        ),
        (
            "NC2: non-invariant box (contains burn-in, F(B) escapes B) rejected",
            lambda: certify_periodic_cycle(
                Y1_SCRIPT, Y2_SCRIPT, eng_a, eng_b, non_invariant_box, BURNIN_STEPS, CLAIMED_NUM, CLAIMED_DEN
            ),
        ),
        (
            "NC3: insufficient burn-in (k_0=5) fails box entry",
            lambda: certify_periodic_cycle(
                Y1_SCRIPT, Y2_SCRIPT, eng_a, eng_b, good_box, 5, CLAIMED_NUM, CLAIMED_DEN
            ),
        ),
        (
            "NC4: flipped Y_1 step 0 (-2 -> +2) rejected",
            lambda: certify_periodic_cycle(
                [2, 2, 2], Y2_SCRIPT, eng_a, eng_b, good_box, BURNIN_STEPS, CLAIMED_NUM, CLAIMED_DEN
            ),
        ),
        (
            "NC5: flipped Y_2 last step (-2 -> +2) rejected",
            lambda: certify_periodic_cycle(
                Y1_SCRIPT, [-2, 2, 2, -3, 2, 2], eng_a, eng_b, good_box, BURNIN_STEPS, CLAIMED_NUM, CLAIMED_DEN
            ),
        ),
        (
            "NC6: invalid step magnitude |k|=1 rejected",
            lambda: certify_periodic_cycle(
                [1, 2, 2], Y2_SCRIPT, eng_a, eng_b, good_box, BURNIN_STEPS, CLAIMED_NUM, CLAIMED_DEN
            ),
        ),
        (
            "NC7: OAI 7-step baseline fails NW2026 bound",
            check_oai_against_nw,
        ),
    ]

    passed = 0
    for label, fn in controls:
        try:
            fn()
        except (ValueError, ArithmeticError) as exc:
            print(f"  [PASS REJECT] {label} -> {exc}")
            passed += 1
        else:
            raise RuntimeError(f"Negative control FAILED to reject: {label}")
    return passed, len(controls)


def main() -> int:
    eng_a = BinaryMercatorExpEngine(320)
    eng_b = DecimalAtanhRecipExpEngine(96)

    print("=== Calibration: [OAI2026] 7-step baseline ===")
    oai = eval_homogeneous_script(OAI_7STEP_SCRIPT, eng_a)
    oai_lo = eng_a.fmt_dec(oai["alpha_red"][0], 20, round_up=False)
    if not oai_lo.startswith("0.466101554898"):
        raise ValueError(f"OAI 7-step calibration mismatch: {oai_lo}")
    print(f"  [PASS CAL] OAI 7-step alpha >= {oai_lo}")

    print("=== Certification: New World Record C_15b > 0.46655841853801461182 ===")
    box_params = (BOX_SCALE, RHO_CENTER, DEL_CENTER, RHO_HALFWIDTH, DEL_HALFWIDTH)
    res = certify_periodic_cycle(
        Y1_SCRIPT, Y2_SCRIPT, eng_a, eng_b, box_params, BURNIN_STEPS, CLAIMED_NUM, CLAIMED_DEN
    )

    # Confirm strict improvement over BOTH live record [Tir2026-15b] and PR #1063 [NW2026-15b]
    if not (CLAIMED_NUM * TIR2026_DEN > TIR2026_NUM * CLAIMED_DEN):
        raise ValueError("Does not strictly beat live record [Tir2026-15b]")
    if not (CLAIMED_NUM * NW2026_DEN > NW2026_NUM * CLAIMED_DEN):
        raise ValueError("Does not strictly beat PR #1063 [NW2026-15b]")

    ea = res["engine_a"]
    eb = res["engine_b"]
    print(f"  [PASS] Exhaustive 3^m coarse-word counts verified: {res['coarse']}")
    print(f"  [PASS] Building blocks: Y_1 (b={ea['b1']}), Y_2 (b={ea['b2']}), cycle b_add={ea['b_cyc']}")
    print(f"  [PASS] {BURNIN_STEPS} explicit burn-in cycles verified (reduced + unreduced overlap, b={ea['burnin_b']})")
    print(f"  [PASS] Invariant box F(B) strictly subset B verified in both engines")
    print(f"  [PASS] Engine A (2^320): alpha_lim in [{ea['alpha_lo_26d']}, {ea['alpha_hi_26d']}] (finite N_0={ea['N0']})")
    print(f"  [PASS] Engine B (10^96): alpha_lim in [{eb['alpha_lo_26d']}, {eb['alpha_hi_26d']}] (finite N_0={eb['N0']})")
    print(f"  [PASS] Exact bound: C_15b > {CLAIMED_NUM}/{CLAIMED_DEN} = 0.46655841853801461182")
    print("  [PASS] Strictly beats [Tir2026-15b] (> 0.46652562338233128449) and PR #1063 [NW2026-15b] (> 0.4665300684146785)")

    print("=== Planted-Error Negative Controls ===")
    p_cnt, tot = run_negative_controls(eng_a, eng_b)
    print(f"  All {p_cnt}/{tot} negative controls rejected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
