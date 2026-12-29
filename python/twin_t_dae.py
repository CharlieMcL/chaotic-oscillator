"""
Index-1 DAE & optional stiff-ODE solver for the parallel-diode chaotic Twin-T oscillator.

Canonical numbering follows the full-chain .asc:
    R1 = 120 kOhm (VB -- V1)       C1 = 12 nF  (V1 -- GND)
    R2 = 120 kOhm (VC -- V1)       C2 = 3.3 nF (VC -- V2)
    R3 = 220 Ohm  (V2 -- GND)      C3 = 3.3 nF (V2 -- VB)
    R4 = 6.8 kOhm (VCC -- VC)      C4 = 90 pF  (VC -- VA)
    R5 = 10 kOhm  (VA -- GND)      Q1 = BC547C
    R7 = 10 kOhm  (VC -- D3 anode) D3 = 1N4148 (cathode -- V1)

Standalone .asc mapping: R2->R3, R3->R4, R4->R5, R5->R2, R6->R7, D1->D3.

State vector:
    x1 = V1,  x2 = VC - V2,  x3 = V2 - VB,  x4 = VC - VA
Algebraic variable:
    VC  (solved from g(x, VC) = 0 via safeguarded analytical Newton)
"""

# ==============================================================================
# Imports
# ==============================================================================

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.special import wrightomega

# ==============================================================================
# Constants & Parameters
# ==============================================================================

# Fundamental SI constants (2019 exact definitions)
K_B = 1.380649e-23      # Boltzmann constant [J/K]
Q_E = 1.602176634e-19   # Elementary charge [C]


@dataclass
class CircuitParams:
    """
    Component, semiconductor, and regime parameters for the Twin-T oscillator.

    Passive reference designators follow the full-chain .asc (see module
    docstring for standalone mapping). All values are in SI units.
    """

    VCC: float = 5.0        # Supply rail [V]

    # Twin-T & damping network (Ohm, F)
    R1: float = 120e3       # VB -- V1 (feedback path)
    R2: float = 120e3       # VC -- V1 (Twin-T parallel-series branch)
    R3: float = 220.0       # V2 -- GND (Twin-T parallel leg)
    R4: float = 6.8e3       # VCC -- VC (collector pull-up)
    R5: float = 10e3        # VA -- GND (high-frequency damping load)
    R7: float = 10e3        # VC -- D3 anode (series with D3 to node V1)
    C1: float = 12e-9       # V1 -- GND (Twin-T parallel cap)
    C2: float = 3.3e-9      # VC -- V2 (Twin-T series cap)
    C3: float = 3.3e-9      # V2 -- VB (Twin-T series cap)
    C4: float = 90e-12      # VC -- VA (AC-coupled damping cap)

    # Junction temperature [C], fixed at LTspice default (tnom = temp = 27 C).
    # Thermal drift is out of scope, so SPICE thermal terms (XTB, EG, XTI) are omitted.
    T_C: float = 27.0

    # Q1: BC547C (NXP Gummel-Poon parameters copied verbatim from LTspice standard.bjt).
    # RB == RBM == 1 Ohm in standard.bjt, so current-dependent RB modulation is not needed.
    # Omitted secondary terms: CJE/VJE/MJE, TF (XTF/VTF/ITF/PTF), TR, CJS, and XCJC split
    # (CJC is lumped externally across VB--VC; Run 2 matches LTspice envelopes to < 0.25%).
    IS_Q: float = 4.679e-14     # Transport saturation current [A]
    NF_Q: float = 1.01          # Forward emission coefficient [-]
    ISE_Q: float = 2.642e-15    # B-E leakage/recombination saturation current [A]
    NE_Q: float = 1.581         # B-E leakage emission coefficient [-]
    BF_Q: float = 458.7         # Ideal maximum forward current gain [-]
    IKF_Q: float = 0.1371       # Forward high-level injection knee current [A]
    VAF_Q: float = 52.64        # Forward Early voltage [V]
    NR_Q: float = 1.019         # Reverse emission coefficient [-]
    ISC_Q: float = 2.337e-14    # B-C leakage/recombination saturation current [A]
    NC_Q: float = 1.164         # B-C leakage emission coefficient [-]
    BR_Q: float = 11.57         # Ideal maximum reverse current gain [-]
    IKR_Q: float = 0.1144       # Reverse high-level injection knee-current [A]
    VAR_Q: float = 364.5        # Reverse Early voltage [V]
    RB_Q: float = 1.0           # Base ohmic resistance [Ohm] (constant; RBM = RB)
    RE_Q: float = 0.2598        # Emitter ohmic resistance [Ohm]
    RC_Q: float = 1.0           # Collector ohmic resistance [Ohm]
    CJC_Q: float = 4.42e-12     # Zero-bias B-C depletion capacitance [F]
    VJC_Q: float = 0.1994       # B-C built-in junction potential [V]
    MJC_Q: float = 0.2782       # B-C junction grading coefficient [-]
    FC_Q: float = 0.7936        # Forward-bias depletion linearisation-factor [-]

    # D3: 1N4148
    # OnSemi static parameters copied verbatim from LTspice standard.dio.
    # Omitted secondary terms: junction capacitance, transit time, and reverse breakdown.
    IS_D: float = 2.52e-9       # Saturation current [A]
    N_D: float = 1.752          # Emission coefficient [-]
    RS_D: float = 0.568         # Series ohmic resistance [Ohm]

    # Model-fidelity toggles used to reproduce the Run 0 -> Run 2 ablation study.
    # Note: include_cjc defaults to False for CLI backwards compatibility (--with-cjc);
    # pass include_cjc=True explicitly when calling the frozen Run 2 model from Python.
    include_soft_sat: bool = True   # Reverse-active injection (I_R, ISC)
    include_recomb: bool = True     # Nonideal B-E / B-C recombination (ISE, ISC)
    include_gp_qb: bool = True      # Base-charge factor qb (Early + high-injection)
    include_term_r: bool = True     # Internal terminal resistances (RB, RE, RC)
    include_cjc: bool = False       # Lumped B-C depletion capacitance (CJC)

    @property
    def VT(self) -> float:
        """Thermal voltage k_B * T / q [V] (~25.865 mV at 27 C)."""
        return K_B * (self.T_C + 273.15) / Q_E

# ==============================================================================
# Device Models (BC547C Gummel-Poon, CJC, 1N4148 Lambert-W)
# ==============================================================================

def _safe_exp(u: float, u_max: float = 45.0) -> tuple[float, float]:
    """
    C1-smooth exponential exp(u) and derivative d/du, with linear continuation
    above u_max to prevent floating-point overflow during Newton bracketing.
    For u < -500, exp(u) < 1e-217 and is (quite!) safely flushed to zero.
    """
    if u < -500.0:
        return 0.0, 0.0
    if u <= u_max:
        e = float(np.exp(u))
        return e, e
    e = float(np.exp(u_max))
    return e * (1.0 + (u - u_max)), e


def cjc_cap(v_bc: float, p: CircuitParams) -> float:
    """
    SPICE BC547C B-C depletion capacitance as a function of v_bc = V_B - V_C.
    Uses standard C1-continuous linear continuation above v_fc = FC * VJC, so the
    capacitance remains finite and smooth under forward B-C bias (soft saturation).
    """
    if not p.include_cjc:
        return 0.0
    v_fc = p.FC_Q * p.VJC_Q
    if v_bc <= v_fc:
        return p.CJC_Q * ((1.0 - v_bc / p.VJC_Q) ** (-p.MJC_Q))
    return (
        p.CJC_Q
        * ((1.0 - p.FC_Q) ** (-(1.0 + p.MJC_Q)))
        * (1.0 - p.FC_Q * (1.0 + p.MJC_Q) + p.MJC_Q * (v_bc / p.VJC_Q))
    )


def diode_branch(v_diff: float, p: CircuitParams) -> tuple[float, float]:
    """
    Exact closed-form current I_DB [A] and conductance dI_DB/d(v_diff) [S] for
    the series branch R7 + D3 (1N4148 with ohmic RS_D), where v_diff = VC - V1.

    Rearranging the Shockley loop equation yields u + ln(u) = z, with
        r_eff = R7 + RS_D,   nv = N_D * VT,   k = (IS_D * r_eff) / nv,
        z = ln(k) + (v_diff + IS_D * r_eff) / nv,   u = (I_DB + IS_D) * r_eff / nv.
    Solving u = wrightomega(z) avoids overflow of lambertw(exp(z)) at high bias, 
    which previously proved to be problematic; differentiating via 
    omega'(z) = omega / (1 + omega) gives dI_DB/d(v_diff).
    """
    r_eff = p.R7 + p.RS_D
    nv = p.N_D * p.VT
    k = (p.IS_D * r_eff) / nv
    z = np.log(k) + (v_diff + p.IS_D * r_eff) / nv
    w = float(np.real(wrightomega(z)))
    i_db = (nv / r_eff) * w - p.IS_D
    di_dv = (1.0 / r_eff) * (w / (1.0 + w))
    return i_db, di_dv


def _gp_core(
    v_be: float, v_bc: float, p: CircuitParams
) -> tuple[float, float, float, float, float, float]:
    """
    Intrinsic static Gummel-Poon currents (I_C, I_B) [A] and the exact partial
    derivatives (dI_C/dv_be, dI_C/dv_bc, dI_B/dv_be, dI_B/dv_bc) [S] at the
    internal junction voltages (v_be, v_bc) = (V_B'E', V_B'C').
    """
    vt = p.VT

    # Forward transport-current (always active)
    nf_vt = p.NF_Q * vt
    ef, def_du = _safe_exp(v_be / nf_vt)
    i_f = p.IS_Q * (ef - 1.0)
    dif_dvbe = p.IS_Q * def_du / nf_vt

    # Reverse transport-injection (soft-saturation/B-C forward bias)
    if p.include_soft_sat:
        nr_vt = p.NR_Q * vt
        er, der_du = _safe_exp(v_bc / nr_vt)
        i_r = p.IS_Q * (er - 1.0)
        dir_dvbc = p.IS_Q * der_du / nr_vt
        i_r_base = i_r / p.BR_Q
        dirb_dvbc = dir_dvbc / p.BR_Q
    else:
        i_r = 0.0
        dir_dvbc = 0.0
        i_r_base = 0.0
        dirb_dvbc = 0.0

    # Non-ideal space-charge recombination (B-C term gated on include_soft_sat)
    if p.include_recomb:
        ne_vt = p.NE_Q * vt
        ee, dee_du = _safe_exp(v_be / ne_vt)
        i_be_rec = p.ISE_Q * (ee - 1.0)
        dibe_dvbe = p.ISE_Q * dee_du / ne_vt
        if p.include_soft_sat:
            nc_vt = p.NC_Q * vt
            ec, dec_du = _safe_exp(v_bc / nc_vt)
            i_bc_rec = p.ISC_Q * (ec - 1.0)
            dibc_dvbc = p.ISC_Q * dec_du / nc_vt
        else:
            i_bc_rec = 0.0
            dibc_dvbc = 0.0
    else:
        i_be_rec = 0.0
        dibe_dvbe = 0.0
        i_bc_rec = 0.0
        dibc_dvbc = 0.0

    # Base-charge factor qb = (q1/2)*(1 + sqrt(1+4*q2)):
    # q1 models Early base-width modulation; q2 models high-level injection.
    # Clamps serve to protect wide Newton trial-steps, and importantly, are never hit on the attractor.
    if p.include_gp_qb:
        inv_q1 = 1.0 - v_bc / p.VAF_Q - v_be / p.VAR_Q
        if inv_q1 > 1e-3:
            q1 = 1.0 / inv_q1
            dq1_dvbe = (q1 * q1) / p.VAR_Q
            dq1_dvbc = (q1 * q1) / p.VAF_Q
        else:
            q1 = 1000.0
            dq1_dvbe = 0.0
            dq1_dvbc = 0.0
        q2_raw = i_f / p.IKF_Q + i_r / p.IKR_Q
        if q2_raw > 0.0:
            q2 = q2_raw
            dq2_dvbe = dif_dvbe / p.IKF_Q
            dq2_dvbc = dir_dvbc / p.IKR_Q
        else:
            q2 = 0.0
            dq2_dvbe = 0.0
            dq2_dvbc = 0.0
        s = float(np.sqrt(1.0 + 4.0 * q2))
        qb = 0.5 * q1 * (1.0 + s)
        dqb_dvbe = 0.5 * dq1_dvbe * (1.0 + s) + q1 * (dq2_dvbe / s)
        dqb_dvbc = 0.5 * dq1_dvbc * (1.0 + s) + q1 * (dq2_dvbc / s)

        num = i_f - i_r
        inv_qb2 = 1.0 / (qb * qb)
        i_ct = num / qb
        dict_dvbe = (dif_dvbe * qb - num * dqb_dvbe) * inv_qb2
        dict_dvbc = (-dir_dvbc * qb - num * dqb_dvbc) * inv_qb2
    else:
        i_ct = i_f - i_r
        dict_dvbe = dif_dvbe
        dict_dvbc = -dir_dvbc

    # Assemble terminal currents and the exact conductances
    i_c = i_ct - i_r_base - i_bc_rec
    i_b = i_f / p.BF_Q + i_be_rec + i_r_base + i_bc_rec
    dic_dvbe = dict_dvbe
    dic_dvbc = dict_dvbc - dirb_dvbc - dibc_dvbc
    dib_dvbe = dif_dvbe / p.BF_Q + dibe_dvbe
    dib_dvbc = dirb_dvbc + dibc_dvbc
    return i_c, i_b, dic_dvbe, dic_dvbc, dib_dvbe, dib_dvbc


def bjt_currents(
    vb: float, vc: float, p: CircuitParams
) -> tuple[float, float, float, float]:
    """
    Static Gummel-Poon terminal currents and derivatives (I_C, I_B, dI_C/dV_C,
    dI_B/dV_C) evaluated at fixed state x (so dV_B/dV_C = 1 and
    v_bc_ext = V_B - V_C = -(x2 + x3) is constant).

    When p.include_term_r is True, resolves internal drops across RB, RE, RC
    (grounded emitter) with damped 2x2 Newton on:
        r1 = v_be - vb       + I_B * RB + (I_C + I_B) * RE = 0
        r2 = v_bc - v_bc_ext + I_B * RB - I_C * RC         = 0
    Implicit differentiation at fixed x gives dr/dV_C = [-1, 0]^T, so
    [dv_be/dV_C, dv_bc/dV_C]^T = J^{-1} [1, 0]^T = [j22, -j21]^T / det(J).
    """
    v_bc_ext = vb - vc
    if not p.include_term_r:
        i_c, i_b, dic_dvbe, _, dib_dvbe, _ = _gp_core(vb, v_bc_ext, p)
        return i_c, i_b, dic_dvbe, dib_dvbe

    rb, re, rc = p.RB_Q, p.RE_Q, p.RC_Q
    # Warm-start internal voltages at external terminal voltages (drops are < ~1 mV)
    v_be = vb
    v_bc = v_bc_ext
    for _ in range(25):
        i_c, i_b, dic_dbe, dic_dbc, dib_dbe, dib_dbc = _gp_core(v_be, v_bc, p)
        r1 = v_be - vb + i_b * rb + (i_c + i_b) * re
        r2 = v_bc - v_bc_ext + i_b * rb - i_c * rc
        norm0 = max(abs(r1), abs(r2))
        if norm0 < 1e-13:
            break
        j11 = 1.0 + (rb + re) * dib_dbe + re * dic_dbe
        j12 = (rb + re) * dib_dbc + re * dic_dbc
        j21 = rb * dib_dbe - rc * dic_dbe
        j22 = 1.0 + rb * dib_dbc - rc * dic_dbc
        det = j11 * j22 - j12 * j21
        d_be = -(j22 * r1 - j12 * r2) / det
        d_bc = -(-j21 * r1 + j11 * r2) / det

        # Halfing the line search on infinity-norm residual
        step = 1.0
        while step > 1e-4:
            vbe_n = v_be + step * d_be
            vbc_n = v_bc + step * d_bc
            ic_n, ib_n, _, _, _, _ = _gp_core(vbe_n, vbc_n, p)
            r1_n = vbe_n - vb + ib_n * rb + (ic_n + ib_n) * re
            r2_n = vbc_n - v_bc_ext + ib_n * rb - ic_n * rc
            if max(abs(r1_n), abs(r2_n)) < norm0 or max(abs(r1_n), abs(r2_n)) < 1e-13:
                v_be, v_bc = vbe_n, vbc_n
                break
            step *= 0.5
        else:
            v_be += step * d_be
            v_bc += step * d_bc

    # Implicit-function sensitivity of terminal currents wrt VC at fixed x
    i_c, i_b, dic_dbe, dic_dbc, dib_dbe, dib_dbc = _gp_core(v_be, v_bc, p)
    j11 = 1.0 + (rb + re) * dib_dbe + re * dic_dbe
    j12 = (rb + re) * dib_dbc + re * dic_dbc
    j21 = rb * dib_dbe - rc * dic_dbe
    j22 = 1.0 + rb * dib_dbc - rc * dic_dbc
    det = j11 * j22 - j12 * j21
    dvbe_dvc = j22 / det
    dvbc_dvc = -j21 / det
    dic_dvc = dic_dbe * dvbe_dvc + dic_dbc * dvbc_dvc
    dib_dvc = dib_dbe * dvbe_dvc + dib_dbc * dvbc_dvc
    return i_c, i_b, dic_dvc, dib_dvc

# ==============================================================================
# DAE Formulation & Algebraic Solver
# ==============================================================================

def vc_constraint(vc: float, x: np.ndarray, p: CircuitParams) -> tuple[float, float]:
    """
    Algebraic KCL constraint g(x, VC) = 0 [A] and exact derivative dg/dVC [S]
    at fixed state x, formed by summing currents leaving the {VC, V2, VB, VA}
    supernode (leaving = positive):

        I_B - (x1 - VB)/R1 + V2/R3 + VA/R5 - (VCC - VC)/R4
            + I_C + I_DB + (VC - x1)/R2 = 0

    Internal CJC displacement current flows strictly between VB and VC and
    cancels out of this supernode sum. Because x1...x4 are held fixed,
    dV2/dVC = dVB/dVC = dVA/dVC = d(VC - x1)/dVC = 1. Positive linear
    conductances plus increasing device currents keep dg/dVC > 0 across the
    operating range, giving a unique root, and thus a well-posed Index-1 DAE.
    """
    x1, x2, x3, x4 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    v2 = vc - x2
    vb = v2 - x3
    va = vc - x4

    i_db, didb_dvc = diode_branch(vc - x1, p)
    i_c, i_b, dic_dvc, dib_dvc = bjt_currents(vb, vc, p)

    g = (
        i_b
        - (x1 - vb) / p.R1
        + v2 / p.R3
        + va / p.R5
        - (p.VCC - vc) / p.R4
        + i_c
        + i_db
        + (vc - x1) / p.R2
    )
    dg = (
        dib_dvc
        + 1.0 / p.R1
        + 1.0 / p.R2
        + 1.0 / p.R3
        + 1.0 / p.R4
        + 1.0 / p.R5
        + dic_dvc
        + didb_dvc
    )
    return g, dg


def solve_vc(
    x: np.ndarray,
    vc_guess: float,
    p: CircuitParams,
    tol_i: float = 1e-13,
    tol_v: float = 1e-12,
) -> float:
    """
    Solve g(x, VC) = 0 for VC [V] using safeguarded 1D Newton-Raphson with
    adaptive exponential bracketing (assuming g crosses from negative to positive).

    During bracketing, the previous boundary is reused on each shift so only
    one constraint evaluation is needed per step. Inside the bracket, Newton
    steps are accepted only when dg/dVC > 0 and the iterate stays strictly
    within (lo, hi); otherwise the step falls back to bisection. Terminates
    when |g| < tol_i (0.1 pA) or when both step and bracket widths satisfy tol_v.
    """
    # Phase 1: expand bracket around warm-start guess until g(lo) <= 0 <= g(hi)
    lo = vc_guess - 0.1
    hi = vc_guess + 0.1
    g_lo, _ = vc_constraint(lo, x, p)
    g_hi, _ = vc_constraint(hi, x, p)
    step = 0.2
    for _ in range(40):
        if g_lo <= 0.0 <= g_hi:
            break
        if g_lo > 0.0:
            hi, g_hi = lo, g_lo
            lo -= step
            g_lo, _ = vc_constraint(lo, x, p)
        elif g_hi < 0.0:
            lo, g_lo = hi, g_hi
            hi += step
            g_hi, _ = vc_constraint(hi, x, p)
        step *= 2.0

    # Phase 2: safeguarded Newton-bisection refinement
    vc = float(np.clip(vc_guess, lo, hi))
    for _ in range(60):
        g_val, dg_val = vc_constraint(vc, x, p)
        if abs(g_val) < tol_i:
            return vc
        if g_val < 0.0:
            lo = vc
        else:
            hi = vc
        cand = vc - g_val / dg_val if dg_val > 0.0 else 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        if abs(cand - vc) < tol_v and (hi - lo) < 10.0 * tol_v:
            return cand
        vc = cand
    return 0.5 * (lo + hi)


def _state_derivatives(x: np.ndarray, vc: float, p: CircuitParams) -> np.ndarray:
    """
    Compute state derivatives dx/dt [V/s], given the state x and consistent VC(x).

    Node KCL balances give:
        V1: C1 * dx1 = I_DB + (VC - x1)/R2 - (x1 - VB)/R1
        VA: C4 * dx4 = VA / R5
        V2: C2 * dx2 - C3 * dx3 = V2 / R3
        VB: C3 * dx3 + (x1 - VB)/R1 = I_B + i_CJC

    Because C2--C3--CJC forms a closed capacitor loop, V_BC = VB - VC = -(x2 + x3),
    so CJC introduces no fifth state variable. Since SPICE defines incremental
    depletion capacitance CJC(v_bc) = dQ/dv_bc, i_CJC = -c_jc * (dx2 + dx3) with
    no extra (dC/dv)*v term. Rearranging V2 and VB yields the 2x2 system:
        [ C2,      -C3    ] [ dx2 ] = [      V2 / R3     ]
        [ c_jc, C3 + c_jc ] [ dx3 ]   [ I_B - (x1-VB)/R1 ]
    solved analytically below; setting c_jc = 0 recovers the decoupled form.
    """
    x1, x2, x3, x4 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    v2 = vc - x2
    vb = v2 - x3
    va = vc - x4

    i_db, _ = diode_branch(vc - x1, p)
    _, i_b, _, _ = bjt_currents(vb, vc, p)

    i_r3 = v2 / p.R3
    i_b_net = i_b - (x1 - vb) / p.R1
    c_jc = cjc_cap(-(x2 + x3), p)
    denom = p.C2 * p.C3 + c_jc * (p.C2 + p.C3)

    dx1 = (i_db + (vc - x1) / p.R2 - (x1 - vb) / p.R1) / p.C1
    dx2 = ((p.C3 + c_jc) * i_r3 + p.C3 * i_b_net) / denom
    dx3 = (-c_jc * i_r3 + p.C2 * i_b_net) / denom
    dx4 = (va / p.R5) / p.C4
    return np.array([dx1, dx2, dx3, dx4], dtype=float)

# ==============================================================================
# Time Integration
# ==============================================================================

def simulate(
    p: CircuitParams,
    t_span: tuple[float, float],
    t_eval: np.ndarray,
    x0: np.ndarray,
    vc0: float,
    c_par: float | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> dict[str, np.ndarray]:
    """
    Integrate the oscillator over t_span using SciPy's L-stable implicit Radau
    solver; chosen for stiffness across fast RC/device corners against the
    empirical ~0.42 ms period.

    Two modes are supported:
      - Index-1 DAE (c_par is None): evolves the 4D capacitor state x while
        solving g(x, VC) = 0 at every RHS evaluation via solve_vc().
      - Stiff ODE (c_par > 0 [F]): adds a virtual parasitic capacitor VC--GND,
        turning the supernode KCL g(x, VC) + c_par * dVC/dt = 0 into a 5D ODE
        with dVC/dt = -g(x, VC) / c_par (singular perturbation check).

    max_step = 20 us guarantees >= ~21 steps per cycle, so that adaptive stepping 
    does not skip narrow turn-on corners. Returns node voltages [V] and KCL 
    residuals [A] evaluated on t_eval.
    """
    if c_par is None:
        # Mutable single-element cell warm-starts Newton from the last VC value.
        # Safe across Radau Jacobian probes/rejected steps due to adaptive bracketing.
        vc_cache = [float(vc0)]

        def rhs(_t: float, x: np.ndarray) -> np.ndarray:
            vc = solve_vc(x, vc_cache[0], p)
            vc_cache[0] = vc
            return _state_derivatives(x, vc, p)

        sol = solve_ivp(
            rhs, t_span, x0, method="Radau", t_eval=t_eval,
            rtol=rtol, atol=atol, max_step=2e-5,
        )
        if not sol.success:
            raise RuntimeError(f"DAE integration failed: {sol.message}")

        # Reconstruct consistent VC and KCL residual at the requested output times
        x_arr = sol.y
        vc_arr = np.empty(len(sol.t), dtype=float)
        res_arr = np.empty(len(sol.t), dtype=float)
        guess = float(vc0)
        for idx in range(len(sol.t)):
            guess = solve_vc(x_arr[:, idx], guess, p)
            vc_arr[idx] = guess
            res_arr[idx], _ = vc_constraint(guess, x_arr[:, idx], p)
    else:
        # Regularized 5D stiff ODE: y = [x1, x2, x3, x4, VC]
        y0 = np.append(x0, vc0)

        def rhs_ode(_t: float, y: np.ndarray) -> np.ndarray:
            x, vc = y[:4], float(y[4])
            dx = _state_derivatives(x, vc, p)
            g_val, _ = vc_constraint(vc, x, p)
            dvc = -g_val / c_par
            return np.append(dx, dvc)

        sol = solve_ivp(
            rhs_ode, t_span, y0, method="Radau", t_eval=t_eval,
            rtol=rtol, atol=atol, max_step=2e-5,
        )
        if not sol.success:
            raise RuntimeError(f"Stiff ODE integration failed: {sol.message}")

        x_arr = sol.y[:4]
        vc_arr = sol.y[4]
        res_arr = np.array(
            [vc_constraint(float(vc_arr[i]), x_arr[:, i], p)[0] for i in range(len(sol.t))]
        )

    # Recover physical node voltages from x = [V1, VC - V2, V2 - VB, VC - VA]
    v1 = x_arr[0]
    v2 = vc_arr - x_arr[1]
    vb = v2 - x_arr[2]
    va = vc_arr - x_arr[3]
    return {
        "t": sol.t, "vc": vc_arr, "v1": v1, "v2": v2,
        "vb": vb, "va": va, "residual": res_arr,
    }


# ==============================================================================
# LTspice I/O & Analysis Helpers
# ==============================================================================

def load_ltspice_export(path: Path) -> dict[str, np.ndarray]:
    """
    Load an LTspice tab- (.txt) or comma-delimited (.csv) time-domain export.

    Tries UTF-8 then Latin-1 (to handle legacy Windows encodings), detects the
    delimiter from the header row, and lowercases column names for consistent
    lookups across LTspice versions (e.g., 'time', 'v(vc)', 'ic(q1)', 'i(d1)').
    """
    for enc in ("utf-8", "latin-1"):
        try:
            with path.open("r", encoding=enc) as fh:
                header_line = fh.readline().strip()
            delim = "\t" if "\t" in header_line else ","
            headers = [h.strip().lower() for h in header_line.split(delim)]
            data = np.loadtxt(path, delimiter=delim, skiprows=1, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise RuntimeError(f"Could not decode {path}")

    # Preserve 2D shape if the export contains only a single data row
    if data.ndim == 1:
        data = data[None, :]
    return {name: data[:, col] for col, name in enumerate(headers)}


def audit_ltspice_device_models(lt: dict[str, np.ndarray], p: CircuitParams) -> None:
    """
    Evaluate static Python device equations directly at LTspice node voltages
    (downsampled uniformly to ~20,000 rows for speed).

    This isolates DC/static equation fidelity from time-integration error;
    dynamic displacement currents (e.g., BC547C CJC/CJE/TF, 1N4148 Cjo) are
    omitted from the static check and appear directly in the reported residuals.
    Supports both standalone ('i(d1)') and full-chain ('i(d3)') diode naming.
    """
    n = len(lt["time"])
    step = max(1, n // 20000)
    sl = slice(0, n, step)
    v1, v2, va, vb, vc = (
        lt["v(v1)"][sl], lt["v(v2)"][sl], lt["v(va)"][sl], lt["v(vb)"][sl], lt["v(vc)"][sl]
    )

    kcl_res = np.empty(len(vc))
    ic_py = np.empty(len(vc))
    id_py = np.empty(len(vc))
    for i in range(len(vc)):
        x = np.array([v1[i], vc[i] - v2[i], v2[i] - vb[i], vc[i] - va[i]])
        kcl_res[i], _ = vc_constraint(float(vc[i]), x, p)
        ic_py[i] = bjt_currents(float(vb[i]), float(vc[i]), p)[0]
        id_py[i] = diode_branch(float(vc[i] - v1[i]), p)[0]

    print(f"\n--- Static Model Check vs LTspice ({len(vc)} sampled rows) ---")
    print(f"KCL g(x_LT, VC_LT)  : RMS = {np.sqrt(np.mean(kcl_res**2))*1e6:.3f} uA, max|g| = {np.max(np.abs(kcl_res))*1e6:.3f} uA")
    if "ic(q1)" in lt:
        err_ic = ic_py - lt["ic(q1)"][sl]
        print(f"Ic(Q1) residual     : RMS = {np.sqrt(np.mean(err_ic**2))*1e6:.3f} uA, max|e| = {np.max(np.abs(err_ic))*1e6:.3f} uA")
    d_key = "i(d1)" if "i(d1)" in lt else ("i(d3)" if "i(d3)" in lt else None)
    if d_key is not None:
        err_id = id_py - lt[d_key][sl]
        print(f"{d_key.upper()} residual       : RMS = {np.sqrt(np.mean(err_id**2))*1e6:.3f} uA, max|e| = {np.max(np.abs(err_id))*1e6:.3f} uA")


def extract_troughs(t: np.ndarray, sig: np.ndarray, min_spacing_s: float = 0.22e-3) -> np.ndarray:
    """
    Extract local minima (troughs) of sig using scipy.signal.find_peaks on -sig.

    min_spacing_s = 0.22 ms sits just above half the nominal oscillation period
    (T ~ 0.42 ms) to suppress intra-cycle ripples without skipping valid cycles.
    Note: converts time spacing to sample index via median(diff(t)), which is
    exact on uniform grids; interpolate non-uniform LTspice exports first if
    strict minimum time separation is required around dense transients.
    """
    dt = float(np.median(np.diff(t)))
    dist = max(1, int(min_spacing_s / dt))
    idx, _ = find_peaks(-sig, distance=dist)
    return sig[idx]

# ==============================================================================
# CLI Entry Point
# ==============================================================================

def main() -> None:
    """
    Command-line interface for running standalone simulations, LTspice overlays,
    and Run 0 -> Run 2 model-fidelity ablations.

    Note: The frozen Run 2 physics requires passing --with-cjc explicitly
    (include_cjc defaults to False for backwards-compatible ablation commands).
    """
    ap = argparse.ArgumentParser(description="Twin-T chaotic oscillator index-1 DAE solver")
    ap.add_argument("--ltspice", type=Path, default=None, help="LTspice .txt/.csv export to overlay")
    ap.add_argument("--t-stop", type=float, default=0.15, help="Standalone simulation stop time [s]")
    ap.add_argument("--t-start", type=float, default=0.05, help="Standalone burn-in cutoff [s]")
    ap.add_argument("--dt", type=float, default=2e-6, help="Uniform output sample step [s]")
    ap.add_argument("--c-par", type=float, default=None, help="Optional VC parasitic cap [F] for stiff ODE")
    ap.add_argument("--pdf-ideal", action="store_true", help="Disable soft-sat, recomb & GP qb")
    ap.add_argument("--no-term-r", action="store_true", help="Disable internal BC547C RB, RE, RC (Run 0 ablation)")
    ap.add_argument("--with-cjc", action="store_true", help="Include BC547C B-C depletion capacitance CJC")
    ap.add_argument("--save-npz", type=Path, default=None, help="Optional path to save simulated signals")
    ap.add_argument("--save-fig", type=Path, default=None, help="Optional path to save overlay figure")
    ap.add_argument("--no-show", action="store_true", help="Skip interactive plt.show() window")
    args = ap.parse_args()

    p = CircuitParams(
        include_soft_sat=not args.pdf_ideal,
        include_recomb=not args.pdf_ideal,
        include_gp_qb=not args.pdf_ideal,
        include_term_r=not args.no_term_r,
        include_cjc=args.with_cjc,
    )

    # Seed initial state either from the first LTspice row (for time-domain
    # shadowing checks) or near the nominal attractor with burn-in discarded.
    lt = None
    if args.ltspice is not None:
        lt = load_ltspice_export(args.ltspice)
        audit_ltspice_device_models(lt, p)
        t_lt = lt["time"]
        vc0 = float(lt["v(vc)"][0])
        v1_0 = float(lt["v(v1)"][0])
        v2_0 = float(lt["v(v2)"][0])
        vb_0 = float(lt["v(vb)"][0])
        va_0 = float(lt["v(va)"][0]) if "v(va)" in lt else 0.0
        t_span = (float(t_lt[0]), float(t_lt[-1]))
        t_eval = np.arange(t_span[0], t_span[1], args.dt)
    else:
        vc0, v1_0, v2_0, vb_0, va_0 = 0.85, 0.78, 0.0, 0.605, 0.0
        t_span = (0.0, args.t_stop)
        t_eval = np.arange(args.t_start, args.t_stop, args.dt)

    # Map node voltages into DAE state vector x = [V1, VC - V2, V2 - VB, VC - VA]
    x0 = np.array([v1_0, vc0 - v2_0, v2_0 - vb_0, vc0 - va_0], dtype=float)
    sim = simulate(p, t_span, t_eval, x0, vc0, c_par=args.c_par)

    # Quick cycle-count frequency estimate (resolution is ~1 / window_len, e.g.,
    # 10 Hz over a 100 ms span). Exact period/FFT invariants live in Phase 1.
    troughs_sim = extract_troughs(sim["t"], sim["vc"])
    f_est = (len(troughs_sim) - 1) / (sim["t"][-1] - sim["t"][0]) if len(troughs_sim) > 1 else 0.0

    # Build self-documenting model label for console/run-log records
    bjt_parts = ["forward-active ideal" if args.pdf_ideal else "GP (soft-sat + recomb + qb)"]
    if p.include_term_r:
        bjt_parts.append("RB/RE/RC")
    if p.include_cjc:
        bjt_parts.append("CJC")
    bjt_label = " + ".join(bjt_parts)

    print(f"\n--- Python DAE Run Summary ---")
    print(f"Solver mode         : {'stiff ODE (Cp=' + str(args.c_par) + ' F)' if args.c_par else 'Index-1 DAE (wrightomega + Newton)'}")
    print(f"BJT model           : {bjt_label}")
    print(f"Max |g(x, VC)|      : {np.max(np.abs(sim['residual'])):.3e} A")
    print(f"Mean f_osc (est)    : {f_est:.1f} Hz  (T ≈ {1e3 / f_est:.3f} ms)" if f_est > 0 else "Mean f_osc (est)    : N/A")
    for k in ("vc", "v1", "v2", "vb", "va"):
        print(f"  {k.upper():2s}: [{sim[k].min():+.4f}, {sim[k].max():+.4f}] V")

    if args.save_npz is not None:
        args.save_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_npz, **sim)

    # Diagnostic 3-panel figure: initial 8 ms (overlay) or final 8 ms (standalone),
    # V(v1)-V(v2) phase-space projection, and 1D V(vc) trough return map.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    if lt is not None:
        t_win_start = float(sim["t"][0])
        t_win_end = min(float(sim["t"][-1]), t_win_start + 8e-3)
        zoom_title = "V(vc) Initial 8 ms Overlay"
    else:
        t_win_end = float(sim["t"][-1])
        t_win_start = max(float(sim["t"][0]), t_win_end - 8e-3)
        zoom_title = "V(vc) Final 8 ms"

    m_sim = (sim["t"] >= t_win_start) & (sim["t"] <= t_win_end)
    axes[0].plot(sim["t"][m_sim] * 1e3, sim["vc"][m_sim], lw=1.0, label="Python DAE")
    axes[1].plot(sim["v2"] * 1e3, sim["v1"] * 1e3, lw=0.35, alpha=0.8, label="Python DAE")
    if len(troughs_sim) > 1:
        axes[2].scatter(troughs_sim[:-1], troughs_sim[1:], s=10, alpha=0.75, label="Python DAE")

    if lt is not None:
        m_lt = (lt["time"] >= t_win_start) & (lt["time"] <= t_win_end)
        axes[0].plot(lt["time"][m_lt] * 1e3, lt["v(vc)"][m_lt], lw=0.9, ls="--", alpha=0.85, label="LTspice")
        axes[1].plot(lt["v(v2)"] * 1e3, lt["v(v1)"] * 1e3, lw=0.3, alpha=0.45, label="LTspice")
        troughs_lt = extract_troughs(lt["time"], lt["v(vc)"])
        if len(troughs_lt) > 1:
            axes[2].scatter(troughs_lt[:-1], troughs_lt[1:], s=10, alpha=0.55, marker="x", label="LTspice")

    axes[0].set(title=zoom_title, xlabel="Time [ms]", ylabel="V(vc) [V]")
    axes[1].set(title="Phase Portrait: V(v1) vs V(v2)", xlabel="V(v2) [mV]", ylabel="V(v1) [mV]")
    axes[2].set(title="V(vc) Trough Return Map", xlabel="V_trough[n] [V]", ylabel="V_trough[n+1] [V]")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    if args.save_fig is not None:
        args.save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save_fig, dpi=200)
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()