"""
twin_t_dae.py -- Index-1 DAE (and optional stiff-ODE) solver for the
shunt-diode chaotic Twin-T oscillator.

Overview
--------
This module is the physics core for the standalone oscillator model and
validation suite. Rather than handing the full nodal circuit to a black-box
ODE solver (or linearising around forward-active bias), the four capacitor
voltages form the state vector and the collector voltage VC is kept as an
algebraic variable solved at every RHS evaluation via safeguarded 1D Newton.
In accordance with the attractor, Q1 drifts into soft saturation near its
voltage troughs and D3 sees strong forward bias, so the model keeps static
Gummel-Poon physics (reverse injection, non-ideal recombination, Early and
high-injection base charge, internal RB/RE/RC drops), lumped B-C depletion
capacitance (CJC), and an exact Lambert-W / Wright-omega solution for the
R7-D3 branch.

Component numbering follows the full-chain LTspice schematic:
    R1 = 120 kOhm (VB -- V1)        C1 = 12 nF  (V1 -- GND)
    R2 = 120 kOhm (VC -- V1)        C2 = 3.3 nF (VC -- V2)
    R3 = 220 Ohm  (V2 -- GND)       C3 = 3.3 nF (V2 -- VB)
    R4 = 6.8 kOhm (VCC -- VC)       C4 = 90 pF  (VC -- VA)
    R5 = 10 kOhm  (VA -- GND)       Q1 = BC547C
    R7 = 10 kOhm  (VC -- D3 anode)  D3 = 1N4148 (cathode -- V1)

Standalone .asc mapping: R2->R3, R3->R4, R4->R5, R5->R2, R6->R7, D1->D3.

State vector:       x = [V1, VC - V2, V2 - VB, VC - VA]
Algebraic variable: VC  (from KCL at the supernode giving g(x, VC) = 0)

Code Layout & Contents
----------------------
1. Constants & Parameters
   - K_B, Q_E and CircuitParams dataclass (all SI units, T_C = 27 C).
   - Passive values, BC547C parameters from LTspice standard.bjt, 1N4148
     static parameters from standard.dio, and five ablation toggles
     (include_soft_sat, include_recomb, include_gp_qb, include_term_r,
     include_cjc). Note that include_cjc defaults to False for CLI backwards
     compatibility; pass include_cjc=True explicitly for the validated model.

2. Device Models
   - _safe_exp()    : C1-smooth exp with linear continuation to avoid overflow.
   - cjc_cap()      : SPICE B-C depletion capacitance (linearised past FC*VJC).
   - diode_branch() : Exact R7 + D3 current and conductance via wrightomega().
   - _gp_core()     : Intrinsic static Gummel-Poon (I_C, I_B) and 4 partials.
   - bjt_currents() : Wraps _gp_core(); optionally solves RB/RE/RC drops with
                      damped 2x2 Newton and implicit differentiation wrt VC.

3. DAE Constraint & State RHS
   - vc_constraint()      : Supernode KCL residual g(x, VC) and dg/dVC.
   - solve_vc()           : Adaptive bracketing + safeguarded Newton-bisection.
   - _state_derivatives() : dx/dt from KCL at V1, VA, V2, VB (solves the 2x2
                            C2--C3--CJC coupling analytically when CJC > 0).

4. Time Integration
   - simulate() : Implicit Radau solver (max_step = 20 us). Runs as a 4D
                  Index-1 DAE when c_par=None, or as a regularised 5D stiff
                  ODE (virtual VC--GND cap) when c_par > 0 as a cross-check.
                  Returns dict keys: t, vc, v1, v2, vb, va, residual.

5. LTspice I/O & Quick Checks
   - load_ltspice_export()         : Reads tab/comma .txt/.csv exports with
                                     lowercased headers (UTF-8 / Latin-1).
   - audit_ltspice_device_models() : Checks static device equations directly
                                     on LTspice waveforms (~20k strided rows);
                                     accepts either i(d1) or i(d3).
   - extract_troughs()             : Local-minimum finder via median(diff(t))
                                     (interpolate non-uniform exports first).

6. CLI Entry Point
   - main() : Runs standalone sims, LTspice overlays, stiff-ODE cross-checks,
              and model ablations (--pdf-ideal, --no-term-r, --with-cjc).
              Optionally writes a compressed .npz (--save-npz) and 3-panel
              summary figure (--save-fig, --no-show).

Interactions With Other Scripts
-------------------------------
This module sits at the base of the oscillator analysis pipeline and does not
import from any sibling scripts:
  - oscillator_utils.py : Imports CircuitParams, bjt_currents, cjc_cap,
                          diode_branch, and simulate (as simulate_frozen, for
                          parity checks). Mirrors the KCL/RHS equations in
                          eval_supernode() and state_derivatives_cached() so
                          device calls are evaluated once per Newton/RHS step.
  - lyapunov_qr.py      : Imports CircuitParams, _gp_core, _state_derivatives,
                          diode_branch, and solve_vc (_state_derivatives and
                          solve_vc only inside verify_analytical_jacobian()).
                          Mirrors the 2x2 RB/RE/RC Newton solve and CJC formula
                          for exact analytical derivatives.
  - rosenstein_audit.py : Imports load_ltspice_export for optional LTspice
                          comparison runs; otherwise consumes cached outputs
                          via oscillator_utils.
  - nominal_invariants.py, bifurcation_r7.py : Do not import twin_t_dae.py
                          directly; both go through oscillator_utils.py.
  - Saved .npz outputs  : --save-npz writes the dict returned by simulate()
                          (t, vc, v1, v2, vb, va, residual). Standalone
                          LTspice .txt/.csv exports are loaded via
                          load_ltspice_export().
  - Full-chain bitstream extraction scripts read LTspice .raw output directly
    and do not depend on this standalone solver.

Some Notes
----------
- Post-burn-in VC reconstruction in simulate() seeds t_eval[0] with vc0 (t = 0);
  adaptive bracketing handles this cleanly at the cost of a couple of extra
  Newton steps on the first saved point.
- _gp_core() and _state_derivatives() carry leading underscores despite being
  imported by lyapunov_qr.py; keep their signatures stable if refactoring.
  Any topology or KCL edits here must also be mirrored in oscillator_utils.py
  (eval_supernode, state_derivatives_cached) and lyapunov_qr.py
  (bjt_full_jacobian, cjc_and_deriv, analytical_jacobian).
- The BJT's CJE/VJE/MJE, TF/TR, CJS, XCJC split, the diode's Cjo/TT/BV, and
  thermal drift terms are intentionally omitted.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.special import wrightomega

K_B = 1.380649e-23      # Boltzmann constant [J/K]
Q_E = 1.602176634e-19   # Elementary charge [C]


@dataclass
class CircuitParams:
    """Component and SPICE device parameters in SI units (full-chain numbering)."""

    VCC: float = 5.0

    # Twin-T core and damping branch (Ohm, F)
    R1: float = 120e3       # VB -- V1
    R2: float = 120e3       # VC -- V1
    R3: float = 220.0       # V2 -- GND
    R4: float = 6.8e3       # VCC -- VC
    R5: float = 10e3        # VA -- GND
    R7: float = 10e3        # VC -- D3 anode
    C1: float = 12e-9       # V1 -- GND
    C2: float = 3.3e-9      # VC -- V2
    C3: float = 3.3e-9      # V2 -- VB
    C4: float = 90e-12      # VC -- VA

    # Fixed at LTspice default (tnom = temp = 27 C); thermal drift terms
    # (XTB, EG, XTI) aren't modelled here.
    T_C: float = 27.0

    # Q1: BC547C parameters copied from LTspice standard.bjt.
    # RB == RBM == 1 Ohm, so current-dependent base resistance drops out.
    # Left out: CJE/VJE/MJE, TF/TR, CJS, and XCJC (CJC is lumped across VB--VC,
    # which already tracks LTspice envelopes to < 0.25%).
    IS_Q: float = 4.679e-14     # Transport saturation current [A]
    NF_Q: float = 1.01          # Forward emission coefficient
    ISE_Q: float = 2.642e-15    # B-E recombination saturation current [A]
    NE_Q: float = 1.581         # B-E recombination emission coefficient
    BF_Q: float = 458.7         # Ideal max forward beta
    IKF_Q: float = 0.1371       # Forward high-injection knee current [A]
    VAF_Q: float = 52.64        # Forward Early voltage [V]
    NR_Q: float = 1.019         # Reverse emission coefficient
    ISC_Q: float = 2.337e-14    # B-C recombination saturation current [A]
    NC_Q: float = 1.164         # B-C recombination emission coefficient
    BR_Q: float = 11.57         # Ideal max reverse beta
    IKR_Q: float = 0.1144       # Reverse high-injection knee current [A]
    VAR_Q: float = 364.5        # Reverse Early voltage [V]
    RB_Q: float = 1.0           # Base ohmic resistance [Ohm]
    RE_Q: float = 0.2598        # Emitter ohmic resistance [Ohm]
    RC_Q: float = 1.0           # Collector ohmic resistance [Ohm]
    CJC_Q: float = 4.42e-12     # Zero-bias B-C depletion capacitance [F]
    VJC_Q: float = 0.1994       # B-C built-in potential [V]
    MJC_Q: float = 0.2782       # B-C grading coefficient
    FC_Q: float = 0.7936        # Forward-bias depletion linearisation factor

    # D3: 1N4148 static parameters from LTspice standard.dio (no Cjo/TT/BV).
    IS_D: float = 2.52e-9       # Saturation current [A]
    N_D: float = 1.752          # Emission coefficient
    RS_D: float = 0.568         # Series ohmic resistance [Ohm]

    # Model-fidelity toggles used for the ablation study (ideal -> +RB/RE/RC -> +CJC).
    # include_cjc stays False by default so older CLI commands keep working;
    # pass include_cjc=True explicitly from Python for the full validated model.
    include_soft_sat: bool = True   # Reverse injection (I_R, ISC)
    include_recomb: bool = True     # Non-ideal B-E / B-C recombination (ISE, ISC)
    include_gp_qb: bool = True      # Base-charge factor qb (Early + high-injection)
    include_term_r: bool = True     # Internal RB, RE, RC drops
    include_cjc: bool = False       # Lumped B-C depletion capacitance (CJC)

    @property
    def VT(self) -> float:
        """Thermal voltage kT/q [V] (~25.865 mV at 27 C)."""
        return K_B * (self.T_C + 273.15) / Q_E


# --- Device models (BC547C Gummel-Poon, CJC, 1N4148 Lambert-W) ---

def _safe_exp(u: float, u_max: float = 45.0) -> tuple[float, float]:
    """exp(u) and its derivative, linearised past u_max to stop Newton overflows."""
    if u < -500.0:
        return 0.0, 0.0
    if u <= u_max:
        e = float(np.exp(u))
        return e, e
    e = float(np.exp(u_max))
    return e * (1.0 + (u - u_max)), e


def cjc_cap(v_bc: float, p: CircuitParams) -> float:
    """
    SPICE B-C depletion capacitance at v_bc = V_B - V_C, using standard C1
    linear continuation above FC * VJC so it stays bounded in soft saturation.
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
    Exact current [A] and conductance [S] for R7 in series with D3 (including RS_D),
    where v_diff = VC - V1.

    The Shockley loop rearranges to u + ln(u) = z, with
        r_eff = R7 + RS_D,   nv = N_D * VT,   k = (IS_D * r_eff) / nv,
        z = ln(k) + (v_diff + IS_D * r_eff) / nv,   u = (I_DB + IS_D) * r_eff / nv.
    Using wrightomega(z) avoids the float64 overflow you get from lambertw(exp(z))
    under strong forward bias; omega'(z) = omega / (1 + omega) gives dI_DB/dv.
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
    Intrinsic static Gummel-Poon (I_C, I_B) [A] and partials wrt internal
    junction voltages (v_be, v_bc) = (V_B'E', V_B'C') [S].
    """
    vt = p.VT

    nf_vt = p.NF_Q * vt
    ef, def_du = _safe_exp(v_be / nf_vt)
    i_f = p.IS_Q * (ef - 1.0)
    dif_dvbe = p.IS_Q * def_du / nf_vt

    # Reverse injection (matters once Q1 enters soft saturation)
    if p.include_soft_sat:
        nr_vt = p.NR_Q * vt
        er, der_du = _safe_exp(v_bc / nr_vt)
        i_r = p.IS_Q * (er - 1.0)
        dir_dvbc = p.IS_Q * der_du / nr_vt
        i_r_base = i_r / p.BR_Q
        dirb_dvbc = dir_dvbc / p.BR_Q
    else:
        i_r = dir_dvbc = i_r_base = dirb_dvbc = 0.0

    # Non-ideal recombination currents (B-C part follows include_soft_sat)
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
            i_bc_rec = dibc_dvbc = 0.0
    else:
        i_be_rec = dibe_dvbe = i_bc_rec = dibc_dvbc = 0.0

    # Base-charge factor qb = (q1/2) * (1 + sqrt(1 + 4*q2)): Early effect + high injection.
    # Clamps only guard wild Newton trial steps; neither triggers on the attractor.
    if p.include_gp_qb:
        inv_q1 = 1.0 - v_bc / p.VAF_Q - v_be / p.VAR_Q
        if inv_q1 > 1e-3:
            q1 = 1.0 / inv_q1
            dq1_dvbe = (q1 * q1) / p.VAR_Q
            dq1_dvbc = (q1 * q1) / p.VAF_Q
        else:
            q1, dq1_dvbe, dq1_dvbc = 1000.0, 0.0, 0.0
        q2_raw = i_f / p.IKF_Q + i_r / p.IKR_Q
        if q2_raw > 0.0:
            q2 = q2_raw
            dq2_dvbe = dif_dvbe / p.IKF_Q
            dq2_dvbc = dir_dvbc / p.IKR_Q
        else:
            q2 = dq2_dvbe = dq2_dvbc = 0.0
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
    Terminal (I_C, I_B, dI_C/dV_C, dI_B/dV_C) at fixed state x, where dV_B/dV_C = 1
    and v_bc_ext = V_B - V_C = -(x2 + x3) stays constant.

    With include_term_r enabled, a damped 2x2 Newton solves the internal drops
    across RB, RE, RC (grounded emitter):
        r1 = v_be - vb       + I_B * RB + (I_C + I_B) * RE = 0
        r2 = v_bc - v_bc_ext + I_B * RB - I_C * RC         = 0
    Implicit differentiation at fixed x gives dr/dV_C = [-1, 0]^T, so
    [dv_be/dV_C, dv_bc/dV_C]^T = [j22, -j21]^T / det(J).
    """
    v_bc_ext = vb - vc
    if not p.include_term_r:
        i_c, i_b, dic_dvbe, _, dib_dvbe, _ = _gp_core(vb, v_bc_ext, p)
        return i_c, i_b, dic_dvbe, dib_dvbe

    rb, re, rc = p.RB_Q, p.RE_Q, p.RC_Q
    # Terminal drops are < ~1 mV here, so the external voltages are a great initial guess
    v_be, v_bc = vb, v_bc_ext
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

        step = 1.0
        while step > 1e-4:
            vbe_n = v_be + step * d_be
            vbc_n = v_bc + step * d_bc
            ic_n, ib_n, _, _, _, _ = _gp_core(vbe_n, vbc_n, p)
            r1_n = vbe_n - vb + ib_n * rb + (ic_n + ib_n) * re
            r2_n = vbc_n - v_bc_ext + ib_n * rb - ic_n * rc
            norm_n = max(abs(r1_n), abs(r2_n))
            if norm_n < norm0 or norm_n < 1e-13:
                v_be, v_bc = vbe_n, vbc_n
                break
            step *= 0.5
        else:
            v_be += step * d_be
            v_bc += step * d_bc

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


# --- DAE constraint, algebraic Newton, and state RHS ---

def vc_constraint(vc: float, x: np.ndarray, p: CircuitParams) -> tuple[float, float]:
    """
    KCL residual g(x, VC) = 0 [A] and dg/dVC [S] on the {VC, V2, VB, VA} supernode
    (currents leaving = positive):

        I_B - (x1 - VB)/R1 + V2/R3 + VA/R5 - (VCC - VC)/R4
            + I_C + I_DB + (VC - x1)/R2 = 0

    CJC sits strictly between VB and VC so its current cancels out of this sum.
    At fixed x, all passive and active terms increase monotonically with VC,
    so dg/dVC > 0 and there's a unique root.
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
    Solve g(x, VC) = 0 with adaptive bracketing followed by safeguarded Newton
    (falls back to bisection whenever a step leaves (lo, hi) or dg/dVC <= 0).
    """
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
    Compute the state derivative dx/dt [V/s], given state x and consistent VC(x).

    KCL at V1, VA, V2, VB gives:
        C1 * dx1 = I_DB + (VC - x1)/R2 - (x1 - VB)/R1
        C4 * dx4 = VA / R5
        C2 * dx2 - C3 * dx3 = V2 / R3
        C3 * dx3 + (x1 - VB)/R1 = I_B + i_CJC

    Because C2--C3--CJC closes a capacitor loop, V_BC = VB - VC = -(x2 + x3), so
    no 5th state is needed. SPICE defines CJC = dQ/dv_bc incrementally, so
    i_CJC = -c_jc * (dx2 + dx3) with no extra (dC/dv)*v term. That couples V2 and
    VB into a 2x2 linear system solved directly below (c_jc = 0 decouples it).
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


# --- Time integration ---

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
    Integrate over t_span with SciPy's implicit Radau solver.

    If c_par is None, solves the 4D Index-1 DAE by calling solve_vc() inside
    the RHS. Passing c_par > 0 [F] adds a small parasitic VC--GND capacitor to
    give a regularised 5D stiff ODE (dVC/dt = -g / c_par) as a cross-check.
    max_step = 20 us keeps at least ~21 steps per ~0.42 ms cycle.
    """
    if c_par is None:
        # Warm-start Newton from the last solved VC (adaptive bracketing keeps
        # Jacobian probes and rejected steps safe).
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

        x_arr = sol.y
        vc_arr = np.empty(len(sol.t), dtype=float)
        res_arr = np.empty(len(sol.t), dtype=float)
        guess = float(vc0)
        for idx in range(len(sol.t)):
            guess = solve_vc(x_arr[:, idx], guess, p)
            vc_arr[idx] = guess
            res_arr[idx], _ = vc_constraint(guess, x_arr[:, idx], p)
    else:
        y0 = np.append(x0, vc0)

        def rhs_ode(_t: float, y: np.ndarray) -> np.ndarray:
            x, vc = y[:4], float(y[4])
            dx = _state_derivatives(x, vc, p)
            g_val, _ = vc_constraint(vc, x, p)
            return np.append(dx, -g_val / c_par)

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

    v1 = x_arr[0]
    v2 = vc_arr - x_arr[1]
    vb = v2 - x_arr[2]
    va = vc_arr - x_arr[3]
    return {
        "t": sol.t, "vc": vc_arr, "v1": v1, "v2": v2,
        "vb": vb, "va": va, "residual": res_arr,
    }


# --- LTspice I/O and quick checks ---

def load_ltspice_export(path: Path) -> dict[str, np.ndarray]:
    """Load a tab- (.txt) or comma-delimited (.csv) LTspice export with lowercased headers."""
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

    if data.ndim == 1:
        data = data[None, :]
    return {name: data[:, col] for col, name in enumerate(headers)}


def audit_ltspice_device_models(lt: dict[str, np.ndarray], p: CircuitParams) -> None:
    """
    Evaluate the static Python device equations directly on LTspice waveforms
    (~20k strided rows) to separate equation mismatch from integration error.
    Dynamic junction currents (CJC/CJE/TF, diode Cjo) show up in the residuals.
    Accepts either standalone ('i(d1)') or full-chain ('i(d3)') diode naming.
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
    Find local minima spaced at least min_spacing_s apart (0.22 ms ~ T/2).
    Uses median(diff(t)), so interpolate adaptive LTspice data onto a uniform
    grid first if you need strict spacing around dense switching transients.
    """
    dt = float(np.median(np.diff(t)))
    dist = max(1, int(min_spacing_s / dt))
    idx, _ = find_peaks(-sig, distance=dist)
    return sig[idx]


def main() -> None:
    """CLI for standalone runs, LTspice overlays, and BJT-model ablations (--with-cjc for full model)."""
    ap = argparse.ArgumentParser(description="Twin-T chaotic oscillator index-1 DAE solver")
    ap.add_argument("--ltspice", type=Path, default=None, help="LTspice .txt/.csv export to overlay")
    ap.add_argument("--t-stop", type=float, default=0.15, help="Standalone simulation stop time [s]")
    ap.add_argument("--t-start", type=float, default=0.05, help="Standalone burn-in cutoff [s]")
    ap.add_argument("--dt", type=float, default=2e-6, help="Uniform output sample step [s]")
    ap.add_argument("--c-par", type=float, default=None, help="Optional VC parasitic cap [F] for stiff ODE")
    ap.add_argument("--pdf-ideal", action="store_true", help="Disable soft-sat, recomb & GP qb")
    ap.add_argument("--no-term-r", action="store_true", help="Disable internal BC547C RB, RE, RC")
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

    x0 = np.array([v1_0, vc0 - v2_0, v2_0 - vb_0, vc0 - va_0], dtype=float)
    sim = simulate(p, t_span, t_eval, x0, vc0, c_par=args.c_par)

    # Rough cycle-count frequency estimate (~10 Hz resolution over 100 ms).
    troughs_sim = extract_troughs(sim["t"], sim["vc"])
    f_est = (len(troughs_sim) - 1) / (sim["t"][-1] - sim["t"][0]) if len(troughs_sim) > 1 else 0.0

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