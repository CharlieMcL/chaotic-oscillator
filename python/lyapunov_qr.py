"""
lyapunov_qr.py - Full 4D Lyapunov spectrum for the Twin-T chaotic oscillator
via continuous variational Benettin QR on the Index-1 DAE.

Overview
--------
Computes all four Lyapunov exponents (lambda_1 .. lambda_4), the Kaplan-Yorke
dimension D_KY, and a Liouville volume-contraction check comparing sum(lambda)
against the time-averaged trace <tr(J)>. Rather than restarting a coupled 20D
finite-difference variational ODE at every QR step, the 4D trajectory x(t) runs
continuously with SciPy's Radau solver while its dense output feeds a 3-stage
L-stable order-5 Radau IIA linear propagator for the 4x4 tangent frame Q, using
the exact analytical implicit-function-theorem Jacobian J(x).

Code Layout & Contents
----------------------
1. Constants & Coefficient Table
   - DEFAULT_LYAP_NPZ     : Default output archive (data/lyapunov_spectrum.npz).
   - _R_C, _R_B, _R_A, _I4 : Exact 3-stage Radau IIA tableau.

2. Analytical Jacobian Primitives
   - cjc_and_deriv()              : CJC(v_bc) and dCJC/dv_bc (mirrors twin_t_dae).
   - bjt_full_jacobian()          : Terminal (I_C, I_B) and exact partials wrt
                                    u = V_B and w = V_B - V_C.
   - analytical_jacobian()        : Exact 4x4 J(x) = dF/dx via IFT on g = 0.
   - verify_analytical_jacobian() : Central-difference check via solve_vc().

3. Lyapunov Integrators
   - benettin_qr_variational() : Continuous 4D Radau + 12x12 Radau IIA linear
                                 tangent step, periodic QR re-orthonormalisation,
                                 and running trace accumulation.
   - shadow_lle_check()        : Independent 8D co-integrated shadow-trajectory
                                 estimate of lambda_1 (renormalised every seg_dt).

4. CLI Entry Point & Plotting
   - main() : Seeds from nominal_run.npz (or runs a short burn-in), checks J(x),
              runs the QR spectrum, optionally executes --shadow-check and
              --conv-check, saves data/lyapunov_spectrum.npz, and plots the
              2-panel convergence figure (lyapunov_qr.png).

Interactions With Other Scripts
-------------------------------
Upstream:
  - twin_t_dae.py       : Imports CircuitParams, _gp_core, _state_derivatives,
                          diode_branch, and solve_vc (_state_derivatives and
                          solve_vc only inside verify_analytical_jacobian()).
                          Mirrors the 2x2 RB/RE/RC Newton solve and CJC formula
                          for exact analytical derivatives.
  - oscillator_utils.py : Imports frozen_params, load_or_simulate_nominal,
                          solve_vc_fast, state_derivatives_cached,
                          kaplan_yorke_dim, DEFAULT_NOMINAL_NPZ,
                          DEFAULT_DIAG_DIR, and REPO_ROOT.

Data flow:
  - Reads data/nominal_run.npz (x_last, vc_last) if present; otherwise falls
    back to load_or_simulate_nominal() for a 50 ms burn-in seed.
  - Writes data/lyapunov_spectrum.npz, which rosenstein_audit.py optionally
    loads to overlay lambda_1 onto the Rosenstein divergence curve.

Some Notes
----------
- Keep the parameter signatures of twin_t_dae._gp_core() and
  _state_derivatives() stable if refactoring the base solver, and mirror any
  topology/CJC edits inside bjt_full_jacobian(), cjc_and_deriv(), and
  analytical_jacobian().
- Enforcing positive diagonals on R during QR yields a unique orthonormal
  frame at each step without altering |R_ii|.
- The tangent warm-start cache vc_q is independent of the trajectory cache
  vc_traj; adaptive bracketing inside solve_vc_fast() keeps both safe when
  sampling Radau IIA internal stages.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import Radau

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from oscillator_utils import (  # noqa: E402
    DEFAULT_DIAG_DIR,
    DEFAULT_NOMINAL_NPZ,
    REPO_ROOT,
    frozen_params,
    kaplan_yorke_dim,
    load_or_simulate_nominal,
    solve_vc_fast,
    state_derivatives_cached,
)
from twin_t_dae import (  # noqa: E402
    CircuitParams,
    _gp_core,
    _state_derivatives,
    diode_branch,
    solve_vc,
)

DEFAULT_LYAP_NPZ = REPO_ROOT / "data" / "lyapunov_spectrum.npz"

# Exact 3-stage Radau IIA Butcher tableau (order 5, L-stable, stiffly accurate)
_SQ6 = float(np.sqrt(6.0))
_R_C = ((4.0 - _SQ6) / 10.0, (4.0 + _SQ6) / 10.0, 1.0)
_R_B = ((16.0 - _SQ6) / 36.0, (16.0 + _SQ6) / 36.0, 1.0 / 9.0)
_R_A = (
    ((88.0 - 7.0 * _SQ6) / 360.0, (296.0 - 169.0 * _SQ6) / 1800.0, (-2.0 + 3.0 * _SQ6) / 225.0),
    ((296.0 + 169.0 * _SQ6) / 1800.0, (88.0 + 7.0 * _SQ6) / 360.0, (-2.0 - 3.0 * _SQ6) / 225.0),
    ((16.0 - _SQ6) / 36.0, (16.0 + _SQ6) / 36.0, 1.0 / 9.0),
)
_I4 = np.eye(4, dtype=float)


# --- Analytical Jacobian primitives ---

def cjc_and_deriv(v_bc: float, p: CircuitParams) -> tuple[float, float]:
    """BC547C depletion capacitance CJC(v_bc) [F] and dCJC/dv_bc [F/V]."""
    if not p.include_cjc:
        return 0.0, 0.0
    v_fc = p.FC_Q * p.VJC_Q
    if v_bc <= v_fc:
        base = 1.0 - v_bc / p.VJC_Q
        c_val = p.CJC_Q * (base ** (-p.MJC_Q))
        dc_val = c_val * (p.MJC_Q / p.VJC_Q) / base
        return c_val, dc_val
    scale = p.CJC_Q * ((1.0 - p.FC_Q) ** (-(1.0 + p.MJC_Q)))
    c_val = scale * (1.0 - p.FC_Q * (1.0 + p.MJC_Q) + p.MJC_Q * (v_bc / p.VJC_Q))
    dc_val = scale * (p.MJC_Q / p.VJC_Q)
    return c_val, dc_val


def bjt_full_jacobian(
    vb: float, vc: float, p: CircuitParams
) -> tuple[float, float, float, float, float, float]:
    """
    Static terminal currents (I_C, I_B) and exact partial derivatives wrt
    u = V_B and w = V_B - V_C: (i_c, i_b, dic_du, dic_dw, dib_du, dib_dw).
    Reuses twin_t_dae._gp_core() and mirrors its damped 2x2 RB/RE/RC solve.
    """
    v_bc_ext = vb - vc
    if not p.include_term_r:
        return _gp_core(vb, v_bc_ext, p)

    rb, re, rc = p.RB_Q, p.RE_Q, p.RC_Q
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
    inv_det = 1.0 / (j11 * j22 - j12 * j21)

    dic_du = (dic_dbe * j22 - dic_dbc * j21) * inv_det
    dic_dw = (-dic_dbe * j12 + dic_dbc * j11) * inv_det
    dib_du = (dib_dbe * j22 - dib_dbc * j21) * inv_det
    dib_dw = (-dib_dbe * j12 + dib_dbc * j11) * inv_det
    return i_c, i_b, dic_du, dic_dw, dib_du, dib_dw


def analytical_jacobian(x: np.ndarray, vc: float, p: CircuitParams) -> np.ndarray:
    """Exact 4x4 tangent Jacobian J(x) = dF/dx of the Index-1 DAE at consistent (x, VC)."""
    x1, x2, x3, x4 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    v2 = vc - x2
    vb = v2 - x3

    _, g_d = diode_branch(vc - x1, p)
    _, i_b, dic_du, dic_dw, dib_du, dib_dw = bjt_full_jacobian(vb, vc, p)

    g1, g2, g3, g4, g5 = 1.0 / p.R1, 1.0 / p.R2, 1.0 / p.R3, 1.0 / p.R4, 1.0 / p.R5
    dg_dvc = g1 + g2 + g3 + g4 + g5 + g_d + dic_du + dib_du
    sum_bc = dic_du + dic_dw + dib_du + dib_dw
    inv_dg = -1.0 / dg_dvc

    # Sensitivities dVC/dx via implicit function theorem on g(x, VC) = 0
    a0 = (-g1 - g2 - g_d) * inv_dg
    a1 = (-g1 - g3 - sum_bc) * inv_dg
    a2 = (-g1 - sum_bc) * inv_dg
    a3 = (-g5) * inv_dg

    dv_d = np.array([a0 - 1.0, a1, a2, a3], dtype=float)
    dv_b1 = np.array([a0 - 1.0, a1 - 1.0, a2 - 1.0, a3], dtype=float)
    dv2 = np.array([a0, a1 - 1.0, a2, a3], dtype=float)
    dvb = np.array([a0, a1 - 1.0, a2 - 1.0, a3], dtype=float)
    dva = np.array([a0, a1, a2, a3 - 1.0], dtype=float)
    dw = np.array([0.0, -1.0, -1.0, 0.0], dtype=float)

    didb_dx = g_d * dv_d
    dib_dx = dib_du * dvb + dib_dw * dw
    dir3_dx = g3 * dv2
    dib_net_dx = dib_dx + g1 * dv_b1

    c_jc, dc_dw = cjc_and_deriv(-(x2 + x3), p)
    denom = p.C2 * p.C3 + c_jc * (p.C2 + p.C3)
    ddenom_dw = (p.C2 + p.C3) * dc_dw

    i_r3 = v2 * g3
    i_b_net = i_b + (vb - x1) * g1
    dx2_val = ((p.C3 + c_jc) * i_r3 + p.C3 * i_b_net) / denom
    dx3_val = (-c_jc * i_r3 + p.C2 * i_b_net) / denom

    J = np.empty((4, 4), dtype=float)
    J[0] = (didb_dx + g2 * dv_d + g1 * dv_b1) / p.C1
    J[1] = (
        (p.C3 + c_jc) * dir3_dx
        + p.C3 * dib_net_dx
        + (i_r3 * dc_dw - dx2_val * ddenom_dw) * dw
    ) / denom
    J[2] = (
        -c_jc * dir3_dx
        + p.C2 * dib_net_dx
        + (-i_r3 * dc_dw - dx3_val * ddenom_dw) * dw
    ) / denom
    J[3] = (g5 / p.C4) * dva
    return J


def verify_analytical_jacobian(x: np.ndarray, vc: float, p: CircuitParams, h: float = 2e-7) -> float:
    """Cross-check analytical_jacobian() against direct solve_vc() central differences."""
    j_an = analytical_jacobian(x, vc, p)
    j_dir = np.empty((4, 4), dtype=float)
    x_tmp = x.copy()
    for j in range(4):
        orig = float(x_tmp[j])
        x_tmp[j] = orig + h
        vc_p = solve_vc(x_tmp, vc, p, tol_i=1e-13, tol_v=1e-13)
        fp = _state_derivatives(x_tmp, vc_p, p)

        x_tmp[j] = orig - h
        vc_m = solve_vc(x_tmp, vc, p, tol_i=1e-13, tol_v=1e-13)
        fm = _state_derivatives(x_tmp, vc_m, p)
        x_tmp[j] = orig
        j_dir[:, j] = (fp - fm) / (2.0 * h)
    return float(np.linalg.norm(j_an - j_dir) / max(np.linalg.norm(j_dir), 1e-12))


# --- Lyapunov integrators ---

def benettin_qr_variational(
    p: CircuitParams,
    x_init: np.ndarray,
    vc_init: float,
    t_warmup: float = 5e-3,
    t_accum: float = 0.08,
    qr_dt: float = 4e-6,
    sub_dt: float = 0.5e-6,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    verbose: bool = True,
) -> dict[str, np.ndarray | float]:
    """
    Continuous 4D Radau trajectory paired with the exact analytical Jacobian
    and a 3-stage L-stable order-5 Radau IIA linear propagator for Q and tr(J).
    """
    vc_traj = [float(vc_init)]
    vc_q = float(vc_init)

    def rhs_4d(_t: float, x: np.ndarray) -> np.ndarray:
        vc, _, i_db, i_b = solve_vc_fast(x, vc_traj[0], p, tol_i=1e-13, tol_v=1e-12)
        vc_traj[0] = vc
        return state_derivatives_cached(x, vc, i_db, i_b, p)

    t_total = t_warmup + t_accum
    solver = Radau(
        rhs_4d, 0.0, np.asarray(x_init, dtype=float), t_total,
        max_step=2e-5, rtol=rtol, atol=atol,
    )

    Q = np.eye(4, dtype=float)
    M = np.empty((12, 12), dtype=float)
    rhs_q = np.empty((12, 4), dtype=float)

    n_warm = int(np.round(t_warmup / qr_dt))
    qr_idx = 0
    next_qr = min(t_total, qr_dt)
    seg_start_t = 0.0
    phi_seg = 0.0

    log_sum = np.zeros(4, dtype=float)
    trace_sum = 0.0
    t_acc = 0.0

    hist_t, hist_lam, hist_tr = [], [], []
    log_step = t_total / 10.0
    next_log = log_step
    hist_step = max(qr_dt, t_accum / 250.0)
    next_hist = hist_step
    wall0 = time.perf_counter()

    while solver.status == "running":
        t_a = solver.t
        solver.step()
        t_b = solver.t
        if t_b <= t_a:
            continue
        interp = solver.dense_output()

        s0 = t_a
        while s0 < t_b - 1e-15:
            t_stop_sub = min(t_b, next_qr, t_total)
            n_sub = max(1, int(np.ceil((t_stop_sub - s0) / sub_dt)))
            h = (t_stop_sub - s0) / n_sub
            for _ in range(n_sub):
                ts = (s0 + _R_C[0] * h, s0 + _R_C[1] * h, s0 + h)
                xs = interp(ts)  # shape (4, 3)

                Js = []
                tr_step = 0.0
                for k in range(3):
                    xk = xs[:, k]
                    vc_q, _, _, _ = solve_vc_fast(xk, vc_q, p, tol_i=1e-13, tol_v=1e-12)
                    Jk = analytical_jacobian(xk, vc_q, p)
                    Js.append(Jk)
                    tr_step += _R_B[k] * (Jk[0, 0] + Jk[1, 1] + Jk[2, 2] + Jk[3, 3])

                for i in range(3):
                    r0, r1 = 4 * i, 4 * (i + 1)
                    ai = _R_A[i]
                    for j in range(3):
                        c0, c1 = 4 * j, 4 * (j + 1)
                        blk = -(h * ai[j]) * Js[j]
                        if i == j:
                            blk += _I4
                        M[r0:r1, c0:c1] = blk
                    rhs_q[r0:r1, :] = Q

                Y = np.linalg.solve(M, rhs_q)
                Q = Y[8:12, :]
                phi_seg += h * tr_step
                s0 += h

            if s0 >= next_qr - 1e-13 * max(1.0, next_qr) or s0 >= t_total - 1e-15:
                Q_new, R = np.linalg.qr(Q, mode="reduced")
                diag_r = np.diag(R)
                Q = Q_new * np.where(diag_r < 0.0, -1.0, 1.0)
                dt_qr = s0 - seg_start_t
                seg_start_t = s0
                if qr_idx >= n_warm and dt_qr > 0.0:
                    log_sum += np.log(np.maximum(np.abs(diag_r), 1e-300))
                    trace_sum += phi_seg
                    t_acc += dt_qr
                    if t_acc >= next_hist or s0 >= t_total - 1e-15:
                        hist_t.append(t_acc)
                        hist_lam.append((log_sum / t_acc).copy())
                        hist_tr.append(trace_sum / t_acc)
                        while next_hist <= t_acc:
                            next_hist += hist_step
                phi_seg = 0.0
                qr_idx += 1
                next_qr = min(t_total, (qr_idx + 1) * qr_dt)

            if verbose and s0 >= next_log and s0 < t_total - 1e-15:
                elapsed = time.perf_counter() - wall0
                frac = s0 / t_total
                eta = elapsed * (1.0 - frac) / max(frac, 1e-9)
                if t_acc > 0.0:
                    cur = log_sum / t_acc
                    print(
                        f"  [QR] {100*frac:5.1f}% | t_acc={t_acc*1e3:5.1f} ms | "
                        f"lam1={cur[0]:+.1f}, lam2={cur[1]:+.1f} s^-1 | "
                        f"wall={elapsed:5.1f}s (ETA ~{eta:4.0f}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"  [QR] {100*frac:5.1f}% (warmup) | wall={elapsed:5.1f}s (ETA ~{eta:4.0f}s)",
                        flush=True,
                    )
                while next_log <= s0:
                    next_log += log_step

    if solver.status != "finished":
        raise RuntimeError(f"4D Radau trajectory failed at t={solver.t:.6e}s: {solver.message}")

    wall = time.perf_counter() - wall0
    lam = log_sum / t_acc
    vc_end, _, _, _ = solve_vc_fast(solver.y, vc_q, p)
    if verbose:
        print(f"  [QR] Done in {wall:.1f} s ({wall / (t_total * 1e3):.2f} s/ms total)", flush=True)
    return {
        "lam": lam,
        "trace_avg": float(trace_sum / t_acc),
        "sum_lam": float(np.sum(lam)),
        "d_ky": kaplan_yorke_dim(lam),
        "t_acc": float(t_acc),
        "hist_t": np.asarray(hist_t),
        "hist_lam": np.asarray(hist_lam),
        "hist_tr": np.asarray(hist_tr),
        "vc_end": float(vc_end),
    }


def shadow_lle_check(
    p: CircuitParams,
    x_init: np.ndarray,
    vc_init: float,
    eps: float = 1e-6,
    t_warmup: float = 5e-3,
    t_accum: float = 0.08,
    seg_dt: float = 1e-4,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> float:
    """Independent 8D co-integrated shadow-trajectory estimate of lambda_1."""
    vc_c = [float(vc_init), float(vc_init)]

    def rhs_8d(_t: float, y: np.ndarray) -> np.ndarray:
        xa, xb = y[:4], y[4:]
        va, _, idb_a, ib_a = solve_vc_fast(xa, vc_c[0], p, tol_i=1e-13, tol_v=1e-12)
        vb, _, idb_b, ib_b = solve_vc_fast(xb, vc_c[1], p, tol_i=1e-13, tol_v=1e-12)
        vc_c[0], vc_c[1] = va, vb
        return np.concatenate([
            state_derivatives_cached(xa, va, idb_a, ib_a, p),
            state_derivatives_cached(xb, vb, idb_b, ib_b, p),
        ])

    rng = np.random.default_rng(42)
    dvec = rng.standard_normal(4)
    dvec = eps * dvec / np.linalg.norm(dvec)
    xa = x_init.copy()
    xb = xa + dvec

    t_total = t_warmup + t_accum
    n_seg = int(np.ceil(t_total / seg_dt))
    n_warm = int(np.round(t_warmup / seg_dt))
    log_sum = 0.0
    t_acc = 0.0
    t_cur = 0.0

    for idx in range(n_seg):
        t_next = min(t_total, t_cur + seg_dt)
        dt_seg = t_next - t_cur
        if dt_seg <= 1e-12:
            break
        solver = Radau(
            rhs_8d, t_cur, np.concatenate([xa, xb]), t_next,
            max_step=2e-5, rtol=rtol, atol=atol,
        )
        while solver.status == "running":
            solver.step()
        if solver.status != "finished":
            raise RuntimeError(f"Shadow Radau failed at t={t_cur:.6e}s: {solver.message}")
        xa = solver.y[:4].copy()
        xb = solver.y[4:].copy()
        diff = xb - xa
        dist = float(np.linalg.norm(diff))
        if idx >= n_warm:
            log_sum += np.log(max(dist / eps, 1e-300))
            t_acc += dt_seg
        xb = xa + eps * (diff / max(dist, 1e-300))
        t_cur = t_next
    return log_sum / t_acc


# --- CLI entry point and plotting ---

def main() -> None:
    ap = argparse.ArgumentParser(description="4D Benettin QR Lyapunov spectrum for the Twin-T oscillator")
    ap.add_argument("--nominal-npz", type=Path, default=DEFAULT_NOMINAL_NPZ)
    ap.add_argument("--out-npz", type=Path, default=DEFAULT_LYAP_NPZ)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_DIAG_DIR)
    ap.add_argument("--t-warmup", type=float, default=5e-3, help="Tangent QR warmup [s]")
    ap.add_argument("--t-accum", type=float, default=0.08, help="QR accumulation span [s]")
    ap.add_argument("--qr-dt", type=float, default=4e-6, help="QR re-orthonormalisation interval [s]")
    ap.add_argument("--sub-dt", type=float, default=0.5e-6, help="Max Radau IIA tangent substep [s]")
    ap.add_argument("--rtol", type=float, default=1e-9, help="4D trajectory Radau rtol")
    ap.add_argument("--atol", type=float, default=1e-11, help="4D trajectory Radau atol")
    ap.add_argument("--shadow-check", action="store_true", help="Cross-check lambda_1 via 8D shadow pair")
    ap.add_argument("--conv-check", action="store_true", help="Check sub_dt & tolerance invariance")
    ap.add_argument("--no-show", action="store_true", help="Skip interactive plt.show()")
    args = ap.parse_args()

    p = frozen_params()
    if args.nominal_npz.exists():
        with np.load(args.nominal_npz) as d:
            x_init = d["x_last"].copy()
            vc_init = float(d["vc_last"][0])
        print(f"[lyapunov] Seeded from {args.nominal_npz}")
    else:
        print(f"[lyapunov] {args.nominal_npz} not found; running short 50 ms burn-in seed...")
        sim = load_or_simulate_nominal(
            args.nominal_npz, p, t_burn=0.04, t_meas=0.01, dt=4e-6, progress_dt=20e-3,
        )
        x_init = sim["x_last"].copy()
        vc_init = float(sim["vc_last"][0])

    jac_err = verify_analytical_jacobian(x_init, vc_init, p)
    print("\n================ Benettin QR Lyapunov Spectrum (R7 = 10 kOhm, CJC=True) ================")
    print(f"Analytical vs direct J rel err : {jac_err:.3e}")

    res = benettin_qr_variational(
        p, x_init, vc_init,
        t_warmup=args.t_warmup, t_accum=args.t_accum,
        qr_dt=args.qr_dt, sub_dt=args.sub_dt,
        rtol=args.rtol, atol=args.atol,
    )
    lam = res["lam"]
    sum_lam = float(res["sum_lam"])
    tr_avg = float(res["trace_avg"])
    rel_tr = abs(sum_lam - tr_avg) / max(abs(tr_avg), 1e-12)

    print(f"\nAccumulated span      : {res['t_acc']*1e3:.1f} ms  (qr_dt={args.qr_dt*1e6:.1f} us, sub_dt={args.sub_dt*1e6:.2f} us)")
    print(f"Exponents [s^-1]      : [{lam[0]:+.2f}, {lam[1]:+.2f}, {lam[2]:+.2f}, {lam[3]:+.2f}]")
    print(f"Sum(lam) vs <tr(J)>   : {sum_lam:+.2f} vs {tr_avg:+.2f} s^-1  (rel diff = {100*rel_tr:.4f}%)")
    print(f"Kaplan-Yorke D_KY     : {res['d_ky']:.5f}")
    if lam[0] > 0:
        print(f"Lyapunov time 1/lam1  : {1e3/lam[0]:.3f} ms")

    if args.shadow_check:
        print("[lyapunov] Running independent 8D shadow-trajectory cross-check...", flush=True)
        lam1_sh = shadow_lle_check(
            p, x_init, vc_init, eps=1e-6,
            t_warmup=args.t_warmup, t_accum=min(args.t_accum, 0.08),
        )
        print(f"Shadow lambda_1       : {lam1_sh:+.2f} s^-1  (delta vs QR = {lam1_sh - lam[0]:+.2f} s^-1)")
        res["shadow_lam1"] = lam1_sh

    if args.conv_check:
        t_c = min(args.t_accum, 0.025)
        print(f"[lyapunov] Running convergence check ({t_c*1e3:.1f} ms each)...", flush=True)
        for label, s_dt, r_t, a_t in [
            ("2x sub_dt", args.sub_dt * 2.0, args.rtol, args.atol),
            ("baseline", args.sub_dt, args.rtol, args.atol),
            ("0.5x sub_dt", args.sub_dt * 0.5, args.rtol * 0.1, args.atol * 0.1),
        ]:
            rc = benettin_qr_variational(
                p, x_init, vc_init, t_warmup=args.t_warmup, t_accum=t_c,
                qr_dt=args.qr_dt, sub_dt=s_dt, rtol=r_t, atol=a_t, verbose=False,
            )
            lc = rc["lam"]
            tr_err = 100.0 * abs(rc["sum_lam"] - rc["trace_avg"]) / max(abs(rc["trace_avg"]), 1e-12)
            print(
                f"  {label:12s} | lam=[{lc[0]:+.1f}, {lc[1]:+.1f}, {lc[2]:+.1f}, {lc[3]:+.1f}] s^-1 "
                f"| D_KY={rc['d_ky']:.5f} | tr_err={tr_err:.4f}%"
            )

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **res)

    ht = res["hist_t"] * 1e3
    hl = res["hist_lam"]
    htr = res["hist_tr"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)

    axes[0].plot(ht, hl[:, 0], lw=1.4, label=f"λ1 = {lam[0]:+.1f} s⁻¹")
    axes[0].plot(ht, hl[:, 1], lw=1.2, label=f"λ2 = {lam[1]:+.1f} s⁻¹ (flow ≈ 0)")
    axes[0].axhline(0.0, color="0.4", ls="--", lw=0.8)
    axes[0].set(title="Leading Lyapunov Exponents (Convergence)", xlabel="Accumulation Time [ms]", ylabel="λ [s⁻¹]")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(ht, hl[:, 2], lw=1.1, label=f"λ3 = {lam[2]:+.0f} s⁻¹")
    axes[1].plot(ht, hl[:, 3], lw=1.1, label=f"λ4 = {lam[3]:+.0f} s⁻¹")
    axes[1].plot(ht, np.sum(hl, axis=1), lw=1.2, color="C3", label="∑λi")
    axes[1].plot(ht, htr, lw=1.0, ls="--", color="k", label="⟨tr(J)⟩ (Liouville)")
    axes[1].set(title="Contracting Modes & Liouville Check", xlabel="Accumulation Time [ms]", ylabel="λ / Rate [s⁻¹]")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig_path = args.fig_dir / "lyapunov_qr.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    print(f"[lyapunov] Saved data -> {args.out_npz} | figure -> {fig_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()