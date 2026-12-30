"""
oscillator_utils.py - Shared helpers and fast Index-1 DAE wrapper for the
shunt-diode chaotic Twin-T oscillator.

Overview
--------
This module sits directly above twin_t_dae.py and keeps the base physics core
untouched while eliminating two per-step bottlenecks in its generic solve_ivp
wrapper:
  1. Wide +/-0.1 V bracketing jumps VB by ~3.8 V_T, forcing extra 2x2 Newton
     iterations inside bjt_currents() on every RHS evaluation.
  2. Evaluating diode_branch() and bjt_currents() separately in solve_vc() and
     again in _state_derivatives() doubles device evaluations per step.

All semiconductor equations and component values are imported verbatim from
twin_t_dae.py. Rather than altering the core solver, this module exposes a
single-pass supernode evaluator, a Newton-first safeguarded algebraic solver,
and a direct SciPy Radau loop with dense-output sampling and progress logging.

Code Layout & Contents
----------------------
1. Constants & Nominal Setup
   - DEFAULT_NOMINAL_NPZ, DEFAULT_DIAG_DIR : Standard repo output locations.
   - frozen_params() : Returns CircuitParams with the full validated model
                       enabled (all Gummel-Poon terms, RB/RE/RC, and CJC).
   - default_ic()    : Nominal attractor seed matching twin_t_dae.py defaults.

2. Single-Pass DAE Helpers
   - eval_supernode()           : Computes g(x, VC), dg/dVC, and branch currents
                                  (I_DB, I_B) together in one pass.
   - solve_vc_fast()            : Newton-first solver (up to 4 probes capped at
                                  25 mV), falling back to 2 mV exponential
                                  bracketing and safeguarded bisection.
   - state_derivatives_cached() : Computes dx/dt reusing already-converged
                                  (I_DB, I_B) from solve_vc_fast().

3. Integrator & Parity Check
   - simulate_fast()      : Direct Radau loop with dense_output() sampling and
                            optional progress logging; matches the dict keys of
                            twin_t_dae.simulate().
   - verify_fast_parity() : Compares runtime and max node-voltage discrepancy
                            against twin_t_dae.simulate() over a short window.

4. Signal Analysis & Caching
   - extract_extrema_exact()    : Sub-sample trough/peak extraction via 3-point
                                  parabolic interpolation on a uniform grid.
   - kaplan_yorke_dim()         : Kaplan-Yorke dimension D_KY from Lyapunov
                                  exponents.
   - load_or_simulate_nominal() : Loads cached data/nominal_run.npz or runs
                                  simulate_fast() and appends x_last / vc_last.

Interactions With Other Scripts
-------------------------------
Upstream:
  - twin_t_dae.py : Imports CircuitParams, bjt_currents, cjc_cap, diode_branch,
                    and simulate (aliased as simulate_frozen for parity checks).
                    Mirrors vc_constraint() and _state_derivatives() here for
                    single-pass reuse of (I_DB, I_B).

Downstream (all standalone analysis scripts go through this module):
  - nominal_invariants.py : Uses frozen_params, load_or_simulate_nominal,
                            extract_extrema_exact, verify_fast_parity, and the
                            default path constants.
  - bifurcation_r7.py     : Uses frozen_params, default_ic, simulate_fast,
                            extract_extrema_exact, REPO_ROOT, DEFAULT_DIAG_DIR.
  - lyapunov_qr.py        : Uses frozen_params, load_or_simulate_nominal,
                            solve_vc_fast, state_derivatives_cached,
                            kaplan_yorke_dim, and the default path constants.
  - rosenstein_audit.py   : Uses frozen_params, load_or_simulate_nominal,
                            extract_extrema_exact, REPO_ROOT, and the default
                            path constants.

Some Notes
----------
- Any topology, passive-node, or KCL change in twin_t_dae.py must be mirrored
  in eval_supernode() and state_derivatives_cached().
- extract_extrema_exact() assumes a uniform time grid via median(diff(t));
  interpolate adaptive LTspice exports before calling it.
- load_or_simulate_nominal() appends x_last and vc_last to nominal_run.npz so
  lyapunov_qr.py can seed directly on the attractor without re-running burn-in.
- Full-chain bitstream extraction scripts read LTspice .raw data directly and
  do not depend on this module.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import Radau
from scipy.signal import find_peaks

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from twin_t_dae import (  # noqa: E402
    CircuitParams,
    bjt_currents,
    cjc_cap,
    diode_branch,
    simulate as simulate_frozen,
)

DEFAULT_NOMINAL_NPZ = REPO_ROOT / "data" / "nominal_run.npz"
DEFAULT_DIAG_DIR = REPO_ROOT / "figures" / "diag"


# --- Nominal parameters and initial state ---

def frozen_params(**overrides) -> CircuitParams:
    """Return full validated CircuitParams (Gummel-Poon, RB/RE/RC, and CJC enabled)."""
    kwargs = dict(
        include_soft_sat=True,
        include_recomb=True,
        include_gp_qb=True,
        include_term_r=True,
        include_cjc=True,
    )
    kwargs.update(overrides)
    return CircuitParams(**kwargs)


def default_ic() -> tuple[np.ndarray, float]:
    """Nominal attractor seed matching twin_t_dae.py standalone defaults."""
    vc0, v1_0, v2_0, vb_0, va_0 = 0.85, 0.78, 0.0, 0.605, 0.0
    x0 = np.array([v1_0, vc0 - v2_0, v2_0 - vb_0, vc0 - va_0], dtype=float)
    return x0, vc0


# --- Single-pass DAE constraint, solver, and RHS ---

def eval_supernode(
    vc: float, x: np.ndarray, p: CircuitParams
) -> tuple[float, float, float, float]:
    """
    Evaluate supernode KCL g(x, VC), dg/dVC, and branch currents (I_DB, I_B)
    in a single pass using the device models from twin_t_dae.py.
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
    return g, dg, i_db, i_b


def solve_vc_fast(
    x: np.ndarray,
    vc_guess: float,
    p: CircuitParams,
    tol_i: float = 1e-13,
    tol_v: float = 1e-12,
) -> tuple[float, float, float, float]:
    """
    Newton-first safeguarded solver for g(x, VC) = 0 returning (vc, g, i_db, i_b).

    Avoids blind +/-0.1 V jumps around a good warm start by running up to 4
    step-capped (25 mV) Newton probes first, falling back to exponential
    bracketing (starting at 2 mV) only if the root is not yet straddled.
    """
    vc = float(vc_guess)
    g, dg, i_db, i_b = eval_supernode(vc, x, p)
    if abs(g) < tol_i:
        return vc, g, i_db, i_b

    lo = vc if g < 0.0 else None
    hi = vc if g > 0.0 else None
    best = (vc, g, dg, i_db, i_b)

    def _update(v: float, gv: float, dgv: float, idb: float, ib: float) -> None:
        nonlocal lo, hi, best
        if gv < 0.0:
            if lo is None or v > lo:
                lo = v
        elif hi is None or v < hi:
            hi = v
        if abs(gv) < abs(best[1]):
            best = (v, gv, dgv, idb, ib)

    # Phase 1: short capped Newton probes from the warm start
    for _ in range(4):
        if dg > 0.0:
            step = float(np.clip(-g / dg, -0.025, 0.025))
        else:
            step = 2e-3 if g < 0.0 else -2e-3
        vc_n = vc + step
        g, dg, i_db, i_b = eval_supernode(vc_n, x, p)
        if abs(g) < tol_i:
            return vc_n, g, i_db, i_b
        _update(vc_n, g, dg, i_db, i_b)
        vc = vc_n
        if lo is not None and hi is not None:
            break

    # Phase 2: fallback exponential bracketing from the nearest known bound
    step_b = 2e-3
    for _ in range(40):
        if lo is not None and hi is not None:
            break
        if hi is None:
            cand = lo + step_b
            gv, dgv, idb, ib = eval_supernode(cand, x, p)
            if abs(gv) < tol_i:
                return cand, gv, idb, ib
            _update(cand, gv, dgv, idb, ib)
        else:
            cand = hi - step_b
            gv, dgv, idb, ib = eval_supernode(cand, x, p)
            if abs(gv) < tol_i:
                return cand, gv, idb, ib
            _update(cand, gv, dgv, idb, ib)
        step_b *= 2.0

    # Phase 3: safeguarded Newton-bisection strictly inside (lo, hi)
    vc, g, dg, i_db, i_b = best
    for _ in range(60):
        cand = vc - g / dg if dg > 0.0 else 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        prev_vc = vc
        vc = cand
        g, dg, i_db, i_b = eval_supernode(vc, x, p)
        if abs(g) < tol_i:
            return vc, g, i_db, i_b
        if g < 0.0:
            lo = vc
        else:
            hi = vc
        if abs(vc - prev_vc) < tol_v and (hi - lo) < 10.0 * tol_v:
            return vc, g, i_db, i_b
    return vc, g, i_db, i_b


def state_derivatives_cached(
    x: np.ndarray, vc: float, i_db: float, i_b: float, p: CircuitParams
) -> np.ndarray:
    """Compute dx/dt reusing already-converged branch currents (i_db, i_b)."""
    x1, x2, x3, x4 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    v2 = vc - x2
    vb = v2 - x3
    va = vc - x4

    i_r3 = v2 / p.R3
    i_b_net = i_b - (x1 - vb) / p.R1
    c_jc = cjc_cap(-(x2 + x3), p)
    denom = p.C2 * p.C3 + c_jc * (p.C2 + p.C3)

    dx1 = (i_db + (vc - x1) / p.R2 - (x1 - vb) / p.R1) / p.C1
    dx2 = ((p.C3 + c_jc) * i_r3 + p.C3 * i_b_net) / denom
    dx3 = (-c_jc * i_r3 + p.C2 * i_b_net) / denom
    dx4 = (va / p.R5) / p.C4
    return np.array([dx1, dx2, dx3, dx4], dtype=float)


# --- Direct Radau integrator and parity check ---

def simulate_fast(
    p: CircuitParams,
    t_span: tuple[float, float],
    t_eval: np.ndarray,
    x0: np.ndarray,
    vc0: float,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_step: float = 2e-5,
    progress_dt: float | None = None,
) -> dict[str, np.ndarray]:
    """
    Fast Index-1 DAE Radau integrator matching twin_t_dae.simulate() output keys.
    Uses solver.dense_output() directly so accepted-step progress logs work
    without restarting the integrator.
    """
    t0, t_end = float(t_span[0]), float(t_span[1])
    t_eval = np.asarray(t_eval, dtype=float)
    vc_cache = [float(vc0)]

    def rhs(_t: float, x: np.ndarray) -> np.ndarray:
        vc, _, i_db, i_b = solve_vc_fast(x, vc_cache[0], p)
        vc_cache[0] = vc
        return state_derivatives_cached(x, vc, i_db, i_b, p)

    solver = Radau(rhs, t0, np.asarray(x0, dtype=float), t_end, max_step=max_step, rtol=rtol, atol=atol)

    x_out = np.empty((4, len(t_eval)), dtype=float)
    cursor = 0
    if len(t_eval) > 0 and t_eval[0] == t0:
        x_out[:, 0] = x0
        cursor = 1

    wall0 = time.perf_counter()
    next_log = (t0 + progress_dt) if progress_dt is not None else None
    while solver.status == "running":
        solver.step()
        if cursor < len(t_eval):
            nxt = int(np.searchsorted(t_eval, solver.t, side="right"))
            if nxt > cursor:
                interp = solver.dense_output()
                x_out[:, cursor:nxt] = interp(t_eval[cursor:nxt])
                cursor = nxt
        if next_log is not None and solver.t >= next_log and solver.t < t_end:
            pct = 100.0 * (solver.t - t0) / max(t_end - t0, 1e-12)
            print(f"  [radau] t={solver.t*1e3:6.1f} ms ({pct:5.1f}%) | wall={time.perf_counter() - wall0:5.1f} s", flush=True)
            while next_log <= solver.t:
                next_log += progress_dt

    if solver.status != "finished":
        raise RuntimeError(f"Fast DAE integration failed at t={solver.t:.6e}s: {solver.message}")

    n = len(t_eval)
    vc_arr = np.empty(n, dtype=float)
    res_arr = np.empty(n, dtype=float)
    guess = float(vc0)
    for idx in range(n):
        guess, g_val, _, _ = solve_vc_fast(x_out[:, idx], guess, p)
        vc_arr[idx] = guess
        res_arr[idx] = g_val

    v1 = x_out[0]
    v2 = vc_arr - x_out[1]
    vb = v2 - x_out[2]
    va = vc_arr - x_out[3]
    return {
        "t": t_eval,
        "vc": vc_arr,
        "v1": v1,
        "v2": v2,
        "vb": vb,
        "va": va,
        "residual": res_arr,
    }


def verify_fast_parity(t_check: float = 4e-3, dt: float = 4e-6) -> None:
    """Compare simulate_fast() directly against twin_t_dae.simulate()."""
    p = frozen_params()
    x0, vc0 = default_ic()
    t_eval = np.arange(0.0, t_check, dt)

    t0 = time.perf_counter()
    ref = simulate_frozen(p, (0.0, t_check), t_eval, x0, vc0)
    dt_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    fast = simulate_fast(p, (0.0, t_check), t_eval, x0, vc0)
    dt_fast = time.perf_counter() - t1

    print(f"\n--- Parity Check: simulate_fast vs twin_t_dae.simulate ({t_check*1e3:.1f} ms) ---")
    print(f"Wall time  : frozen={dt_ref:.2f} s | fast={dt_fast:.2f} s | speedup={dt_ref / max(dt_fast, 1e-9):.2f}x")
    print(f"Max |g|    : frozen={np.max(np.abs(ref['residual'])):.3e} A | fast={np.max(np.abs(fast['residual'])):.3e} A")
    for k in ("vc", "v1", "v2", "vb", "va"):
        max_dv = float(np.max(np.abs(fast[k] - ref[k])))
        print(f"  max|d{k.upper():2s}| : {max_dv:.3e} V")


# --- Signal diagnostics and nominal run caching ---

def extract_extrema_exact(
    t: np.ndarray,
    sig: np.ndarray,
    mode: str = "trough",
    min_spacing_s: float = 0.22e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-sample local minima ('trough') or maxima ('peak') via 3-point parabola."""
    if len(t) < 3:
        return np.empty(0), np.empty(0)
    dt = float(np.median(np.diff(t)))
    dist = max(1, int(min_spacing_s / dt))
    work = -sig if mode == "trough" else sig
    idx_arr, _ = find_peaks(work, distance=dist)

    t_out = np.empty(len(idx_arr), dtype=float)
    v_out = np.empty(len(idx_arr), dtype=float)
    n = len(sig)
    for k, i in enumerate(idx_arr):
        if 0 < i < n - 1:
            y0, y1, y2 = float(sig[i - 1]), float(sig[i]), float(sig[i + 1])
            denom = y0 - 2.0 * y1 + y2
            if (mode == "trough" and denom > 0.0) or (mode == "peak" and denom < 0.0):
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                t_out[k] = float(t[i]) + delta * dt
                v_out[k] = y1 - 0.25 * (y0 - y2) * delta
                continue
        t_out[k] = float(t[i])
        v_out[k] = float(sig[i])
    return t_out, v_out


def kaplan_yorke_dim(exps: np.ndarray) -> float:
    """Compute Kaplan-Yorke (Lyapunov) dimension D_KY from sorted exponents."""
    lam = np.sort(np.asarray(exps, dtype=float))[::-1]
    if lam[0] < 0.0:
        return 0.0
    s = 0.0
    for j, val in enumerate(lam):
        if s + val < 0.0:
            return float(j + s / abs(val))
        s += val
    return float(len(lam))


def load_or_simulate_nominal(
    npz_path: Path,
    p: CircuitParams,
    t_burn: float,
    t_meas: float,
    dt: float,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    force: bool = False,
    progress_dt: float = 25e-3,
) -> dict[str, np.ndarray]:
    """Load cached steady-state nominal run, or integrate and save it via simulate_fast()."""
    if npz_path.exists() and not force:
        with np.load(npz_path) as d:
            if "t" in d and "vc" in d and "v1" in d:
                print(f"[nominal] Loaded cache -> {npz_path}")
                return {k: d[k] for k in d.files}

    x0, vc0 = default_ic()
    t_stop = t_burn + t_meas
    t_eval = np.arange(t_burn, t_stop, dt)
    print(
        f"[nominal] Integrating t=[0, {t_stop:.3f}] s "
        f"(saving [{t_burn:.3f}, {t_stop:.3f}] s, dt={dt*1e6:.2f} us)...",
        flush=True,
    )
    t0 = time.perf_counter()
    sim = simulate_fast(
        p, (0.0, t_stop), t_eval, x0, vc0,
        rtol=rtol, atol=atol, progress_dt=progress_dt,
    )
    wall = time.perf_counter() - t0
    print(
        f"[nominal] Done in {wall:.1f} s ({wall / (t_stop * 1e3):.2f} s/ms) "
        f"| max|g| = {np.max(np.abs(sim['residual'])):.3e} A"
    )

    sim["x_last"] = np.array(
        [
            sim["v1"][-1],
            sim["vc"][-1] - sim["v2"][-1],
            sim["v2"][-1] - sim["vb"][-1],
            sim["vc"][-1] - sim["va"][-1],
        ],
        dtype=float,
    )
    sim["vc_last"] = np.array([float(sim["vc"][-1])], dtype=float)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **sim)
    return sim