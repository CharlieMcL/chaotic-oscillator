"""
bifurcation_r7.py - Parallelised R7 (standalone R6) bifurcation scout for the
parallel-diode chaotic Twin-T oscillator.

Overview
--------
Sweeps the diode-branch series resistor R7 across a user-specified grid using
multiprocessing and the fast Index-1 DAE solver in oscillator_utils.py. Each
operating point is classified heuristically by counting distinct 1D V(v1)
trough clusters, revealing period-doubling cascades, periodic windows, and
oscillation-collapse boundaries. The script also prints blind out-of-sample
LTspice spot-check candidates spanning lower-R7 chaos, shifted chaos, and a
periodic window.

Code Layout & Contents
----------------------
1. Constants
   - DEFAULT_SWEEP_NPZ : Default output archive (data/bifurcation_r7.npz).

2. Cluster Counter & Worker
   - count_clusters() : Counts 1D trough clusters separated by > tol [V].
   - _sweep_worker()  : Top-level spawn-safe worker integrating one R7 value
                        and extracting exact V(vc)/V(v1) troughs.

3. CLI Entry Point & Plotting
   - main() : Launches ProcessPoolExecutor, aggregates sorted arrays and
              flattened bifurcation scatter pairs, suggests blind LTspice
              spot-checks, saves the compressed .npz archive, and renders a
              3-panel bifurcation diagram (bifurcation_r7.png).

Interactions With Other Scripts
-------------------------------
Upstream:
  - oscillator_utils.py : Imports frozen_params, default_ic, simulate_fast,
                          extract_extrema_exact, REPO_ROOT, DEFAULT_DIAG_DIR.
                          Does not import twin_t_dae.py directly.

Outputs:
  - data/bifurcation_r7.npz (or --out-npz, e.g. bifurcation_r7_zoom.npz) :
      Stores r7_grid, f_mean, swing_vc, swing_v1, n_clusters, status, max_res,
      and flattened scatter arrays (bif_r7_vc, bif_vc, bif_r7_v1, bif_v1).
  - figures/diag/bifurcation_r7.png : 3-panel plot (V(v1) troughs, V(vc)
                                      troughs, and mean oscillation frequency).

Some Notes
----------
- Each R7 value starts independently from default_ic() with t_burn discarded
  rather than adiabatic continuation; this makes the sweep embarrassingly
  parallel, though coexisting attractors or slow transients right on a
  bifurcation boundary are not tracked across neighbours.
- The status field encodes 0 = no oscillation (swing_vc < 50 mV), 1..8 = low-
  period heuristic cluster count, 9 = 9+ clusters (high-period / chaotic), and
  -1 = solver failure. Because count_clusters() is a 1D gap heuristic, confirm
  candidate chaotic or periodic regimes with full spectra or LTspice runs.
- Running a narrow zoom sweep with the same default --fig-dir overwrites
  bifurcation_r7.png unless a separate --fig-dir is supplied.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from oscillator_utils import (  # noqa: E402
    DEFAULT_DIAG_DIR,
    REPO_ROOT,
    default_ic,
    extract_extrema_exact,
    frozen_params,
    simulate_fast,
)

DEFAULT_SWEEP_NPZ = REPO_ROOT / "data" / "bifurcation_r7.npz"


# --- Cluster heuristic and multiprocessing worker ---

def count_clusters(vals: np.ndarray, tol: float = 1.5e-3) -> int:
    """Heuristic count of distinct 1D trough clusters separated by > tol [V]."""
    if len(vals) == 0:
        return 0
    s = np.sort(vals)
    return 1 + int(np.sum(np.diff(s) > tol))


def _sweep_worker(job: tuple[float, float, float, float, float, float]) -> dict[str, object]:
    """Windows spawn-safe worker integrating a single R7 operating point."""
    r7_ohm, t_burn, t_meas, dt, rtol, atol = job
    p = frozen_params(R7=r7_ohm)
    x0, vc0 = default_ic()
    t_stop = t_burn + t_meas
    t_eval = np.arange(t_burn, t_stop, dt)
    try:
        sim = simulate_fast(p, (0.0, t_stop), t_eval, x0, vc0, rtol=rtol, atol=atol)
        t, vc, v1 = sim["t"], sim["vc"], sim["v1"]
        swing_vc = float(vc.max() - vc.min())
        swing_v1 = float(v1.max() - v1.min())
        max_res = float(np.max(np.abs(sim["residual"])))
        if swing_vc < 0.05:
            return {
                "r7": r7_ohm, "f_mean": 0.0, "swing_vc": swing_vc, "swing_v1": swing_v1,
                "vc_tr": np.empty(0), "v1_tr": np.empty(0),
                "n_clusters": 0, "status": 0, "max_res": max_res,
            }
        t_tr_vc, vc_tr = extract_extrema_exact(t, vc, mode="trough", min_spacing_s=0.20e-3)
        _, v1_tr = extract_extrema_exact(t, v1, mode="trough", min_spacing_s=0.20e-3)
        f_mean = float(1.0 / np.mean(np.diff(t_tr_vc))) if len(t_tr_vc) > 1 else 0.0
        n_cl = count_clusters(v1_tr, tol=1.5e-3)
        return {
            "r7": r7_ohm, "f_mean": f_mean, "swing_vc": swing_vc, "swing_v1": swing_v1,
            "vc_tr": vc_tr, "v1_tr": v1_tr,
            "n_clusters": n_cl, "status": min(n_cl, 9), "max_res": max_res,
        }
    except Exception:
        return {
            "r7": r7_ohm, "f_mean": 0.0, "swing_vc": 0.0, "swing_v1": 0.0,
            "vc_tr": np.empty(0), "v1_tr": np.empty(0),
            "n_clusters": -1, "status": -1, "max_res": np.nan,
        }


# --- CLI entry point and plotting ---

def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel R7 (standalone R6) bifurcation scout")
    ap.add_argument("--r7-min", type=float, default=1e3, help="Minimum R7 [Ohm]")
    ap.add_argument("--r7-max", type=float, default=60e3, help="Maximum R7 [Ohm]")
    ap.add_argument("--points", type=int, default=60, help="Number of R7 sweep points")
    ap.add_argument("--t-burn", type=float, default=0.06, help="Per-point burn-in [s]")
    ap.add_argument("--t-meas", type=float, default=0.05, help="Per-point measurement window [s]")
    ap.add_argument("--dt", type=float, default=4e-6, help="Uniform sample step [s]")
    ap.add_argument("--rtol", type=float, default=1e-8, help="Radau rtol")
    ap.add_argument("--atol", type=float, default=1e-10, help="Radau atol")
    ap.add_argument("--workers", type=int, default=None, help="ProcessPoolExecutor worker count")
    ap.add_argument("--out-npz", type=Path, default=DEFAULT_SWEEP_NPZ)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_DIAG_DIR)
    ap.add_argument("--no-show", action="store_true", help="Skip interactive plt.show()")
    args = ap.parse_args()

    r7_grid = np.linspace(args.r7_min, args.r7_max, args.points)
    jobs = [(float(r), args.t_burn, args.t_meas, args.dt, args.rtol, args.atol) for r in r7_grid]
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)

    print(
        f"\n================ R7 (Standalone R6) Bifurcation Scout ================\n"
        f"Range: {args.r7_min*1e-3:.2f} -> {args.r7_max*1e-3:.2f} kOhm ({args.points} pts) | "
        f"workers={workers} | burn={args.t_burn*1e3:.0f} ms, meas={args.t_meas*1e3:.0f} ms",
        flush=True,
    )

    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_sweep_worker, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            elapsed = time.perf_counter() - t0
            eta = elapsed * (len(jobs) - done) / max(done, 1)
            print(
                f"  [sweep] {done:2d}/{len(jobs)} | R7={res['r7']*1e-3:5.2f} kOhm | "
                f"clusters={res['n_clusters']:2d} | f={res['f_mean']:6.1f} Hz | "
                f"wall={elapsed:5.1f}s (ETA ~{eta:4.0f}s)",
                flush=True,
            )

    results.sort(key=lambda d: d["r7"])
    r7_arr = np.array([d["r7"] for d in results], dtype=float)
    f_arr = np.array([d["f_mean"] for d in results], dtype=float)
    sw_vc = np.array([d["swing_vc"] for d in results], dtype=float)
    sw_v1 = np.array([d["swing_v1"] for d in results], dtype=float)
    n_cl = np.array([d["n_clusters"] for d in results], dtype=int)
    status = np.array([d["status"] for d in results], dtype=int)
    max_res = np.array([d["max_res"] for d in results], dtype=float)

    bif_r7_vc = np.concatenate([np.full(len(d["vc_tr"]), d["r7"]) for d in results if len(d["vc_tr"])]) if any(len(d["vc_tr"]) for d in results) else np.empty(0)
    bif_vc = np.concatenate([d["vc_tr"] for d in results if len(d["vc_tr"])]) if any(len(d["vc_tr"]) for d in results) else np.empty(0)
    bif_r7_v1 = np.concatenate([np.full(len(d["v1_tr"]), d["r7"]) for d in results if len(d["v1_tr"])]) if any(len(d["v1_tr"]) for d in results) else np.empty(0)
    bif_v1 = np.concatenate([d["v1_tr"] for d in results if len(d["v1_tr"])]) if any(len(d["v1_tr"]) for d in results) else np.empty(0)

    print(
        f"Summary: periodic(heur.)={int(np.sum((status>=1)&(status<=8)))}, "
        f"high-P/chaos={int(np.sum(status==9))}, no-osc={int(np.sum(status==0))}, "
        f"failed={int(np.sum(status<0))}"
    )
    hi_p_idx = np.flatnonzero(status == 9)
    per_idx = np.flatnonzero((status >= 1) & (status <= 4))
    if len(hi_p_idx) or len(per_idx):
        print("Suggested blind LTspice spot-checks:")
    if len(hi_p_idx):
        print(f"  - Lower-R7 chaos candidate : R7 ≈ {r7_arr[hi_p_idx[0]]*1e-3:.2f} kOhm")
        far_idx = hi_p_idx[np.argmax(np.abs(r7_arr[hi_p_idx] - 10e3))]
        print(f"  - Shifted chaos candidate  : R7 ≈ {r7_arr[far_idx]*1e-3:.2f} kOhm")
    if len(per_idx):
        mid = per_idx[len(per_idx) // 2]
        print(f"  - Periodic window candidate: R7 ≈ {r7_arr[mid]*1e-3:.2f} kOhm (clusters={n_cl[mid]})")

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        r7_grid=r7_arr, f_mean=f_arr, swing_vc=sw_vc, swing_v1=sw_v1,
        n_clusters=n_cl, status=status, max_res=max_res,
        bif_r7_vc=bif_r7_vc, bif_vc=bif_vc, bif_r7_v1=bif_r7_v1, bif_v1=bif_v1,
    )

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    axes[0].scatter(bif_r7_v1 * 1e-3, bif_v1 * 1e3, s=0.7, alpha=0.45, color="k", rasterized=True)
    axes[0].axvline(10.0, color="C3", ls="--", lw=0.9, label="Nominal R7 = 10 kΩ")
    axes[0].set(title="R7 (Standalone R6) Bifurcation Scout — V(v1) Troughs", ylabel="V(v1) trough [mV]")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].scatter(bif_r7_vc * 1e-3, bif_vc * 1e3, s=0.7, alpha=0.45, color="C0", rasterized=True)
    axes[1].axvline(10.0, color="C3", ls="--", lw=0.9)
    axes[1].set(title="V(vc) Troughs", ylabel="V(vc) trough [mV]")
    axes[1].grid(alpha=0.25)

    ok = f_arr > 0
    axes[2].plot(r7_arr[ok] * 1e-3, f_arr[ok] * 1e-3, lw=1.3, color="C2")
    axes[2].axvline(10.0, color="C3", ls="--", lw=0.9)
    axes[2].set(title="Mean Oscillation Frequency", xlabel="R7 (standalone R6) [kΩ]", ylabel="f_mean [kHz]")
    axes[2].grid(alpha=0.25)

    fig_path = args.fig_dir / "bifurcation_r7.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    print(f"[sweep] Saved data -> {args.out_npz} | figure -> {fig_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()