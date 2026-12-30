"""
rosenstein_audit.py - Independent Rosenstein LLE audit on uniformly resampled
V(v1) or V(vc) waveforms.

Overview
--------
Provides a delay-embedding check on the leading Lyapunov exponent directly
from scalar time-series data (either the validated DAE trajectory or an LTspice
export). Resamples onto a uniform time grid before embedding, selects delay
tau via Average Mutual Information (reporting the ACF 1/e crossing alongside
it), enforces a Theiler exclusion window equal to one mean oscillation period,
and prints both the global scaling-region slope and the short-time (0-0.15 ms)
slope where non-uniform resampling or jump transients can inflate estimates.

Code Layout & Contents
----------------------
1. Constants
   - DEFAULT_LYAP_NPZ, DEFAULT_ROS_NPZ : Input/output archive defaults.

2. Delay & Rosenstein Estimators
   - estimate_acf_delay() : First lag where normalised ACF drops below 1/e.
   - estimate_ami_delay() : First local minimum of histogram-based AMI.
   - rosenstein_lle()     : Uniform resampling, z-normalisation, delay
                            embedding, chunked nearest-neighbour search with
                            Theiler exclusion, average log-divergence curve,
                            rolling 0.4 ms slopes, and scaling-window fit.

3. CLI Entry Point & Plotting
   - main() : Loads either an LTspice export (--ltspice) or cached
              nominal_run.npz, runs rosenstein_lle(), optionally overlays
              Benettin QR lambda_1 from data/lyapunov_spectrum.npz, saves the
              compressed .npz archive, and writes rosenstein_audit_<tag>.png.

Interactions With Other Scripts
-------------------------------
Upstream:
  - twin_t_dae.py       : Imports load_ltspice_export() for --ltspice runs.
  - oscillator_utils.py : Imports frozen_params, load_or_simulate_nominal,
                          extract_extrema_exact, DEFAULT_NOMINAL_NPZ,
                          DEFAULT_DIAG_DIR, and REPO_ROOT.

Optional cross-reference:
  - data/lyapunov_spectrum.npz (from lyapunov_qr.py) : Loaded automatically if
    present to overlay lambda_1 on the divergence and local-slope panels.

Outputs:
  - data/rosenstein_audit.npz (pass distinct --out-npz paths when comparing
    multiple nodes or LTspice exports, e.g. rosenstein_ltspice_v1.npz).
  - figures/diag/rosenstein_audit_<dae|ltspice>_<node>.png.

Some Notes
----------
- Candidate neighbours X_cand take the first max_cand embedded vectors (e.g.
  100 ms at dt_emb = 10 us for default max_cand = 10000), not a random draw
  across the entire record.
- Running directly on raw adaptive-timestep LTspice exports without uniform
  resampling biases both the delay lag and divergence-time axis; this script
  always interpolates onto a uniform dt_emb grid first.
- Rolling local slopes expose whether a clean linear scaling plateau exists;
  use the Benettin QR spectrum in lyapunov_qr.py as the primary quantitative
  exponent estimate for the DAE model.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from oscillator_utils import (  # noqa: E402
    DEFAULT_DIAG_DIR,
    DEFAULT_NOMINAL_NPZ,
    REPO_ROOT,
    extract_extrema_exact,
    frozen_params,
    load_or_simulate_nominal,
)
from twin_t_dae import load_ltspice_export  # noqa: E402

DEFAULT_LYAP_NPZ = REPO_ROOT / "data" / "lyapunov_spectrum.npz"
DEFAULT_ROS_NPZ = REPO_ROOT / "data" / "rosenstein_audit.npz"


# --- Delay and Rosenstein estimators ---

def estimate_acf_delay(sig: np.ndarray, max_lag: int = 120) -> int:
    """First lag where normalised autocorrelation drops to or below 1/e."""
    s = sig - np.mean(sig)
    var = float(np.dot(s, s))
    if var <= 0.0:
        return 1
    for lag in range(1, max_lag + 1):
        if float(np.dot(s[:-lag], s[lag:])) / var <= np.exp(-1.0):
            return lag
    return max(1, max_lag // 4)


def estimate_ami_delay(sig: np.ndarray, max_lag: int = 120, n_bins: int = 48) -> int:
    """First local minimum of histogram-based Average Mutual Information."""
    lo, hi = float(np.min(sig)), float(np.max(sig))
    if hi <= lo:
        return 1
    edges = np.linspace(lo, hi, n_bins + 1)
    b = np.clip(np.digitize(sig, edges) - 1, 0, n_bins - 1)
    ami = np.empty(max_lag, dtype=float)
    n2 = n_bins * n_bins
    for lag in range(1, max_lag + 1):
        joint = np.bincount(b[:-lag] * n_bins + b[lag:], minlength=n2).reshape(n_bins, n_bins)
        pxy = joint / float(joint.sum())
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        nz = pxy > 0.0
        ami[lag - 1] = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px * py)[nz])))
    for i in range(1, len(ami) - 1):
        if ami[i] < ami[i - 1] and ami[i] <= ami[i + 1]:
            return i + 1
    return int(np.argmin(ami)) + 1


def rosenstein_lle(
    t: np.ndarray,
    sig: np.ndarray,
    emb_dim: int = 5,
    dt_emb: float = 10e-6,
    max_div_time: float = 6e-3,
    theiler_s: float | None = None,
    lag_samples: int | None = None,
    max_ref: int = 4500,
    max_cand: int = 10000,
) -> dict[str, np.ndarray | float | int]:
    """Uniformly resample, embed, apply Theiler exclusion, and compute <ln d(t)>."""
    order = np.argsort(t)
    t_s, sig_s = t[order], sig[order]
    keep = np.concatenate(([True], np.diff(t_s) > 0.0))
    t_s, sig_s = t_s[keep], sig_s[keep]

    t_u = np.arange(float(t_s[0]), float(t_s[-1]), dt_emb)
    s_u = np.interp(t_u, t_s, sig_s)
    s_u = (s_u - np.mean(s_u)) / max(float(np.std(s_u)), 1e-15)

    t_tr, _ = extract_extrema_exact(t_u, s_u, mode="trough", min_spacing_s=0.20e-3)
    t_period = float(np.median(np.diff(t_tr))) if len(t_tr) > 2 else 0.422e-3
    if theiler_s is None:
        theiler_s = t_period
    theiler = max(1, int(round(theiler_s / dt_emb)))

    max_lag_search = max(20, int(round(0.6 * t_period / dt_emb)))
    tau_acf = estimate_acf_delay(s_u, max_lag=max_lag_search)
    tau_ami = estimate_ami_delay(s_u, max_lag=max_lag_search)
    lag = lag_samples if lag_samples is not None else max(1, tau_ami)

    k_max = max(5, int(round(max_div_time / dt_emb)))
    n_vec = len(s_u) - (emb_dim - 1) * lag
    m_total = n_vec - k_max
    if m_total < max(200, 3 * theiler):
        raise ValueError(f"Time series too short for Rosenstein embedding (M={m_total}).")

    X = np.empty((n_vec, emb_dim), dtype=float)
    for d in range(emb_dim):
        start = d * lag
        X[:, d] = s_u[start : start + n_vec]

    n_cand = min(m_total, max_cand)
    n_ref = min(n_cand, max_ref)
    X_cand = X[:n_cand]
    ref_indices = np.linspace(0, n_cand - 1, n_ref, dtype=int)
    X_ref = X[ref_indices]

    nn_idx = np.empty(n_ref, dtype=int)
    cand_ids = np.arange(n_cand)
    chunk = 128
    for s0 in range(0, n_ref, chunk):
        s1 = min(n_ref, s0 + chunk)
        diff = X_ref[s0:s1, None, :] - X_cand[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        d2[np.abs(ref_indices[s0:s1, None] - cand_ids[None, :]) <= theiler] = np.inf
        nn_idx[s0:s1] = np.argmin(d2, axis=1)

    k_arr = np.arange(k_max + 1)
    y_div = np.empty(k_max + 1, dtype=float)
    for k in k_arr:
        dk = np.linalg.norm(X[ref_indices + k] - X[nn_idx + k], axis=1)
        y_div[k] = float(np.mean(np.log(np.maximum(dk, 1e-15))))

    t_div = k_arr * dt_emb
    win_k = max(5, int(round(0.4e-3 / dt_emb)))
    t_mid, slopes = [], []
    for i in range(0, len(t_div) - win_k + 1):
        sl = np.polyfit(t_div[i : i + win_k], y_div[i : i + win_k], 1)[0]
        t_mid.append(float(np.mean(t_div[i : i + win_k])))
        slopes.append(float(sl))

    y_sat = float(np.mean(y_div[int(0.8 * len(y_div)) :]))
    fit_mask = (t_div >= 0.15e-3) & (y_div <= y_sat - 0.35) & (t_div <= 3.5e-3)
    if np.sum(fit_mask) < 5:
        fit_mask = (t_div >= 0.1e-3) & (t_div <= 1.2e-3)
    slope_fit, intercept_fit = np.polyfit(t_div[fit_mask], y_div[fit_mask], 1)

    init_mask = t_div <= 0.15e-3
    slope_init = float(np.polyfit(t_div[init_mask], y_div[init_mask], 1)[0]) if np.sum(init_mask) >= 3 else float("nan")

    return {
        "t_div": t_div,
        "y_div": y_div,
        "t_mid": np.asarray(t_mid),
        "slopes": np.asarray(slopes),
        "fit_mask": fit_mask,
        "slope_fit": float(slope_fit),
        "intercept_fit": float(intercept_fit),
        "slope_init": slope_init,
        "tau_acf": tau_acf,
        "tau_ami": tau_ami,
        "lag_used": lag,
        "theiler_samples": theiler,
        "t_period": t_period,
        "n_ref": n_ref,
        "n_cand": n_cand,
    }


# --- CLI entry point and plotting ---

def main() -> None:
    ap = argparse.ArgumentParser(description="Rosenstein LLE delay-embedding audit on V(v1) or V(vc)")
    ap.add_argument("--nominal-npz", type=Path, default=DEFAULT_NOMINAL_NPZ)
    ap.add_argument("--ltspice", type=Path, default=None, help="Optional LTspice .txt/.csv export")
    ap.add_argument("--lyap-npz", type=Path, default=DEFAULT_LYAP_NPZ)
    ap.add_argument("--out-npz", type=Path, default=DEFAULT_ROS_NPZ)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_DIAG_DIR)
    ap.add_argument("--node", choices=("v1", "vc"), default="v1", help="Scalar node to embed")
    ap.add_argument("--emb-dim", type=int, default=5, help="Delay embedding dimension m")
    ap.add_argument("--dt-emb", type=float, default=10e-6, help="Uniform resampling step [s]")
    ap.add_argument("--max-div-time", type=float, default=6e-3, help="Divergence curve horizon [s]")
    ap.add_argument("--max-ref", type=int, default=4500, help="Max reference vectors")
    ap.add_argument("--max-cand", type=int, default=10000, help="Max candidate vectors")
    ap.add_argument("--no-show", action="store_true", help="Skip interactive plt.show()")
    args = ap.parse_args()

    if args.ltspice is not None:
        lt = load_ltspice_export(args.ltspice)
        t_sig = lt["time"]
        sig = lt[f"v({args.node})"]
        src_label = f"LTspice V({args.node}) ({args.ltspice.name})"
    else:
        sim = load_or_simulate_nominal(
            args.nominal_npz, frozen_params(), t_burn=0.05, t_meas=0.25, dt=4e-6,
        )
        t_sig = sim["t"]
        sig = sim[args.node]
        src_label = f"DAE V({args.node})"

    res = rosenstein_lle(
        t_sig, sig, emb_dim=args.emb_dim, dt_emb=args.dt_emb,
        max_div_time=args.max_div_time, max_ref=args.max_ref, max_cand=args.max_cand,
    )

    print(f"\n================ Rosenstein LLE Audit ({src_label}) ================")
    print(f"Embedding params      : m={args.emb_dim}, dt_emb={args.dt_emb*1e6:.1f} us, lag={res['lag_used']} (AMI={res['tau_ami']}, ACF={res['tau_acf']})")
    print(f"Theiler window        : {res['theiler_samples']} samples ({res['theiler_samples']*args.dt_emb*1e3:.3f} ms ≈ 1 period)")
    print(f"Vectors (ref / cand)  : {res['n_ref']} / {res['n_cand']}")
    print(f"Fitted scaling LLE    : {res['slope_fit']:+.2f} s^-1")
    print(f"Initial 0-0.15ms slope: {res['slope_init']:+.2f} s^-1  (short-time curvature / jump risk)")

    qr_lam1 = None
    if args.lyap_npz.exists():
        with np.load(args.lyap_npz) as dl:
            if "lam" in dl:
                qr_lam1 = float(dl["lam"][0])
                print(f"Benettin QR lambda_1  : {qr_lam1:+.2f} s^-1")

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **res)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    td = res["t_div"] * 1e3
    yd = res["y_div"]
    fm = res["fit_mask"]
    axes[0].plot(td, yd, lw=1.5, label="⟨ln d(t)⟩ (uniformly resampled)")
    axes[0].plot(
        td[fm], res["intercept_fit"] + res["slope_fit"] * res["t_div"][fm],
        color="C3", ls="--", lw=1.6, label=f"Fit: {res['slope_fit']:.0f} s⁻¹",
    )
    if qr_lam1 is not None:
        idx0 = int(np.flatnonzero(fm)[0]) if np.any(fm) else 0
        t_ref = np.linspace(0.0, min(2.0, td[-1]), 50)
        axes[0].plot(
            t_ref, yd[idx0] + qr_lam1 * (t_ref - td[idx0]) * 1e-3,
            color="C2", ls=":", lw=1.5, label=f"QR λ1 ref ({qr_lam1:.0f} s⁻¹)",
        )
    axes[0].set(title=f"Rosenstein Divergence — {src_label}", xlabel="Time t [ms]", ylabel="⟨ln d(t)⟩")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(res["t_mid"] * 1e3, res["slopes"], lw=1.2, label="Rolling 0.4 ms slope")
    axes[1].axhline(res["slope_fit"], color="C3", ls="--", lw=1.0, label=f"Fit = {res['slope_fit']:.0f} s⁻¹")
    if qr_lam1 is not None:
        axes[1].axhline(qr_lam1, color="C2", ls=":", lw=1.2, label=f"QR λ1 = {qr_lam1:.0f} s⁻¹")
    axes[1].set(title="Local Scaling Slope d⟨ln d⟩/dt", xlabel="Window Center [ms]", ylabel="Slope [s⁻¹]")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    tag = f"ltspice_{args.node}" if args.ltspice is not None else f"dae_{args.node}"
    fig_path = args.fig_dir / f"rosenstein_audit_{tag}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    print(f"[rosenstein] Saved data -> {args.out_npz} | figure -> {fig_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()