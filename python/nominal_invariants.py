"""
nominal_invariants.py - Steady-state dynamical invariants for the Twin-T
chaotic oscillator at nominal R7 = 10 kOhm.

Overview
--------
Characterises the nominal attractor of the validated BC547C + CJC DAE model
and populates the cached steady-state trajectory (data/nominal_run.npz) reused
by the Lyapunov and Rosenstein scripts. Reports spectral structure (uniform-
grid Hann FFT with log-parabolic peak interpolation and multi-segment Welch
PSD SNR), exact inter-trough period statistics, Q1 soft-saturation depth at the
collector troughs, and 1D return-map slopes as a geometric stretching check.

Code Layout & Contents
----------------------
1. Return-Map Slope Estimator
   - local_return_map_slopes() : Quantile-binned median slopes and sliding-
                                 window OLS slopes on consecutive trough pairs.

2. Main Analysis & Plotting
   - analyze_nominal() : Loads or generates nominal_run.npz, computes FFT,
                         Welch PSD, period stats, Q1 V_BC depth at troughs, and
                         return-map slopes, prints a summary, and saves a 2x2
                         diagnostic figure (nominal_invariants.png).

3. CLI Entry Point
   - main() : Parses timing, solver tolerance, cache override (--recompute),
              parity check (--verify-parity), and output path arguments.

Interactions With Other Scripts
-------------------------------
Upstream:
  - oscillator_utils.py : Imports frozen_params, load_or_simulate_nominal,
                          extract_extrema_exact, verify_fast_parity,
                          DEFAULT_NOMINAL_NPZ, and DEFAULT_DIAG_DIR. Does not
                          import twin_t_dae.py directly.

Outputs consumed downstream:
  - data/nominal_run.npz : Saved via load_or_simulate_nominal() (includes
                           x_last and vc_last). Reused by lyapunov_qr.py to
                           seed the variational trajectory and by
                           rosenstein_audit.py when run without --ltspice.
  - figures/diag/nominal_invariants.png : 2x2 summary plot (Welch PSD, period
                                          histogram, V(vc) and V(v1) return
                                          maps).

Some Notes
----------
- FFT peak refinement fits a parabola to log-magnitude bins around the maximum
  inside [800, 6000] Hz, which removes coarse bin-grid quantisation on a Hann
  windowed spectrum.
- PSD SNR compares the peak in [0.9, 1.1] * f0 against the median broadband
  floor in [1.35, 1.65] * f0, so it is a compact tonal-to-continuum contrast
  metric rather than a narrowband electronics SNR.
- If --t-burn, --t-meas, or --dt changes, pass --recompute so an existing
  cached nominal_run.npz is not silently reused.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from oscillator_utils import (  # noqa: E402
    DEFAULT_DIAG_DIR,
    DEFAULT_NOMINAL_NPZ,
    extract_extrema_exact,
    frozen_params,
    load_or_simulate_nominal,
    verify_fast_parity,
)


# --- Return-map slope estimator ---

def local_return_map_slopes(
    v_n: np.ndarray, v_np1: np.ndarray
) -> dict[str, np.ndarray | float | int]:
    """
    Estimate 1D return-map slopes via adaptive quantile-binned medians and
    sliding-window OLS (scales bin count down automatically on short runs).
    """
    order = np.argsort(v_n)
    xs = v_n[order]
    ys = v_np1[order]

    n_bins = min(24, max(6, len(xs) // 8))
    edges = np.quantile(xs, np.linspace(0.0, 1.0, n_bins + 1))
    bx, by = [], []
    for i in range(n_bins):
        upper_ok = xs <= edges[i + 1] if i == n_bins - 1 else xs < edges[i + 1]
        mask = (xs >= edges[i]) & upper_ok
        if np.sum(mask) >= 3:
            bx.append(float(np.median(xs[mask])))
            by.append(float(np.median(ys[mask])))
    bx_arr = np.asarray(bx)
    by_arr = np.asarray(by)
    if len(bx_arr) >= 2:
        dx = np.diff(bx_arr)
        valid = np.abs(dx) > 1e-5
        bin_slopes = np.diff(by_arr)[valid] / dx[valid]
    else:
        bin_slopes = np.empty(0)

    w = max(7, min(25, len(xs) // 10))
    if w % 2 == 0:
        w += 1
    half = w // 2
    ols_slopes = []
    if len(xs) > w:
        for i in range(half, len(xs) - half):
            xw = xs[i - half : i + half + 1]
            yw = ys[i - half : i + half + 1]
            if (xw[-1] - xw[0]) >= 1e-4:
                ols_slopes.append(float(np.polyfit(xw, yw, 1)[0]))
    ols_arr = np.asarray(ols_slopes)

    return {
        "n_bins": len(bx_arr),
        "bx": bx_arr,
        "by": by_arr,
        "bin_slopes": bin_slopes,
        "ols_slopes": ols_arr,
        "max_abs_bin": float(np.max(np.abs(bin_slopes))) if len(bin_slopes) else float("nan"),
        "frac_gt1_bin": float(np.mean(np.abs(bin_slopes) > 1.0)) if len(bin_slopes) else float("nan"),
        "max_abs_ols": float(np.max(np.abs(ols_arr))) if len(ols_arr) else float("nan"),
        "frac_gt1_ols": float(np.mean(np.abs(ols_arr) > 1.0)) if len(ols_arr) else float("nan"),
    }


# --- Main analysis and plotting ---

def analyze_nominal(args: argparse.Namespace) -> None:
    if args.verify_parity:
        verify_fast_parity()

    p = frozen_params()
    sim = load_or_simulate_nominal(
        args.out_npz, p, args.t_burn, args.t_meas, args.dt,
        rtol=args.rtol, atol=args.atol, force=args.recompute,
        progress_dt=max(10e-3, (args.t_burn + args.t_meas) / 8.0),
    )

    t = sim["t"]
    vc, v1, vb = sim["vc"], sim["v1"], sim["vb"]
    dt = float(np.median(np.diff(t)))
    fs = 1.0 / dt

    # Uniform-grid Hann FFT with log-magnitude parabolic peak refinement
    sig_vc = vc - np.mean(vc)
    win = np.hanning(len(sig_vc))
    amp_vc = (2.0 / np.sum(win)) * np.abs(np.fft.rfft(sig_vc * win))
    freqs = np.fft.rfftfreq(len(sig_vc), d=dt)

    fmask = (freqs >= 800.0) & (freqs <= 6000.0)
    f_idx = int(np.flatnonzero(fmask)[int(np.argmax(amp_vc[fmask]))])
    if 0 < f_idx < len(amp_vc) - 1:
        a0, a1, a2 = np.log(np.maximum(amp_vc[f_idx - 1 : f_idx + 2], 1e-30))
        denom = a0 - 2.0 * a1 + a2
        delta = 0.5 * (a0 - a2) / denom if denom < 0 else 0.0
        f0_fft = float(freqs[f_idx] + delta * (freqs[1] - freqs[0]))
    else:
        f0_fft = float(freqs[f_idx])

    # Multi-segment Welch PSD (cap at 8192 pts to keep ~7+ 50%-overlap averages)
    nperseg = min(8192, 1 << int(np.floor(np.log2(max(256, len(sig_vc) // 4)))))
    nperseg = min(nperseg, len(sig_vc))
    n_seg_est = max(1, (2 * len(sig_vc)) // nperseg - 1)
    fw_vc, pxx_vc = welch(sig_vc, fs=fs, window="hann", nperseg=nperseg, scaling="density")
    fw_v1, pxx_v1 = welch(v1 - np.mean(v1), fs=fs, window="hann", nperseg=nperseg, scaling="density")

    peak_mask = (fw_vc >= 0.9 * f0_fft) & (fw_vc <= 1.1 * f0_fft)
    floor_mask = (fw_vc >= 1.35 * f0_fft) & (fw_vc <= 1.65 * f0_fft)
    psd_peak_db = 10.0 * np.log10(np.max(pxx_vc[peak_mask]))
    psd_floor_db = 10.0 * np.log10(np.median(pxx_vc[floor_mask]))
    snr_db = psd_peak_db - psd_floor_db

    # Exact inter-trough period statistics and Q1 soft-saturation depth
    t_tr_vc, v_tr_vc = extract_extrema_exact(t, vc, mode="trough", min_spacing_s=0.22e-3)
    _, v_tr_v1 = extract_extrema_exact(t, v1, mode="trough", min_spacing_s=0.22e-3)
    periods = np.diff(t_tr_vc)
    p_mean, p_std = float(np.mean(periods)), float(np.std(periods))
    p_med = float(np.median(periods))
    p_iqr = float(np.percentile(periods, 75) - np.percentile(periods, 25))

    vb_at_tr = np.interp(t_tr_vc, t, vb)
    vbc_at_tr = vb_at_tr - v_tr_vc

    rm_vc = local_return_map_slopes(v_tr_vc[:-1], v_tr_vc[1:])
    rm_v1 = local_return_map_slopes(v_tr_v1[:-1], v_tr_v1[1:])

    print("\n================ Nominal Invariants (R7 = 10 kOhm, CJC=True) ================")
    print(f"Window               : {t[0]*1e3:.1f} -> {t[-1]*1e3:.1f} ms  ({len(t)} pts, dt={dt*1e6:.2f} us, df_FFT={freqs[1]-freqs[0]:.2f} Hz)")
    print(f"Max |g(x, VC)|       : {np.max(np.abs(sim['residual'])):.3e} A")
    print(f"FFT fundamental f0   : {f0_fft:.2f} Hz  (T0 = {1e3/f0_fft:.4f} ms)")
    print(f"Welch PSD (n={nperseg}, ~{n_seg_est} avg): SNR = {snr_db:.1f} dB  (peak {psd_peak_db:.1f} vs 1.35-1.65*f0 floor {psd_floor_db:.1f} dBV^2/Hz)")
    print(f"Inter-trough T stats : n={len(periods)} | mean={p_mean*1e3:.4f} ms ({1.0/p_mean:.2f} Hz) | std={p_std*1e3:.4f} ms (CV={100*p_std/p_mean:.2f}%)")
    print(f"                       median={p_med*1e3:.4f} ms | IQR={p_iqr*1e3:.4f} ms | range=[{periods.min()*1e3:.4f}, {periods.max()*1e3:.4f}] ms")
    print(f"V(vc) trough range   : [{v_tr_vc.min():.4f}, {v_tr_vc.max():.4f}] V  (mean={v_tr_vc.mean():.4f}, std={v_tr_vc.std():.4f} V)")
    print(f"Q1 soft-sat @ trough : V(vb)=[{vb_at_tr.min():.4f}, {vb_at_tr.max():.4f}] V | V_BC med={np.median(vbc_at_tr):.4f} V, max={vbc_at_tr.max():.4f} V ({100*np.mean(vbc_at_tr>0.3):.1f}% > 0.3 V)")
    print(f"1D V(vc) return slope: {rm_vc['n_bins']} bins, max|m|={rm_vc['max_abs_bin']:.2f} ({100*rm_vc['frac_gt1_bin']:.1f}% |m|>1) | OLS max|m|={rm_vc['max_abs_ols']:.2f}")
    print(f"1D V(v1) return slope: {rm_v1['n_bins']} bins, max|m|={rm_v1['max_abs_bin']:.2f} ({100*rm_v1['frac_gt1_bin']:.1f}% |m|>1) | OLS max|m|={rm_v1['max_abs_ols']:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)

    m_f = fw_vc <= 20000.0
    axes[0, 0].semilogy(fw_vc[m_f] * 1e-3, pxx_vc[m_f], lw=1.1, label="V(vc)")
    axes[0, 0].semilogy(fw_v1[m_f] * 1e-3, pxx_v1[m_f], lw=0.9, alpha=0.85, label="V(v1)")
    axes[0, 0].axvline(f0_fft * 1e-3, color="C3", ls="--", lw=0.9, label=f"f0 = {f0_fft:.1f} Hz")
    axes[0, 0].set(title=f"Welch PSD (nperseg={nperseg}, ~{n_seg_est} avg)", xlabel="Frequency [kHz]", ylabel="PSD [V²/Hz]")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25, which="both")

    axes[0, 1].hist(periods * 1e3, bins=min(40, max(12, len(periods) // 4)), color="C0", alpha=0.8, edgecolor="white", lw=0.4)
    axes[0, 1].axvline(p_mean * 1e3, color="C3", ls="--", lw=1.0, label=f"Mean = {p_mean*1e3:.4f} ms")
    axes[0, 1].set(title="Inter-Trough Period Distribution (V(vc))", xlabel="Period T_n [ms]", ylabel="Count")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].scatter(v_tr_vc[:-1], v_tr_vc[1:], s=10, alpha=0.55, label="Trough pairs")
    axes[1, 0].plot(rm_vc["bx"], rm_vc["by"], color="C3", lw=1.6, label=f"Binned median ({rm_vc['n_bins']})")
    lims = [v_tr_vc.min(), v_tr_vc.max()]
    axes[1, 0].plot(lims, lims, color="0.4", ls="--", lw=0.8, label="Identity")
    axes[1, 0].set(title="1D Return Map: V(vc) Troughs", xlabel="V_trough[n] [V]", ylabel="V_trough[n+1] [V]")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].scatter(v_tr_v1[:-1] * 1e3, v_tr_v1[1:] * 1e3, s=10, alpha=0.55, color="C2", label="Trough pairs")
    axes[1, 1].plot(rm_v1["bx"] * 1e3, rm_v1["by"] * 1e3, color="C3", lw=1.6, label=f"Binned median ({rm_v1['n_bins']})")
    lims1 = [v_tr_v1.min() * 1e3, v_tr_v1.max() * 1e3]
    axes[1, 1].plot(lims1, lims1, color="0.4", ls="--", lw=0.8, label="Identity")
    axes[1, 1].set(title="1D Return Map: V(v1) Troughs", xlabel="V1_trough[n] [mV]", ylabel="V1_trough[n+1] [mV]")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig_path = args.fig_dir / "nominal_invariants.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    print(f"[invariants] Saved figure -> {fig_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description="Nominal invariants for the Twin-T chaotic oscillator")
    ap.add_argument("--t-burn", type=float, default=0.05, help="Burn-in cutoff [s]")
    ap.add_argument("--t-meas", type=float, default=0.25, help="Measurement window [s]")
    ap.add_argument("--dt", type=float, default=4e-6, help="Uniform output sample step [s]")
    ap.add_argument("--rtol", type=float, default=1e-8, help="Radau rtol")
    ap.add_argument("--atol", type=float, default=1e-10, help="Radau atol")
    ap.add_argument("--recompute", action="store_true", help="Ignore cached nominal .npz")
    ap.add_argument("--verify-parity", action="store_true", help="Run 4 ms parity check vs twin_t_dae.simulate()")
    ap.add_argument("--out-npz", type=Path, default=DEFAULT_NOMINAL_NPZ)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_DIAG_DIR)
    ap.add_argument("--no-show", action="store_true", help="Skip interactive plt.show()")
    args = ap.parse_args()
    analyze_nominal(args)


if __name__ == "__main__":
    main()