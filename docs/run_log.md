## Run 0 - Static GP baseline (no RB/RE/RC, no junction capacitances)
- **Model:** BC547C static GP (`IS, NF, BF, IKF, VAF, NR, BR, IKR, VAR, ISE/NE, ISC/NC`) + 1N4148 `wrightomega` (`IS, N, RS`)
- **Hypothesis:** Establish baseline index-1 DAE fidelity using verbatim `.model` parameters without internal terminal resistances or charge storage.
- **Command:** `python python/twin_t_dae.py --ltspice data/osc_core_50_150ms.txt --save-npz data/sim_dae.npz --save-fig figures/dae_vs_ltspice.png`
- **Artifacts:** `data/sim_dae.npz`, `figures/dae_vs_ltspice.png`
- **Static check vs LTspice (20,001 sampled rows):**
  - `KCL g(x_LT, VC_LT)` : RMS = `4.090 uA`, max|g| = `6.375 uA`
  - `Ic(Q1)` residual    : RMS = `4.085 uA`, max|e| = `6.518 uA`
  - `I(D1)` residual     : RMS = `0.020 uA`, max|e| = `0.046 uA`
- **DAE integration:**
  - `Max |g(x, VC)|`     : `9.997e-14 A`
  - `Mean f_osc (est)`   : `2360.0 Hz` (`T ≈ 0.424 ms`)
  - `VC`: `[+0.0703, +1.3829] V` | `V1`: `[+0.7298, +0.8582] V`
  - `V2`: `[-0.0109, +0.0066] V` | `VB`: `[+0.6032, +0.6158] V` | `VA`: `[-0.0136, +0.0082] V`
- **Observation & diagnosis:** Index-1 DAE converges cleanly and confirms a unimodal folded trough return map, matching LTspice's simulated frequency closely (`~2360 Hz`), and `I(D1)` matches to `0.020 uA` RMS. However, 
the `V(vc)` trough ceiling overshoots (`~0.61 V` vs `~0.42 V` in LTspice) and `V1` peaks `~11 mV` higher. Static residual is dominated by `Ic(Q1)` (`4.085 uA` RMS) - hypothesis: omitted internal `RE = 0.2598 Ω` shifts `I_C` by `g_m · I_E · R_E ≈ 4 uA` RMS.


## Run 1 - Add BC547C terminal resistances (`RB = 1`, `RE = 0.2598`, `RC = 1 Ω`)
- **Change:** Added verbatim NXP `RB/RE/RC` values using precise 2×2 inner Newton solve with implicit differentiation inside `bjt_currents` (since `RBM = RB = 1 Ω`, `IRB` modulation goes away identically). No capacitance terms added yet.
- **Hypothesis:** Eliminating the `~4 uA` RMS `Ic(Q1)` transconductance error tests whether omitted `RE` accounts for the attractor overshoot.
- **Command:** `python python/twin_t_dae.py --ltspice data/osc_core_50_150ms.txt --save-npz data/sim_dae_termr.npz --save-fig figures/dae_vs_ltspice_termr.png`
- **Artifacts:** `data/sim_dae_termr.npz`, `figures/dae_vs_ltspice_termr.png`
- **Static check vs LTspice (20,001 sampled rows):**
  - `KCL g(x_LT, VC_LT)` : RMS = `0.027 uA` (-151×), max|g| = `0.194 uA`
  - `Ic(Q1)` residual    : RMS = `0.051 uA` (-80×), max|e| = `0.360 uA`
  - `I(D1)` residual     : RMS = `0.020 uA` (unchanged), max|e| = `0.046 uA`
- **DAE integration:**
  - `Max |g(x, VC)|`     : `9.997e-14 A`
  - `Mean f_osc (est)`   : `2380.0 Hz` (`T ≈ 0.420 ms`)
  - `VC`: `[+0.0715, +1.3814] V` | `V1`: `[+0.7300, +0.8579] V`
  - `V2`: `[-0.0108, +0.0066] V` | `VB`: `[+0.6033, +0.6160] V` | `VA`: `[-0.0135, +0.0082] V`
- **Observation & diagnosis:** Static DC KCL/BJT model is now exact to `< 0.004%` of nominal `I_C`, confirming `RE` caused ~99% of the Run 0 residual. Crucially, the dynamic attractor barely changed (`V1` still reaches `0.858 V`, `V(vc)` trough ceiling still `~0.61 V` vs LTspice `~0.42 V`), ruling out DC/static resistance errors as the cause of the overshoot. Next step: correlate the remaining `0.051 uA` RMS / `0.360 uA` max `Ic(Q1)` residual, `0.020 uA` `I(D1)` residual, and `0.027 uA` `KCL g` residual against `dV/dt` to verify dynamic junction-capacitance terms (`BC547C` `CJC`, `CJE`, `TF`; `1N4148` `Cjo`, `tt`) before editing the solver.


- **LTspice ablation (`CJC=0` scratch copy, `Twin-T Chaotic Oscillator - Null CJC.asc`, LTspice 24.0.12, Normal, modified trap, 27 °C):** `.meas` over `0–0.1 s` (50–150 ms steady-state window) gives `vc_min = 0.0727533 V`, `vc_max = 1.37817 V`. Zeroing `CJC` alone accounts for 93% of the `vc_min` gap (`-16.0` of `-17.3 mV`) and 91% of the `vc_max` gap (`+31.5` of `+34.7 mV`) vs baseline LTspice, leaving only `1.3 mV` / `3.2 mV` relative to Python Run 1. Confirms `BC547C` B-C depletion capacitance (`CJC = 4.42 pF`) drives the dynamic attractor overshoot.


## Run 2 - Add BC547C B-C depletion capacitance (`CJC = 4.42 pF`)
- **Change:** Added verbatim NXP `CJC=4.42e-12, VJC=0.1994, MJC=0.2782, FC=0.7936` via a C1-continuous SPICE depletion model lumped across `VB–VC` (`V_BC = -(x2 + x3)`). Exact closed-form 2×2 coupling added to `dx2/dt` and `dx3/dt` in `_state_derivatives()`; supernode constraint `g(x, VC) = 0` unchanged (internal branch cancels). Exposed `--with-cjc`, `--no-term-r`, and `--no-show` CLI flags in `twin_t_dae.py`.
- **Hypothesis:** Adding `CJC` should close ~91–93% of the Run 1 `VC` overshoot (`+16.0 mV` min / `-31.5 mV` max), matching the LTspice `CJC=0` ablation.
- **Command:** `python python/twin_t_dae.py --with-cjc --no-show --ltspice data/osc_core_50_150ms.txt --save-npz data/sim_dae_cjc.npz --save-fig figures/dae_vs_ltspice_cjc.png`
- **Artifacts:** `data/sim_dae_cjc.npz`, `figures/dae_vs_ltspice_cjc.png`
- **Static check vs LTspice (20,001 sampled rows, unchanged as expected):**
  - `KCL g(x_LT, VC_LT)` : RMS = `0.027 uA`, max|g| = `0.194 uA`
  - `Ic(Q1)` residual    : RMS = `0.051 uA`, max|e| = `0.360 uA`
  - `I(D1)` residual     : RMS = `0.020 uA`, max|e| = `0.046 uA`
- **DAE integration:**
  - `Max |g(x, VC)|`     : `9.990e-14 A`
  - `Mean f_osc (est)`   : `2370.0 Hz` (`T ≈ 0.422 ms`, +1 trough vs LTspice `2360.00 Hz`)
  - `VC`: `[+0.0875, +1.3497] V` (`-1.3 / +3.0 mV` vs LTspice)
  - `V1`: `[+0.7304, +0.8476] V` (`-0.1 / +0.8 mV` vs LTspice)
  - `V2`: `[-0.0092, +0.0060] V` (`-0.2 / +0.1 mV` vs LTspice)
  - `VB`: `[+0.6037, +0.6150] V` (`-0.1 / +0.1 mV` vs LTspice)
  - `VA`: `[-0.0114, +0.0075] V` (`-0.1 / +0.1 mV` vs LTspice)
- **Observation & diagnosis:** Shift from Run 1 (`+16.0 mV` min / `-31.7 mV` max) matches LTspice `CJC=0` ablation (`-16.05 mV` / `+31.47 mV`) to within `0.2 mV`, bringing every node envelope within `0.1–3.0 mV` (`< 0.25%` of `VC` swing). Remaining `1–3 mV` gap matches secondary terms (`1N4148` `Cjo`, `BC547C` `CJE`/`TF`, `XCJC` split). - **Visual verification (`dae_vs_ltspice_cjc.png`):** Trough return map collapses directly onto LTspice's single unimodal folded curve (`~0.088–0.424 V`, minimum near `~0.089 V`, `~3–6 mV` tip offset at `0.42 V`). Phase portrait ribbons superimpose seamlessly (`< 1 mV` outer edge sliver). Time series shadows tightly for `~2–3 ms`, separates over `~3–5.5 ms` (expected chaotic divergence from tiny residuals), and realigns around `~5.8–8 ms`. **Physics frozen at Run 2**; remaining `1–3 mV` / `~0.2%` residual attributed to omitted secondary capacitances (`1N4148` `Cjo`, `BC547C` `CJE`/`TF`, `XCJC` split).