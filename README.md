# Parallel-Diode Chaotic Twin-T Oscillator

Index-1 DAE solver (`python/twin_t_dae.py`) for a parallel-diode chaotic Twin-T RC oscillator, validated against LTspice.

Using verbatim library device parameters (static Gummel-Poon + `RB/RE/RC` + lumped `CJC`), steady-state node-voltage envelopes match LTspice within **0.1–3.0 mV** (less than 0.25% of collector swing).

## Quick Start

```bash
pip install -r requirements.txt

# Standalone simulation (full model with CJC)
python python/twin_t_dae.py --with-cjc --t-start 0.05 --t-stop 0.15

# Overlay against LTspice export (data/osc_core_50_150ms.txt is gitignored)
python python/twin_t_dae.py --with-cjc --no-show --ltspice data/osc_core_50_150ms.txt
```

Pass `--with-cjc` explicitly to include `CJC` (`include_cjc` defaults to `False`).

## Notes

- Canonical numbering follows the full-chain `.asc` (standalone mapping: `R2->R3, R3->R4, R4->R5, R5->R2, R6->R7, D1->D3`; see the `twin_t_dae.py` docstring).
- Optional model/solver flags: omit `--with-cjc` (exclude `CJC`), `--no-term-r` (exclude internal `RB/RE/RC`), `--pdf-ideal` (ideal forward-active BJT), or `--c-par <F>` (5D stiff-ODE mode).