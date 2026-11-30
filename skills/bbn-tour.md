---
name: bbn-tour
description: Three-minute all-local tour of the BBN server - inputs and observations, one Standard Model BBN run with pulls, the Schramm plot, the BBN/CMB baryon-density fit, a neutron-lifetime scan and a small Omega_b h^2 x Delta N_eff grid
---

# BBN tour (all local, ~3 min)

Prerequisite: PRyMordial fetched once with
`uv run python scripts/setup_prymordial.py` (tools raise a clear error
otherwise). Use one `output_dir`, e.g. `output/tour`.

## 1. Inputs and observations
`describe_bbn_inputs()` -> the three inputs (omega_b_h2, delta_neff,
tau_n_s), the measured abundances (Aver+21 Yp = 0.2453 +- 0.0034, Cooke+18
D/H = 2.547 +- 0.025 x1e-5, Spite plateau Li7/H = 1.6 +- 0.3 x1e-10), Planck
omega_b_h2 = 0.02237 +- 0.00015.

## 2. One Standard Model point (63 reactions, ~3 s)
`compute_bbn_abundances()` -> Neff = 3.044, Yp = 0.2469 (pull +0.5 sigma),
D/H = 2.445e-5 (pull -1.6 sigma), Li7/H = 5.47e-10 (pull +6.6 sigma: the
lithium problem). `compute_bbn_abundances(delta_neff=1.0)` -> Neff = 4.05,
Yp = 0.2595, D/H = 2.78e-5.

## 3. Schramm plot (~20 s)
`scan_bbn_parameter(output_dir, parameter="omega_b_h2", n_points=23)` (default
range 0.010-0.032) then `plot_bbn_scan(scan_files=[<CSV>], output_dir)`.
D/H falls from 8.8e-5 to 1.3e-5 across the range; Yp rises 0.238 -> 0.250.

## 4. Concordance in one number
`fit_bbn_baryon_density(scan_file=<step 3 CSV>)` -> omega_b_h2 = 0.02180
+0.00034 -0.00032 from D/H + Yp, -1.5 sigma from Planck.

## 5. Neutron lifetime (~4 s)
`scan_bbn_parameter(output_dir, parameter="tau_n_s", n_points=5)` ->
Yp 0.2443 -> 0.2505 over 866-896 s; `plot_bbn_scan` draws the bottle (UCNtau)
and beam bands.

## 6. Dark radiation, jointly with the baryon density (~10-60 s)
`scan_bbn_grid(output_dir, cmb_prior=True)` (8 x 4 grid; `n_workers=0` uses
every local core) -> best fit Delta N_eff ~ +0.13, 68% interval ~[-0.03, 0.30];
`plot_bbn_grid(grid_file=<CSV>, output_dir)`.

## Report
Files written, the SM abundances with pulls, the BBN omega_b_h2 vs Planck,
the Delta N_eff interval, and the lithium problem in one sentence.
