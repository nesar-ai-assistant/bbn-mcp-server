---
name: bbn-neff-dark-radiation
description: Constrain extra relativistic species (Delta N_eff, dark radiation) with BBN - 1D Delta N_eff scan at fixed baryon density, then the joint Omega_b h^2 x Delta N_eff grid with and without the Planck baryon prior, contour plot and 68% interval
---

# How many light species does BBN allow?

Delta N_eff is an INPUT here: if the user has a particle model (e.g. a
sterile neutrino), get its Delta N_eff from that model's server first and
compare it with the interval found here.

## Steps
1. Sensitivity at the Planck baryon density:
   `scan_bbn_parameter(output_dir, parameter="delta_neff", range_min=-1, range_max=2, n_points=7)`
   (~20 s; max 9 points) then `plot_bbn_scan(scan_files=[<CSV>], output_dir)`.
   Expect Yp 0.232 -> 0.271 and D/H 2.11 -> 3.11 x1e-5 over -1..+2
   (dYp/dNeff ~ 0.013).
2. Joint grid, BBN only:
   `scan_bbn_grid(output_dir, omega_b_h2_min=0.019, omega_b_h2_max=0.026, n_omega_b=12,
   delta_neff_min=-0.9, delta_neff_max=0.9, n_delta_neff=7, n_workers=0)`
   (84 runs; ~30 s on 8 local cores, several minutes serial) ->
   Delta N_eff ~ -0.10, 68% ~[-0.32, +0.14]; omega_b_h2 ~[0.0211, 0.0222].
3. Same grid with `cmb_prior=True` -> Delta N_eff ~ +0.13, 68% ~[-0.03, +0.29]
   (D/H sits above the SM prediction at the Planck density, which a little
   extra radiation raises).
4. `plot_bbn_grid(grid_file=<CSV>, output_dir, save_pdf=True)` for each grid.
5. If an interval comes back null, the 68% region touches the grid edge:
   widen the range and rerun.

## When to use HPC
Grids beyond ~300 points, a finer tau_n_s set, or several observable
choices: load `hpc-dispatch-handoff` - the grid runs as one facility job on
every core of a node, with identical numbers.

## Report
Both intervals (BBN alone, BBN + CMB omega_b), N_eff = 3.044 + Delta N_eff,
the contour figure, and whether the user's model value is allowed (in
sigma, from the 1D profile). Note these are grid-interpolated profile
intervals with the PRIMAT rates.
