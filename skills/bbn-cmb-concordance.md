---
name: bbn-cmb-concordance
description: Test BBN/CMB concordance - scan the baryon density, fit Omega_b h^2 from deuterium (and helium), compare with Planck in sigma, and show it on the Schramm plot with the lithium problem
---

# Does the CMB baryon density predict the primordial deuterium?

## Steps
1. `scan_bbn_parameter(output_dir, parameter="omega_b_h2", range_min=0.010,
   range_max=0.032, n_points=23)` (~20 s; 12-reaction network, within ~0.2%
   of the full one). The range must bracket the chi^2 minimum.
2. `fit_bbn_baryon_density(scan_file=<CSV>, observables=["D_H_x1e5", "Yp_BBN"])`
   and again with `["D_H_x1e5"]` and `["Yp_BBN"]`. Expected with this server:
   D/H(+Yp) -> 0.02180 +0.00034 -0.00032 (-1.5 sigma from Planck 0.02237);
   Yp alone is a weak baryometer (0.019 +0.008 -0.005).
3. `plot_bbn_scan(scan_files=[<CSV>], output_dir, save_pdf=True)` - stacked
   Yp, D/H, He3/H, Li7/H panels with measured bands and the Planck band.
4. Point check at the Planck value: `compute_bbn_abundances(omega_b_h2=0.02237)`
   -> pulls Yp +0.5, D/H -1.6, Li7/H +6.6 sigma.

## Interpretation
- The errors include the nuclear-rate theory error (PRIMAT, PRyMordial
  default) in quadrature; the d(p,gamma)He3 rate dominates the D/H
  uncertainty - a ~1.5 sigma offset is a live discussion in the field
  (rate compilations differ by a few %), not a failure.
- Lithium-7: predicted ~3.4x the Spite plateau at the CMB density - the
  unsolved lithium problem; no baryon density fixes it together with D/H.

## Report
BBN omega_b_h2 (both observable choices) vs Planck with the tension in
sigma, the figure, the pulls at the Planck value, and the lithium sentence.
