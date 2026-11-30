---
name: hpc-dispatch-handoff
description: Run this server's PRyMordial kernels (bbn.kernels.bbn_abundance_grid / bbn_abundance_points - large Omega_b h^2 x Delta N_eff grids and long scans) on ALCF Polaris or NERSC Perlmutter through the hep-genesis IRI engine - client-side pack export (hosted) or server-side set_dispatch (own machine)
---

# HPC dispatch handoff

This server holds NO facility credentials, project, workdir or environment
settings. All facility access goes through IRI (job submission) and Globus /
the IRI filesystem API (staging) via the hep-genesis engine; nothing here
writes batch scripts or opens SSH sessions. Tool names `set_dispatch`,
`get_dispatch`, `auth_status`, `export_dispatch_pack` are a cross-server
convention matched by the hep-genesis harness.

## Kernels in this server
| kernel | when worth dispatching | duration_hint_s |
|---|---|---|
| `bbn.kernels.bbn_abundance_grid` | `scan_bbn_grid` beyond ~300 points (each Delta N_eff != 0 point re-solves the thermal history, ~4-10 s per core) | 3600 |
| `bbn.kernels.bbn_abundance_points` | any list of (omega_b_h2, delta_neff, tau_n_s) points - what `scan_bbn_parameter` and `scan_bbn_grid` send | 1800 |

Args (JSON), points kernel: `{"points": [{"omega_b_h2": 0.022, "delta_neff":
0.5, "tau_n_s": 878.4}, ...], "small_network": true, "n_workers": 0}`;
grid kernel: `{"omega_b_h2": [..], "delta_neff": [..], "tau_n_s": 878.4,
"small_network": true, "n_workers": 0}`. `n_workers=0` uses every core of
the node (points are independent; results do not depend on it).

PRyMordial (GPL-3.0) is not on PyPI and is never shipped in the pack: the
kernel downloads the pinned commit (725d8a8) from GitHub into the job
directory and precomputes its tables (~1 min) before the first point. A
node without outbound internet needs a staged checkout and `PRYM_DIR` set.
pip_deps: numpy, scipy, numba, numdifftools (mcp_server.dispatch adds
pydantic, which the pack's tools/bbn/__init__.py imports on the node). Returns the abundances per
point (Neff, Yp_BBN, D_H_x1e5, He3_H_x1e5, Li7_H_x1e10, ...) and eta10.

Local timings for scale (Apple M-series, one core): SM point 1 s with cached
tables; Delta N_eff != 0 point ~3.5 s; 32-point grid 9 s on 8 cores.

## Client-side (hosted servers - recommended)
1. `export_dispatch_pack` -> the client saves `files` locally (do NOT echo
   their contents) and reads `kernels`: each has `function`, `args_shape`,
   `pip_deps`, `duration_hint_s`, `returns`.
2. On the client's facility server call
   `run_pack_kernel(pack=<saved>/tools, function="bbn.kernels.bbn_abundance_grid",
   args={...}, pip_deps=[...from the manifest...], duration>=3600,
   artifact_dir=<run dir>)`.
3. Long or parallel jobs (e.g. one grid per tau_n_s): `wait=False`, then
   `find_dispatched_jobs` / `collect_dispatched_job(record=...)`.
4. Build chi^2 / plots from the returned grids, or hand the abundances back
   to the user as a table.

## Server-side (server runs on the user's own machine)
1. `auth_status` -> IRI + transfer tokens must be "available".
2. `set_dispatch("perlmutter" | "polaris")`. `scan_bbn_grid` and
   `scan_bbn_parameter` now run as one facility job each; the CSVs are still
   written locally and `computed_on` reports the facility host. Light tools
   (compute_bbn_abundances, plots, fits) stay local. `set_dispatch("local")`
   to undo.
3. Never blind-retry a failed dispatch: surface the error. A walltime
   rejection may be resubmitted ONCE with a shorter duration.
