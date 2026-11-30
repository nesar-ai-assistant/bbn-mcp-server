"""Big Bang Nucleosynthesis tools exposed by the MCP server.

__all__ lists the functions the mcp_server wrapper registers as MCP tools.
DISPATCH_KERNELS lists the PRyMordial kernels (tools/bbn/kernels.py) that
mcp_server.dispatch can run on a facility node: scan_bbn_parameter and
scan_bbn_grid call them through run_kernel when set_dispatch picked a site,
and directly (same function, same numbers) otherwise.
"""

from .bbn_tools import (
    compute_bbn_abundances,
    describe_bbn_inputs,
    fit_bbn_baryon_density,
    plot_bbn_grid,
    plot_bbn_scan,
    scan_bbn_grid,
    scan_bbn_parameter,
)

__all__ = [
    "describe_bbn_inputs",
    "compute_bbn_abundances",
    "scan_bbn_parameter",
    "plot_bbn_scan",
    "fit_bbn_baryon_density",
    "scan_bbn_grid",
    "plot_bbn_grid",
]

# PRyMordial is not on PyPI (GPL-3.0, no setup.py): the kernels download the
# pinned commit from GitHub into the job directory (or use PRYM_DIR). These
# are its own requirements; mcp_server.dispatch adds pydantic (imported by
# this __init__ on the node) to every pip-built node environment.
_PIP_DEPS = ["numpy", "scipy", "numba", "numdifftools"]

DISPATCH_KERNELS = {
    "bbn_abundance_points": {
        "function": "bbn.kernels.bbn_abundance_points",
        "args_shape": "{'points': [{'omega_b_h2': float, 'delta_neff': float, 'tau_n_s': float}, ...], "
                      "'small_network': bool (True = 12-reaction network), 'n_workers': int (0 = all cores), "
                      "'fetch': bool (True: download PRyMordial @ pinned commit into the job dir unless "
                      "PRYM_DIR is set)}",
        "pip_deps": _PIP_DEPS,
        "duration_hint_s": 1800,
        "returns": "keys, points, results [{Neff, Yp_BBN, D_H_x1e5, He3_H_x1e5, Li7_H_x1e10, ...} per point], "
                   "eta10, n_workers, elapsed_s, prymordial_commit",
    },
    "bbn_abundance_grid": {
        "function": "bbn.kernels.bbn_abundance_grid",
        "args_shape": "{'omega_b_h2': [float], 'delta_neff': [float], 'tau_n_s': float, 'small_network': bool, "
                      "'n_workers': int (0 = all cores), 'fetch': bool}",
        "pip_deps": _PIP_DEPS,
        "duration_hint_s": 3600,
        "returns": "omega_b_h2, delta_neff, tau_n_s, grids {key: [[value per omega_b_h2] per delta_neff]}, "
                   "eta10, n_workers, elapsed_s, prymordial_commit",
    },
}
