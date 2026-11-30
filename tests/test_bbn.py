import asyncio

import numpy as np
import pytest

import tools.bbn as tools
from mcp_server.server import create_server
from tools.bbn import kernels
from tools.bbn.kernels import cached_tables_exist, prym_dir

needs_prym = pytest.mark.skipif(
    not (prym_dir() / "PRyM" / "PRyM_main.py").exists(),
    reason="PRyMordial not fetched - run: uv run python scripts/setup_prymordial.py",
)


def _col(path, name):
    _, cols = tools.bbn_tools._read_scan(path)
    return cols[name]


def test_server_exposes_all_tools():
    mcp = create_server()
    assert mcp.name == "BBN MCP Server"
    listed = {t.name for t in asyncio.run(mcp.list_tools())}
    assert set(tools.__all__) == {
        "describe_bbn_inputs", "compute_bbn_abundances", "scan_bbn_parameter",
        "plot_bbn_scan", "fit_bbn_baryon_density", "scan_bbn_grid", "plot_bbn_grid"}
    assert set(tools.__all__) <= listed
    # every science tool name carries the bbn token (no generic names across servers)
    assert all("bbn" in name for name in tools.__all__)


def test_describe_lists_the_physics():
    meta = tools.describe_bbn_inputs().metadata
    assert set(meta["parameters"]) == {"omega_b_h2", "delta_neff", "tau_n_s"}
    assert "D_H_x1e5" in meta["observed_abundances"]
    assert "INPUT" in meta["scope"]


@needs_prym
def test_sm_abundances_match_textbook_values():
    res = tools.compute_bbn_abundances()
    pred = res.metadata["predictions"]
    assert pred["Neff"] == pytest.approx(3.044, abs=0.01)
    assert pred["Yp_BBN"] == pytest.approx(0.247, abs=0.003)
    assert pred["D_H_x1e5"] == pytest.approx(2.5, abs=0.15)
    pulls = res.metadata["comparison_with_observations"]
    assert abs(pulls["Yp_BBN"]["pull_sigma"]) < 2.0


@needs_prym
def test_baryon_scan_fit_and_plot(tmp_path):
    assert cached_tables_exist(), "setup_prymordial.py should have precomputed tables"
    out = str(tmp_path)
    scan = tools.scan_bbn_parameter(output_dir=out, parameter="omega_b_h2",
                                    range_min=0.016, range_max=0.028, n_points=7)
    f = scan.files[0]
    assert np.all(np.diff(_col(f, "D_H_x1e5")) < 0)  # D/H falls with omega_b
    assert np.all(np.diff(_col(f, "Yp_BBN")) > 0)    # Yp rises with omega_b

    plot = tools.plot_bbn_scan(scan_files=[f], output_dir=out, save_pdf=True)
    assert [p.rsplit(".", 1)[1] for p in plot.files] == ["png", "pdf"]
    assert plot.metadata["panels"][-1] == "Li7_H_x1e10"

    fit = tools.fit_bbn_baryon_density(scan_file=f)
    # concordance: BBN and CMB agree on omega_b within ~2 sigma
    assert fit.metadata["best_fit_omega_b_h2"] == pytest.approx(0.0222, abs=0.001)
    assert abs(fit.metadata["tension_sigma"]) < 2.5


@needs_prym
def test_scans_at_different_fixed_inputs_do_not_overwrite(tmp_path):
    out = str(tmp_path)
    a = tools.scan_bbn_parameter(output_dir=out, parameter="omega_b_h2", n_points=4)
    b = tools.scan_bbn_parameter(output_dir=out, parameter="omega_b_h2", n_points=4,
                                 tau_n_s=887.7)
    assert a.files[0] != b.files[0]
    plot = tools.plot_bbn_scan(scan_files=a.files + b.files, output_dir=out)
    assert plot.metadata["legend_labels"][1].endswith("887.7")


@needs_prym
def test_neutron_lifetime_scan_and_plot(tmp_path):
    out = str(tmp_path)
    scan = tools.scan_bbn_parameter(output_dir=out, parameter="tau_n_s", n_points=5)
    assert np.all(np.diff(_col(scan.files[0], "Yp_BBN")) > 0)  # more He4
    plot = tools.plot_bbn_scan(scan_files=scan.files, output_dir=out)
    assert "laboratory_measurements" in plot.metadata
    with pytest.raises(ValueError, match="needs scan_bbn_parameter"):
        tools.fit_bbn_baryon_density(scan_file=scan.files[0])


def test_scan_rejects_bad_ranges(tmp_path):
    with pytest.raises(ValueError, match="smaller than"):
        tools.scan_bbn_parameter(output_dir=str(tmp_path), parameter="omega_b_h2",
                                 range_min=0.03, range_max=0.01)
    with pytest.raises(ValueError, match="at most 9"):
        tools.scan_bbn_parameter(output_dir=str(tmp_path), parameter="delta_neff",
                                 n_points=20)


def test_plot_rejects_wrong_csv(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("# source: junk\na,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a scan_bbn_parameter CSV"):
        tools.plot_bbn_scan(scan_files=[str(bad)], output_dir=str(tmp_path))


# ------------------------------------------------------------------ kernels
def test_dispatch_manifest_points_at_kernels():
    for key, spec in tools.DISPATCH_KERNELS.items():
        fn = getattr(kernels, spec["function"].rsplit(".", 1)[1])
        assert fn.__name__ == key
        assert {"numpy", "scipy"} <= set(spec["pip_deps"])
    assert tools.scan_bbn_grid.weight == "heavy" and tools.scan_bbn_parameter.weight == "heavy"


def test_kernels_import_no_server_stack():
    """kernels.py must run on a compute node: stdlib + numpy at module level only."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(kernels.__file__).read_text(encoding="utf-8"))
    top = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
           for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
           for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert not top & {"pydantic", "matplotlib", "mcp", "tools"}, top


def test_kernel_requires_checkout_without_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("PRYM_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(RuntimeError, match="setup_prymordial"):
        kernels.bbn_abundance_points([{"omega_b_h2": 0.022}], fetch=False)


@needs_prym
def test_points_kernel_matches_single_runs_and_is_worker_independent():
    pts = [{"omega_b_h2": 0.022}, {"omega_b_h2": 0.022, "delta_neff": 1.0}]
    serial = kernels.bbn_abundance_points(pts, n_workers=1, fetch=False)
    assert serial["keys"] == kernels.RESULT_KEYS and len(serial["results"]) == 2
    one = kernels.run_bbn(0.022, 1.0, 878.4, small_network=True)
    assert serial["results"][1] == pytest.approx(one, rel=1e-10)
    # one extra species: N_eff ~ 4.05 and more helium
    assert serial["results"][1]["Neff"] == pytest.approx(4.05, abs=0.02)
    assert serial["results"][1]["Yp_BBN"] > serial["results"][0]["Yp_BBN"] + 0.01
    assert serial["eta10"][0] == pytest.approx(273.75 * 0.022, rel=1e-3)
    parallel = kernels.bbn_abundance_points(pts, n_workers=2, fetch=False)
    assert parallel["n_workers"] == 2 and parallel["results"] == serial["results"]


@needs_prym
def test_grid_kernel_shape():
    g = kernels.bbn_abundance_grid([0.020, 0.024], [0.0], fetch=False, n_workers=1)
    assert len(g["grids"]["D_H_x1e5"]) == 1 and len(g["grids"]["D_H_x1e5"][0]) == 2
    assert g["grids"]["D_H_x1e5"][0][0] > g["grids"]["D_H_x1e5"][0][1]  # D/H falls with omega_b


@needs_prym
def test_grid_tool_and_plot_small(tmp_path):
    out = str(tmp_path)
    res = tools.scan_bbn_grid(output_dir=out, omega_b_h2_min=0.021, omega_b_h2_max=0.024, n_omega_b=3,
                              delta_neff_min=0.0, delta_neff_max=0.5, n_delta_neff=2)
    assert res.metadata["computed_on"] == "local"
    assert res.metadata["neff_sm"] == pytest.approx(3.044, abs=0.01)
    assert res.metadata["delta_neff_68"] is None and "widen" in res.message  # 2 rows cannot close it
    plot = tools.plot_bbn_grid(grid_file=res.files[0], output_dir=out, save_pdf=True)
    assert plot.metadata["grid_shape"] == [2, 3] and len(plot.files) == 2
    bad = tmp_path / "x.csv"
    bad.write_text("# source: x\na,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a scan_bbn_grid CSV"):
        tools.plot_bbn_grid(grid_file=str(bad), output_dir=out)


@needs_prym
@pytest.mark.slow
def test_grid_bbn_plus_cmb_neff_constraint(tmp_path):
    """BBN (D/H + Yp) + Planck omega_b: N_eff consistent with the SM within ~1 sigma."""
    res = tools.scan_bbn_grid(output_dir=str(tmp_path), omega_b_h2_min=0.020, omega_b_h2_max=0.025,
                              n_omega_b=6, delta_neff_min=-0.6, delta_neff_max=0.9, n_delta_neff=4,
                              cmb_prior=True, n_workers=0)
    best = res.metadata["best_fit"]
    assert abs(best["delta_neff"]) <= 0.5
    assert 0.021 <= best["omega_b_h2"] <= 0.023
    lo, hi = res.metadata["delta_neff_68"]
    assert -0.6 < lo < 0.0 and -0.3 < hi < 0.6
    plot = tools.plot_bbn_grid(grid_file=res.files[0], output_dir=str(tmp_path))
    assert plot.metadata["grid_shape"] == [4, 6]


@pytest.mark.network
@pytest.mark.slow
def test_kernel_fetches_prymordial_like_a_compute_node(tmp_path, monkeypatch):
    """What a facility job does: no checkout, download the pinned commit into
    the job directory, precompute the tables, run."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRYM_DIR", str(tmp_path / "absent"))
    monkeypatch.setattr(kernels, "_prym", None)
    import sys
    for name in [m for m in sys.modules if m == "PRyM" or m.startswith("PRyM.")]:
        monkeypatch.delitem(sys.modules, name)
    res = kernels.bbn_abundance_points([{"omega_b_h2": 0.02237}], fetch=True)
    assert (tmp_path / f"PRyMordial-{kernels.PINNED_COMMIT}" / "PRyM").is_dir()
    assert res["results"][0]["Yp_BBN"] == pytest.approx(0.247, abs=0.002)


def test_kernel_and_setup_script_pin_the_same_prymordial_commit():
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "scripts" / "setup_prymordial.py").read_text(encoding="utf-8")
    assert f'PINNED_COMMIT = "{kernels.PINNED_COMMIT}"' in script
