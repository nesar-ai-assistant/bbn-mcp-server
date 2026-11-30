"""Science layer and dispatchable kernels: adapter around PRyMordial.

PRyMordial (Burns, Tait & Valli, EPJC 84 (2024) 86, arXiv:2307.07061) is the
community Python code for Big Bang Nucleosynthesis within and beyond the
Standard Model. It is a clone-and-import package configured through module
globals in PRyM.PRyM_init, and it resolves its nuclear rate tables relative
to the working directory captured at import time. This adapter contains all
of that handling so the tool layer stays plain:

- locates the checkout (scripts/setup_prymordial.py puts it in extern/,
  override with the PRYM_DIR environment variable); on a facility compute
  node, where neither exists, the kernels download the same pinned commit
  from GitHub into the job directory (``ensure_prymordial(fetch=True)``),
- imports it exactly once, with the working directory temporarily switched
  and stdout diverted to stderr (the stdio MCP transport owns stdout),
- serializes runs behind a lock (PRyM configuration is module-global state),
- reuses the precomputed background/weak-rate tables whenever the run leaves
  the Standard Model thermal history unchanged (delta_neff == 0), which makes
  baryon-density and neutron-lifetime scans ~6x faster.

Dispatch contract (mcp_server.dispatch, DISPATCH_KERNELS in tools/bbn): this
module imports only the standard library and numpy at module level;
PRyMordial itself needs numpy, scipy, numba, numdifftools (the kernels'
pip_deps). PRyMordial is GPL-3.0 and is never copied into this repository or
the dispatch pack - it is fetched from upstream where it runs. The kernels
``bbn_abundance_points`` and ``bbn_abundance_grid`` take JSON-safe args and
return JSON-safe dicts; the tools call the very same functions locally.
"""

import contextlib
import os
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/vallima/PRyMordial"
PINNED_COMMIT = "725d8a8db3ad5ea2630580d825c9d0d69ed76533"  # same pin as scripts/setup_prymordial.py
TARBALL_URL = f"https://codeload.github.com/vallima/PRyMordial/tar.gz/{PINNED_COMMIT}"
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "extern" / "PRyMordial"

RESULT_KEYS = [
    "Neff",             # effective number of neutrino species after BBN
    "Omega_nu_rel_h2_x1e6",
    "inv_Omega_nu_nr_h2_per_eV",
    "Yp_CMB",           # helium-4 baryonic mass fraction (CMB convention)
    "Yp_BBN",           # helium-4 as 4*Y_He4 (BBN convention, what PDG quotes)
    "D_H_x1e5",         # deuterium over hydrogen x 1e5
    "He3_H_x1e5",       # helium-3 over hydrogen x 1e5
    "Li7_H_x1e10",      # lithium-7 over hydrogen x 1e10
]

_lock = threading.Lock()
_prym = None


def prym_dir() -> Path:
    return Path(os.environ.get("PRYM_DIR", str(DEFAULT_DIR)))


def _has_prym(directory: Path) -> bool:
    return (directory / "PRyM" / "PRyM_main.py").exists()


def fetch_prymordial(dest_root: str | Path = ".") -> Path:
    """Download the pinned PRyMordial commit (GitHub tarball, stdlib only)
    into ``dest_root``/PRyMordial-<commit>; returns the checkout path.

    Used on compute nodes, which have neither extern/ nor git necessarily.
    Proxies are honoured through the usual http(s)_proxy variables.
    """
    dest_root = Path(dest_root).resolve()
    target = dest_root / f"PRyMordial-{PINNED_COMMIT}"
    if _has_prym(target):
        return target
    dest_root.mkdir(parents=True, exist_ok=True)
    archive = dest_root / f"PRyMordial-{PINNED_COMMIT}.tar.gz"
    tmp = archive.with_suffix(".part")
    try:
        with urllib.request.urlopen(TARBALL_URL, timeout=300) as resp, open(tmp, "wb") as fh:
            fh.write(resp.read())
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download PRyMordial from {TARBALL_URL}: {exc}. On a node "
            "without internet access, stage a checkout and set PRYM_DIR.") from exc
    tmp.replace(archive)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers()
                   if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
        try:
            tar.extractall(dest_root, members=members, filter="data")
        except TypeError:  # Python without tarfile extraction filters
            tar.extractall(dest_root, members=members)
    archive.unlink(missing_ok=True)
    if not _has_prym(target):
        raise RuntimeError(f"PRyMordial tarball did not unpack to {target}.")
    return target


def ensure_prymordial(fetch: bool = False) -> Path:
    """Return a usable PRyMordial checkout.

    Order: PRYM_DIR, then extern/PRyMordial in this repository, then (only
    with ``fetch=True``) a download of the pinned commit into the current
    working directory - which is the job directory on a compute node. The
    chosen path is exported as PRYM_DIR so worker processes inherit it.
    """
    directory = prym_dir()
    if not _has_prym(directory):
        if not fetch:
            raise RuntimeError(
                f"PRyMordial not found at {directory}. Run "
                "'uv run python scripts/setup_prymordial.py' once (see README), or "
                "point the PRYM_DIR environment variable at a checkout."
            )
        directory = fetch_prymordial(Path.cwd())
    os.environ["PRYM_DIR"] = str(directory)
    return directory


def _load():
    """Import PRyMordial once; returns (PRyM_init, PRyM_main) modules."""
    global _prym
    if _prym is None:
        directory = prym_dir()
        if not _has_prym(directory):
            raise RuntimeError(
                f"PRyMordial not found at {directory}. Run "
                "'python scripts/setup_prymordial.py' once (see README), or "
                "point the PRYM_DIR environment variable at a checkout."
            )
        cwd = os.getcwd()
        sys.path.insert(0, str(directory))
        os.chdir(directory)  # PRyM_init captures its data root from getcwd()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                import PRyM.PRyM_init as PRyMini

                PRyMini.verbose_flag = False
                PRyMini.julia_flag = False
                import PRyM.PRyM_main as PRyMmain
        finally:
            os.chdir(cwd)
        _prym = (PRyMini, PRyMmain)
    return _prym


def cached_tables_exist() -> bool:
    directory = prym_dir()
    return (
        (directory / "PRyMrates" / "thermo" / "Tgamma_Tnu.txt").exists()
        and (directory / "PRyMrates" / "nTOp" / "nTOp_frwrd_HT.txt").exists()
    )


def eta10(omega_b_h2: float) -> float:
    """Baryon-to-photon ratio in units of 1e-10 for a given omega_b h^2."""
    PRyMini, _ = _load()
    return 1.0e10 * PRyMini.Omegabh2_to_eta0b * omega_b_h2


def run_bbn(
    omega_b_h2: float,
    delta_neff: float = 0.0,
    tau_n_s: float = 878.4,
    small_network: bool = False,
) -> dict[str, float]:
    """Run one BBN computation and return the abundance dictionary.

    small_network=True uses the 12-reaction network (D/H shifts by ~0.2%),
    appropriate for scans; single evaluations use all 63 reactions.
    """
    PRyMini, PRyMmain = _load()
    with _lock:
        reuse = (delta_neff == 0.0) and cached_tables_exist()
        PRyMini.smallnet_flag = small_network
        PRyMini.compute_bckg_flag = not reuse
        PRyMini.compute_nTOp_flag = not reuse
        PRyMini.save_bckg_flag = False
        PRyMini.save_nTOp_flag = False
        PRyMini.tau_n_flag = True
        PRyMini.Omegabh2 = omega_b_h2
        PRyMini.eta0b = PRyMini.Omegabh2_to_eta0b * omega_b_h2
        PRyMini.DeltaNeff = delta_neff
        PRyMini.tau_n = tau_n_s
        with contextlib.redirect_stdout(sys.stderr):
            res = PRyMmain.PRyMclass().PRyMresults()
    return {key: float(value) for key, value in zip(RESULT_KEYS, res, strict=True)}


def precompute_tables() -> bool:
    """Run one Standard Model point with PRyM's save flags on, so the thermal
    background and n<->p weak rates are cached in the checkout (what
    scripts/setup_prymordial.py does). Returns True if it had to compute."""
    if cached_tables_exist():
        return False
    PRyMini, PRyMmain = _load()
    with _lock:
        PRyMini.smallnet_flag = True
        PRyMini.compute_bckg_flag = True
        PRyMini.compute_nTOp_flag = True
        PRyMini.save_bckg_flag = True
        PRyMini.save_nTOp_flag = True
        PRyMini.tau_n_flag = True
        PRyMini.Omegabh2 = 0.02237
        PRyMini.eta0b = PRyMini.Omegabh2_to_eta0b * 0.02237
        PRyMini.DeltaNeff = 0.0
        PRyMini.tau_n = 878.4
        cwd = os.getcwd()
        os.chdir(prym_dir())  # PRyM writes its tables relative to the cwd at import
        try:
            with contextlib.redirect_stdout(sys.stderr):
                PRyMmain.PRyMclass().PRyMresults()
        finally:
            os.chdir(cwd)
            PRyMini.save_bckg_flag = False
            PRyMini.save_nTOp_flag = False
    if not cached_tables_exist():
        raise RuntimeError("PRyMordial did not write its cache tables.")
    return True


# ====================================================================== kernels
def _point(p: dict) -> dict[str, float]:
    return {"omega_b_h2": float(p["omega_b_h2"]),
            "delta_neff": float(p.get("delta_neff", 0.0)),
            "tau_n_s": float(p.get("tau_n_s", 878.4))}


def _run_point(point: dict, small_network: bool) -> dict[str, float]:
    """One BBN run (top level so worker processes can pickle it)."""
    ensure_prymordial(fetch=False)
    return run_bbn(point["omega_b_h2"], point["delta_neff"], point["tau_n_s"],
                   small_network=small_network)


def bbn_abundance_points(points: list, small_network: bool = True, n_workers: int = 1,
                         fetch: bool = True) -> dict:
    """KERNEL: PRyMordial abundances at a list of input points.

    points: [{"omega_b_h2": float, "delta_neff": float, "tau_n_s": float}, ...]
    (delta_neff / tau_n_s default to 0 / 878.4 s). n_workers: processes
    (0 = every core; each point is independent, so a facility node runs
    them in parallel). fetch: download PRyMordial into the job directory if
    no checkout is found. Returns {"keys", "points", "results" (list of
    {key: value}), "eta10", "n_workers", "elapsed_s", "prymordial_commit"}.
    Results do not depend on n_workers.
    """
    started = time.time()
    pts = [_point(p) for p in points]
    if not pts:
        raise ValueError("points is empty")
    ensure_prymordial(fetch=fetch)
    precompute_tables()
    n = (os.cpu_count() or 1) if int(n_workers) <= 0 else int(n_workers)
    n = max(1, min(n, len(pts)))
    if n == 1:
        results = [_run_point(p, small_network) for p in pts]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        ctx = mp.get_context("fork") if sys.platform.startswith("linux") else None
        with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as pool:
            results = list(pool.map(_run_point, pts, [small_network] * len(pts)))
    k = eta10(1.0)
    return {"keys": RESULT_KEYS, "points": pts, "results": results,
            "eta10": [k * p["omega_b_h2"] for p in pts],
            "small_network": bool(small_network), "n_workers": n,
            "elapsed_s": round(time.time() - started, 1), "prymordial_commit": PINNED_COMMIT}


def bbn_abundance_grid(omega_b_h2: list, delta_neff: list, tau_n_s: float = 878.4,
                       small_network: bool = True, n_workers: int = 0, fetch: bool = True) -> dict:
    """KERNEL: PRyMordial abundances on an omega_b_h2 x delta_neff grid.

    Every delta_neff != 0 point re-solves the thermal history (~10 s on a
    laptop core), so a 20 x 10 grid is ~30 min serial and a few minutes on
    one facility node. Returns {"omega_b_h2", "delta_neff", "tau_n_s",
    "grids": {key: [[value per omega_b_h2] per delta_neff]}, "eta10", ...}.
    """
    import numpy as np

    ob = [float(x) for x in np.atleast_1d(np.asarray(omega_b_h2, dtype=float))]
    dn = [float(x) for x in np.atleast_1d(np.asarray(delta_neff, dtype=float))]
    points = [{"omega_b_h2": o, "delta_neff": d, "tau_n_s": float(tau_n_s)} for d in dn for o in ob]
    res = bbn_abundance_points(points, small_network=small_network, n_workers=n_workers, fetch=fetch)
    rows = res["results"]
    grids = {key: [[rows[i * len(ob) + j][key] for j in range(len(ob))] for i in range(len(dn))]
             for key in RESULT_KEYS}
    return {"omega_b_h2": ob, "delta_neff": dn, "tau_n_s": float(tau_n_s), "grids": grids,
            "eta10": res["eta10"][:len(ob)], "small_network": res["small_network"],
            "n_workers": res["n_workers"], "elapsed_s": res["elapsed_s"],
            "prymordial_commit": PINNED_COMMIT}
