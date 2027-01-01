"""Cross-OS regression tests for non-OpenMP PersistentPool hardening & determinism.

Covers:
1. Zero external OpenMP runtime linkage on macOS (otool -L).
2. POSIX os.fork() safety (child executes multi-threaded kernels & exits cleanly;
   child exits immediately via sys.exit(0) without SIGABRT; parent stays healthy).
3. OMP_NUM_THREADS / pql_workers_c() contract & zero background threads at OMP=1.
4. 0-ULP bitwise invariance across OMP_NUM_THREADS in (1, 2, 4, 8) on bulk()
   (paired & unpaired) and de() (basis="auto" & strata_key).
5. Concurrent Python threads calling isocline.bulk() + numpy/scipy/sklearn
   co-import safety (zero OMP Error #15).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _clean_env(omp_threads: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if omp_threads is None:
        env.pop("OMP_NUM_THREADS", None)
    else:
        env["OMP_NUM_THREADS"] = omp_threads
    return env


def _make_bulk_data(paired: bool = False, seed: int = 1234):
    rng = np.random.default_rng(seed)
    n_donors = 12
    n_genes = 250
    if paired:
        n_patients = n_donors // 2
        patient = [f"p{i}" for i in range(n_patients) for _ in range(2)]
        cond = ["ctrl", "case"] * n_patients
        meta = pd.DataFrame(
            {"condition": cond, "patient": patient},
            index=[f"s{i}" for i in range(n_donors)],
        )
    else:
        cond = ["ctrl"] * (n_donors // 2) + ["case"] * (n_donors // 2)
        batch = ["b0", "b1"] * (n_donors // 2)
        meta = pd.DataFrame(
            {"condition": cond, "batch": batch},
            index=[f"s{i}" for i in range(n_donors)],
        )
    base_mu = np.exp(rng.normal(4.0, 1.2, size=n_genes))
    lfc = np.zeros(n_genes)
    lfc[:25] = rng.normal(0.0, 1.2, size=25)
    counts = np.zeros((n_donors, n_genes), dtype=np.int64)
    for d in range(n_donors):
        eff = np.exp(lfc) if meta["condition"].iloc[d] == "case" else 1.0
        mu = base_mu * eff * rng.uniform(0.7, 1.4)
        p = 10.0 / (10.0 + mu)
        counts[d] = rng.negative_binomial(10.0, p)
    df = pd.DataFrame(
        counts,
        index=meta.index,
        columns=[f"g{i}" for i in range(n_genes)],
    )
    return df, meta


def _assert_tables_bitwise_equal(df_a: pd.DataFrame, df_b: pd.DataFrame, label: str) -> None:
    assert list(df_a.columns) == list(df_b.columns), f"{label}: column mismatch"
    assert list(df_a.index) == list(df_b.index), f"{label}: index mismatch"
    for col in df_a.columns:
        a = df_a[col].to_numpy()
        b = df_b[col].to_numpy()
        if np.issubdtype(a.dtype, np.floating):
            a64 = np.asarray(a, dtype=np.float64)
            b64 = np.asarray(b, dtype=np.float64)
            nan_a = np.isnan(a64)
            nan_b = np.isnan(b64)
            assert np.array_equal(nan_a, nan_b), f"{label}.{col}: NaN mask mismatch"
            mask = ~nan_a
            assert np.array_equal(
                a64[mask].view(np.uint64), b64[mask].view(np.uint64)
            ), f"{label}.{col}: non-zero ULP diff"
        else:
            assert np.array_equal(a, b), f"{label}.{col}: value mismatch"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only Mach-O linkage check")
def test_macos_zero_external_openmp_linkage():
    import isocline
    import isocline._backends as bk

    pkg_dir = Path(isocline.__file__).resolve().parent
    native_libs = list(pkg_dir.glob("_native*.so"))
    assert native_libs, f"No _native*.so found in {pkg_dir}"

    for lib_path in native_libs:
        proc = subprocess.run(
            ["otool", "-L", str(lib_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines()[1:] if ln.strip()]
        forbidden = ("libomp", "libiomp", "libgomp", "/opt/homebrew", "/usr/local/opt", "@rpath")
        for ln in lines:
            low = ln.lower()
            for tok in forbidden:
                assert tok not in low, f"Forbidden linkage {tok!r} in {lib_path}: {ln}"

    lib = bk._load_cpp_lib()
    assert lib is not None
    assert int(lib.law_has_openmp_c()) == 0


@pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "fork"),
    reason="POSIX os.fork() test",
)
def test_posix_fork_safety_child_runs_and_child_exits():
    import isocline._backends as bk

    lib = bk._load_cpp_lib()
    if lib is None or int(lib.law_has_openmp_c()) != 0:
        pytest.skip("Only applies to non-OpenMP PersistentPool builds")

    script = textwrap.dedent(
        """
        import os, sys, signal
        import numpy as np
        import pandas as pd
        import scipy.sparse as sp
        import anndata as ad
        import isocline
        import isocline._backends as bk

        lib = bk._load_cpp_lib()
        assert lib is not None and int(lib.law_has_openmp_c()) == 0
        assert int(lib.pql_workers_c()) >= 2

        rng = np.random.default_rng(77)
        n_donors, n_genes = 12, 200
        cond = ["ctrl"] * 6 + ["case"] * 6
        meta = pd.DataFrame({"condition": cond}, index=[f"s{i}" for i in range(n_donors)])
        mu = np.exp(rng.normal(4.0, 1.0, size=n_genes))
        cts = rng.negative_binomial(10.0, 10.0 / (10.0 + mu[None, :]), size=(n_donors, n_genes))
        df = pd.DataFrame(cts, index=meta.index, columns=[f"g{i}" for i in range(n_genes)])

        # Also build a compact single-cell AnnData to exercise de()
        n_cells = 480
        donor_ids = np.repeat(np.arange(n_donors), n_cells // n_donors)
        sc_cond = np.array([cond[d] for d in donor_ids])
        sc_ct = np.tile(["T", "B"], n_cells // 2)
        X = sp.random(n_cells, 120, density=0.15, format="csr", random_state=77)
        X.data = np.ceil(X.data * 5.0).astype(np.float32)
        obs = pd.DataFrame({
            "donor": [f"d{d}" for d in donor_ids],
            "condition": sc_cond,
            "cell_type": sc_ct,
        })
        adata = ad.AnnData(X=X, obs=obs)

        # Warm the PersistentPool in the parent
        ref_bulk = isocline.bulk(df, meta, formula="~ condition", contrast=("condition", "case", "ctrl"), backend="cpp").table
        ref_de = isocline.de(adata, donor_key="donor", formula="~ condition", contrast=("condition", "case", "ctrl"), strata_key="cell_type", backend="cpp").table

        def _bitwise_eq(a_df, b_df):
            for col in a_df.columns:
                a = a_df[col].to_numpy()
                b = b_df[col].to_numpy()
                if np.issubdtype(a.dtype, np.floating):
                    a64 = np.asarray(a, dtype=np.float64)
                    b64 = np.asarray(b, dtype=np.float64)
                    if not np.array_equal(np.isnan(a64), np.isnan(b64)):
                        return False
                    m = ~np.isnan(a64)
                    if not np.array_equal(a64[m].view(np.uint64), b64[m].view(np.uint64)):
                        return False
                elif not np.array_equal(a, b):
                    return False
            return True

        # (a) Fork -> child runs multi-threaded bulk() & de(), verifies 0-ULP match, exits via sys.exit(0)
        pid1 = os.fork()
        if pid1 == 0:
            signal.alarm(20)
            c_bulk = isocline.bulk(df, meta, formula="~ condition", contrast=("condition", "case", "ctrl"), backend="cpp").table
            c_de = isocline.de(adata, donor_key="donor", formula="~ condition", contrast=("condition", "case", "ctrl"), strata_key="cell_type", backend="cpp").table
            assert _bitwise_eq(ref_bulk, c_bulk), "child bulk 0-ULP mismatch"
            assert _bitwise_eq(ref_de, c_de), "child de 0-ULP mismatch"
            sys.exit(0)
        _, st1 = os.waitpid(pid1, 0)
        assert os.WIFEXITED(st1) and os.WEXITSTATUS(st1) == 0, f"child (a) failed: status={st1}"

        # (b) Fork -> child exits immediately via sys.exit(0) without calling isocline (regression for SIGABRT)
        pid2 = os.fork()
        if pid2 == 0:
            signal.alarm(10)
            sys.exit(0)
        _, st2 = os.waitpid(pid2, 0)
        assert os.WIFEXITED(st2) and os.WEXITSTATUS(st2) == 0, f"child (b) failed: status={st2}"

        # (c) Parent remains functional and bit-exact afterward
        post_bulk = isocline.bulk(df, meta, formula="~ condition", contrast=("condition", "case", "ctrl"), backend="cpp").table
        post_de = isocline.de(adata, donor_key="donor", formula="~ condition", contrast=("condition", "case", "ctrl"), strata_key="cell_type", backend="cpp").table
        assert _bitwise_eq(ref_bulk, post_bulk), "parent post-fork bulk mismatch"
        assert _bitwise_eq(ref_de, post_de), "parent post-fork de mismatch"
        print("FORK_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_clean_env("4"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Fork safety test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FORK_OK" in proc.stdout


def test_omp_num_threads_and_pql_workers():
    cpu_cnt = os.cpu_count() or 1
    for val, expected in [
        ("1", 1),
        ("2", min(2, cpu_cnt)),
        ("4", min(4, cpu_cnt)),
    ]:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import isocline._backends as bk; print(int(bk._load_cpp_lib().pql_workers_c()))",
            ],
            env=_clean_env(val),
            capture_output=True,
            text=True,
            check=True,
        )
        assert int(proc.stdout.strip()) == expected, f"OMP_NUM_THREADS={val}: got {proc.stdout!r}, expected {expected}"

    for bad in ("0", "-4", "abc", ""):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import isocline._backends as bk; print(int(bk._load_cpp_lib().pql_workers_c()))",
            ],
            env=_clean_env(bad),
            capture_output=True,
            text=True,
            check=True,
        )
        got = int(proc.stdout.strip())
        assert 1 <= got <= cpu_cnt, f"OMP_NUM_THREADS={bad!r}: got {got}, expected 1..{cpu_cnt}"

    # Verify OMP_NUM_THREADS=1 spawns 0 background OS threads when running a kernel
    if sys.platform in ("darwin", "linux"):
        thread_check = textwrap.dedent(
            """
            import os, subprocess, sys
            import numpy as np
            import pandas as pd
            import isocline

            def os_thread_count():
                if sys.platform == "darwin":
                    out = subprocess.check_output(["ps", "-M", "-p", str(os.getpid())], text=True)
                    return max(0, len([ln for ln in out.splitlines() if ln.strip()]) - 1)
                with open("/proc/self/status") as f:
                    for ln in f:
                        if ln.startswith("Threads:"):
                            return int(ln.split()[1])
                return -1

            rng = np.random.default_rng(42)
            meta = pd.DataFrame({"condition": ["ctrl"] * 6 + ["case"] * 6}, index=[f"s{i}" for i in range(12)])
            df = pd.DataFrame(rng.poisson(50, size=(12, 150)), index=meta.index, columns=[f"g{i}" for i in range(150)])
            before = os_thread_count()
            _ = isocline.bulk(df, meta, formula="~ condition", contrast=("condition", "case", "ctrl"), backend="cpp")
            after = os_thread_count()
            print(f"{before} {after}")
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", thread_check],
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        before, after = map(int, proc.stdout.strip().split())
        assert after <= before, f"Expected 0 spawned threads at OMP_NUM_THREADS=1, got before={before}, after={after}"


def test_bitwise_thread_count_invariance_1_2_4_8(tmp_path):
    worker = textwrap.dedent(
        """
        import sys
        import numpy as np
        import pandas as pd
        import scipy.sparse as sp
        import anndata as ad
        import isocline

        out_dir = sys.argv[1]
        rng = np.random.default_rng(2026)

        # 1. bulk unpaired
        n_d, n_g = 12, 200
        meta_u = pd.DataFrame(
            {"condition": ["ctrl"] * 6 + ["case"] * 6, "batch": ["b0", "b1"] * 6},
            index=[f"s{i}" for i in range(n_d)],
        )
        mu = np.exp(rng.normal(4.0, 1.1, size=n_g))
        lfc = np.zeros(n_g); lfc[:20] = rng.normal(0.0, 1.1, size=20)
        cts_u = np.zeros((n_d, n_g), dtype=np.int64)
        for d in range(n_d):
            eff = np.exp(lfc) if meta_u["condition"].iloc[d] == "case" else 1.0
            m = mu * eff
            cts_u[d] = rng.negative_binomial(10.0, 10.0 / (10.0 + m))
        df_u = pd.DataFrame(cts_u, index=meta_u.index, columns=[f"g{i}" for i in range(n_g)])
        res_u = isocline.bulk(df_u, meta_u, formula="~ condition + batch", contrast=("condition", "case", "ctrl"), backend="cpp").table

        # 2. bulk paired
        meta_p = pd.DataFrame(
            {"condition": ["ctrl", "case"] * 6, "patient": [f"p{i}" for i in range(6) for _ in range(2)]},
            index=[f"s{i}" for i in range(n_d)],
        )
        res_p = isocline.bulk(df_u, meta_p, formula="~ condition", contrast=("condition", "case", "ctrl"), block="patient", backend="cpp").table

        # 3. de(strata_key) and de(basis="auto")
        n_cells, n_sc_g = 640, 150
        donors = np.repeat(np.arange(16), n_cells // 16)
        conds = np.array(["ctrl" if d < 8 else "case" for d in donors])
        cts_sc = np.tile(["T", "B"], n_cells // 2)
        X = sp.random(n_cells, n_sc_g, density=0.18, format="csr", random_state=2026)
        X.data = np.ceil(X.data * 6.0).astype(np.float32)
        # Add cell-type separation so basis="auto" finds real cuts
        X_arr = X.toarray()
        X_arr[cts_sc == "T", :15] += 4.0
        X_arr[cts_sc == "B", 15:30] += 4.0
        X = sp.csr_matrix(X_arr)
        obs = pd.DataFrame({"donor": [f"d{d}" for d in donors], "condition": conds, "cell_type": cts_sc})
        adata = ad.AnnData(X=X, obs=obs)

        res_strata = isocline.de(adata, donor_key="donor", formula="~ condition", contrast=("condition", "case", "ctrl"), strata_key="cell_type", backend="cpp").table
        res_auto = isocline.de(adata, donor_key="donor", formula="~ condition", contrast=("condition", "case", "ctrl"), basis="auto", backend="cpp").table

        for name, tbl in [("bulk_unpaired", res_u), ("bulk_paired", res_p), ("sc_strata", res_strata), ("sc_auto", res_auto)]:
            tbl.to_pickle(f"{out_dir}/{name}.pkl")
        """
    )

    dirs = {}
    for t in ("1", "2", "4", "8"):
        d = tmp_path / f"t{t}"
        d.mkdir()
        subprocess.run(
            [sys.executable, "-c", worker, str(d)],
            env=_clean_env(t),
            check=True,
            timeout=120,
        )
        dirs[t] = d

    for name in ("bulk_unpaired", "bulk_paired", "sc_strata", "sc_auto"):
        ref = pd.read_pickle(dirs["1"] / f"{name}.pkl")
        for t in ("2", "4", "8"):
            cand = pd.read_pickle(dirs[t] / f"{name}.pkl")
            _assert_tables_bitwise_equal(ref, cand, f"{name}(t1 vs t{t})")


def test_concurrent_python_threads_and_coimport_safety():
    import isocline

    # 1. Co-import safety (numpy, scipy, optional sklearn + isocline): zero OMP Error #15
    coimport_code = textwrap.dedent(
        """
        import numpy as np
        import scipy.sparse as sp
        try:
            import sklearn
        except ImportError:
            pass
        import isocline
        print("COIMPORT_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", coimport_code],
        env=_clean_env("4"),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "COIMPORT_OK" in proc.stdout
    assert "OMP: Error #15" not in proc.stderr

    # 2. Concurrent Python threads calling isocline.bulk()
    df, meta = _make_bulk_data(paired=False, seed=99)

    def _run_one(_idx: int) -> pd.DataFrame:
        return isocline.bulk(
            df, meta, formula="~ condition + batch", contrast=("condition", "case", "ctrl"), backend="cpp"
        ).table

    with ThreadPoolExecutor(max_workers=4) as ex:
        tables = list(ex.map(_run_one, range(4)))

    for i in range(1, len(tables)):
        _assert_tables_bitwise_equal(tables[0], tables[i], f"thread_0_vs_thread_{i}")
