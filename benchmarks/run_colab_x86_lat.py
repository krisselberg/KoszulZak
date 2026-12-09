#!/usr/bin/env python3
"""
Portable single-core x86_64 C++17 latency benchmark (5 x 1,000 shots for Zak-BP;
5 x 200 shots for KalmanLUT21 and KalmanLUT25).
"""
import json
import math
import os
import platform
import subprocess
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import zk_cpp


def build_bb_sx(ell, m, ap, bp):
    lm = ell * m
    def sm(dx, dy):
        M = np.zeros((lm, lm), dtype=np.uint8)
        for x in range(ell):
            for y in range(m):
                M[x * m + y, ((x + dx) % ell) * m + ((y + dy) % m)] = 1
        return M
    A = (sm(ap[0], 0) + sm(0, ap[1]) + sm(0, ap[2])) % 2
    B = (sm(0, bp[0]) + sm(bp[1], 0) + sm(bp[2], 0)) % 2
    return np.hstack([A.astype(float), -B.astype(float)])


def build_tri108_sx():
    ell, m, n = 3, 3, 4
    g = ell * m * n
    def mon(ix, iy, iz):
        M = np.zeros((g, g), dtype=np.int64)
        for x in range(ell):
            for y in range(m):
                for z in range(n):
                    M[(x * m + y) * n + z, (((x + ix) % ell) * m + ((y + iy) % m)) * n + ((z + iz) % n)] += 1
        return M
    A = sum(mon(*p) for p in [(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)]) % 2
    B = sum(mon(*p) for p in [(0, 2, 1), (2, 1, 3)]) % 2
    C = sum(mon(*p) for p in [(2, 0, 0), (2, 1, 2)]) % 2
    return np.hstack([A.T, B.T, C.T]).astype(float)


def build_surf_sx(d):
    n_q = d * d
    xs = []
    for r in range(d - 1):
        for c in range(d - 1):
            if (r + c) % 2 == 1:
                xs.append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
    for r in range(0, d - 1, 2):
        xs.append([(r, 0), (r + 1, 0)])
    for r in range(1, d - 1, 2):
        xs.append([(r, d - 1), (r + 1, d - 1)])
    S = np.zeros((len(xs), n_q), dtype=float)
    for i, cs in enumerate(xs):
        for r, c in cs:
            S[i, r * d + c] = 1.0 if (r + c) % 2 == 0 else -1.0
    return S


def main():
    cpu_info = subprocess.check_output('lscpu | grep -E "Model name|CPU\\(s\\):" || uname -m', shell=True).decode().strip()
    print("CPU:", cpu_info, flush=True)
    rng = np.random.default_rng(12345)
    out = {
        "cpu_info": cpu_info,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "zak_bp_reps": 5,
        "zak_bp_shots_per_rep": 1000,
        "kalman_reps": 5,
        "kalman_shots_per_rep": 200,
    }
    for label, S in [
        ("BB72_ZakAncilla", build_bb_sx(6, 6, (3, 1, 2), (3, 1, 2))),
        ("BB144_ZakAncilla", build_bb_sx(12, 6, (3, 1, 2), (3, 1, 2))),
        ("Tri108_ZakAncilla", build_tri108_sx()),
        ("Surface_d7_ZakAncilla", build_surf_sx(7)),
        ("Surface_d9_ZakAncilla", build_surf_sx(9)),
    ]:
        csr = zk_cpp.DualGraphCSR(S)
        rems = rng.uniform(-0.88, 0.88, size=(1000, S.shape[1]))
        zk_cpp.zak_dual_ancilla_bp_cpp(rems[:5], csr, 0.25, 0.16, n_iters=6, damp=0.45)
        for nit in (6, 10):
            p50s, p99s, bavgs = [], [], []
            for _ in range(5):
                lats = []
                for s in range(1000):
                    t0 = time.perf_counter()
                    zk_cpp.zak_dual_ancilla_bp_cpp(rems[s:s + 1], csr, 0.25, 0.16, n_iters=nit, damp=0.45)
                    lats.append(1000.0 * (time.perf_counter() - t0))
                p50s.append(float(np.median(lats)))
                p99s.append(float(np.percentile(lats, 99)))
                tb = time.perf_counter()
                zk_cpp.zak_dual_ancilla_bp_cpp(rems, csr, 0.25, 0.16, n_iters=nit, damp=0.45)
                bavgs.append(1000.0 * (time.perf_counter() - tb) / 1000.0)
            k = f"{label}_it{nit}"
            v50, v99, vba = float(np.median(p50s)), float(np.median(p99s)), float(np.median(bavgs))
            out[k] = {"b1_p50_ms": v50, "b1_p99_ms": v99, "batch1000_avg_ms": vba}
            print(f"  {k:28s}: p50={v50:.3f} ms | p99={v99:.3f} ms | batch={vba:.3f} ms", flush=True)

    c_corr = math.sqrt(0.97)
    for K_g in (21, 25):
        for label, T, nq in [("Surface_d5_T5", 5, 25), ("Surface_d7_T7", 7, 49), ("Surface_d9_T9", 9, 81), ("BB144_T12", 12, 144)]:
            rk = rng.uniform(-0.88, 0.88, size=(T + 1, nq))
            zk_cpp.kalman_zak_smoother_cpp(rk, 0.05, 0.06, 0.03, 0.025, c_corr, K_g=K_g)
            p50s, p99s = [], []
            for _ in range(5):
                lats = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    zk_cpp.kalman_zak_smoother_cpp(rk, 0.05, 0.06, 0.03, 0.025, c_corr, K_g=K_g)
                    lats.append(1000.0 * (time.perf_counter() - t0))
                p50s.append(float(np.median(lats)))
                p99s.append(float(np.percentile(lats, 99)))
            k = f"KalmanLUT{K_g}_{label}"
            v50, v99 = float(np.median(p50s)), float(np.median(p99s))
            out[k] = {
                "total_b1_p50_ms": v50,
                "per_round_p50_ms": v50 / T,
                "total_b1_p99_ms": v99,
                "per_round_p99_ms": v99 / T,
            }
            print(f"  {k:28s}: total p50={v50:.3f} ms ({v50 / T:.3f}/rd)", flush=True)

    res_dir = os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else HERE
    out_path = os.path.join(res_dir, "results_wave2_x86_latency.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"X86_LAT_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
