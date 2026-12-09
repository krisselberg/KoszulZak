#!/usr/bin/env python3
"""
Apple M4 single-core accuracy-matched dual-branch latency benchmark (Front-End & Outer Decoder separately)
for KoszulZak v2 referee remediation. Merges latency_apple_m4 into results/results_v2_controls_latency.json.
"""
import json
import os
import platform
import sys
import time
import numpy as np
import pymatching
import relay_bp
from ldpc.bposd_decoder import BpOsdDecoder
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import zk_cpp
import run_wave2_trackA_yuan_universal as trA
import run_wave2_trackB_surface_stress_latency as trB


def build_code(cn):
    BB = {
        "BB72": (6, 6, (3, 1, 2), (3, 1, 2)),
        "BB144": (12, 6, (3, 1, 2), (3, 1, 2)),
    }
    TRI = {
        "Tri108": (3, 3, 4, [(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)], [(0, 2, 1), (2, 1, 3)], [(2, 0, 0), (2, 1, 2)]),
    }
    if cn in BB:
        Hx, Hz, Lx, Lz, Sx, Sz = trA.build_bb_code(*BB[cn])
    else:
        Hx, Hz, Lx, Lz, Sx, Sz = trA.build_tricycle_code(*TRI[cn])
    return dict(Hx=Hx, Hz=Hz, Lx=Lx, Lz=Lz, Sx=Sx, Sz=Sz, lz=trA.greedy_edge_coloring(Hz), lx=trA.greedy_edge_coloring(Hx))


def main():
    rng = np.random.default_rng(2026120840)
    lat = {"machine": platform.processor() or platform.machine(), "system": platform.platform(), "numpy": np.__version__}

    def time_zak_dual(S_q, S_p, n_iters, n_reps=5, n_s=400):
        csr_q = zk_cpp.DualGraphCSR(S_q)
        csr_p = zk_cpp.DualGraphCSR(S_p)
        nq = S_q.shape[1]
        rq = rng.uniform(-0.88, 0.88, size=(n_s, nq))
        rp = rng.uniform(-0.88, 0.88, size=(n_s, nq))
        zk_cpp.zak_dual_ancilla_bp_cpp(rq[:4], csr_q, 0.25, 0.16, n_iters=n_iters, damp=0.45)
        p50_1, p99_1, p50_2, p99_2 = [], [], [], []
        for _ in range(n_reps):
            l1, l2 = [], []
            for s in range(n_s):
                t0 = time.perf_counter()
                zk_cpp.zak_dual_ancilla_bp_cpp(rq[s:s+1], csr_q, 0.25, 0.16, n_iters=n_iters, damp=0.45)
                tm = time.perf_counter()
                zk_cpp.zak_dual_ancilla_bp_cpp(rp[s:s+1], csr_p, 0.25, 0.16, n_iters=n_iters, damp=0.45)
                te = time.perf_counter()
                l1.append(1000.0 * (tm - t0))
                l2.append(1000.0 * (te - t0))
            p50_1.append(float(np.median(l1))); p99_1.append(float(np.percentile(l1, 99)))
            p50_2.append(float(np.median(l2))); p99_2.append(float(np.percentile(l2, 99)))
        return {
            "single_branch_p50_ms": float(np.median(p50_1)),
            "single_branch_p99_ms": float(np.median(p99_1)),
            "dual_branch_p50_ms": float(np.median(p50_2)),
            "dual_branch_p99_ms": float(np.median(p99_2)),
        }

    for cn in ["BB72", "BB144", "Tri108"]:
        c = build_code(cn)
        lat[f"{cn}_ZakFrontEnd_it10"] = time_zak_dual(c["Sx"], -c["Sz"], 10)
        lat[f"{cn}_ZakFrontEnd_it6"] = time_zak_dual(c["Sx"], -c["Sz"], 6)

    for d_s in [7, 9]:
        H_Z, H_X, S_Z, S_X, L_Z, L_X = trB.build_dual_surface(d_s)
        nq = H_Z.shape[1]
        lat[f"Surface_d{d_s}_ZakFrontEnd_it6"] = time_zak_dual(S_X, -S_Z, 6)
        lat[f"Surface_d{d_s}_ZakFrontEnd_it10"] = time_zak_dual(S_X, -S_Z, 10)
        rems_k = rng.uniform(-0.88, 0.88, size=(d_s + 1, 200, nq))
        zk_cpp.kalman_zak_smoother_cpp(rems_k[:, :2, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
        lk = []
        for s in range(200):
            t0 = time.perf_counter()
            zk_cpp.kalman_zak_smoother_cpp(rems_k[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
            zk_cpp.kalman_zak_smoother_cpp(rems_k[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
            lk.append(1000.0 * (time.perf_counter() - t0) / d_s)
        lat[f"Surface_d{d_s}_KalmanK25_dual_per_round_ms"] = {"p50_ms": float(np.median(lk)), "p99_ms": float(np.percentile(lk, 99))}

    rems_bb = rng.uniform(-0.88, 0.88, size=(7, 200, 144))
    zk_cpp.kalman_zak_smoother_cpp(rems_bb[:, :2, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
    lkb = []
    for s in range(200):
        t0 = time.perf_counter()
        zk_cpp.kalman_zak_smoother_cpp(rems_bb[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
        zk_cpp.kalman_zak_smoother_cpp(rems_bb[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
        lkb.append(1000.0 * (time.perf_counter() - t0) / 6.0)
    lat["BB144_KalmanK25_dual_per_round_ms"] = {"p50_ms": float(np.median(lkb)), "p99_ms": float(np.percentile(lkb, 99))}

    # Outer decoders on BB144 (sigma=0.28, T=6) and Surface d=7, d=9
    cc144 = build_code("BB144")
    Mz144, _, _ = trA.build_spacetime_matrix(cc144["Hz"], 6)
    Mx144, _, _ = trA.build_spacetime_matrix(cc144["Hx"], 6)
    n_od = 100
    sim144 = trA.simulate_yuan_circuit(rng, cc144["Hx"], cc144["Hz"], cc144["Sx"], cc144["Sz"], cc144["lz"], cc144["lx"], 0.28, 6, n_od)
    csrx, csrz = zk_cpp.DualGraphCSR(cc144["Sx"]), zk_cpp.DualGraphCSR(-cc144["Sz"])
    pq144, fq144, pp144, fp144, yX144 = trA.run_correlated_cleaner(sim144, cc144["Hx"], cc144["Hz"], cc144["Sx"], cc144["Sz"], 0.28, 6, "zak", False, 1.273 * 0.28, 1.60 * 0.28, csrx, csrz)

    def _build_det(H_c, y_b, y_f, fl_l):
        cf = np.cumsum(np.stack(fl_l, axis=0), axis=0) % 2
        ya = y_b.copy()
        for tt in range(6):
            ya[tt] ^= ((cf[tt] @ H_c.T) % 2)
        yf = y_f ^ ((cf[6] @ H_c.T) % 2)
        yall = np.concatenate([ya, yf[None]], axis=0)
        D = np.empty_like(yall); D[0] = yall[0]; D[1:] = yall[1:] ^ yall[:-1]
        return D.transpose(1, 0, 2).reshape(n_od, -1).astype(np.uint8)

    Dz144 = _build_det(cc144["Hz"], sim144["y_Z_bin"], sim144["y_Z_fin"], fq144)
    Dx144 = _build_det(cc144["Hx"], yX144, sim144["y_X_fin"], fp144)
    dec_z = BpOsdDecoder(Mz144, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    dec_x = BpOsdDecoder(Mx144, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    t_bp = []
    for s in range(n_od):
        t0 = time.perf_counter()
        if np.any(Dz144[s]):
            dec_z.update_channel_probs(np.clip(pq144[s], 1e-10, 0.4999)); dec_z.decode(Dz144[s])
        if np.any(Dx144[s]):
            dec_x.update_channel_probs(np.clip(pp144[s], 1e-10, 0.4999)); dec_x.decode(Dx144[s])
        t_bp.append(1000.0 * (time.perf_counter() - t0) / 6.0)
    lat["BB144_Outer_BPOSD_MS0625_OSD7_dual_per_round_ms"] = {"sigma": 0.28, "p50_ms": float(np.median(t_bp)), "p99_ms": float(np.percentile(t_bp, 99))}

    Mz_csr, Mx_csr = sparse.csr_matrix(Mz144, dtype=np.uint8), sparse.csr_matrix(Mx144, dtype=np.uint8)
    t_ry = []
    for s in range(50):
        t0 = time.perf_counter()
        if np.any(Dz144[s]):
            r = relay_bp.RelayDecoderF64(Mz_csr, error_priors=np.ascontiguousarray(np.clip(pq144[s], 1e-10, 0.4999)), gamma0=0.125, pre_iter=80, num_sets=600, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5, seed=s)
            r.decode_detailed(Dz144[s])
        if np.any(Dx144[s]):
            r = relay_bp.RelayDecoderF64(Mx_csr, error_priors=np.ascontiguousarray(np.clip(pp144[s], 1e-10, 0.4999)), gamma0=0.125, pre_iter=80, num_sets=600, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5, seed=s + 1000)
            r.decode_detailed(Dx144[s])
        t_ry.append(1000.0 * (time.perf_counter() - t0) / 6.0)
    lat["BB144_Outer_CanonicalRelayBP5_dual_per_round_ms"] = {"sigma": 0.28, "p50_ms": float(np.median(t_ry)), "p99_ms": float(np.percentile(t_ry, 99))}

    for d_s in [7, 9]:
        H_Z, H_X, _, _, L_Z, L_X = trB.build_dual_surface(d_s)
        Hz3, Fz3 = trB.build_3d_st(H_Z, L_Z, d_s)
        Hx3, Fx3 = trB.build_3d_st(H_X, L_X, d_s)
        w_z = rng.uniform(1.0, 10.0, size=Hz3.shape[1])
        w_x = rng.uniform(1.0, 10.0, size=Hx3.shape[1])
        dz_vec = (rng.random((100, Hz3.shape[0])) < 0.08).astype(np.uint8)
        dx_vec = (rng.random((100, Hx3.shape[0])) < 0.08).astype(np.uint8)
        t_pm = []
        for s in range(100):
            t0 = time.perf_counter()
            pymatching.Matching.from_check_matrix(Hz3, weights=w_z, faults_matrix=Fz3).decode(dz_vec[s])
            pymatching.Matching.from_check_matrix(Hx3, weights=w_x, faults_matrix=Fx3).decode(dx_vec[s])
            t_pm.append(1000.0 * (time.perf_counter() - t0) / d_s)
        lat[f"Surface_d{d_s}_Outer_PyMatching_dual_per_round_ms"] = {"p50_ms": float(np.median(t_pm)), "p99_ms": float(np.percentile(t_pm, 99))}

    out_path = os.path.join(ROOT, "results", "results_v2_m4_latency.json")
    with open(out_path, "w") as f:
        json.dump(lat, f, indent=2)
    print("SAVED", out_path, flush=True)


if __name__ == "__main__":
    main()
