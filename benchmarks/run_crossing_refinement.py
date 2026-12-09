#!/usr/bin/env python3
"""
Exact high-resolution crossing bracket refinement + bootstrap 95% CIs for:
  1. BB72 vs BB144 SympSign_ZakAncilla (sigma = 0.325, 0.335, 0.345, 0.355)
  2. Tricycle 48/84/108 SympSign_ZakAncilla (sigma = 0.215, 0.225, 0.235, 0.245, 0.255)
  3. Exact Theorem 1 / 2 / 3 algebraic & metacheck-nullspace verification metrics.
"""
import json
import math
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zk_cpp
import run_wave2_trackA_yuan_universal as trA
import v2_metrics as vm


def bootstrap_crossing(rng_b, sigmas, k1, n1, k2, n2, n_boot=2000):
    """Bootstrap 95% CI on finite-size crossing using the single unified estimator in v2_metrics."""
    y1 = np.array(k1, dtype=float) / np.array(n1, dtype=float)
    y2 = np.array(k2, dtype=float) / np.array(n2, dtype=float)
    pt_res = vm.unified_crossing(sigmas, y1, y2, ler_floor=vm.LER_FLOOR, to_db=True)
    pt = pt_res["sigma_th"] if pt_res is not None else None
    boots = []
    for _ in range(n_boot):
        b1 = rng_b.binomial(n1, np.clip(y1, 0, 1)) / np.array(n1, dtype=float)
        b2 = rng_b.binomial(n2, np.clip(y2, 0, 1)) / np.array(n2, dtype=float)
        c = vm.unified_crossing(sigmas, b1, b2, ler_floor=vm.LER_FLOOR, to_db=True)
        if c is not None:
            boots.append(c["sigma_th"])
    if pt is None or len(boots) < 100:
        return {"sigma_th": pt, "squeezing_dB": (-10 * math.log10(2 * pt * pt) if pt else None), "ci95_sigma": None, "ci95_dB": None, "boot_valid_frac": len(boots) / n_boot}
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "sigma_th": pt,
        "squeezing_dB": float(-10.0 * math.log10(2.0 * pt * pt)),
        "ci95_sigma": [lo, hi],
        "ci95_dB": [float(-10.0 * math.log10(2.0 * hi * hi)), float(-10.0 * math.log10(2.0 * lo * lo))],
        "boot_valid_frac": len(boots) / n_boot,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026120777)
    T = 6

    # 1. Exact algebraic audit of Theorems 1 & 3 (ranks over R and F_2!)
    alg = {}
    for name, fn in [
        ("BB18", lambda: trA.build_bb_code(3, 3, (1, 0, 2), (1, 0, 2))),
        ("BB72", lambda: trA.build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))),
        ("BB144", lambda: trA.build_bb_code(12, 6, (3, 1, 2), (3, 1, 2))),
        ("Tri48", lambda: trA.build_tricycle_code(2, 2, 4, [(0,1,0),(0,0,1),(1,0,1),(1,1,2)], [(0,1,2),(0,1,3)], [(0,1,0),(1,1,1)])),
        ("Tri84", lambda: trA.build_tricycle_code(2, 2, 7, [(0,1,0),(0,0,1),(1,0,1),(1,1,2)], [(0,0,3),(1,0,4)], [(0,1,0),(0,1,4)])),
        ("Tri108", lambda: trA.build_tricycle_code(3, 3, 4, [(1,0,0),(0,0,2),(0,1,1),(2,1,3)], [(0,2,1),(2,1,3)], [(2,0,0),(2,1,2)])),
    ]:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = fn()
        # Real nullity of H_Z^T (i.e. metacheck ancilla nullspace dim over R!)
        rk_hz_real = int(np.linalg.matrix_rank(Hz.astype(float)))
        null_hzT_real = int(Hz.shape[0] - rk_hz_real)
        # Unsigned cross-talk Frobenius norm ||H_X H_Z^T||_F vs Symplectic ||S_X S_Z^T||_F
        xt_unmod = float(np.linalg.norm(Hx.astype(float) @ Hz.astype(float).T))
        xt_symp = float(np.linalg.norm(Sx_s @ Sz_s.T))
        # Check metacheck-nullspace leakage on unsigned vs symplectic:
        # Nullspace basis V of H_Z^T over R satisfies H_Z^T V = 0; check ||H_X H_Z^T V|| vs ||H_X @ (H_Z^T V)||?
        # Wait: careful! If H_Z^T v = 0 over R, then H_X (H_Z^T v) = 0 too!
        # What IS the metacheck nullspace over F_2 (or mod sqrt(pi))?!
        # Over F_2, H_meta @ H_Z = 0 (mod 2), meaning H_Z^T v has EVEN integer entries (2 * Z), NOT 0 over R!!
        # Let's check exact GF(2) nullity of H_Z^T!
        rk_hz_f2 = trA.gf2_rank(Hz)
        null_hzT_f2 = int(Hz.shape[0] - rk_hz_f2)
        alg[name] = {
            "n": int(Hx.shape[1]), "mx": int(Hx.shape[0]), "mz": int(Hz.shape[0]),
            "k": int(Lx.shape[0]),
            "rank_Hz_F2": rk_hz_f2, "nullity_HzT_F2": null_hzT_f2,
            "rank_Hz_R": rk_hz_real, "nullity_HzT_R": null_hzT_real,
            "xtalk_frob_unmod": xt_unmod, "xtalk_frob_symp": xt_symp,
        }
    print("ALGEBRAIC AUDIT:", json.dumps(alg, indent=2), flush=True)

    # 2. High-res BB SympSign_ZakAncilla refinement (sigma = 0.320, 0.330, 0.340, 0.350, 0.360)
    bb_sigs = [0.320, 0.330, 0.340, 0.350, 0.360]
    bb_specs = [("BB18", 3, 3, (1,0,2), (1,0,2), 800), ("BB72", 6, 6, (3,1,2), (3,1,2), 600), ("BB144", 12, 6, (3,1,2), (3,1,2), 500)]
    bb_counts = {c[0]: {"k": [], "n": []} for c in bb_specs}
    bb_built = {}
    for cn, ell, mp, ap, bp, nsh in bb_specs:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = trA.build_bb_code(ell, mp, ap, bp)
        lz, lx = trA.greedy_edge_coloring(Hz), trA.greedy_edge_coloring(Hx)
        Mz, _, _ = trA.build_spacetime_matrix(Hz, T); Mx, _, _ = trA.build_spacetime_matrix(Hx, T)
        bb_built[cn] = (Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx, zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s), nsh)
    print("\n--- High-Res BB SympSign_ZakAncilla ---", flush=True)
    for sig in bb_sigs:
        row = []
        for cn, *_ in bb_specs:
            Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx, csrx, csrz, nsh = bb_built[cn]
            sim_s = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, sig, T, nsh)
            pe_q, fe_q, pe_p, fe_p, _ = trA.run_correlated_cleaner(sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "zak", False, 1.273 * sig, 1.60 * sig, csrx, csrz)
            ler = trA.verify_and_score(sim_s, trA.blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pe_q, fe_q, T=T),
                                       trA.blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx)
            k_err = int(round(ler * nsh))
            bb_counts[cn]["k"].append(k_err); bb_counts[cn]["n"].append(nsh)
            row.append(f"{cn}={ler:.4f}({k_err}/{nsh})")
        print(f"  sig={sig:.3f} ({-10*math.log10(2*sig*sig):.2f} dB): " + " | ".join(row), flush=True)

    # 3. High-res Tricycle SympSign_ZakAncilla refinement (sigma = 0.215, 0.225, 0.235, 0.245, 0.255, 0.265)
    tri_sigs = [0.215, 0.225, 0.235, 0.245, 0.255, 0.265]
    tri_specs = [
        ("Tri48", 2, 2, 4, [(0,1,0),(0,0,1),(1,0,1),(1,1,2)], [(0,1,2),(0,1,3)], [(0,1,0),(1,1,1)], 600),
        ("Tri84", 2, 2, 7, [(0,1,0),(0,0,1),(1,0,1),(1,1,2)], [(0,0,3),(1,0,4)], [(0,1,0),(0,1,4)], 500),
        ("Tri108", 3, 3, 4, [(1,0,0),(0,0,2),(0,1,1),(2,1,3)], [(0,2,1),(2,1,3)], [(2,0,0),(2,1,2)], 450),
    ]
    tri_counts = {c[0]: {"k": [], "n": []} for c in tri_specs}
    tri_built = {}
    for cn, ell, mp, np_, pa, pb, pc, nsh in tri_specs:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = trA.build_tricycle_code(ell, mp, np_, pa, pb, pc)
        lz, lx = trA.greedy_edge_coloring(Hz), trA.greedy_edge_coloring(Hx)
        Mz, _, _ = trA.build_spacetime_matrix(Hz, T); Mx, _, _ = trA.build_spacetime_matrix(Hx, T)
        tri_built[cn] = (Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx, zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s), nsh)
    print("\n--- High-Res Tricycle SympSign_ZakAncilla ---", flush=True)
    for sig in tri_sigs:
        row = []
        for cn, *_ in tri_specs:
            Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx, csrx, csrz, nsh = tri_built[cn]
            sim_s = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, sig, T, nsh)
            pe_q, fe_q, pe_p, fe_p, _ = trA.run_correlated_cleaner(sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "zak", False, 1.29 * sig, 1.94 * sig, csrx, csrz)
            ler = trA.verify_and_score(sim_s, trA.blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pe_q, fe_q, T=T),
                                       trA.blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx)
            k_err = int(round(ler * nsh))
            tri_counts[cn]["k"].append(k_err); tri_counts[cn]["n"].append(nsh)
            row.append(f"{cn}={ler:.4f}({k_err}/{nsh})")
        print(f"  sig={sig:.3f} ({-10*math.log10(2*sig*sig):.2f} dB): " + " | ".join(row), flush=True)

    rng_b = np.random.default_rng(999)
    bb_cross = {
        "BB18_vs_BB144": bootstrap_crossing(rng_b, bb_sigs, bb_counts["BB18"]["k"], bb_counts["BB18"]["n"], bb_counts["BB144"]["k"], bb_counts["BB144"]["n"]),
        "BB72_vs_BB144": bootstrap_crossing(rng_b, bb_sigs, bb_counts["BB72"]["k"], bb_counts["BB72"]["n"], bb_counts["BB144"]["k"], bb_counts["BB144"]["n"]),
    }
    tri_cross = {
        "Tri48_vs_Tri108": bootstrap_crossing(rng_b, tri_sigs, tri_counts["Tri48"]["k"], tri_counts["Tri48"]["n"], tri_counts["Tri108"]["k"], tri_counts["Tri108"]["n"]),
        "Tri84_vs_Tri108": bootstrap_crossing(rng_b, tri_sigs, tri_counts["Tri84"]["k"], tri_counts["Tri84"]["n"], tri_counts["Tri108"]["k"], tri_counts["Tri108"]["n"]),
    }

    out = {
        "elapsed_sec": time.time() - t0,
        "algebraic_audit": alg,
        "bb_sympzak_highres": {"sigmas": bb_sigs, "counts": bb_counts, "crossings_ci95": bb_cross},
        "tricycle_sympzak_highres": {"sigmas": tri_sigs, "counts": tri_counts, "crossings_ci95": tri_cross},
    }
    with open(os.path.join(HERE, "results_crossing_refinement.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nREFINED CROSSINGS WITH 95% CIs:", json.dumps({"bb": bb_cross, "tricycle": tri_cross}, indent=2), flush=True)


if __name__ == "__main__":
    main()
