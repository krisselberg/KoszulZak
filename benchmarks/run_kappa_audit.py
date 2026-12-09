#!/usr/bin/env python3
"""
Exact analytical and Monte Carlo quadrature noise-amplification (kappa) audit
for unsigned +SUM vs. Koszul integer-symplectic lift circuits across BB18/72/144
and Tri48/84/108 (T=6, sigma=0.03, N=200 shots per code, seed=20261207).
"""
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_wave2_trackA_yuan_universal as trA


def main():
    rng = np.random.default_rng(20261207)
    sig = 0.03
    T = 6
    n_sh = 200
    out = {"sigma": sig, "T": T, "n_shots": n_sh, "seed": 20261207, "codes": {}}

    bb_specs = [
        ("BB18", 3, 3, (1, 0, 2), (1, 0, 2)),
        ("BB72", 6, 6, (3, 1, 2), (3, 1, 2)),
        ("BB144", 12, 6, (3, 1, 2), (3, 1, 2)),
    ]
    tri_specs = [
        ("Tri48", 2, 2, 4, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 1, 2), (0, 1, 3)], [(0, 1, 0), (1, 1, 1)]),
        ("Tri84", 2, 2, 7, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 0, 3), (1, 0, 4)], [(0, 1, 0), (0, 1, 4)]),
        ("Tri108", 3, 3, 4, [(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)], [(0, 2, 1), (2, 1, 3)], [(2, 0, 0), (2, 1, 2)]),
    ]

    all_codes = []
    for cn, ell, mp, ap, bp in bb_specs:
        Hx, Hz, _, _, Sx, Sz = trA.build_bb_code(ell, mp, ap, bp)
        all_codes.append((cn, Hx, Hz, Sx, Sz))
    for cn, ell, mp, np_, pa, pb, pc in tri_specs:
        Hx, Hz, _, _, Sx, Sz = trA.build_tricycle_code(ell, mp, np_, pa, pb, pc)
        all_codes.append((cn, Hx, Hz, Sx, Sz))

    for cn, Hx, Hz, Sx, Sz in all_codes:
        lz = trA.greedy_edge_coloring(Hz)
        lx = trA.greedy_edge_coloring(Hx)
        su = trA.simulate_yuan_circuit(rng, Hx, Hz, Hx.astype(float), Hz.astype(float), lz, lx, sig, T, n_sh)
        ss = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx, Sz, lz, lx, sig, T, n_sh)
        kx_u = float(np.std(su["y_X_raw"]) / sig)
        kx_s = float(np.std(ss["y_X_raw"]) / sig)
        kz_u = float(np.std(su["y_Z_raw"]) / sig)
        kz_s = float(np.std(ss["y_Z_raw"]) / sig)
        out["codes"][cn] = {
            "kappa_q_unmod": float(np.std(su["rem_q"][1:]) / sig),
            "kappa_p_unmod": float(np.std(su["rem_p"][1:]) / sig),
            "kappa_Z_unmod": kz_u,
            "kappa_X_unmod": kx_u,
            "kappa_q_symp": float(np.std(ss["rem_q"][1:]) / sig),
            "kappa_p_symp": float(np.std(ss["rem_p"][1:]) / sig),
            "kappa_Z_symp": kz_s,
            "kappa_X_symp": kx_s,
            "x_check_variance_reduction_ratio": float((kx_u / kx_s) ** 2),
        }

    out_path = os.path.join(os.path.dirname(HERE), "results", "results_kappa_audit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
