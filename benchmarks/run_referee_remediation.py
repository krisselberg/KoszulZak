#!/usr/bin/env python3
"""
Post-audit referee remediation suite (appended as a separate JSON without modifying
any existing primary results in results/):
  1. Tricycle damping & alternating-sign frustration sweep (Tri48/84/108, T=6):
     PureZak_Unmodified (d=0.45, it=10) vs PureZak_Unmodified (d=0.80, it=20)
     vs KoszulZak (d=0.45, it=10).
  2. Matched-circuit Koszul Lift + Gaussian Linear MMSE on BB18/72/144 and Tri48/84/108.
  3. Sequential vs interleaved schedule kappa audit on BB72 (zero gate noise).
  4. Exact C++17 vs pure-NumPy parity audit for both FastFFT16 Zak-BP and PeriodicGaussLUT Kalman-Zak.
  5. Blind circular-CF null distribution (true z-score) and intermediate-coupling sweep (0..100%).
  6. KalmanLUT25 (K_g=25, matching accuracy runs) + dual-branch M4 latency & environment metadata.
"""
import json
import math
import os
import platform
import subprocess
import sys
import time
import numpy as np
import scipy
from scipy.special import logsumexp
import ldpc
import pymatching
import relay_bp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import zk_cpp
import run_wave2_trackA_yuan_universal as trA
import run_wave2_trackB_surface_stress_latency as trB

SQRT_PI = math.sqrt(math.pi)


import v2_metrics as vm


def sig_to_db(sig):
    return vm.sig_to_db(sig)


def find_crossing(sigmas, y1, y2):
    res = vm.unified_crossing(sigmas, y1, y2, ler_floor=vm.LER_FLOOR, to_db=True)
    if res is None:
        return {"sigma_th": None, "squeezing_dB": None}
    return {"sigma_th": res["sigma_th"], "squeezing_dB": res["squeezing_dB"]}


def pure_numpy_zak_bp(rems, S_dual, sigma_sh, sigma_ind, n_iters=10, damp=0.45, Q=16):
    """Independent pure-NumPy Q=16 Zak-Fourier BP (np.fft.rfft/irfft, log-space damping)."""
    n_shots, n_q = rems.shape
    m_dual = S_dual.shape[0]
    half_q = Q // 2
    grid = (np.arange(Q, dtype=np.float64) / Q) * SQRT_PI - 0.5 * SQRT_PI
    ms = np.arange(-2, 3, dtype=np.float64) * SQRT_PI
    ms_odd = np.array([-3.0, -1.0, 1.0, 3.0]) * SQRT_PI
    ms_all = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
    v_sh = max(sigma_sh * sigma_sh, 1e-8)
    v_ind = max(sigma_ind * sigma_ind, 1e-8)

    log_prior = logsumexp(-0.5 * ((grid[:, None] - ms[None, :]) ** 2) / v_sh, axis=-1)
    log_prior -= logsumexp(log_prior)

    dg = grid[(np.arange(Q) + half_q) % Q]
    k_ind = np.sum(np.exp(-0.5 * ((dg[:, None] - ms[None, :]) ** 2) / v_ind), axis=-1)
    k_ind /= np.sum(k_ind)
    K_f = np.fft.rfft(k_ind)

    q_adj = [list(np.flatnonzero(S_dual[:, j])) for j in range(n_q)]
    a_adj = [list(np.flatnonzero(S_dual[a, :])) for a in range(m_dual)]
    angles = (2.0 * math.pi / SQRT_PI) * grid
    cos_g, sin_g = np.cos(angles), np.sin(angles)
    ks_freq = np.arange(Q // 2 + 1, dtype=np.float64)

    s_hat = np.zeros((n_shots, m_dual), dtype=np.float64)
    var_s = np.zeros((n_shots, m_dual), dtype=np.float64)
    p_clean = np.zeros((n_shots, n_q), dtype=np.float64)
    flips = np.zeros((n_shots, n_q), dtype=np.uint8)

    for sh in range(n_shots):
        r = rems[sh]
        msg = {(j, a): np.zeros(Q, dtype=np.float64) for j in range(n_q) for a in q_adj[j]}
        for j in range(n_q):
            if len(q_adj[j]) == 1:
                a0 = q_adj[j][0]
                sg = S_dual[a0, j]
                diff = r[j] - sg * grid
                diff -= np.rint(diff / SQRT_PI) * SQRT_PI
                lnew = logsumexp(-0.5 * ((diff[:, None] - ms[None, :]) ** 2) / v_ind, axis=-1)
                msg[(j, a0)] = lnew - logsumexp(lnew)

        ph_all = np.exp(1j * (2.0 * math.pi / SQRT_PI) * r[:, None] * ks_freq[None, :])

        for _ in range(n_iters):
            bel = np.empty((m_dual, Q), dtype=np.float64)
            for a in range(m_dual):
                ba = log_prior.copy()
                for j in a_adj[a]:
                    ba += msg[(j, a)]
                bel[a] = ba - logsumexp(ba)

            for j in range(n_q):
                nbrs = q_adj[j]
                deg = len(nbrs)
                if deg <= 1:
                    continue
                F_list = []
                for a in nbrs:
                    lcav = bel[a] - msg[(j, a)]
                    p_roll = np.exp(lcav[(np.arange(Q) + half_q) % Q] - logsumexp(lcav))
                    F = np.fft.rfft(p_roll)
                    if S_dual[a, j] < 0:
                        F = np.conj(F)
                    F_list.append(F)

                ph = ph_all[j]
                for idx_dst, a_dst in enumerate(nbrs):
                    prod = K_f.copy()
                    for idx_o in range(deg):
                        if idx_o != idx_dst:
                            prod *= F_list[idx_o]
                    if S_dual[a_dst, j] < 0:
                        G = prod * ph
                    else:
                        G = np.conj(prod) * np.conj(ph)
                    p_out_roll = np.maximum(np.fft.irfft(G, n=Q), 1e-15)
                    lnew = np.log(p_out_roll[(np.arange(Q) + half_q) % Q])
                    lnew -= logsumexp(lnew)
                    msg[(j, a_dst)] = damp * msg[(j, a_dst)] + (1.0 - damp) * lnew

        for a in range(m_dual):
            ba = log_prior.copy()
            for j in a_adj[a]:
                ba += msg[(j, a)]
            pm = np.exp(ba - logsumexp(ba))
            cm = float(np.dot(pm, cos_g))
            sm = float(np.dot(pm, sin_g))
            R = min(max(math.hypot(cm, sm), 1e-6), 1.0 - 1e-9)
            s_hat[sh, a] = math.atan2(sm, cm) * (SQRT_PI / (2.0 * math.pi))
            vv = -2.0 * math.log(R) * (SQRT_PI / (2.0 * math.pi)) ** 2
            var_s[sh, a] = min(max(vv, 1e-5), v_sh)

        for j in range(n_q):
            sh_sum = sum(S_dual[a, j] * s_hat[sh, a] for a in q_adj[j])
            v_eff = v_ind + sum(var_s[sh, a] for a in q_adj[j])
            diff = r[j] - sh_sum
            kf = int(round(diff / SQRT_PI))
            rc = diff - kf * SQRT_PI
            flips[sh, j] = abs(kf) % 2
            l_odd = logsumexp(-0.5 * ((rc - ms_odd) ** 2) / v_eff)
            l_all = logsumexp(-0.5 * ((rc - ms_all) ** 2) / v_eff)
            p_clean[sh, j] = float(np.clip(math.exp(l_odd - l_all), 1e-12, 0.499999))

    return s_hat, var_s, p_clean, flips


def pure_numpy_kalman_zak(rems_all, v_a, v_step0, v_step, v_stepT, c_corr, K_g=21):
    """Exact direct-exp pure-NumPy Forward-Backward Kalman-Zak (no LUT interpolation)."""
    Tp1, N_tot = rems_all.shape[0], int(np.prod(rems_all.shape[1:]))
    T = Tp1 - 1
    rems = rems_all.reshape(Tp1, N_tot)
    lim = 4.2 * math.sqrt(v_a)
    g = np.linspace(-lim, lim, K_g, dtype=np.float64)
    prior = np.exp(-0.5 * (g ** 2) / v_a)
    prior /= np.sum(prior)
    ms_even = np.array([-4.0, -2.0, 0.0, 2.0, 4.0]) * SQRT_PI
    ms_odd = np.array([-3.0, -1.0, 1.0, 3.0]) * SQRT_PI

    def pe(x, var):
        return np.sum(np.exp(-0.5 * ((x[..., None] - ms_even) ** 2) / var), axis=-1)

    def po(x, var):
        return np.sum(np.exp(-0.5 * ((x[..., None] - ms_odd) ** 2) / var), axis=-1)

    p_odd = np.empty((Tp1, N_tot), dtype=np.float64)
    e_hat = np.empty((T, N_tot), dtype=np.float64)
    var_e = np.empty((T, N_tot), dtype=np.float64)
    diff_ij = g[None, :] - c_corr * g[:, None]  # (K_g, K_g): i -> j

    for q in range(N_tot):
        r = rems[:, q]
        # Round 0 emission: pe(r[0]-g, v_step0) + po(r[0]-g, v_step0)
        pe0 = pe(r[0] - g, v_step0)
        po0 = po(r[0] - g, v_step0)
        alpha = np.empty((T, K_g), dtype=np.float64)
        beta = np.empty((T, K_g), dtype=np.float64)
        a0 = prior * (pe0 + po0)
        alpha[0] = a0 / max(np.sum(a0), 1e-300)

        M_e = []
        M_o = []
        for t in range(1, T):
            x = r[t] - diff_ij
            me = pe(x, v_step) * prior[None, :]
            mo = po(x, v_step) * prior[None, :]
            M_e.append(me)
            M_o.append(mo)
            at = alpha[t - 1] @ (me + mo)
            alpha[t] = at / max(np.sum(at), 1e-300)

        peT = pe(r[T] + c_corr * g, v_stepT)
        poT = po(r[T] + c_corr * g, v_stepT)
        b_last = peT + poT
        beta[T - 1] = b_last / max(np.sum(b_last), 1e-300)
        for t in range(T - 2, -1, -1):
            bt = (M_e[t] + M_o[t]) @ beta[t + 1]
            beta[t] = bt / max(np.sum(bt), 1e-300)

        # Round 0 p_odd
        num0 = float(np.sum(prior * po0 * beta[0]))
        den0 = float(np.sum(prior * (pe0 + po0) * beta[0]))
        p_odd[0, q] = np.clip(num0 / max(den0, 1e-300), 1e-12, 1.0 - 1e-12)
        for t in range(1, T):
            num = float(alpha[t - 1] @ M_o[t - 1] @ beta[t])
            den = float(alpha[t - 1] @ (M_e[t - 1] + M_o[t - 1]) @ beta[t])
            p_odd[t, q] = np.clip(num / max(den, 1e-300), 1e-12, 1.0 - 1e-12)
        numT = float(np.sum(alpha[T - 1] * poT))
        denT = float(np.sum(alpha[T - 1] * (peT + poT)))
        p_odd[T, q] = np.clip(numT / max(denT, 1e-300), 1e-12, 1.0 - 1e-12)

        for t in range(T):
            w = alpha[t] * beta[t]
            w /= max(np.sum(w), 1e-300)
            mu = float(np.dot(w, g))
            e_hat[t, q] = mu
            var_e[t, q] = max(1e-8, float(np.dot(w, (g - mu) ** 2)))

    return p_odd.reshape(rems_all.shape), e_hat.reshape((T,) + rems_all.shape[1:]), var_e.reshape((T,) + rems_all.shape[1:])


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261208)
    out = {
        "seed": 20261208,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_brand": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if platform.system() == "Darwin" else platform.processor(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "ldpc": getattr(ldpc, "__version__", "installed"),
            "pymatching": getattr(pymatching, "__version__", "installed"),
            "relay_bp": getattr(relay_bp, "__version__", "installed"),
        },
    }

    # ==========================================================================
    # 1. Exact C++17 vs pure-NumPy parity (FastFFT16 & PeriodicGaussLUT)
    # ==========================================================================
    print("[1/7] Running exact C++17 vs pure-NumPy parity audit...", flush=True)
    Hx72, Hz72, _, _, Sx72, Sz72 = trA.build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))
    csr72 = zk_cpp.DualGraphCSR(Sx72)
    r_par = rng.uniform(-0.48 * SQRT_PI, 0.48 * SQRT_PI, size=(64, 72))
    s_c, v_c, p_c, f_c = zk_cpp.zak_dual_ancilla_bp_cpp(r_par, csr72, 0.25, 0.16, n_iters=10, damp=0.45)
    s_p, v_p, p_p, f_p = pure_numpy_zak_bp(r_par, Sx72, 0.25, 0.16, n_iters=10, damp=0.45)
    r_k = rng.uniform(-0.48 * SQRT_PI, 0.48 * SQRT_PI, size=(8, 32, 18))
    pk_c, ek_c, vk_c = zk_cpp.kalman_zak_smoother_cpp(r_k, 0.03, 0.06, 0.09, 0.06, math.sqrt(0.97), K_g=25)
    pk_p, ek_p, vk_p = pure_numpy_kalman_zak(r_k, 0.03, 0.06, 0.09, 0.06, math.sqrt(0.97), K_g=25)
    out["cpp_numpy_parity"] = {
        "zak_bp_n_shots": 64,
        "zak_bp_n_modes": 72,
        "zak_bp_total_decisions": 64 * 72,
        "zak_bp_max_abs_p_diff": float(np.max(np.abs(p_c - p_p))),
        "zak_bp_max_abs_s_diff": float(np.max(np.abs(s_c - s_p))),
        "zak_bp_flip_mismatches": int(np.sum(f_c != f_p)),
        "kalman_lut25_max_abs_p_diff": float(np.max(np.abs(pk_c - pk_p))),
        "kalman_lut25_max_abs_e_diff": float(np.max(np.abs(ek_c - ek_p))),
    }
    print("  Parity:", json.dumps(out["cpp_numpy_parity"]), flush=True)

    # ==========================================================================
    # 2. Sequential vs Interleaved Schedule Audit on BB72 (zero gate noise)
    # ==========================================================================
    print("[2/7] Running sequential vs interleaved schedule audit on BB72...", flush=True)
    lz72 = trA.greedy_edge_coloring(Hz72)
    lx72 = trA.greedy_edge_coloring(Hx72)
    sig_s = 0.03
    n_sc = 400
    def sim_sched(Sx_m, Sz_m, interleaved):
        mz, nq = Sz_m.shape; mx = Sx_m.shape[0]
        qd = np.zeros((n_sc, nq)); pd = np.zeros((n_sc, nq))
        qz = rng.normal(0.0, sig_s, size=(n_sc, mz)); pz = rng.normal(0.0, sig_s, size=(n_sc, mz))
        qx = rng.normal(0.0, sig_s, size=(n_sc, mx)); px = rng.normal(0.0, sig_s, size=(n_sc, mx))
        if not interleaved:
            for layer in lz72:
                for a, j in layer:
                    sg = Sz_m[a, j]; qz[:, a] += sg * qd[:, j]; pd[:, j] -= sg * pz[:, a]
            for layer in lx72:
                for a, j in layer:
                    sg = Sx_m[a, j]; qd[:, j] += sg * qx[:, a]; px[:, a] -= sg * pd[:, j]
        else:
            L = max(len(lz72), len(lx72))
            for idx in range(L):
                if idx < len(lz72):
                    for a, j in lz72[idx]:
                        sg = Sz_m[a, j]; qz[:, a] += sg * qd[:, j]; pd[:, j] -= sg * pz[:, a]
                if idx < len(lx72):
                    for a, j in lx72[idx]:
                        sg = Sx_m[a, j]; qd[:, j] += sg * qx[:, a]; px[:, a] -= sg * pd[:, j]
        return float(np.std(qz) / sig_s), float(np.std(px) / sig_s)

    u_seq = sim_sched(Hx72.astype(float), Hz72.astype(float), False)
    u_int = sim_sched(Hx72.astype(float), Hz72.astype(float), True)
    k_seq = sim_sched(Sx72, Sz72, False)
    k_int = sim_sched(Sx72, Sz72, True)
    out["schedule_audit_bb72"] = {
        "n_shots": n_sc,
        "unsigned_sequential_kZ_kX": list(u_seq),
        "unsigned_interleaved_kZ_kX": list(u_int),
        "koszul_sequential_kZ_kX": list(k_seq),
        "koszul_interleaved_kZ_kX": list(k_int),
    }
    print("  Schedule:", json.dumps(out["schedule_audit_bb72"]), flush=True)

    # ==========================================================================
    # 3. Matched-Circuit Koszul + Gaussian Linear MMSE on BB & Tricycle
    # ==========================================================================
    print("[3/7] Running matched-circuit Koszul + Gaussian Linear MMSE on BB & Tricycle...", flush=True)
    T = 6
    bb_specs = [
        ("BB18", 3, 3, (1, 0, 2), (1, 0, 2), 400),
        ("BB72", 6, 6, (3, 1, 2), (3, 1, 2), 300),
        ("BB144", 12, 6, (3, 1, 2), (3, 1, 2), 250),
    ]
    bb_sigs = [0.22, 0.25, 0.28, 0.31, 0.34]
    bb_gl = {c[0]: [] for c in bb_specs}
    bb_kz = {c[0]: [] for c in bb_specs}
    for cn, ell, mp, ap, bp, nsh in bb_specs:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = trA.build_bb_code(ell, mp, ap, bp)
        lz, lx = trA.greedy_edge_coloring(Hz), trA.greedy_edge_coloring(Hx)
        Mz, _, _ = trA.build_spacetime_matrix(Hz, T)
        Mx, _, _ = trA.build_spacetime_matrix(Hx, T)
        csrx_s, csrz_s = zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s)
        for sig in bb_sigs:
            sim_s = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, sig, T, nsh)
            pg_q, fg_q, pg_p, fg_p, _ = trA.run_correlated_cleaner(
                sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "gaussian", False, 1.273 * sig, 1.60 * sig
            )
            ler_g = trA.verify_and_score(
                sim_s,
                trA.blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pg_q, fg_q, T=T),
                trA.blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pg_p, fg_p, T=T),
                Hz, Hx, Lz, Lx,
            )
            pz_q, fz_q, pz_p, fz_p, _ = trA.run_correlated_cleaner(
                sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "zak", False, 1.273 * sig, 1.60 * sig, csrx_s, csrz_s
            )
            ler_z = trA.verify_and_score(
                sim_s,
                trA.blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pz_q, fz_q, T=T),
                trA.blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pz_p, fz_p, T=T),
                Hz, Hx, Lz, Lx,
            )
            bb_gl[cn].append(ler_g)
            bb_kz[cn].append(ler_z)

    tri_specs = [
        ("Tri48", 2, 2, 4, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 1, 2), (0, 1, 3)], [(0, 1, 0), (1, 1, 1)], 300),
        ("Tri84", 2, 2, 7, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 0, 3), (1, 0, 4)], [(0, 1, 0), (0, 1, 4)], 250),
        ("Tri108", 3, 3, 4, [(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)], [(0, 2, 1), (2, 1, 3)], [(2, 0, 0), (2, 1, 2)], 200),
    ]
    tri_sigs = [0.12, 0.14, 0.16, 0.19, 0.22, 0.25, 0.27]
    tri_gl = {c[0]: [] for c in tri_specs}
    tri_pz45 = {c[0]: [] for c in tri_specs}
    tri_pz80 = {c[0]: [] for c in tri_specs}
    tri_kz = {c[0]: [] for c in tri_specs}

    print("[4/7] Running Tricycle damping/sign-frustration & matched Koszul+GaussLin sweep...", flush=True)
    for cn, ell, mp, np_, pa, pb, pc, nsh in tri_specs:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = trA.build_tricycle_code(ell, mp, np_, pa, pb, pc)
        lz, lx = trA.greedy_edge_coloring(Hz), trA.greedy_edge_coloring(Hx)
        Mz, _, _ = trA.build_spacetime_matrix(Hz, T)
        Mx, _, _ = trA.build_spacetime_matrix(Hx, T)
        csrx_u, csrz_u = zk_cpp.DualGraphCSR(Hx.astype(float)), zk_cpp.DualGraphCSR(-Hz.astype(float))
        csrx_s, csrz_s = zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s)
        kap_z, kap_x_s = 1.285, 1.96

        for sig in tri_sigs:
            # Unsigned circuit: PureZak d=0.45 it=10 vs PureZak d=0.80 it=20
            sim_u = trA.simulate_yuan_circuit(rng, Hx, Hz, Hx.astype(float), Hz.astype(float), lz, lx, sig, T, nsh)
            # d=0.45 it=10
            p45_q, f45_q, p45_p, f45_p, yX45 = trA.run_correlated_cleaner(
                sim_u, Hx, Hz, Hx.astype(float), Hz.astype(float), sig, T, "zak", True, kap_z * sig, kap_x_s * sig, csrx_u, csrz_u
            )
            tri_pz45[cn].append(trA.verify_and_score(
                sim_u,
                trA.blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], p45_q, f45_q, T=T),
                trA.blind_decode_bposd(Mx, Hx, yX45, sim_u["y_X_fin"], p45_p, f45_p, T=T),
                Hz, Hx, Lz, Lx,
            ))
            # d=0.80 it=20 (heavy damping on unmodified unsigned circuit, exact run_correlated_cleaner convention)
            sig_sh = 1.0 * sig
            sig_ind = 0.65 * sig
            sig_d0 = 0.25 * sig
            mz_t, n_q_t = Hz.shape; mx_t = Hx.shape[0]
            Sz_SxT = Hz.astype(float) @ Hx.astype(float).T
            pq_list = [trA.p_ana_gkp(sim_u["rem_q"][0], sig_d0)]
            fq_list = [np.zeros((nsh, n_q_t), dtype=np.uint8)]
            pp_list = [trA.p_ana_gkp(sim_u["rem_p"][0], sig_d0)]
            fp_list = [np.zeros((nsh, n_q_t), dtype=np.uint8)]
            yX80 = sim_u["y_X_bin"].copy()
            p_yX_slices = []
            ms_odd_v = np.array([-3.0, -1.0, 1.0, 3.0]) * SQRT_PI
            ms_all_v = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
            for t_idx in range(1, T + 1):
                _, _, pq_t, fq_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim_u["rem_q"][t_idx], csrx_u, sig_sh, sig_ind, n_iters=20, damp=0.80)
                sh_pz, vpz, pp_t, fp_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim_u["rem_p"][t_idx], csrz_u, sig_sh, sig_ind, n_iters=20, damp=0.80)
                pq_list.append(pq_t); fq_list.append(fq_t)
                pp_list.append(pp_t); fp_list.append(fp_t)
                diff_yX = sim_u["rem_yX"][t_idx - 1] - (sh_pz @ Sz_SxT)
                k_yX = np.rint(diff_yX / SQRT_PI).astype(np.int64)
                yX80[t_idx - 1] ^= (np.abs(k_yX) % 2).astype(np.uint8)
                r_cl = diff_yX - k_yX * SQRT_PI
                v_cl = (kap_x_s * sig) ** 2 + (vpz @ (Sz_SxT ** 2))
                inv2v = 0.5 / np.maximum(v_cl[..., None], 1e-8)
                lo = logsumexp(-inv2v * ((r_cl[..., None] - ms_odd_v) ** 2), axis=-1)
                la = logsumexp(-inv2v * ((r_cl[..., None] - ms_all_v) ** 2), axis=-1)
                p_yX_slices.append(np.clip(np.exp(lo - la), 1e-12, 0.499999))
            p_yZ_arr = trA.p_ana_gkp(sim_u["rem_yZ"], kap_z * sig).transpose(1, 0, 2).reshape(nsh, T * mz_t)
            p_yX_arr = np.stack(p_yX_slices, axis=0).transpose(1, 0, 2).reshape(nsh, T * mx_t)
            p80_q = np.concatenate([np.stack(pq_list, axis=0).transpose(1, 0, 2).reshape(nsh, (T + 1) * n_q_t), p_yZ_arr], axis=1)
            p80_p = np.concatenate([np.stack(pp_list, axis=0).transpose(1, 0, 2).reshape(nsh, (T + 1) * n_q_t), p_yX_arr], axis=1)
            tri_pz80[cn].append(trA.verify_and_score(
                sim_u,
                trA.blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], p80_q, fq_list, T=T),
                trA.blind_decode_bposd(Mx, Hx, yX80, sim_u["y_X_fin"], p80_p, fp_list, T=T),
                Hz, Hx, Lz, Lx,
            ))

            # Koszul-lifted circuit: Koszul+GaussLin vs KoszulZak (d=0.45, it=10)
            sim_s = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, sig, T, nsh)
            pg_q, fg_q, pg_p, fg_p, _ = trA.run_correlated_cleaner(
                sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "gaussian", False, kap_z * sig, kap_x_s * sig
            )
            tri_gl[cn].append(trA.verify_and_score(
                sim_s,
                trA.blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pg_q, fg_q, T=T),
                trA.blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pg_p, fg_p, T=T),
                Hz, Hx, Lz, Lx,
            ))
            pz_q, fz_q, pz_p, fz_p, _ = trA.run_correlated_cleaner(
                sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "zak", False, kap_z * sig, kap_x_s * sig, csrx_s, csrz_s
            )
            tri_kz[cn].append(trA.verify_and_score(
                sim_s,
                trA.blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pz_q, fz_q, T=T),
                trA.blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pz_p, fz_p, T=T),
                Hz, Hx, Lz, Lx,
            ))

    out["matched_koszul_gausslin_bb"] = {
        "sigmas": bb_sigs,
        "n_shots": {"BB18": 400, "BB72": 300, "BB144": 250},
        "ler_koszul_gausslin": bb_gl,
        "ler_koszulzak": bb_kz,
        "crossings_koszul_gausslin": {
            "BB18_vs_BB144": find_crossing(bb_sigs, bb_gl["BB18"], bb_gl["BB144"]),
            "BB72_vs_BB144": find_crossing(bb_sigs, bb_gl["BB72"], bb_gl["BB144"]),
        },
        "crossings_koszulzak": {
            "BB18_vs_BB144": find_crossing(bb_sigs, bb_kz["BB18"], bb_kz["BB144"]),
            "BB72_vs_BB144": find_crossing(bb_sigs, bb_kz["BB72"], bb_kz["BB144"]),
        },
    }
    out["tricycle_damping_and_matched_gl"] = {
        "sigmas": tri_sigs,
        "n_shots": {"Tri48": 300, "Tri84": 250, "Tri108": 200},
        "ler_purezak_d045_it10": tri_pz45,
        "ler_purezak_d080_it20": tri_pz80,
        "ler_koszul_gausslin": tri_gl,
        "ler_koszulzak_d045_it10": tri_kz,
        "crossings": {
            "PureZak_d080_it20_Tri48_vs_Tri108": find_crossing(tri_sigs, tri_pz80["Tri48"], tri_pz80["Tri108"]),
            "Koszul_GaussLin_Tri48_vs_Tri108": find_crossing(tri_sigs, tri_gl["Tri48"], tri_gl["Tri108"]),
            "KoszulZak_Tri48_vs_Tri108": find_crossing(tri_sigs, tri_kz["Tri48"], tri_kz["Tri108"]),
        },
    }
    print("  BB matched GL crossings:", json.dumps(out["matched_koszul_gausslin_bb"]["crossings_koszul_gausslin"]), flush=True)
    print("  Tri crossings:", json.dumps(out["tricycle_damping_and_matched_gl"]["crossings"]), flush=True)

    # ==========================================================================
    # 5. Blind Circular-CF True z-Score (N=400 null reps) & Intermediate Coupling
    # ==========================================================================
    print("[5/7] Running blind circular-CF null z-score & intermediate-coupling sweep...", flush=True)
    w_cf = 2.0 * math.pi / SQRT_PI
    def calc_cf_excess(rems, S_m):
        z = np.exp(1j * w_cf * rems)
        c1_sq = float(np.mean(np.abs(np.mean(z, axis=0)) ** 2))
        pcs = []
        for a in range(S_m.shape[0]):
            js = np.flatnonzero(S_m[a]); sgs = S_m[a, js]
            for u in range(len(js)):
                for v in range(u + 1, len(js)):
                    pcs.append(float(np.real(np.mean(z[:, js[u]] * (np.conj(z[:, js[v]]) if sgs[u] * sgs[v] > 0 else z[:, js[v]])))))
        return float(np.mean(pcs)) - c1_sq

    # Measure empirical null std over 50 independent N=400 batches
    null_vals = []
    for _ in range(50):
        q0 = rng.normal(0.0, 0.36, size=(400, 72))
        r0 = q0 - np.rint(q0 / SQRT_PI) * SQRT_PI
        null_vals.append(calc_cf_excess(r0, Sx72))
    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals, ddof=1))

    # Also measure single-shot std over 200 shots
    ss_vals = []
    q_ss = rng.normal(0.0, 0.36, size=(200, 72))
    r_ss = q_ss - np.rint(q_ss / SQRT_PI) * SQRT_PI
    for s in range(200):
        ss_vals.append(calc_cf_excess(r_ss[s:s + 1], Sx72))
    single_shot_std = float(np.std(ss_vals, ddof=1))

    # Intermediate coupling sweep (fixed total marginal variance 0.36^2, N=300)
    from ldpc.bposd_decoder import BpOsdDecoder
    dec72 = BpOsdDecoder(Hz72, error_rate=0.05, max_iter=50, bp_method="ms", osd_method="osd_cs", osd_order=7)
    Lz72 = trA.extract_logicals(Hx72, Hz72)
    coup_rows = {}
    for frac in [0.0, 0.2, 0.3, 0.5, 1.0]:
        v_tot = 0.36 ** 2
        # Each qubit has 3 incident X-checks -> shared var per check = frac * v_tot / 3
        v_sh_true = frac * v_tot / 3.0
        v_ind_true = (1.0 - frac) * v_tot
        q_a = rng.normal(0.0, math.sqrt(v_sh_true), size=(300, 36)) if v_sh_true > 0 else np.zeros((300, 36))
        q_i = rng.normal(0.0, math.sqrt(v_ind_true), size=(300, 72)) if v_ind_true > 0 else np.zeros((300, 72))
        q_tot = q_i + q_a @ Sx72
        k_t = np.rint(q_tot / SQRT_PI).astype(np.int64)
        rem_c = q_tot - k_t * SQRT_PI
        ex_c = (np.abs(k_t) % 2).astype(np.uint8)
        y_c = (ex_c @ Hz72.T) % 2
        cf_val = calc_cf_excess(rem_c, Sx72)
        # Eval IndSoft vs nominal Zak-BP (sigma_sh=0.25, sigma_ind=0.16)
        p_ind = trA.p_ana_gkp(rem_c, 0.36)
        _, _, p_zak, f_zak = zk_cpp.zak_dual_ancilla_bp_cpp(rem_c, csr72, 0.25, 0.16, n_iters=10, damp=0.45)
        e_ind, e_zak = 0, 0
        for s in range(300):
            if np.any(y_c[s]):
                dec72.update_channel_probs(np.clip(p_ind[s], 1e-10, 0.4999))
                eh = dec72.decode(y_c[s])
            else:
                eh = np.zeros(72, dtype=np.uint8)
            e_ind += int(np.any(((ex_c[s] ^ eh) @ Lz72.T) % 2))
            ys2 = (y_c[s] ^ ((f_zak[s] @ Hz72.T) % 2))
            if np.any(ys2):
                dec72.update_channel_probs(np.clip(p_zak[s], 1e-10, 0.4999))
                eh2 = dec72.decode(ys2) ^ f_zak[s]
            else:
                eh2 = f_zak[s]
            e_zak += int(np.any(((ex_c[s] ^ eh2) @ Lz72.T) % 2))
        coup_rows[f"{int(100*frac)}pct"] = {
            "cf_excess": cf_val,
            "indsoft_ler": e_ind / 300.0,
            "nominal_zak_ler": e_zak / 300.0,
            "binary_gate_002_ler": (e_ind if cf_val < 0.02 else e_zak) / 300.0,
        }

    # True z-score of Track B nominal (+0.086068) vs N=400 null_std
    with open(os.path.join(ROOT, "results", "results_wave2_trackB.json")) as f:
        trB_old = json.load(f)
    nom_cf = trB_old["part_2b2_controls"]["zero_backaction_mismatch_bb72"]["blind_cf_excess_at_nominal_100pct"]
    out["blind_cf_rigorous"] = {
        "n_batch_null": 400,
        "n_reps_null": 50,
        "null_mean": null_mean,
        "null_std_N400": null_std,
        "single_shot_std": single_shot_std,
        "nominal_cf_excess": nom_cf,
        "z_score_N400": float((nom_cf - null_mean) / null_std),
        "intermediate_coupling_sweep_N300": coup_rows,
    }
    print("  CF z-score (N=400):", f"{out['blind_cf_rigorous']['z_score_N400']:.1f} sigma", flush=True)

    # ==========================================================================
    # 6. KalmanLUT25 (K_g=25, matching accuracy runs) M4 Latency (5 x 200)
    # ==========================================================================
    print("[6/7] Benchmarking KalmanLUT25 (K_g=25) on Apple M4...", flush=True)
    k25_lat = {}
    for label, T_k, n_q_k in [
        ("KalmanLUT25_Surface_d5_T5", 5, 25),
        ("KalmanLUT25_Surface_d7_T7", 7, 49),
        ("KalmanLUT25_Surface_d9_T9", 9, 81),
        ("KalmanLUT25_BB144_T12", 12, 144),
    ]:
        r_k25 = rng.uniform(-0.88, 0.88, size=(T_k + 1, 200, n_q_k))
        zk_cpp.kalman_zak_smoother_cpp(r_k25[:, :2, :], 0.03, 0.06, 0.09, 0.06, math.sqrt(0.97), K_g=25)
        p50s, p99s = [], []
        for _ in range(5):
            ts = []
            for s in range(200):
                ta = time.perf_counter()
                zk_cpp.kalman_zak_smoother_cpp(r_k25[:, s:s + 1, :], 0.03, 0.06, 0.09, 0.06, math.sqrt(0.97), K_g=25)
                ts.append((time.perf_counter() - ta) * 1000.0)
            p50s.append(float(np.percentile(ts, 50)))
            p99s.append(float(np.percentile(ts, 99)))
        k25_lat[label] = {
            "T": T_k,
            "n_reps": 5,
            "shots_per_rep": 200,
            "total_b1_p50_ms": float(np.median(p50s)),
            "per_round_p50_ms": float(np.median(p50s)) / T_k,
            "total_b1_p99_ms": float(np.median(p99s)),
            "per_round_p99_ms": float(np.median(p99s)) / T_k,
        }
    out["kalman_lut25_m4_latency"] = k25_lat

    out["elapsed_sec"] = time.time() - t0
    out_path = os.path.join(ROOT, "results", "results_referee_remediation.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[7/7] DONE in {out['elapsed_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
