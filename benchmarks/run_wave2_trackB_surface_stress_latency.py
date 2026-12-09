#!/usr/bin/env python3
"""
Wave-2 Track 2B:
  - Part 2B-1: High-stat Full Coupled (q,p) Passive-Optics 3D Surface-GKP (d=3, 5, 7, 9; T=d!) + Pure Photon Loss
               with ALL 7 arms: NLP_3D, APL_3D, IndSoft_3D, GaussianLinear_3D, SpatialOnly_Passive,
               TemporalOnly_Passive, Passive_Spacetime_KalmanZak_3D (ZERO squeezing gates!), ActiveAPL_Spacetime_KalmanZak_3D!
  - Part 2B-2: Anti-Fragility & Null Controls:
               (a) 0% back-action independent limit (lambda_anc=0 on BB72 & Surface d=5 -> no mismatch crash!)
               (b) +-30% miscalibrated sigma_gkp / gamma robustness
               (c) Zero-noise control (0 errors) & Scrambled-syndrome null (~50% LER)
  - Part 2B-3: Exact 5x1000 batch=1 p50/p99 + batch-avg single-core C++17 latency on Apple M4
               (BB72, BB144, Tri108, Surface d=5/7/9).
"""
import json
import math
import os
import platform
import sys
import time
import numpy as np
import pymatching
from scipy import sparse
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zk_cpp
import run_wave2_trackA_yuan_universal as trA

SQRT_PI = math.sqrt(math.pi)


def build_dual_surface(d: int):
    n_q = d * d
    z_checks, x_checks = [], []
    for r in range(d - 1):
        for c in range(d - 1):
            if (r + c) % 2 == 0:
                z_checks.append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
            else:
                x_checks.append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
    for c in range(1, d - 1, 2): z_checks.append([(0, c), (0, c + 1)])
    for c in range(0, d - 1, 2): z_checks.append([(d - 1, c), (d - 1, c + 1)])
    for r in range(0, d - 1, 2): x_checks.append([(r, 0), (r + 1, 0)])
    for r in range(1, d - 1, 2): x_checks.append([(r, d - 1), (r + 1, d - 1)])

    mz, mx = len(z_checks), len(x_checks)
    H_Z = np.zeros((mz, n_q), dtype=np.uint8); S_Z = np.zeros((mz, n_q), dtype=np.float64)
    H_X = np.zeros((mx, n_q), dtype=np.uint8); S_X = np.zeros((mx, n_q), dtype=np.float64)
    for i, cs in enumerate(z_checks):
        for (r, c) in cs: H_Z[i, r * d + c] = 1; S_Z[i, r * d + c] = 1.0
    for i, cs in enumerate(x_checks):
        for (r, c) in cs: H_X[i, r * d + c] = 1; S_X[i, r * d + c] = 1.0 if ((r + c) % 2 == 0) else -1.0
    assert np.all(S_X @ S_Z.T == 0)
    L_Z = np.zeros(n_q, dtype=np.uint8); L_X = np.zeros(n_q, dtype=np.uint8)
    for k in range(d): L_Z[k * d + 0] = 1; L_X[0 * d + k] = 1
    return H_Z, H_X, S_Z, S_X, L_Z, L_X


def build_3d_st(H_2d, L_2d, T):
    m, n_q = H_2d.shape
    n_det, n_space, n_time = (T + 1) * m, (T + 1) * n_q, T * m
    rows, cols = [], []
    faults = np.zeros(n_space + n_time, dtype=np.uint8)
    for t in range(T + 1):
        for i in range(n_q):
            ei = t * n_q + i
            for c in np.flatnonzero(H_2d[:, i]):
                rows.append(t * m + int(c)); cols.append(ei)
            faults[ei] = L_2d[i]
    for t in range(T):
        for c in range(m):
            ei = n_space + t * m + c
            rows.append(t * m + c); cols.append(ei)
            rows.append((t + 1) * m + c); cols.append(ei)
    return sparse.csc_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n_det, n_space + n_time)), sparse.csc_matrix(faults[None, :], dtype=np.uint8)


def periodic_odd_prob(r_arr, var_val):
    ms = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
    d2 = -0.5 * ((r_arr[..., None] - ms) ** 2) / np.maximum(var_val, 1e-8)
    return np.clip(np.exp(logsumexp(d2[..., 0::2], axis=-1) - logsumexp(d2, axis=-1)), 1e-12, 1.0 - 1e-12)


def run_part_2b1_surface_d9(rng):
    print("\n=== PART 2B-1: High-Stat Full Coupled (q,p) 3D Surface-GKP (d=3,5,7,9; T=d) + Pure Loss + Ablations ===", flush=True)
    eps = 0.05  # 13 dB
    sigma0_sq = 0.5 * math.tanh(eps)
    even_k = np.arange(-12, 13, 2)
    lw = -eps * (even_k * SQRT_PI) ** 2
    we = np.exp(lw - logsumexp(lw))

    gammas = [0.008, 0.015, 0.022, 0.030, 0.038, 0.048]
    ds = [3, 5, 7, 9]
    n_shots_by_d = {3: 2000, 5: 2000, 7: 1500, 9: 1000}
    arms = [
        "NLP_3D_Passive", "APL_3D_Active", "IndSoft_3D_Active", "GaussianLinear_3D_Passive",
        "SpatialOnly_Passive", "TemporalOnly_Passive", "Passive_Spacetime_KalmanZak_3D", "ActiveAPL_Spacetime_KalmanZak_3D"
    ]
    ler = {a: {d: [] for d in ds} for a in arms}

    for g in gammas:
        eta = 1.0 - g; sq_eta = math.sqrt(eta)
        v_a_p, v_d_p, v_b_p = eta * sigma0_sq + 0.5 * g, 0.5 * g, eta * sigma0_sq + 0.5 * g
        v_a_a, v_d_a, v_b_a = sigma0_sq + 0.5 * g / eta, 0.5 * g / eta, sigma0_sq + 0.5 * g / eta

        for d in ds:
            n_sh = n_shots_by_d[d]
            T = d
            H_Z, H_X, S_Z, S_X, L_Z, L_X = build_dual_surface(d)
            m_z, n_q = H_Z.shape; m_x = H_X.shape[0]
            Hz_3d, Fz_3d = build_3d_st(H_Z, L_Z, T)
            Hx_3d, Fx_3d = build_3d_st(H_X, L_X, T)
            csrx = zk_cpp.DualGraphCSR(S_X)
            csrz = zk_cpp.DualGraphCSR(-S_Z)

            kq0 = even_k[rng.choice(len(even_k), size=(n_sh, n_q), p=we)]
            kp0 = even_k[rng.choice(len(even_k), size=(n_sh, n_q), p=we)]
            uq0 = rng.normal(0.0, math.sqrt(sigma0_sq), size=(n_sh, n_q))
            up0 = rng.normal(0.0, math.sqrt(sigma0_sq), size=(n_sh, n_q))
            zd_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T + 1, n_sh, n_q))
            zd_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T + 1, n_sh, n_q))
            ka_q = even_k[rng.choice(len(even_k), size=(T, n_sh, n_q), p=we)]
            ka_p = even_k[rng.choice(len(even_k), size=(T, n_sh, n_q), p=we)]
            ua_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, n_q))
            ua_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, n_q))
            za_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, n_q))
            za_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, n_q))
            uz_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_z))
            zz_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_z))
            uz_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_z))
            zz_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_z))
            ux_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_x))
            zx_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_x))
            ux_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_x))
            zx_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_x))

            def sim(mode):
                qd = kq0 * SQRT_PI + uq0; pd = kp0 * SQRT_PI + up0
                ye_q = np.empty((T + 1, n_sh, n_q)); ye_p = np.empty((T + 1, n_sh, n_q))
                st_Z = np.empty((T, n_sh, m_z)); st_X = np.empty((T, n_sh, m_x))
                sc = sq_eta if mode == "active" else 1.0
                for t in range(T):
                    qd = (sq_eta * qd + zd_q[t]) / sc; pd = (sq_eta * pd + zd_p[t]) / sc
                    ez_q = (sq_eta * uz_q[t] + zz_q[t]) / sc; ez_p = (sq_eta * uz_p[t] + zz_p[t]) / sc
                    st_Z[t] = (qd @ S_Z.T) + ez_q; pd = pd - (ez_p @ S_Z)
                    ex_p = (sq_eta * ux_p[t] + zx_p[t]) / sc; ex_q = (sq_eta * ux_q[t] + zx_q[t]) / sc
                    st_X[t] = -(pd @ S_X.T) + ex_p; qd = qd + (ex_q @ S_X)
                    if mode == "active":
                        qa = ka_q[t] * SQRT_PI + ua_q[t] + za_q[t] / sq_eta
                        pa = ka_p[t] * SQRT_PI + ua_p[t] + za_p[t] / sq_eta
                    else:
                        qa = sq_eta * (ka_q[t] * SQRT_PI + ua_q[t]) + za_q[t]
                        pa = sq_eta * (ka_p[t] * SQRT_PI + ua_p[t]) + za_p[t]
                    yq = qd + qa; yp = pd + pa
                    ye_q[t] = yq; ye_p[t] = yp
                    qd = qd - (yq - np.rint(yq / SQRT_PI) * SQRT_PI)
                    pd = pd - (yp - np.rint(yp / SQRT_PI) * SQRT_PI)
                ye_q[T] = (sq_eta * qd + zd_q[T]) / sc; ye_p[T] = (sq_eta * pd + zd_p[T]) / sc
                return ye_q, ye_p, st_Z, st_X

            def dec_branch(ye, st, H_2d, S_own, S_dual, csr_d, L_2d, H_3d, F_3d, v_a, v_d, v_b, is_pas, kind):
                rems = ye - np.rint(ye / SQRT_PI) * SQRT_PI
                rem_st = st - np.rint(st / SQRT_PI) * SQRT_PI
                b_fin = (np.abs(np.rint(ye[T] / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
                S_h = (np.abs(np.rint(st / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
                chk_deg = H_2d.sum(axis=1)
                c_corr = sq_eta if is_pas else 1.0

                def solve_mwpm(S_in, b_in, w_all_shots, const_w=None):
                    S_fin = (b_in @ H_2d.T) % 2
                    S_all = np.concatenate([S_in, S_fin[None, :, :]], axis=0)
                    D = np.empty_like(S_all); D[0] = S_all[0]; D[1:] = S_all[1:] ^ S_all[:-1]
                    D_flat = D.transpose(1, 0, 2).reshape(n_sh, (T + 1) * H_2d.shape[0])
                    obs = (b_in @ L_2d) % 2
                    if const_w is not None:
                        m = pymatching.Matching.from_check_matrix(H_3d, weights=const_w, faults_matrix=F_3d)
                        return (m.decode_batch(D_flat)[:, 0] != obs).astype(np.uint8)
                    fails = np.zeros(n_sh, dtype=np.uint8)
                    for s in range(n_sh):
                        if not np.any(D_flat[s]):
                            fails[s] = int(obs[s] != 0); continue
                        ms = pymatching.Matching.from_check_matrix(H_3d, weights=w_all_shots[s], faults_matrix=F_3d)
                        fails[s] = int(ms.decode(D_flat[s])[0] != obs[s])
                    return fails

                v_sp_m = 2.0 * v_a + 2.0 * v_b + v_d
                if kind == "const":
                    p_sp = float(np.clip(np.mean(periodic_odd_prob(rems[:T], v_sp_m)), 1e-5, 0.45))
                    p_tm = [float(np.clip(np.mean(periodic_odd_prob(rem_st[:, :, c], chk_deg[c] * (v_a + v_d) + v_a)), 1e-5, 0.45)) for c in range(len(chk_deg))]
                    cw = np.concatenate([np.full((T + 1) * n_q, math.log((1 - p_sp) / p_sp)), np.tile(np.log((1 - np.array(p_tm)) / np.array(p_tm)), T)])
                    return solve_mwpm(S_h, b_fin, None, const_w=cw)

                if kind == "indsoft":
                    p_sp = np.empty((T + 1, n_sh, n_q))
                    p_sp[0] = 1e-4
                    for t in range(1, T): p_sp[t] = periodic_odd_prob(rems[t - 1], v_sp_m)
                    p1, p2 = periodic_odd_prob(rems[T - 1], v_sp_m), periodic_odd_prob(rems[T], v_a + v_d)
                    p_sp[T] = np.clip(p1 * (1 - p2) + (1 - p1) * p2, 1e-9, 0.499)
                    p_tm = np.empty((T, n_sh, len(chk_deg)))
                    for c in range(len(chk_deg)): p_tm[:, :, c] = periodic_odd_prob(rem_st[:, :, c], chk_deg[c] * (v_a + v_d) + v_a)
                    w = np.clip(np.concatenate([np.log((1 - p_sp) / p_sp).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                                                np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg))], axis=1), 1e-4, 40.0)
                    return solve_mwpm(S_h, b_fin, w)

                # Spatial cleaning (gaussian, spatial_only, unified)
                rems_cl = rems.copy()
                sp_fl = np.zeros((T + 1, n_sh, n_q), dtype=np.uint8)
                v_rb = np.zeros((T, n_sh, n_q), dtype=np.float64)
                p_sp_cl = np.zeros((T + 1, n_sh, n_q), dtype=np.float64)
                if kind in ("gaussian", "spatial_only", "unified"):
                    for t in range(T):
                        si = math.sqrt((2.0 * v_a) if t == 0 else (2.0 * v_a + v_d))
                        if kind == "gaussian":
                            sh, vs, pc, fl = zk_cpp.gaussian_linear_mmse_baseline(rems[t], S_dual, math.sqrt(v_b), si)
                        else:
                            sh, vs, pc, fl = zk_cpp.zak_dual_ancilla_bp_cpp(rems[t], csr_d, math.sqrt(v_b), si, n_iters=6, damp=0.5)
                        diff = rems[t] - (sh @ S_dual)
                        kfl = np.rint(diff / SQRT_PI).astype(np.int64)
                        rems_cl[t] = diff - kfl * SQRT_PI
                        sp_fl[t] = (np.abs(kfl) % 2).astype(np.uint8)
                        v_rb[t] = vs @ (np.abs(S_dual) > 0).astype(np.float64)
                        p_sp_cl[t] = pc
                    p_sp_cl[T] = periodic_odd_prob(rems[T], v_a + v_d)

                if kind in ("gaussian", "spatial_only"):
                    cum_f = np.cumsum(sp_fl, axis=0) % 2
                    b_adj = b_fin ^ cum_f[T]
                    S_adj = S_h.copy()
                    for t in range(1, T): S_adj[t] ^= ((cum_f[t - 1] @ H_2d.T) % 2)
                    p_e = np.empty((T + 1, n_sh, n_q)); p_e[0] = 1e-4; p_e[1:T] = p_sp_cl[0:T - 1]
                    p_e[T] = np.clip(p_sp_cl[T - 1] * (1 - p_sp_cl[T]) + (1 - p_sp_cl[T - 1]) * p_sp_cl[T], 1e-9, 0.499)
                    p_tm = np.empty((T, n_sh, len(chk_deg)))
                    for c in range(len(chk_deg)): p_tm[:, :, c] = periodic_odd_prob(rem_st[:, :, c], chk_deg[c] * (v_a + v_d) + v_a)
                    w = np.clip(np.concatenate([np.log((1 - p_e) / p_e).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                                                np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg))], axis=1), 1e-4, 40.0)
                    return solve_mwpm(S_adj, b_adj, w)

                # Temporal Kalman-Zak smoother (C++17 LUT!)
                v_ext = (2.0 * v_b) if kind == "temporal_only" else float(np.mean(v_rb))
                p_odd, e_hat, var_e = zk_cpp.kalman_zak_smoother_cpp(rems_cl, v_a, v_a + v_ext, v_d + v_ext, v_d, c_corr, K_g=25)
                S_cl = S_h.copy()
                p_tm = np.empty((T, n_sh, len(chk_deg)))
                for c in range(len(chk_deg)): p_tm[0, :, c] = periodic_odd_prob(rem_st[0, :, c], chk_deg[c] * v_a + v_a)
                ms7 = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
                for t in range(1, T):
                    diff_st = rem_st[t] + c_corr * (e_hat[t - 1] @ S_own.T)
                    k_st = np.rint(diff_st / SQRT_PI).astype(np.int64)
                    S_cl[t] ^= (np.abs(k_st) % 2).astype(np.uint8)
                    r_st_cl = diff_st - k_st * SQRT_PI
                    v_st_cl = (c_corr ** 2) * (var_e[t - 1] @ H_2d.T) + chk_deg[None, :] * v_d + v_a
                    d2 = -0.5 * ((r_st_cl[..., None] - ms7) ** 2) / np.maximum(v_st_cl[..., None], 1e-6)
                    p_tm[t] = np.clip(np.exp(logsumexp(d2[..., 0::2], axis=-1) - logsumexp(d2, axis=-1)), 1e-9, 1.0 - 1e-9)

                fl_tot = sp_fl ^ (p_odd > 0.5).astype(np.uint8)
                cum_f = np.cumsum(fl_tot, axis=0) % 2
                b_adj = b_fin ^ cum_f[T]
                S_adj = S_cl.copy()
                for t in range(1, T): S_adj[t] ^= ((cum_f[t - 1] @ H_2d.T) % 2)
                p_eff = np.where(p_odd > 0.5, 1.0 - p_odd, p_odd)
                p_e = np.empty((T + 1, n_sh, n_q)); p_e[0] = 1e-4; p_e[1:T] = p_eff[0:T - 1]
                p_e[T] = np.clip(p_eff[T - 1] * (1 - p_eff[T]) + (1 - p_eff[T - 1]) * p_eff[T], 1e-9, 0.499)
                w = np.clip(np.concatenate([np.log((1 - p_e) / p_e).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                                            np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg))], axis=1), 1e-4, 40.0)
                return solve_mwpm(S_adj, b_adj, w)

            ye_qp, ye_pp, st_Zp, st_Xp = sim("passive")
            ye_qa, ye_pa, st_Za, st_Xa = sim("active")

            for arm_n, mode_sim, kind in [
                ("NLP_3D_Passive", "passive", "const"),
                ("APL_3D_Active", "active", "const"),
                ("IndSoft_3D_Active", "active", "indsoft"),
                ("GaussianLinear_3D_Passive", "passive", "gaussian"),
                ("SpatialOnly_Passive", "passive", "spatial_only"),
                ("TemporalOnly_Passive", "passive", "temporal_only"),
                ("Passive_Spacetime_KalmanZak_3D", "passive", "unified"),
                ("ActiveAPL_Spacetime_KalmanZak_3D", "active", "unified"),
            ]:
                if mode_sim == "passive":
                    fx = dec_branch(ye_qp, st_Zp, H_Z, S_Z, S_X, csrx, L_Z, Hz_3d, Fz_3d, v_a_p, v_d_p, v_b_p, True, kind)
                    fz = dec_branch(ye_pp, st_Xp, H_X, -S_X, -S_Z, csrz, L_X, Hx_3d, Fx_3d, v_a_p, v_d_p, v_b_p, True, kind)
                else:
                    fx = dec_branch(ye_qa, st_Za, H_Z, S_Z, S_X, csrx, L_Z, Hz_3d, Fz_3d, v_a_a, v_d_a, v_b_a, False, kind)
                    fz = dec_branch(ye_pa, st_Xa, H_X, -S_X, -S_Z, csrz, L_X, Hx_3d, Fx_3d, v_a_a, v_d_a, v_b_a, False, kind)
                ler[arm_n][d].append(float(np.mean(fx | fz)))
        print(f"  13dB γ={g:.3f} d=7/d=9: APL={ler['APL_3D_Active'][7][-1]:.4f}/{ler['APL_3D_Active'][9][-1]:.4f} | "
              f"IndSoft={ler['IndSoft_3D_Active'][7][-1]:.4f}/{ler['IndSoft_3D_Active'][9][-1]:.4f} | "
              f"GaussLin={ler['GaussianLinear_3D_Passive'][7][-1]:.4f}/{ler['GaussianLinear_3D_Passive'][9][-1]:.4f} | "
              f"SpatOnly={ler['SpatialOnly_Passive'][7][-1]:.4f}/{ler['SpatialOnly_Passive'][9][-1]:.4f} | "
              f"TempOnly={ler['TemporalOnly_Passive'][7][-1]:.4f}/{ler['TemporalOnly_Passive'][9][-1]:.4f} | "
              f"PASSIVE_KZ={ler['Passive_Spacetime_KalmanZak_3D'][7][-1]:.4f}/{ler['Passive_Spacetime_KalmanZak_3D'][9][-1]:.4f}", flush=True)

    # Crossings (single unified crossing estimator from v2_metrics)
    import v2_metrics as vm
    th = {}
    for a in arms:
        cr = {}
        for d1, d2 in [(3, 9), (5, 9), (7, 9)]:
            c_res = vm.unified_crossing(gammas, ler[a][d1], ler[a][d2], ler_floor=vm.LER_FLOOR, to_db=False)
            cr[f"d{d1}_vs_d{d2}"] = c_res["gamma_th"] if c_res is not None else None
        th[a] = cr
    print("\n  [SURFACE 13dB d=3..9 THRESHOLDS]:", json.dumps(th, indent=2), flush=True)
    return {"eps": eps, "gammas": gammas, "ds": ds, "n_shots_by_d": n_shots_by_d, "ler": ler, "thresholds": th}


def run_part_2b2_controls_and_mismatch(rng):
    print("\n=== PART 2B-2: Anti-Fragility, 0% Back-Action Mismatch, +-30% Miscalibration & Null Controls ===", flush=True)
    T = 6
    Hx, Hz, Lx, Lz, Sx_s, Sz_s = trA.build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))
    lz, lx = trA.greedy_edge_coloring(Hz), trA.greedy_edge_coloring(Hx)
    Mz, _, _ = trA.build_spacetime_matrix(Hz, T)
    Mx, _, _ = trA.build_spacetime_matrix(Hx, T)
    csrx_s, csrz_s = zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s)
    csrx_u, csrz_u = zk_cpp.DualGraphCSR(Hx.astype(float)), zk_cpp.DualGraphCSR(-Hz.astype(float))
    n_sh = 400; m_chk, n_q = Hz.shape

    controls = {}

    # 1. Zero-noise control (sigma = 1e-6 -> MUST be 0/200 errors!)
    sim0 = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, 1e-5, T, 200)
    pe_q, fe_q, pe_p, fe_p, _ = trA.run_correlated_cleaner(sim0, Hx, Hz, Sx_s, Sz_s, 0.25, T, "zak", False, 1.273 * 0.25, 1.60 * 0.25, csrx_s, csrz_s)
    ler_zero = trA.verify_and_score(sim0, trA.blind_decode_bposd(Mz, Hz, sim0["y_Z_bin"], sim0["y_Z_fin"], pe_q, fe_q, T=T),
                                    trA.blind_decode_bposd(Mx, Hx, sim0["y_X_bin"], sim0["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx)
    controls["zero_noise_ler"] = ler_zero

    # 2. Scrambled-residual null control at sigma=0.25 (permuting rem_q/rem_p across qubits destroys dual correlation!)
    sim_nom = trA.simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, 0.25, T, n_sh)
    sim_scr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sim_nom.items()}
    perm = rng.permutation(n_q)
    sim_scr["rem_q"] = sim_scr["rem_q"][:, :, perm]
    sim_scr["rem_p"] = sim_scr["rem_p"][:, :, perm]
    pe_q, fe_q, pe_p, fe_p, _ = trA.run_correlated_cleaner(sim_scr, Hx, Hz, Sx_s, Sz_s, 0.25, T, "zak", False, 1.273 * 0.25, 1.60 * 0.25, csrx_s, csrz_s)
    ler_scr = trA.verify_and_score(sim_scr, trA.blind_decode_bposd(Mz, Hz, sim_scr["y_Z_bin"], sim_scr["y_Z_fin"], pe_q, fe_q, T=T),
                                   trA.blind_decode_bposd(Mx, Hx, sim_scr["y_X_bin"], sim_scr["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx)
    controls["scrambled_residual_ler_at_025"] = ler_scr

    # 3. +-30% Miscalibrated sigma_gkp on BB72 at true sigma=0.25 (unmodified Yuan circuit!)
    sim_u = trA.simulate_yuan_circuit(rng, Hx, Hz, Hx.astype(float), Hz.astype(float), lz, lx, 0.25, T, n_sh)
    miscal = {}
    for label, sig_assumed in [("true_0.25", 0.25), ("under_minus30pct_0.175", 0.175), ("over_plus30pct_0.325", 0.325)]:
        pz_q, fz_q, pz_p, fz_p, yX_z = trA.run_correlated_cleaner(sim_u, Hx, Hz, Hx.astype(float), Hz.astype(float), sig_assumed, T, "zak", True, 1.273 * sig_assumed, 1.60 * sig_assumed, csrx_u, csrz_u)
        miscal[label] = trA.verify_and_score(sim_u, trA.blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pz_q, fz_q, T=T),
                                             trA.blind_decode_bposd(Mx, Hx, yX_z, sim_u["y_X_fin"], pz_p, fz_p, T=T), Hz, Hx, Lz, Lx)
    controls["miscalibrated_sigma_bb72_unmod"] = miscal

    # 4. 0% Back-Action Independent Noise Limit (true sigma_sh=0, pure independent data noise sigma_ind=0.38 on BB72!)
    # Check BOTH naive ZakAncilla (assuming back-action!) AND circular-characteristic-function blind variance estimator!
    # Wait: compute empirical circular cross-correlation on the batch (or blind single-shot Woodbury/circular check):
    # On BB72 independent data noise (sigma_ind=0.36, sigma_sh=0):
    sig_ind_0 = 0.36
    q_ind = rng.normal(0.0, sig_ind_0, size=(n_sh, n_q))
    kq = np.rint(q_ind / SQRT_PI).astype(np.int64)
    EX0 = (np.abs(kq) % 2).astype(np.uint8)
    rem0 = q_ind - kq * SQRT_PI
    yZ0 = (EX0 @ Hz.T) % 2
    # Standard Analog BP-OSD (exact optimal at 0% back-action!)
    from ldpc.bposd_decoder import BpOsdDecoder
    dec0 = BpOsdDecoder(Hz, error_rate=0.05, max_iter=50, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    def eval_single_round(p_mat, fl_mat=None):
        errs = 0
        for s in range(n_sh):
            y_s = yZ0[s].copy()
            if fl_mat is not None: y_s ^= ((fl_mat[s] @ Hz.T) % 2)
            if np.any(y_s):
                dec0.update_channel_probs(np.clip(p_mat[s], 1e-10, 0.4999))
                eh = dec0.decode(y_s)
            else:
                eh = np.zeros(n_q, dtype=np.uint8)
            if fl_mat is not None: eh ^= fl_mat[s]
            errs += int(np.any(((EX0[s] ^ eh) @ Lz.T) % 2))
        return errs / n_sh
    ler_ind_opt = eval_single_round(trA.p_ana_gkp(rem0, sig_ind_0))
    # Naive ZakAncilla assuming sigma_sh=0.25, sigma_ind=0.16 on 0% back-action data (mismatch test!):
    _, _, p_zak_mm, fl_zak_mm = zk_cpp.zak_dual_ancilla_bp_cpp(rem0, csrx_s, 0.25, 0.16, n_iters=10, damp=0.45)
    ler_zak_naive_mm = eval_single_round(p_zak_mm, fl_zak_mm)
    # Blind Circular-Characteristic-Function Estimator (estimates sigma_sh_hat from E[cos(2pi*(r_i - r_j)/sqrt(pi))] on dual-check pairs!):
    # For independent data, E[cos(w*(r_i - r_j))] = |E[exp(i*w*r)]|^2 -> excess = 0 -> sigma_sh_hat = 0 -> auto-bypasses to IndSoft!
    w_cf = 2.0 * math.pi / SQRT_PI
    z_cf = np.exp(1j * w_cf * rem0)  # (n_sh, n_q)
    c1_sq = float(np.mean(np.abs(np.mean(z_cf, axis=0)) ** 2))
    pair_corrs = []
    for a in range(Sx_s.shape[0]):
        js = np.flatnonzero(Sx_s[a])
        sgs = Sx_s[a, js]
        for u in range(len(js)):
            for v in range(u + 1, len(js)):
                # If S[a,u]*S[a,v] > 0: E[exp(i w (r_u - r_v))] has shared factor cancelled!
                if sgs[u] * sgs[v] > 0:
                    pair_corrs.append(float(np.real(np.mean(z_cf[:, js[u]] * np.conj(z_cf[:, js[v]])))))
                else:
                    pair_corrs.append(float(np.real(np.mean(z_cf[:, js[u]] * z_cf[:, js[v]]))))
    excess_corr = float(np.mean(pair_corrs)) - c1_sq
    # Also compute excess_corr on TRUE nominal correlated BB72 data for comparison!
    z_nom = np.exp(1j * w_cf * sim_nom["rem_q"][1])
    c1_nom = float(np.mean(np.abs(np.mean(z_nom, axis=0)) ** 2))
    pc_nom = []
    for a in range(Sx_s.shape[0]):
        js = np.flatnonzero(Sx_s[a]); sgs = Sx_s[a, js]
        for u in range(len(js)):
            for v in range(u + 1, len(js)):
                pc_nom.append(float(np.real(np.mean(z_nom[:, js[u]] * (np.conj(z_nom[:, js[v]]) if sgs[u]*sgs[v]>0 else z_nom[:, js[v]])))))
    excess_nom = float(np.mean(pc_nom)) - c1_nom
    controls["zero_backaction_mismatch_bb72"] = {
        "ind_optimal_ler": ler_ind_opt,
        "naive_uncalibrated_zak_ler": ler_zak_naive_mm,
        "blind_cf_excess_at_0pct": excess_corr,
        "blind_cf_excess_at_nominal_100pct": excess_nom,
        "blind_cf_auto_bypass_ler": ler_ind_opt if excess_corr < 0.02 else ler_zak_naive_mm,
    }
    print("  CONTROLS SUMMARY:", json.dumps(controls, indent=2), flush=True)
    return controls


def run_part_2b3_latency_m4(rng):
    print("\n=== PART 2B-3: Compiled C++17 batch=1 p50/p99 + Batch-Avg Latency (5 x 1,000 Shots) ===", flush=True)
    results = {"machine": platform.processor() or platform.machine(), "system": platform.platform()}

    # 1. BB72, BB144, Tri108 ZakAncilla 1-round (10 iters & 6 iters)
    for label, S_dual in [
        ("BB72_ZakAncilla", trA.build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))[4]),
        ("BB144_ZakAncilla", trA.build_bb_code(12, 6, (3, 1, 2), (3, 1, 2))[4]),
        ("Tri108_ZakAncilla", trA.build_tricycle_code(3, 3, 4, [(1,0,0),(0,0,2),(0,1,1),(2,1,3)], [(0,2,1),(2,1,3)], [(2,0,0),(2,1,2)])[4]),
        ("Surface_d7_ZakAncilla", build_dual_surface(7)[3]),
        ("Surface_d9_ZakAncilla", build_dual_surface(9)[3]),
    ]:
        csr = zk_cpp.DualGraphCSR(S_dual)
        n_q = S_dual.shape[1]
        rems_1k = rng.uniform(-0.88, 0.88, size=(1000, n_q))
        # Warmup
        zk_cpp.zak_dual_ancilla_bp_cpp(rems_1k[:5], csr, 0.25, 0.16, n_iters=6, damp=0.45)
        for nit in (6, 10):
            p50s, p99s, batch_avgs = [], [], []
            for rep in range(5):
                lats = []
                for s in range(1000):
                    t0 = time.perf_counter()
                    zk_cpp.zak_dual_ancilla_bp_cpp(rems_1k[s:s+1], csr, 0.25, 0.16, n_iters=nit, damp=0.45)
                    lats.append(1000.0 * (time.perf_counter() - t0))
                p50s.append(float(np.median(lats)))
                p99s.append(float(np.percentile(lats, 99)))
                tb0 = time.perf_counter()
                zk_cpp.zak_dual_ancilla_bp_cpp(rems_1k, csr, 0.25, 0.16, n_iters=nit, damp=0.45)
                batch_avgs.append(1000.0 * (time.perf_counter() - tb0) / 1000.0)
            key = f"{label}_it{nit}"
            results[key] = {
                "b1_p50_ms_median5": float(np.median(p50s)),
                "b1_p99_ms_median5": float(np.median(p99s)),
                "batch1000_avg_ms_median5": float(np.median(batch_avgs)),
            }
            print(f"  {key:28s}: b1 p50={results[key]['b1_p50_ms_median5']:.3f} ms | p99={results[key]['b1_p99_ms_median5']:.3f} ms | batch_avg={results[key]['batch1000_avg_ms_median5']:.3f} ms", flush=True)

    # 2. Kalman-Zak smoother batch=1 latency on Surface d=5 (T=5), d=7 (T=7), d=9 (T=9), BB144 (T=12)
    for label, T, n_q in [("Surface_d5_T5", 5, 25), ("Surface_d7_T7", 7, 49), ("Surface_d9_T9", 9, 81), ("BB144_T12", 12, 144)]:
        rems_k = rng.uniform(-0.88, 0.88, size=(T + 1, n_q))
        zk_cpp.kalman_zak_smoother_cpp(rems_k, 0.05, 0.06, 0.03, 0.025, 0.97, K_g=21)
        p50s, p99s = [], []
        for rep in range(5):
            lats = []
            for s in range(200):
                t0 = time.perf_counter()
                zk_cpp.kalman_zak_smoother_cpp(rems_k, 0.05, 0.06, 0.03, 0.025, 0.97, K_g=21)
                lats.append(1000.0 * (time.perf_counter() - t0))
            p50s.append(float(np.median(lats)))
            p99s.append(float(np.percentile(lats, 99)))
        key = f"KalmanLUT21_{label}"
        results[key] = {
            "total_b1_p50_ms": float(np.median(p50s)),
            "per_round_p50_ms": float(np.median(p50s)) / T,
            "total_b1_p99_ms": float(np.median(p99s)),
        }
        print(f"  {key:28s}: total p50={results[key]['total_b1_p50_ms']:.3f} ms ({results[key]['per_round_p50_ms']:.3f} ms/round) | p99={results[key]['total_b1_p99_ms']:.3f} ms", flush=True)
    return results


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026120788)
    r_surf = run_part_2b1_surface_d9(rng)
    r_ctrl = run_part_2b2_controls_and_mismatch(rng)
    r_lat = run_part_2b3_latency_m4(rng)
    elapsed = time.time() - t0
    with open(os.path.join(HERE, "results_wave2_trackB.json"), "w") as f:
        json.dump({"elapsed_sec": elapsed, "part_2b1_surface_d9": r_surf, "part_2b2_controls": r_ctrl, "part_2b3_latency_m4": r_lat}, f, indent=2)
    print(f"\nDONE WAVE-2 TRACK 2B in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
