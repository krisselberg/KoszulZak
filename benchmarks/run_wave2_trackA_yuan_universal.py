#!/usr/bin/env python3
"""
Wave-2 Track 2A: Universal Full Circuit-Level Proof Suite (100% Blind Modular Decoding + 100% Exact Syndrome Verification).

Part 2A-1: Exact Yuan et al. (arXiv:2609.35282v1) BB Sequence (BB18, BB72, BB144; T=6 Cycles)
           ALL 7 ARMS incl. IBM canonical Relay-BP-5 (stop_nconv=5) AND Gaussian/Mahalanobis Linear MMSE!
Part 2A-2: Exact Yuan et al. (arXiv:2609.35282v1) 3D Tricycle Sequence ([[48,6,(8,4)]], [[84,6,(12,5)]], [[108,6,(12,6)]]; T=6)
           with Chain-Complex Integer-Symplectic Lift S_Z = [C,0,-A; 0,C,-B; B,-A,0] (S_X S_Z^T = 0 over Z!)
Part 2A-3: Unified Realistic Noisy Finite-Energy Steane GKP-EC + Pure Photon Loss + Full (q,p) SUM Back-Action
           + T=d Scaling on BB72 (T=6) & BB144 (T=12), comparing APL, IndSoft, GaussianLinear, SpatialOnly,
           TemporalOnly, and Unified_Spacetime_ZakKalman (BOTH Spatial + Temporal ancilla cancellation!).
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy import sparse
from scipy.special import erfc, logsumexp
from ldpc.bposd_decoder import BpOsdDecoder
import relay_bp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zk_cpp

SQRT_PI = math.sqrt(math.pi)


def gf2_nullspace(M):
    rows, cols = M.shape
    Ar = M.copy().astype(np.uint8)
    pivs = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if Ar[i, c]:
                piv = i; break
        if piv is None:
            continue
        if piv != r:
            Ar[[r, piv]] = Ar[[piv, r]]
        for i in range(rows):
            if i != r and Ar[i, c]:
                Ar[i] ^= Ar[r]
        pivs.append(c); r += 1
    free = [c for c in range(cols) if c not in pivs]
    basis = []
    for f in free:
        v = np.zeros(cols, dtype=np.uint8)
        v[f] = 1
        for idx, p in enumerate(pivs):
            v[p] = Ar[idx, f]
        basis.append(v)
    return np.array(basis, dtype=np.uint8)


def gf2_rank(M):
    Ar = M.copy().astype(np.uint8)
    rows, cols = Ar.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if Ar[i, c]:
                piv = i; break
        if piv is None:
            continue
        if piv != r:
            Ar[[r, piv]] = Ar[[piv, r]]
        for i in range(r + 1, rows):
            if Ar[i, c]:
                Ar[i] ^= Ar[r]
        r += 1
    return r


def extract_logicals(H_comm, H_stab):
    ker = gf2_nullspace(H_comm)
    cur = H_stab.copy()
    rk = gf2_rank(cur)
    logs = []
    for v in ker:
        cand = np.vstack([cur, v[None, :]])
        rk2 = gf2_rank(cand)
        if rk2 > rk:
            logs.append(v); cur = cand; rk = rk2
    return np.array(logs, dtype=np.uint8)


def build_bb_code(ell: int, m: int, a_pows, b_pows):
    lm = ell * m
    def sm(dx, dy):
        M = np.zeros((lm, lm), dtype=np.uint8)
        for x in range(ell):
            for y in range(m):
                M[x * m + y, ((x + dx) % ell) * m + ((y + dy) % m)] = 1
        return M
    A = (sm(a_pows[0], 0) + sm(0, a_pows[1]) + sm(0, a_pows[2])) % 2
    B = (sm(0, b_pows[0]) + sm(b_pows[1], 0) + sm(b_pows[2], 0)) % 2
    Hx = np.hstack([A, B]) % 2
    Hz = np.hstack([B.T, A.T]) % 2
    Sx_s = np.hstack([A.astype(np.float64), -B.astype(np.float64)])
    Sz_s = np.hstack([B.T.astype(np.float64), A.T.astype(np.float64)])
    assert np.all((Hx @ Hz.T) % 2 == 0)
    assert np.all(Sx_s @ Sz_s.T == 0), "BB symplectic lift failed!"
    Lz = extract_logicals(Hx, Hz)
    Lx = extract_logicals(Hz, Hx)
    return Hx, Hz, Lx, Lz, Sx_s, Sz_s


def build_tricycle_code(ell: int, m: int, n_p: int, poly_a, poly_b, poly_c):
    """Build exact Yuan Table 6 3D Tricycle code + exact Chain-Complex Integer-Symplectic Lift over Z!"""
    g = ell * m * n_p
    def monom(ix, iy, iz):
        M = np.zeros((g, g), dtype=np.int64)
        for x in range(ell):
            for y in range(m):
                for z in range(n_p):
                    i = (x * m + y) * n_p + z
                    j = (((x + ix) % ell) * m + ((y + iy) % m)) * n_p + ((z + iz) % n_p)
                    M[i, j] += 1
        return M
    A = sum(monom(*p) for p in poly_a) % 2
    B = sum(monom(*p) for p in poly_b) % 2
    C = sum(monom(*p) for p in poly_c) % 2
    Z0 = np.zeros((g, g), dtype=np.int64)

    Hx = np.hstack([A.T, B.T, C.T]).astype(np.uint8)
    Hz = np.vstack([
        np.hstack([C, Z0, A]),
        np.hstack([Z0, C, B]),
        np.hstack([B, A, Z0]),
    ]).astype(np.uint8)
    assert np.all((Hx @ Hz.T) % 2 == 0), "Tricycle CSS failed!"

    # Exact Koszul / Chain-Complex Integer-Symplectic Lift over Z:
    # S_X = [A^T, B^T, C^T]
    # S_Z = [[ C,  0, -A],
    #        [ 0,  C, -B],
    #        [ B, -A,  0]]
    # Check: S_X @ S_Z^T = [A^T C^T - C^T A^T, B^T C^T - C^T B^T, A^T B^T - B^T A^T] == [0, 0, 0] IDENTICALLY OVER Z!!
    Sx_s = np.hstack([A.T, B.T, C.T]).astype(np.float64)
    Sz_s = np.vstack([
        np.hstack([C, Z0, -A]),
        np.hstack([Z0, C, -B]),
        np.hstack([B, -A, Z0]),
    ]).astype(np.float64)
    assert np.all(Sx_s @ Sz_s.T == 0), "Tricycle integer-symplectic lift failed!"

    Lz = extract_logicals(Hx, Hz)
    Lx = extract_logicals(Hz, Hx)
    return Hx, Hz, Lx, Lz, Sx_s, Sz_s


def greedy_edge_coloring(H: np.ndarray):
    m, n = H.shape
    edges = [(int(a), int(j)) for a in range(m) for j in np.flatnonzero(H[a])]
    layers = []
    for (a, j) in edges:
        placed = False
        for lay in layers:
            if all(a != a2 and j != j2 for (a2, j2) in lay):
                lay.append((a, j)); placed = True; break
        if not placed:
            layers.append([(a, j)])
    return layers


def build_spacetime_matrix(H: np.ndarray, T: int):
    m, n = H.shape
    n_rows = (T + 1) * m
    n_data = (T + 1) * n
    n_meas = T * m
    left = sparse.block_diag([sparse.csc_matrix(H)] * (T + 1), format="csc")
    r_idx, c_idx = [], []
    for t in range(T):
        for a in range(m):
            col = t * m + a
            r_idx.append(t * m + a); c_idx.append(col)
            r_idx.append((t + 1) * m + a); c_idx.append(col)
    right = sparse.csc_matrix((np.ones(len(r_idx), dtype=np.uint8), (r_idx, c_idx)), shape=(n_rows, n_meas))
    return sparse.hstack([left, right], format="csc"), n_data, n_meas


def p_hard_gkp(sigma: float) -> float:
    tot = 0.0
    for k in range(-5, 6):
        lo = (2 * k + 0.5) * SQRT_PI / (math.sqrt(2.0) * sigma)
        hi = (2 * k + 1.5) * SQRT_PI / (math.sqrt(2.0) * sigma)
        tot += 0.5 * (erfc(lo) - erfc(hi))
    return float(np.clip(tot, 1e-12, 0.499999))


def p_ana_gkp(z: np.ndarray, sigma: float) -> np.ndarray:
    ms_odd = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]) * SQRT_PI
    ms_all = np.arange(-5, 6, dtype=np.float64) * SQRT_PI
    inv_2s2 = 0.5 / max(sigma * sigma, 1e-12)
    l_odd = logsumexp(-inv_2s2 * ((z[..., None] - ms_odd) ** 2), axis=-1)
    l_all = logsumexp(-inv_2s2 * ((z[..., None] - ms_all) ** 2), axis=-1)
    return np.clip(np.exp(l_odd - l_all), 1e-12, 0.499999)


def simulate_yuan_circuit(rng, Hx, Hz, Sx, Sz, layers_z, layers_x, sigma_gkp: float, T: int, n_shots: int):
    mz, n = Hz.shape
    mx = Hx.shape[0]
    s_data, s_anc, s_gate, s_meas, s_idle = 0.25 * sigma_gkp, 1.0 * sigma_gkp, 0.15 * sigma_gkp, 0.50 * sigma_gkp, 0.05 * sigma_gkp
    idle_z = [np.array([j for j in range(n) if j not in {jj for (_, jj) in lay}], dtype=np.int32) for lay in layers_z]
    idle_x = [np.array([j for j in range(n) if j not in {jj for (_, jj) in lay}], dtype=np.int32) for lay in layers_x]

    qd = np.zeros((n_shots, n), dtype=np.float64)
    pd = np.zeros((n_shots, n), dtype=np.float64)
    EX = np.zeros((n_shots, n), dtype=np.uint8)
    EZ = np.zeros((n_shots, n), dtype=np.uint8)
    rem_q = np.zeros((T + 1, n_shots, n), dtype=np.float64)
    rem_p = np.zeros((T + 1, n_shots, n), dtype=np.float64)
    rem_yZ = np.zeros((T, n_shots, mz), dtype=np.float64)
    rem_yX = np.zeros((T, n_shots, mx), dtype=np.float64)
    y_Z_bin = np.zeros((T, n_shots, mz), dtype=np.uint8)
    y_X_bin = np.zeros((T, n_shots, mx), dtype=np.uint8)
    y_Z_raw = np.zeros((T, n_shots, mz), dtype=np.float64)
    y_X_raw = np.zeros((T, n_shots, mx), dtype=np.float64)

    for t in range(T):
        qd += rng.normal(0.0, s_data, size=(n_shots, n))
        pd += rng.normal(0.0, s_data, size=(n_shots, n))
        kq = np.rint(qd / SQRT_PI).astype(np.int64)
        kp = np.rint(pd / SQRT_PI).astype(np.int64)
        rem_q[t] = qd - kq * SQRT_PI
        rem_p[t] = pd - kp * SQRT_PI
        EX ^= (np.abs(kq) % 2).astype(np.uint8)
        EZ ^= (np.abs(kp) % 2).astype(np.uint8)
        qd.fill(0.0); pd.fill(0.0)

        q_az = rng.normal(0.0, s_anc, size=(n_shots, mz))
        p_az = rng.normal(0.0, s_anc, size=(n_shots, mz))
        for lay, idl in zip(layers_z, idle_z):
            for (a, j) in lay:
                sg = Sz[a, j]
                q_az[:, a] += sg * qd[:, j]
                pd[:, j] -= sg * p_az[:, a]
                qd[:, j] += rng.normal(0.0, s_gate, size=n_shots)
                pd[:, j] += rng.normal(0.0, s_gate, size=n_shots)
                q_az[:, a] += rng.normal(0.0, s_gate, size=n_shots)
                p_az[:, a] += rng.normal(0.0, s_gate, size=n_shots)
            if len(idl) > 0:
                qd[:, idl] += rng.normal(0.0, s_idle, size=(n_shots, len(idl)))
                pd[:, idl] += rng.normal(0.0, s_idle, size=(n_shots, len(idl)))
        q_az += rng.normal(0.0, s_meas, size=(n_shots, mz))
        y_Z_raw[t] = q_az
        k_yz = np.rint(q_az / SQRT_PI).astype(np.int64)
        rem_yZ[t] = q_az - k_yz * SQRT_PI
        y_Z_bin[t] = ((EX @ Hz.T) % 2) ^ (np.abs(k_yz) % 2).astype(np.uint8)

        q_ax = rng.normal(0.0, s_anc, size=(n_shots, mx))
        p_ax = rng.normal(0.0, s_anc, size=(n_shots, mx))
        for lay, idl in zip(layers_x, idle_x):
            for (a, j) in lay:
                sg = Sx[a, j]
                qd[:, j] += sg * q_ax[:, a]
                p_ax[:, a] -= sg * pd[:, j]
                qd[:, j] += rng.normal(0.0, s_gate, size=n_shots)
                pd[:, j] += rng.normal(0.0, s_gate, size=n_shots)
                q_ax[:, a] += rng.normal(0.0, s_gate, size=n_shots)
                p_ax[:, a] += rng.normal(0.0, s_gate, size=n_shots)
            if len(idl) > 0:
                qd[:, idl] += rng.normal(0.0, s_idle, size=(n_shots, len(idl)))
                pd[:, idl] += rng.normal(0.0, s_idle, size=(n_shots, len(idl)))
        p_ax += rng.normal(0.0, s_meas, size=(n_shots, mx))
        y_X_raw[t] = p_ax
        k_yx = np.rint(p_ax / SQRT_PI).astype(np.int64)
        rem_yX[t] = p_ax - k_yx * SQRT_PI
        y_X_bin[t] = ((EZ @ Hx.T) % 2) ^ (np.abs(k_yx) % 2).astype(np.uint8)

    kq = np.rint(qd / SQRT_PI).astype(np.int64)
    kp = np.rint(pd / SQRT_PI).astype(np.int64)
    rem_q[T] = qd - kq * SQRT_PI
    rem_p[T] = pd - kp * SQRT_PI
    EX ^= (np.abs(kq) % 2).astype(np.uint8)
    EZ ^= (np.abs(kp) % 2).astype(np.uint8)
    y_Z_fin = (EX @ Hz.T) % 2
    y_X_fin = (EZ @ Hx.T) % 2
    return {
        "EX": EX, "EZ": EZ, "rem_q": rem_q, "rem_p": rem_p,
        "rem_yZ": rem_yZ, "rem_yX": rem_yX, "y_Z_bin": y_Z_bin, "y_X_bin": y_X_bin,
        "y_Z_fin": y_Z_fin, "y_X_fin": y_X_fin, "y_Z_raw": y_Z_raw, "y_X_raw": y_X_raw,
    }


def blind_decode_bposd(M_H, H_chk, y_bin_in, y_fin_in, p_all, flips_data_list=None, T=6):
    """100% BLIND DECODER: receives ONLY observed syndromes + modular priors (NEVER EX/EZ!). Returns e_hat (n_sh, n_q)."""
    n_sh = y_fin_in.shape[0]
    m_chk, n_q = H_chk.shape
    n_data = (T + 1) * n_q
    if flips_data_list is not None:
        flips_arr = np.stack(flips_data_list, axis=0)
        cum_f = np.cumsum(flips_arr, axis=0) % 2
        y_adj = y_bin_in.copy()
        for t in range(T):
            y_adj[t] ^= ((cum_f[t] @ H_chk.T) % 2)
        y_fin_adj = y_fin_in ^ ((cum_f[T] @ H_chk.T) % 2)
    else:
        cum_f = None
        y_adj = y_bin_in
        y_fin_adj = y_fin_in

    y_all = np.concatenate([y_adj, y_fin_adj[None, :, :]], axis=0)
    D = np.empty_like(y_all); D[0] = y_all[0]; D[1:] = y_all[1:] ^ y_all[:-1]
    D_flat = D.transpose(1, 0, 2).reshape(n_sh, (T + 1) * m_chk)

    dec = BpOsdDecoder(M_H, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    e_out = np.zeros((n_sh, n_q), dtype=np.uint8)
    for s in range(n_sh):
        if np.any(D_flat[s]):
            dec.update_channel_probs(np.clip(p_all[s], 1e-10, 0.4999))
            xh = dec.decode(D_flat[s])
            e_res = (np.sum(xh[:n_data].reshape(T + 1, n_q), axis=0) % 2).astype(np.uint8)
        else:
            e_res = np.zeros(n_q, dtype=np.uint8)
        e_out[s] = (e_res ^ cum_f[T, s]) if cum_f is not None else e_res
    return e_out


def blind_decode_relaybp5(M_H, H_chk, y_bin_in, y_fin_in, p_all, flips_data_list=None, T=6):
    """100% BLIND canonical IBM Relay-BP-5 (stop_nconv=5, num_sets=60) with BP-OSD fallback on non-converged shots."""
    n_sh = y_fin_in.shape[0]
    m_chk, n_q = H_chk.shape
    n_data = (T + 1) * n_q
    if flips_data_list is not None:
        flips_arr = np.stack(flips_data_list, axis=0)
        cum_f = np.cumsum(flips_arr, axis=0) % 2
        y_adj = y_bin_in.copy()
        for t in range(T):
            y_adj[t] ^= ((cum_f[t] @ H_chk.T) % 2)
        y_fin_adj = y_fin_in ^ ((cum_f[T] @ H_chk.T) % 2)
    else:
        cum_f = None
        y_adj = y_bin_in
        y_fin_adj = y_fin_in

    y_all = np.concatenate([y_adj, y_fin_adj[None, :, :]], axis=0)
    D = np.empty_like(y_all); D[0] = y_all[0]; D[1:] = y_all[1:] ^ y_all[:-1]
    D_flat = D.transpose(1, 0, 2).reshape(n_sh, (T + 1) * m_chk).astype(np.uint8)

    M_csr = sparse.csr_matrix(M_H, dtype=np.uint8)
    dec_fb = BpOsdDecoder(M_H, error_rate=0.05, max_iter=50, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    e_out = np.zeros((n_sh, n_q), dtype=np.uint8)
    for s in range(n_sh):
        if np.any(D_flat[s]):
            ps = np.ascontiguousarray(np.clip(p_all[s], 1e-10, 0.4999), dtype=np.float64)
            rdec = relay_bp.RelayDecoderF64(M_csr, error_priors=ps, pre_iter=60, num_sets=60, set_max_iter=40, stop_nconv=5, seed=s)
            res = rdec.decode_detailed(D_flat[s])
            if res.success:
                xh = np.asarray(res.decoding, dtype=np.uint8)
            else:
                dec_fb.update_channel_probs(ps)
                xh = dec_fb.decode(D_flat[s])
            e_res = (np.sum(xh[:n_data].reshape(T + 1, n_q), axis=0) % 2).astype(np.uint8)
        else:
            e_res = np.zeros(n_q, dtype=np.uint8)
        e_out[s] = (e_res ^ cum_f[T, s]) if cum_f is not None else e_res
    return e_out


def verify_and_score(sim, e_hat_X, e_hat_Z, Hz, Hx, Lz, Lx):
    """Strict 100% syndrome-satisfaction audit + exact total (X OR Z) logical failure rate."""
    res_X = sim["EX"] ^ e_hat_X
    res_Z = sim["EZ"] ^ e_hat_Z
    assert np.all((res_X @ Hz.T) % 2 == 0), "Syndrome mismatch on X-branch!"
    assert np.all((res_Z @ Hx.T) % 2 == 0), "Syndrome mismatch on Z-branch!"
    fx = np.any((res_X @ Lz.T) % 2, axis=1)
    fz = np.any((res_Z @ Lx.T) % 2, axis=1)
    return float(np.mean(fx | fz))


def run_correlated_cleaner(sim, Hx, Hz, Sx, Sz, sig, T, method: str, clean_yX: bool, sig_zc: float, sig_xc_base: float,
                           csr_x=None, csr_z=None):
    """Run either 'zak' (C++17 Q=16 periodic Zak-Fourier) or 'gaussian' (Linear MMSE) on 100% modular inputs."""
    n_sh = sim["EX"].shape[0]
    n_q = Hx.shape[1]
    sig_d0 = 0.25 * sig
    # Independent variance per data qubit: data(0.25)^2 + deg_z*gate(0.15)^2 + deg_x*gate(0.15)^2 + idle ~ 0.65*sig
    sig_ind = 0.65 * sig

    pq_list = [p_ana_gkp(sim["rem_q"][0], sig_d0)]
    fq_list = [np.zeros((n_sh, n_q), dtype=np.uint8)]
    pp_list = [p_ana_gkp(sim["rem_p"][0], sig_d0)]
    fp_list = [np.zeros((n_sh, n_q), dtype=np.uint8)]

    yX_bin_cl = sim["y_X_bin"].copy()
    p_yX_slices = []
    Sz_SxT = Sz @ Sx.T  # (mz, mx) cross-talk matrix; 0 identically for symplectic lift!

    for t in range(1, T + 1):
        if method == "zak":
            _, _, pq_t, fq_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim["rem_q"][t], csr_x, 1.0 * sig, sig_ind, n_iters=10, damp=0.45)
            sh_pz, vpz, pp_t, fp_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim["rem_p"][t], csr_z, 1.0 * sig, sig_ind, n_iters=10, damp=0.45)
        else:
            _, _, pq_t, fq_t = zk_cpp.gaussian_linear_mmse_baseline(sim["rem_q"][t], Sx, 1.0 * sig, sig_ind)
            sh_pz, vpz, pp_t, fp_t = zk_cpp.gaussian_linear_mmse_baseline(sim["rem_p"][t], -Sz, 1.0 * sig, sig_ind)
        pq_list.append(pq_t); fq_list.append(fq_t)
        pp_list.append(pp_t); fp_list.append(fp_t)

        if clean_yX:
            # 100% MODULAR cross-talk subtraction from rem_yX[t-1] (ZERO unfolded y_X_raw!)
            leak_est = sh_pz @ Sz_SxT
            diff_yX = sim["rem_yX"][t - 1] - leak_est
            k_yX = np.rint(diff_yX / SQRT_PI).astype(np.int64)
            yX_bin_cl[t - 1] ^= (np.abs(k_yX) % 2).astype(np.uint8)
            r_cl = diff_yX - k_yX * SQRT_PI
            v_cl = (sig_xc_base ** 2) + (vpz @ (Sz_SxT ** 2))
            ms_odd = np.array([-3.0, -1.0, 1.0, 3.0]) * SQRT_PI
            ms_all = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
            inv = 0.5 / np.maximum(v_cl[..., None], 1e-8)
            p_yX_slices.append(np.clip(np.exp(
                logsumexp(-inv * ((r_cl[..., None] - ms_odd) ** 2), axis=-1) -
                logsumexp(-inv * ((r_cl[..., None] - ms_all) ** 2), axis=-1)
            ), 1e-12, 0.499999))
        else:
            p_yX_slices.append(p_ana_gkp(sim["rem_yX"][t - 1], sig_xc_base))

    p_yZ_arr = p_ana_gkp(sim["rem_yZ"], sig_zc).transpose(1, 0, 2).reshape(n_sh, T * Hz.shape[0])
    p_yX_arr = np.stack(p_yX_slices, axis=0).transpose(1, 0, 2).reshape(n_sh, T * Hx.shape[0])
    p_q_all = np.concatenate([np.stack(pq_list, axis=0).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q), p_yZ_arr], axis=1)
    p_p_all = np.concatenate([np.stack(pp_list, axis=0).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q), p_yX_arr], axis=1)
    return p_q_all, fq_list, p_p_all, fp_list, yX_bin_cl


def build_relabel_spacetime_matrix(H: np.ndarray, T: int):
    """Spacetime parity-check matrix for deterministic mod-sqrt(pi) relabelled X-check detectors."""
    m, n = H.shape
    Hs = sparse.csc_matrix(H)
    coo = Hs.tocoo()
    rows, cols, off = [], [], 0
    for s in range(T + 1):
        rb = max(s - 1, 0)
        rows.extend((rb * m + coo.row).tolist())
        cols.extend((off + coo.col).tolist())
        off += n
    for t in range(T):
        for a in range(m):
            rows.extend([t * m + a, (t + 1) * m + a])
            cols.extend([off + a, off + a])
        off += m
    return sparse.csc_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=((T + 1) * m, off))


def decode_relabel_x_branch(Hx, sim_u, T: int, sig: float, kd_p: float, k_x_relabel: float, use_relay: bool = False):
    """
    First-class Unsigned_Relabel_Analog (and Relay-BP-5 variant) baseline on the UNSIGNED circuit:
    z_t = rem_yX[t] + rem_p[t+1] @ Hx^T (mod sqrt(pi)), XOR fold parity into y_X_bin, rebuild detectors,
    and decode with the identical analog outer decoder (zero circuit change, zero inference).
    """
    Hxf = Hx.astype(float)
    nsh = sim_u["EZ"].shape[0]
    z = np.stack([sim_u["rem_yX"][t] + sim_u["rem_p"][t + 1] @ Hxf.T for t in range(T)])
    k = np.rint(z / SQRT_PI).astype(np.int64)
    zc = z - k * SQRT_PI
    y_rel = sim_u["y_X_bin"] ^ (np.abs(k) % 2).astype(np.uint8)
    f = lambda a: a.transpose(1, 0, 2).reshape(nsh, -1)
    p_all = np.concatenate([
        p_ana_gkp(sim_u["rem_p"][0], 0.25 * sig),
        f(p_ana_gkp(sim_u["rem_p"][1:], kd_p * sig)),
        f(p_ana_gkp(zc, k_x_relabel * sig)),
    ], axis=1)
    M_rel = build_relabel_spacetime_matrix(Hx, T)
    if use_relay:
        return blind_decode_relaybp5(M_rel, Hx, y_rel, sim_u["y_X_fin"], p_all, flips_data_list=None, T=T)
    return blind_decode_bposd(M_rel, Hx, y_rel, sim_u["y_X_fin"], p_all, flips_data_list=None, T=T)


def estimate_crossing(sigmas, ler_c1, ler_c2):
    import v2_metrics as vm
    res = vm.unified_crossing(sigmas, ler_c1, ler_c2, ler_floor=vm.LER_FLOOR, to_db=True)
    if res is None:
        return {"sigma_th": None, "squeezing_dB": None}
    return {"sigma_th": res["sigma_th"], "squeezing_dB": res["squeezing_dB"]}


def run_part_2a1_bb(rng):
    print("\n=== PART 2A-1: Exact Yuan BB18/72/144 (T=6) — 7 Arms incl. Relay-BP-5 & Gaussian Linear MMSE ===", flush=True)
    T = 6
    codes = [
        ("BB18", 3, 3, (1, 0, 2), (1, 0, 2), 800),
        ("BB72", 6, 6, (3, 1, 2), (3, 1, 2), 600),
        ("BB144", 12, 6, (3, 1, 2), (3, 1, 2), 500),
    ]
    sigmas = [0.18, 0.20, 0.22, 0.25, 0.28, 0.31, 0.34]
    arms = [
        "Yao_Hard_BPOSD", "Yao_Analog_BPOSD", "Yao_Analog_RelayBP5",
        "Unsigned_Relabel_Analog", "Unsigned_Relabel_RelayBP5",
        "GaussianLinear_Unmodified_BPOSD", "PureZak_Unmodified_BPOSD",
        "SympSign_Analog_BPOSD", "SympSign_ZakAncilla_BPOSD", "SympSign_ZakAncilla_RelayBP5",
    ]
    built = {}
    for cn, ell, mp, ap, bp, nsh in codes:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = build_bb_code(ell, mp, ap, bp)
        lz, lx = greedy_edge_coloring(Hz), greedy_edge_coloring(Hx)
        Mz, _, _ = build_spacetime_matrix(Hz, T)
        Mx, _, _ = build_spacetime_matrix(Hx, T)
        built[cn] = (Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx,
                     zk_cpp.DualGraphCSR(Hx.astype(float)), zk_cpp.DualGraphCSR(-Hz.astype(float)),
                     zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s), nsh)

    ler = {a: {c[0]: [] for c in codes} for a in arms}
    for sig in sigmas:
        s_db = -10.0 * math.log10(2.0 * sig * sig)
        print(f"\n  [BB] sigma={sig:.3f} ({s_db:.2f} dB)", flush=True)
        for cn, *_ in codes:
            Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx, csrx_u, csrz_u, csrx_s, csrz_s, nsh = built[cn]
            m_chk, n_q = Hz.shape
            sim_u = simulate_yuan_circuit(rng, Hx, Hz, Hx.astype(float), Hz.astype(float), lz, lx, sig, T, nsh)
            sig_d0, sig_d1, sig_zc, sig_xc = 0.25 * sig, 1.848 * sig, 1.273 * sig, 6.679 * sig

            # 1. Hard BP-OSD
            ph_q = np.concatenate([np.full((nsh, n_q), p_hard_gkp(sig_d0)), np.full((nsh, T * n_q), p_hard_gkp(sig_d1)), np.full((nsh, T * m_chk), p_hard_gkp(sig_zc))], axis=1)
            ph_p = np.concatenate([np.full((nsh, n_q), p_hard_gkp(sig_d0)), np.full((nsh, T * n_q), p_hard_gkp(sig_d1)), np.full((nsh, T * m_chk), p_hard_gkp(sig_xc))], axis=1)
            ler["Yao_Hard_BPOSD"][cn].append(verify_and_score(sim_u, blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], ph_q, T=T), blind_decode_bposd(Mx, Hx, sim_u["y_X_bin"], sim_u["y_X_fin"], ph_p, T=T), Hz, Hx, Lz, Lx))

            # 2 & 3. Yao Analog BP-OSD & Relay-BP-5 + First-Class Unsigned_Relabel_Analog / RelayBP5
            pa_q = np.concatenate([p_ana_gkp(sim_u["rem_q"][0], sig_d0), p_ana_gkp(sim_u["rem_q"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_u["rem_yZ"], sig_zc).transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
            pa_p = np.concatenate([p_ana_gkp(sim_u["rem_p"][0], sig_d0), p_ana_gkp(sim_u["rem_p"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_u["rem_yX"], sig_xc).transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
            eX_ana = blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pa_q, T=T)
            ler["Yao_Analog_BPOSD"][cn].append(verify_and_score(sim_u, eX_ana, blind_decode_bposd(Mx, Hx, sim_u["y_X_bin"], sim_u["y_X_fin"], pa_p, T=T), Hz, Hx, Lz, Lx))
            eX_rel = blind_decode_relaybp5(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pa_q, T=T)
            ler["Yao_Analog_RelayBP5"][cn].append(verify_and_score(sim_u, eX_rel, blind_decode_relaybp5(Mx, Hx, sim_u["y_X_bin"], sim_u["y_X_fin"], pa_p, T=T), Hz, Hx, Lz, Lx))
            ler["Unsigned_Relabel_Analog"][cn].append(verify_and_score(sim_u, eX_ana, decode_relabel_x_branch(Hx, sim_u, T, sig, 1.848, 1.41, use_relay=False), Hz, Hx, Lz, Lx))
            ler["Unsigned_Relabel_RelayBP5"][cn].append(verify_and_score(sim_u, eX_rel, decode_relabel_x_branch(Hx, sim_u, T, sig, 1.848, 1.41, use_relay=True), Hz, Hx, Lz, Lx))

            # 4. Gaussian/Mahalanobis Linear MMSE (strongest non-periodic correlated baseline!)
            pg_q, fg_q, pg_p, fg_p, yX_g = run_correlated_cleaner(sim_u, Hx, Hz, Hx.astype(float), Hz.astype(float), sig, T, "gaussian", True, sig_zc, 1.60 * sig)
            ler["GaussianLinear_Unmodified_BPOSD"][cn].append(verify_and_score(sim_u, blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pg_q, fg_q, T=T), blind_decode_bposd(Mx, Hx, yX_g, sim_u["y_X_fin"], pg_p, fg_p, T=T), Hz, Hx, Lz, Lx))

            # 5. PureZak (C++17 Q=16 periodic Zak-Fourier on UNMODIFIED Yuan +SUM circuit!)
            pz_q, fz_q, pz_p, fz_p, yX_z = run_correlated_cleaner(sim_u, Hx, Hz, Hx.astype(float), Hz.astype(float), sig, T, "zak", True, sig_zc, 1.60 * sig, csrx_u, csrz_u)
            ler["PureZak_Unmodified_BPOSD"][cn].append(verify_and_score(sim_u, blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pz_q, fz_q, T=T), blind_decode_bposd(Mx, Hx, yX_z, sim_u["y_X_fin"], pz_p, fz_p, T=T), Hz, Hx, Lz, Lx))

            # 6, 7, 8. Symplectic Sign-Balanced [A, -B] circuit
            sim_s = simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, sig, T, nsh)
            sig_xc_s = 1.60 * sig
            ps_q = np.concatenate([p_ana_gkp(sim_s["rem_q"][0], sig_d0), p_ana_gkp(sim_s["rem_q"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_s["rem_yZ"], sig_zc).transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
            ps_p = np.concatenate([p_ana_gkp(sim_s["rem_p"][0], sig_d0), p_ana_gkp(sim_s["rem_p"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_s["rem_yX"], sig_xc_s).transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
            ler["SympSign_Analog_BPOSD"][cn].append(verify_and_score(sim_s, blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], ps_q, T=T), blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], ps_p, T=T), Hz, Hx, Lz, Lx))

            pe_q, fe_q, pe_p, fe_p, _ = run_correlated_cleaner(sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "zak", False, sig_zc, sig_xc_s, csrx_s, csrz_s)
            ler["SympSign_ZakAncilla_BPOSD"][cn].append(verify_and_score(sim_s, blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pe_q, fe_q, T=T), blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx))
            ler["SympSign_ZakAncilla_RelayBP5"][cn].append(verify_and_score(sim_s, blind_decode_relaybp5(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pe_q, fe_q, T=T), blind_decode_relaybp5(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx))

            print(f"    {cn:5s}: Hard={ler['Yao_Hard_BPOSD'][cn][-1]:.4f} | AnaBP={ler['Yao_Analog_BPOSD'][cn][-1]:.4f} | "
                  f"Relabel={ler['Unsigned_Relabel_Analog'][cn][-1]:.4f} | "
                  f"AnaRel5={ler['Yao_Analog_RelayBP5'][cn][-1]:.4f} | GaussLin={ler['GaussianLinear_Unmodified_BPOSD'][cn][-1]:.4f} | "
                  f"PureZak={ler['PureZak_Unmodified_BPOSD'][cn][-1]:.4f} | SympAna={ler['SympSign_Analog_BPOSD'][cn][-1]:.4f} | "
                  f"SympZak={ler['SympSign_ZakAncilla_BPOSD'][cn][-1]:.4f} | SympZakRel5={ler['SympSign_ZakAncilla_RelayBP5'][cn][-1]:.4f}", flush=True)

    crossings = {a: {"BB18_vs_BB144": estimate_crossing(sigmas, ler[a]["BB18"], ler[a]["BB144"]),
                     "BB72_vs_BB144": estimate_crossing(sigmas, ler[a]["BB72"], ler[a]["BB144"])} for a in arms}
    print("\n  [BB CROSSINGS]:", json.dumps(crossings, indent=2), flush=True)
    return {"sigmas": sigmas, "ler": ler, "crossings": crossings}


def run_part_2a2_tricycle(rng):
    print("\n=== PART 2A-2: Exact Yuan 3D Tricycle Sequence ([[48,6]], [[84,6]], [[108,6]]; T=6) ===", flush=True)
    T = 6
    # Exact Table 6 Tricycle polynomials from Yuan et al. arXiv:2609.35282v1!
    tri_specs = [
        ("Tri48", 2, 2, 4, [(0,1,0),(0,0,1),(1,0,1),(1,1,2)], [(0,1,2),(0,1,3)], [(0,1,0),(1,1,1)], 500),
        ("Tri84", 2, 2, 7, [(0,1,0),(0,0,1),(1,0,1),(1,1,2)], [(0,0,3),(1,0,4)], [(0,1,0),(0,1,4)], 400),
        ("Tri108", 3, 3, 4, [(1,0,0),(0,0,2),(0,1,1),(2,1,3)], [(0,2,1),(2,1,3)], [(2,0,0),(2,1,2)], 350),
    ]
    sigmas = [0.12, 0.14, 0.16, 0.19, 0.22, 0.25, 0.28]
    arms = ["Yao_Hard", "Yao_Analog", "Unsigned_Relabel_Analog", "Unsigned_Relabel_RelayBP5", "GaussianLinear_Unmodified", "PureZak_Unmodified", "SympSign_Analog", "SympSign_ZakAncilla"]

    built = {}
    for cn, ell, mp, np_, pa, pb, pc, nsh in tri_specs:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = build_tricycle_code(ell, mp, np_, pa, pb, pc)
        lz, lx = greedy_edge_coloring(Hz), greedy_edge_coloring(Hx)
        Mz, _, _ = build_spacetime_matrix(Hz, T)
        Mx, _, _ = build_spacetime_matrix(Hx, T)
        built[cn] = (Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx,
                     zk_cpp.DualGraphCSR(Hx.astype(float)), zk_cpp.DualGraphCSR(-Hz.astype(float)),
                     zk_cpp.DualGraphCSR(Sx_s), zk_cpp.DualGraphCSR(-Sz_s), nsh)
        if cn == "Tri48":
            # Measure kappa audit for Tricycle unmodified vs symplectic!
            su = simulate_yuan_circuit(rng, Hx, Hz, Hx.astype(float), Hz.astype(float), lz, lx, 0.03, T, 80)
            ss = simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, 0.03, T, 80)
            print(f"  Tricycle48 Kappa Audit: Unmod (q={np.std(su['rem_q'][1:])/0.03:.2f}, p={np.std(su['rem_p'][1:])/0.03:.2f}, Z={np.std(su['y_Z_raw'])/0.03:.2f}, X={np.std(su['y_X_raw'])/0.03:.2f}) "
                  f"vs Symp (q={np.std(ss['rem_q'][1:])/0.03:.2f}, p={np.std(ss['rem_p'][1:])/0.03:.2f}, Z={np.std(ss['y_Z_raw'])/0.03:.2f}, X={np.std(ss['y_X_raw'])/0.03:.2f})", flush=True)
            kap_tri_x_symp = float(np.std(ss['y_X_raw']) / 0.03)
            kap_tri_z = float(np.std(ss['y_Z_raw']) / 0.03)

    ler = {a: {c[0]: [] for c in tri_specs} for a in arms}
    for sig in sigmas:
        s_db = -10.0 * math.log10(2.0 * sig * sig)
        print(f"\n  [TRICYCLE] sigma={sig:.3f} ({s_db:.2f} dB)", flush=True)
        for cn, *_ in tri_specs:
            Hx, Hz, Lx, Lz, Sx_s, Sz_s, lz, lx, Mz, Mx, csrx_u, csrz_u, csrx_s, csrz_s, nsh = built[cn]
            mz, n_q = Hz.shape; mx = Hx.shape[0]
            sim_u = simulate_yuan_circuit(rng, Hx, Hz, Hx.astype(float), Hz.astype(float), lz, lx, sig, T, nsh)
            # Yuan Sec III.2.3 uses frozen BB kappas (1.848, 1.273, 6.679) transferred unchanged to Tricycle!
            sig_d0, sig_d1, sig_zc, sig_xc = 0.25 * sig, 1.848 * sig, 1.273 * sig, 6.679 * sig

            ph_q = np.concatenate([np.full((nsh, n_q), p_hard_gkp(sig_d0)), np.full((nsh, T * n_q), p_hard_gkp(sig_d1)), np.full((nsh, T * mz), p_hard_gkp(sig_zc))], axis=1)
            ph_p = np.concatenate([np.full((nsh, n_q), p_hard_gkp(sig_d0)), np.full((nsh, T * n_q), p_hard_gkp(sig_d1)), np.full((nsh, T * mx), p_hard_gkp(sig_xc))], axis=1)
            ler["Yao_Hard"][cn].append(verify_and_score(sim_u, blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], ph_q, T=T), blind_decode_bposd(Mx, Hx, sim_u["y_X_bin"], sim_u["y_X_fin"], ph_p, T=T), Hz, Hx, Lz, Lx))

            pa_q = np.concatenate([p_ana_gkp(sim_u["rem_q"][0], sig_d0), p_ana_gkp(sim_u["rem_q"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_u["rem_yZ"], sig_zc).transpose(1, 0, 2).reshape(nsh, T * mz)], axis=1)
            pa_p = np.concatenate([p_ana_gkp(sim_u["rem_p"][0], sig_d0), p_ana_gkp(sim_u["rem_p"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_u["rem_yX"], sig_xc).transpose(1, 0, 2).reshape(nsh, T * mx)], axis=1)
            eX_ana = blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pa_q, T=T)
            ler["Yao_Analog"][cn].append(verify_and_score(sim_u, eX_ana, blind_decode_bposd(Mx, Hx, sim_u["y_X_bin"], sim_u["y_X_fin"], pa_p, T=T), Hz, Hx, Lz, Lx))
            ler["Unsigned_Relabel_Analog"][cn].append(verify_and_score(sim_u, eX_ana, decode_relabel_x_branch(Hx, sim_u, T, sig, 1.848, 1.41, use_relay=False), Hz, Hx, Lz, Lx))
            eX_rel = blind_decode_relaybp5(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pa_q, T=T)
            ler["Unsigned_Relabel_RelayBP5"][cn].append(verify_and_score(sim_u, eX_rel, decode_relabel_x_branch(Hx, sim_u, T, sig, 1.848, 1.41, use_relay=True), Hz, Hx, Lz, Lx))

            pg_q, fg_q, pg_p, fg_p, yX_g = run_correlated_cleaner(sim_u, Hx, Hz, Hx.astype(float), Hz.astype(float), sig, T, "gaussian", True, kap_tri_z * sig, kap_tri_x_symp * sig)
            ler["GaussianLinear_Unmodified"][cn].append(verify_and_score(sim_u, blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pg_q, fg_q, T=T), blind_decode_bposd(Mx, Hx, yX_g, sim_u["y_X_fin"], pg_p, fg_p, T=T), Hz, Hx, Lz, Lx))

            pz_q, fz_q, pz_p, fz_p, yX_z = run_correlated_cleaner(sim_u, Hx, Hz, Hx.astype(float), Hz.astype(float), sig, T, "zak", True, kap_tri_z * sig, kap_tri_x_symp * sig, csrx_u, csrz_u)
            ler["PureZak_Unmodified"][cn].append(verify_and_score(sim_u, blind_decode_bposd(Mz, Hz, sim_u["y_Z_bin"], sim_u["y_Z_fin"], pz_q, fz_q, T=T), blind_decode_bposd(Mx, Hx, yX_z, sim_u["y_X_fin"], pz_p, fz_p, T=T), Hz, Hx, Lz, Lx))

            sim_s = simulate_yuan_circuit(rng, Hx, Hz, Sx_s, Sz_s, lz, lx, sig, T, nsh)
            ps_q = np.concatenate([p_ana_gkp(sim_s["rem_q"][0], sig_d0), p_ana_gkp(sim_s["rem_q"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_s["rem_yZ"], kap_tri_z * sig).transpose(1, 0, 2).reshape(nsh, T * mz)], axis=1)
            ps_p = np.concatenate([p_ana_gkp(sim_s["rem_p"][0], sig_d0), p_ana_gkp(sim_s["rem_p"][1:], sig_d1).transpose(1, 0, 2).reshape(nsh, T * n_q), p_ana_gkp(sim_s["rem_yX"], kap_tri_x_symp * sig).transpose(1, 0, 2).reshape(nsh, T * mx)], axis=1)
            ler["SympSign_Analog"][cn].append(verify_and_score(sim_s, blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], ps_q, T=T), blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], ps_p, T=T), Hz, Hx, Lz, Lx))

            pe_q, fe_q, pe_p, fe_p, _ = run_correlated_cleaner(sim_s, Hx, Hz, Sx_s, Sz_s, sig, T, "zak", False, kap_tri_z * sig, kap_tri_x_symp * sig, csrx_s, csrz_s)
            ler["SympSign_ZakAncilla"][cn].append(verify_and_score(sim_s, blind_decode_bposd(Mz, Hz, sim_s["y_Z_bin"], sim_s["y_Z_fin"], pe_q, fe_q, T=T), blind_decode_bposd(Mx, Hx, sim_s["y_X_bin"], sim_s["y_X_fin"], pe_p, fe_p, T=T), Hz, Hx, Lz, Lx))

            print(f"    {cn:6s}: Hard={ler['Yao_Hard'][cn][-1]:.4f} | YaoAna={ler['Yao_Analog'][cn][-1]:.4f} | "
                  f"Relabel={ler['Unsigned_Relabel_Analog'][cn][-1]:.4f} | "
                  f"GaussLin={ler['GaussianLinear_Unmodified'][cn][-1]:.4f} | PureZak={ler['PureZak_Unmodified'][cn][-1]:.4f} | "
                  f"SympAna={ler['SympSign_Analog'][cn][-1]:.4f} | SympZak={ler['SympSign_ZakAncilla'][cn][-1]:.4f}", flush=True)

    crossings = {a: {"Tri48_vs_Tri108": estimate_crossing(sigmas, ler[a]["Tri48"], ler[a]["Tri108"]),
                     "Tri84_vs_Tri108": estimate_crossing(sigmas, ler[a]["Tri84"], ler[a]["Tri108"])} for a in arms}
    print("\n  [TRICYCLE CROSSINGS]:", json.dumps(crossings, indent=2), flush=True)
    return {"sigmas": sigmas, "ler": ler, "crossings": crossings}


def run_part_2a3_unified_noisy_steane_bb(rng):
    """
    Part 2A-3: Realistic noisy finite-energy Steane GKP-EC + pure photon loss stress test.
    Replaces Yao's idealized inner GKP-EC with noisy finite-energy Steane GKP-EC + pure photon loss
    + full (q, p) SUM back-action + T=d scaling on BB72 (d=6, T=6) and BB144 (d=12, T=12) at 13 dB (eps=0.05).
    Tests ALL 6 arms (isolating Spatial vs Temporal vs Unified Spacetime):
      1. APL_BPOSD
      2. IndSoft_BPOSD
      3. GaussianLinear_BPOSD
      4. SpatialZak_Only_BPOSD
      5. TemporalKalman_Only_BPOSD
      6. Unified_Spacetime_ZakKalman_BPOSD (BOTH Spatial ZakAncilla + Temporal Kalman-Zak + cleaned stabilizers!)
    """
    print("\n=== PART 2A-3: Unified Noisy Finite-Energy Steane + Pure Photon Loss + Full (q,p) Back-Action on BB72(T=6) & BB144(T=12) @ 13 dB ===", flush=True)
    eps = 0.05  # 13 dB realistic finite-energy GKP
    sigma0_sq = 0.5 * math.tanh(eps)
    even_k = np.arange(-12, 13, 2)
    lw = -eps * (even_k * SQRT_PI) ** 2
    we = np.exp(lw - logsumexp(lw))

    gammas = [0.005, 0.010, 0.015, 0.020, 0.028, 0.036]
    arms = ["APL_BPOSD", "IndSoft_BPOSD", "GaussianLinear_BPOSD", "SpatialZak_Only", "TemporalKalman_Only", "Unified_Spacetime_ZakKalman"]
    specs = [("BB72_T6", 6, 6, (3, 1, 2), (3, 1, 2), 6, 400), ("BB144_T12", 12, 6, (3, 1, 2), (3, 1, 2), 12, 300)]
    ler = {a: {s[0]: [] for s in specs} for a in arms}

    for cname, ell, mp, ap, bp, T, nsh in specs:
        Hx, Hz, Lx, Lz, Sx_s, Sz_s = build_bb_code(ell, mp, ap, bp)
        m_chk, n_q = Hz.shape
        Mz, _, _ = build_spacetime_matrix(Hz, T)
        Mx, _, _ = build_spacetime_matrix(Hx, T)
        csrx_s = zk_cpp.DualGraphCSR(Sx_s)
        csrz_s = zk_cpp.DualGraphCSR(-Sz_s)

        for g in gammas:
            eta = 1.0 - g
            sq_eta = math.sqrt(eta)
            # Passive optics (ZERO active squeezing gates!) with symplectic [A,-B] signs:
            v_a = eta * sigma0_sq + 0.5 * g
            v_d = 0.5 * g
            v_back = v_a

            # Simulate T rounds of full coupled (q,p) passive Steane + pure loss + symplectic Z/X stabilizers!
            kq0 = even_k[rng.choice(len(even_k), size=(nsh, n_q), p=we)]
            kp0 = even_k[rng.choice(len(even_k), size=(nsh, n_q), p=we)]
            qd = kq0 * SQRT_PI + rng.normal(0.0, math.sqrt(sigma0_sq), size=(nsh, n_q))
            pd = kp0 * SQRT_PI + rng.normal(0.0, math.sqrt(sigma0_sq), size=(nsh, n_q))

            ye_q = np.empty((T + 1, nsh, n_q), dtype=np.float64)
            ye_p = np.empty((T + 1, nsh, n_q), dtype=np.float64)
            st_Z = np.empty((T, nsh, m_chk), dtype=np.float64)
            st_X = np.empty((T, nsh, m_chk), dtype=np.float64)

            for t in range(T):
                qd = sq_eta * qd + rng.normal(0.0, math.sqrt(0.5 * g), size=(nsh, n_q))
                pd = sq_eta * pd + rng.normal(0.0, math.sqrt(0.5 * g), size=(nsh, n_q))
                ez_q = rng.normal(0.0, math.sqrt(v_a), size=(nsh, m_chk))
                ez_p = rng.normal(0.0, math.sqrt(v_back), size=(nsh, m_chk))
                st_Z[t] = (qd @ Sz_s.T) + ez_q
                pd = pd - (ez_p @ Sz_s)
                ex_p = rng.normal(0.0, math.sqrt(v_a), size=(nsh, m_chk))
                ex_q = rng.normal(0.0, math.sqrt(v_back), size=(nsh, m_chk))
                st_X[t] = -(pd @ Sx_s.T) + ex_p
                qd = qd + (ex_q @ Sx_s)

                # Steane GKP-EC (passive displacement, ZERO active squeezing!)
                kaq = even_k[rng.choice(len(even_k), size=(nsh, n_q), p=we)]
                kap = even_k[rng.choice(len(even_k), size=(nsh, n_q), p=we)]
                qa = sq_eta * (kaq * SQRT_PI + rng.normal(0.0, math.sqrt(sigma0_sq), size=(nsh, n_q))) + rng.normal(0.0, math.sqrt(0.5 * g), size=(nsh, n_q))
                pa = sq_eta * (kap * SQRT_PI + rng.normal(0.0, math.sqrt(sigma0_sq), size=(nsh, n_q))) + rng.normal(0.0, math.sqrt(0.5 * g), size=(nsh, n_q))
                yq = qd + qa; yp = pd + pa
                ye_q[t] = yq; ye_p[t] = yp
                qd = qd - (yq - np.rint(yq / SQRT_PI) * SQRT_PI)
                pd = pd - (yp - np.rint(yp / SQRT_PI) * SQRT_PI)

            ye_q[T] = sq_eta * qd + rng.normal(0.0, math.sqrt(0.5 * g), size=(nsh, n_q))
            ye_p[T] = sq_eta * pd + rng.normal(0.0, math.sqrt(0.5 * g), size=(nsh, n_q))

            EX = (np.abs(np.rint(ye_q[T] / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
            EZ = (np.abs(np.rint(ye_p[T] / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
            yZ_bin = (np.abs(np.rint(st_Z / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
            yX_bin = (np.abs(np.rint(st_X / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
            yZ_fin = (EX @ Hz.T) % 2
            yX_fin = (EZ @ Hx.T) % 2
            rem_q = ye_q - np.rint(ye_q / SQRT_PI) * SQRT_PI
            rem_p = ye_p - np.rint(ye_p / SQRT_PI) * SQRT_PI
            rem_stZ = st_Z - np.rint(st_Z / SQRT_PI) * SQRT_PI
            rem_stX = st_X - np.rint(st_X / SQRT_PI) * SQRT_PI
            sim_bb = {"EX": EX, "EZ": EZ}

            # Helper to decode one branch under each ablation arm (100% blind modular!)
            def decode_bb_branch(M_H, H_chk, S_own, S_dual, csr_dual, rem_e, rem_st, y_bin, y_fin, mode: str):
                # Marginal variances (each BB qubit touches 3 dual checks!)
                v_sp_marg = 2.0 * v_a + 3.0 * v_back + v_d
                v_tm_marg = 6.0 * (v_a + v_d) + v_a

                if mode == "apl":
                    p_sp = p_hard_gkp(math.sqrt(v_sp_marg))
                    p_tm = p_hard_gkp(math.sqrt(v_tm_marg))
                    p_all = np.concatenate([np.full((nsh, (T + 1) * n_q), p_sp), np.full((nsh, T * m_chk), p_tm)], axis=1)
                    return blind_decode_bposd(M_H, H_chk, y_bin, y_fin, p_all, T=T)

                if mode == "indsoft":
                    p_sp = np.empty((T + 1, nsh, n_q))
                    p_sp[0] = 1e-4
                    for t in range(1, T):
                        p_sp[t] = p_ana_gkp(rem_e[t - 1], math.sqrt(v_sp_marg))
                    p_eTm1 = p_ana_gkp(rem_e[T - 1], math.sqrt(v_sp_marg))
                    p_eT = p_ana_gkp(rem_e[T], math.sqrt(v_a + v_d))
                    p_sp[T] = np.clip(p_eTm1 * (1 - p_eT) + (1 - p_eTm1) * p_eT, 1e-10, 0.4999)
                    p_tm = p_ana_gkp(rem_st, math.sqrt(v_tm_marg))
                    p_all = np.concatenate([p_sp.transpose(1, 0, 2).reshape(nsh, (T + 1) * n_q), p_tm.transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
                    return blind_decode_bposd(M_H, H_chk, y_bin, y_fin, p_all, T=T)

                # Spatial step (for gaussian, spatial_only, unified)
                rem_cl = rem_e.copy()
                sp_flips = np.zeros((T + 1, nsh, n_q), dtype=np.uint8)
                v_res_b = np.zeros((T, nsh, n_q), dtype=np.float64)
                p_sp_spatial = np.zeros((T + 1, nsh, n_q), dtype=np.float64)
                if mode in ("gaussian", "spatial_only", "unified"):
                    for t in range(T):
                        sig_ind_t = math.sqrt(2.0 * v_a + v_d)
                        if mode == "gaussian":
                            sh, vs, pc, fl = zk_cpp.gaussian_linear_mmse_baseline(rem_e[t], S_dual, math.sqrt(v_back), sig_ind_t)
                        else:
                            sh, vs, pc, fl = zk_cpp.zak_dual_ancilla_bp_cpp(rem_e[t], csr_dual, math.sqrt(v_back), sig_ind_t, n_iters=10, damp=0.45)
                        diff = rem_e[t] - (sh @ S_dual)
                        kfl = np.rint(diff / SQRT_PI).astype(np.int64)
                        rem_cl[t] = diff - kfl * SQRT_PI
                        sp_flips[t] = (np.abs(kfl) % 2).astype(np.uint8)
                        v_res_b[t] = vs @ (np.abs(S_dual) > 0).astype(np.float64)
                        p_sp_spatial[t] = pc
                    p_sp_spatial[T] = p_ana_gkp(rem_e[T], math.sqrt(v_a + v_d))

                if mode in ("gaussian", "spatial_only"):
                    # Align step-t flips to space slice t+1 (since Steane t occurs AFTER stabilizer t!)
                    p_edge = np.empty((T + 1, nsh, n_q))
                    p_edge[0] = 1e-4
                    p_edge[1:T] = p_sp_spatial[0:T - 1]
                    p_edge[T] = np.clip(p_sp_spatial[T - 1] * (1 - p_sp_spatial[T]) + (1 - p_sp_spatial[T - 1]) * p_sp_spatial[T], 1e-10, 0.4999)
                    # Build aligned flips_slice (slice 0=0, slice t=sp_flips[t-1] for t=1..T-1, slice T=sp_flips[T-1])
                    fl_slices = [np.zeros((nsh, n_q), dtype=np.uint8)] + [sp_flips[t] for t in range(T)]
                    p_tm = p_ana_gkp(rem_st, math.sqrt(v_tm_marg))
                    p_all = np.concatenate([p_edge.transpose(1, 0, 2).reshape(nsh, (T + 1) * n_q), p_tm.transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
                    return blind_decode_bposd(M_H, H_chk, y_bin, y_fin, p_all, fl_slices, T=T)

                # Temporal Kalman-Zak smoother (for temporal_only & unified!)
                v_extra = (3.0 * v_back) if mode == "temporal_only" else float(np.mean(v_res_b))
                p_odd, e_hat, var_e = zk_cpp.kalman_zak_smoother_cpp(
                    rem_cl, v_a=v_a, v_step0=v_a + v_extra, v_step=v_d + v_extra, v_stepT=v_d, c_corr=sq_eta, K_g=25
                )
                # Clean stabilizer outcomes (100% modular using rem_st!)
                y_bin_cl = y_bin.copy()
                p_tm = np.empty((T, nsh, m_chk), dtype=np.float64)
                p_tm[0] = p_ana_gkp(rem_st[0], math.sqrt(6.0 * v_a + v_a))
                ms_odd = np.array([-3.0, -1.0, 1.0, 3.0]) * SQRT_PI
                ms_all = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
                for t in range(1, T):
                    corr_st = sq_eta * (e_hat[t - 1] @ S_own.T)
                    diff_st = rem_st[t] + corr_st
                    k_st = np.rint(diff_st / SQRT_PI).astype(np.int64)
                    y_bin_cl[t] ^= (np.abs(k_st) % 2).astype(np.uint8)
                    r_st_cl = diff_st - k_st * SQRT_PI
                    v_st_cl = (sq_eta ** 2) * (var_e[t - 1] @ H_chk.T) + 6.0 * v_d + v_a
                    inv = 0.5 / np.maximum(v_st_cl[..., None], 1e-8)
                    p_tm[t] = np.clip(np.exp(
                        logsumexp(-inv * ((r_st_cl[..., None] - ms_odd) ** 2), axis=-1) -
                        logsumexp(-inv * ((r_st_cl[..., None] - ms_all) ** 2), axis=-1)
                    ), 1e-10, 0.4999)

                flips_tot = sp_flips ^ (p_odd > 0.5).astype(np.uint8)
                p_eff = np.where(p_odd > 0.5, 1.0 - p_odd, p_odd)
                # Align step t flips to space slice t+1 (last slice T combines step T-1 and final readout T)
                fl_slices = [np.zeros((nsh, n_q), dtype=np.uint8)] + [flips_tot[t] for t in range(T - 1)] + [flips_tot[T - 1] ^ flips_tot[T]]
                p_edge = np.empty((T + 1, nsh, n_q))
                p_edge[0] = 1e-4
                p_edge[1:T] = p_eff[0:T - 1]
                p_edge[T] = np.clip(p_eff[T - 1] * (1 - p_eff[T]) + (1 - p_eff[T - 1]) * p_eff[T], 1e-10, 0.4999)
                p_all = np.concatenate([p_edge.transpose(1, 0, 2).reshape(nsh, (T + 1) * n_q), p_tm.transpose(1, 0, 2).reshape(nsh, T * m_chk)], axis=1)
                return blind_decode_bposd(M_H, H_chk, y_bin_cl, y_fin, p_all, fl_slices, T=T)

            for arm_name, mode_key in [
                ("APL_BPOSD", "apl"), ("IndSoft_BPOSD", "indsoft"), ("GaussianLinear_BPOSD", "gaussian"),
                ("SpatialZak_Only", "spatial_only"), ("TemporalKalman_Only", "temporal_only"),
                ("Unified_Spacetime_ZakKalman", "unified")
            ]:
                ehX = decode_bb_branch(Mz, Hz, Sz_s, Sx_s, csrx_s, rem_q, rem_stZ, yZ_bin, yZ_fin, mode_key)
                ehZ = decode_bb_branch(Mx, Hx, -Sx_s, -Sz_s, csrz_s, rem_p, rem_stX, yX_bin, yX_fin, mode_key)
                ler[arm_name][cname].append(verify_and_score(sim_bb, ehX, ehZ, Hz, Hx, Lz, Lx))

            print(f"  {cname:9s} γ={g:.3f}: APL={ler['APL_BPOSD'][cname][-1]:.4f} | IndSoft={ler['IndSoft_BPOSD'][cname][-1]:.4f} | "
                  f"GaussLin={ler['GaussianLinear_BPOSD'][cname][-1]:.4f} | SpatOnly={ler['SpatialZak_Only'][cname][-1]:.4f} | "
                  f"TempOnly={ler['TemporalKalman_Only'][cname][-1]:.4f} | UNIFIED={ler['Unified_Spacetime_ZakKalman'][cname][-1]:.4f}", flush=True)

    return {"eps": eps, "gammas": gammas, "ler": ler}


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026120799)
    r_bb = run_part_2a1_bb(rng)
    r_tri = run_part_2a2_tricycle(rng)
    r_uni = run_part_2a3_unified_noisy_steane_bb(rng)
    elapsed = time.time() - t0
    out = {"elapsed_sec": elapsed, "part_2a1_bb": r_bb, "part_2a2_tricycle": r_tri, "part_2a3_unified_steane_bb": r_uni}
    with open(os.path.join(HERE, "results_wave2_trackA.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE WAVE-2 TRACK 2A in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
