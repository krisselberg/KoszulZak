#!/usr/bin/env python3
"""
Modal serverless parallel CPU fan-out suite for KoszulZak v2 Referee Remediation.
Strictly executes frozen plan: benchmarks/plan_v2_referee_remediation.json
NEVER modifies archived results/*.json; writes ONLY results/results_v2_*.json.

Usage:
  modal run benchmarks/modal_v2_sweeps.py --sweep sw2
  modal run benchmarks/modal_v2_sweeps.py --sweep sw3
  modal run benchmarks/modal_v2_sweeps.py --sweep sw4
  modal run benchmarks/modal_v2_sweeps.py --sweep sw1
"""
from __future__ import annotations

import datetime
import json
import math
import os
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PLAN_PATH = os.path.join(HERE, "plan_v2_referee_remediation.json")
RESULTS_DIR = os.path.join(ROOT, "results")

# Modal standard CPU pricing (USD/sec): $0.0000131 / vCPU-sec + $0.00000222 / GiB-sec
MODAL_VCPU_RATE = 0.0000131
MODAL_GIB_RATE = 0.00000222

app = modal.App("koszulzak-v2-remediation")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++")
    .pip_install(
        "numpy==2.2.6",
        "scipy==1.15.2",
        "ldpc==2.4.1",
        "pymatching==2.2.2",
        "relay-bp==0.3.0",
    )
    .add_local_file(os.path.join(HERE, "spacetime_zakkalman_core.cpp"), "/app/spacetime_zakkalman_core.cpp", copy=True)
    .add_local_file(os.path.join(HERE, "zk_cpp.py"), "/app/zk_cpp.py", copy=True)
    .add_local_file(os.path.join(HERE, "run_wave2_trackA_yuan_universal.py"), "/app/run_wave2_trackA_yuan_universal.py", copy=True)
    .add_local_file(os.path.join(HERE, "run_wave2_trackB_surface_stress_latency.py"), "/app/run_wave2_trackB_surface_stress_latency.py", copy=True)
    .run_commands("g++ -O3 -std=c++17 -shared -fPIC /app/spacetime_zakkalman_core.cpp -o /app/libspacetime_zk.so")
)


def _code_builder(code_name: str):
    import run_wave2_trackA_yuan_universal as trA

    BB = {
        "BB18": (3, 3, (1, 0, 2), (1, 0, 2)),
        "BB72": (6, 6, (3, 1, 2), (3, 1, 2)),
        "BB144": (12, 6, (3, 1, 2), (3, 1, 2)),
    }
    TRI = {
        "Tri48": (2, 2, 4, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 1, 2), (0, 1, 3)], [(0, 1, 0), (1, 1, 1)]),
        "Tri84": (2, 2, 7, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 0, 3), (1, 0, 4)], [(0, 1, 0), (0, 1, 4)]),
        "Tri108": (3, 3, 4, [(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)], [(0, 2, 1), (2, 1, 3)], [(2, 0, 0), (2, 1, 2)]),
    }
    if code_name in BB:
        Hx, Hz, Lx, Lz, Sx, Sz = trA.build_bb_code(*BB[code_name])
        family = "bb"
    else:
        Hx, Hz, Lx, Lz, Sx, Sz = trA.build_tricycle_code(*TRI[code_name])
        family = "tricycle"
    lz = trA.greedy_edge_coloring(Hz)
    lx = trA.greedy_edge_coloring(Hx)
    return dict(family=family, Hx=Hx, Hz=Hz, Lx=Lx, Lz=Lz, Sx=Sx, Sz=Sz, lz=lz, lx=lx)


def _relabel_matrix(H, T: int):
    import numpy as np
    from scipy import sparse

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


def _generate_paired_noise(rng, mz: int, mx: int, n: int, layers_z, layers_x, T: int, n_shots: int, ec: float = 0.0):
    """Draw unit-normal physical noise realizations once so unsigned and signed circuits are 100% paired."""
    import numpy as np

    idle_z = [np.array([j for j in range(n) if j not in {jj for (_, jj) in lay}], dtype=np.int32) for lay in layers_z]
    idle_x = [np.array([j for j in range(n) if j not in {jj for (_, jj) in lay}], dtype=np.int32) for lay in layers_x]
    noise = {
        "data_q": rng.standard_normal((T, n_shots, n)),
        "data_p": rng.standard_normal((T, n_shots, n)),
        "ec_q": rng.standard_normal((T, n_shots, n)) if ec > 0.0 else None,
        "ec_p": rng.standard_normal((T, n_shots, n)) if ec > 0.0 else None,
        "anc_qz": rng.standard_normal((T, n_shots, mz)),
        "anc_pz": rng.standard_normal((T, n_shots, mz)),
        "anc_qx": rng.standard_normal((T, n_shots, mx)),
        "anc_px": rng.standard_normal((T, n_shots, mx)),
        "meas_z": rng.standard_normal((T, n_shots, mz)),
        "meas_x": rng.standard_normal((T, n_shots, mx)),
        "gate_z": [[rng.standard_normal((len(lay), 4, n_shots)) for lay in layers_z] for _ in range(T)],
        "idle_z_n": [[rng.standard_normal((2, n_shots, len(idl))) if len(idl) > 0 else None for idl in idle_z] for _ in range(T)],
        "gate_x": [[rng.standard_normal((len(lay), 4, n_shots)) for lay in layers_x] for _ in range(T)],
        "idle_x_n": [[rng.standard_normal((2, n_shots, len(idl))) if len(idl) > 0 else None for idl in idle_x] for _ in range(T)],
        "idle_z_idx": idle_z,
        "idle_x_idx": idle_x,
    }
    return noise


def _run_yao_circuit_from_noise(noise, Hx, Hz, Sx, Sz, layers_z, layers_x, sigma_gkp: float, T: int, n_shots: int, ec: float = 0.0, interleaved: bool = False):
    import numpy as np

    SP = math.sqrt(math.pi)
    mz, n = Hz.shape
    mx = Hx.shape[0]
    s_data, s_anc, s_gate, s_meas, s_idle = 0.25 * sigma_gkp, 1.0 * sigma_gkp, 0.15 * sigma_gkp, 0.50 * sigma_gkp, 0.05 * sigma_gkp
    s_ec = ec * sigma_gkp
    idle_z = noise["idle_z_idx"]
    idle_x = noise["idle_x_idx"]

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
        qd += s_data * noise["data_q"][t]
        pd += s_data * noise["data_p"][t]
        mq = qd + (s_ec * noise["ec_q"][t] if ec > 0.0 else 0.0)
        mp = pd + (s_ec * noise["ec_p"][t] if ec > 0.0 else 0.0)
        kq = np.rint(mq / SP).astype(np.int64)
        kp = np.rint(mp / SP).astype(np.int64)
        rem_q[t] = mq - kq * SP
        rem_p[t] = mp - kp * SP
        EX ^= (np.abs(kq) % 2).astype(np.uint8)
        EZ ^= (np.abs(kp) % 2).astype(np.uint8)
        qd = qd - mq
        pd = pd - mp

        q_az = s_anc * noise["anc_qz"][t].copy()
        p_az = s_anc * noise["anc_pz"][t].copy()
        q_ax = s_anc * noise["anc_qx"][t].copy()
        p_ax = s_anc * noise["anc_px"][t].copy()

        def apply_z_layer(li: int):
            lay = layers_z[li]
            gz = noise["gate_z"][t][li]
            for ei, (a, j) in enumerate(lay):
                sg = Sz[a, j]
                q_az[:, a] += sg * qd[:, j]
                pd[:, j] -= sg * p_az[:, a]
                qd[:, j] += s_gate * gz[ei, 0]
                pd[:, j] += s_gate * gz[ei, 1]
                q_az[:, a] += s_gate * gz[ei, 2]
                p_az[:, a] += s_gate * gz[ei, 3]
            idl = idle_z[li]
            if len(idl) > 0:
                iz = noise["idle_z_n"][t][li]
                qd[:, idl] += s_idle * iz[0]
                pd[:, idl] += s_idle * iz[1]

        def apply_x_layer(li: int):
            lay = layers_x[li]
            gx = noise["gate_x"][t][li]
            for ei, (a, j) in enumerate(lay):
                sg = Sx[a, j]
                qd[:, j] += sg * q_ax[:, a]
                p_ax[:, a] -= sg * pd[:, j]
                qd[:, j] += s_gate * gx[ei, 0]
                pd[:, j] += s_gate * gx[ei, 1]
                q_ax[:, a] += s_gate * gx[ei, 2]
                p_ax[:, a] += s_gate * gx[ei, 3]
            idl = idle_x[li]
            if len(idl) > 0:
                ix = noise["idle_x_n"][t][li]
                qd[:, idl] += s_idle * ix[0]
                pd[:, idl] += s_idle * ix[1]

        if not interleaved:
            for li in range(len(layers_z)):
                apply_z_layer(li)
            q_az += s_meas * noise["meas_z"][t]
            y_Z_raw[t] = q_az
            k_yz = np.rint(q_az / SP).astype(np.int64)
            rem_yZ[t] = q_az - k_yz * SP
            y_Z_bin[t] = ((EX @ Hz.T) % 2) ^ (np.abs(k_yz) % 2).astype(np.uint8)

            for li in range(len(layers_x)):
                apply_x_layer(li)
            p_ax += s_meas * noise["meas_x"][t]
            y_X_raw[t] = p_ax
            k_yx = np.rint(p_ax / SP).astype(np.int64)
            rem_yX[t] = p_ax - k_yx * SP
            y_X_bin[t] = ((EZ @ Hx.T) % 2) ^ (np.abs(k_yx) % 2).astype(np.uint8)
        else:
            n_max = max(len(layers_z), len(layers_x))
            for li in range(n_max):
                if li < len(layers_z):
                    apply_z_layer(li)
                if li < len(layers_x):
                    apply_x_layer(li)
            q_az += s_meas * noise["meas_z"][t]
            y_Z_raw[t] = q_az
            k_yz = np.rint(q_az / SP).astype(np.int64)
            rem_yZ[t] = q_az - k_yz * SP
            y_Z_bin[t] = ((EX @ Hz.T) % 2) ^ (np.abs(k_yz) % 2).astype(np.uint8)

            p_ax += s_meas * noise["meas_x"][t]
            y_X_raw[t] = p_ax
            k_yx = np.rint(p_ax / SP).astype(np.int64)
            rem_yX[t] = p_ax - k_yx * SP
            y_X_bin[t] = ((EZ @ Hx.T) % 2) ^ (np.abs(k_yx) % 2).astype(np.uint8)

    kq = np.rint(qd / SP).astype(np.int64)
    kp = np.rint(pd / SP).astype(np.int64)
    rem_q[T] = qd - kq * SP
    rem_p[T] = pd - kp * SP
    EX ^= (np.abs(kq) % 2).astype(np.uint8)
    EZ ^= (np.abs(kp) % 2).astype(np.uint8)
    return {
        "EX": EX, "EZ": EZ, "rem_q": rem_q, "rem_p": rem_p,
        "rem_yZ": rem_yZ, "rem_yX": rem_yX, "y_Z_bin": y_Z_bin, "y_X_bin": y_X_bin,
        "y_Z_fin": (EX @ Hz.T) % 2, "y_X_fin": (EZ @ Hx.T) % 2,
        "y_Z_raw": y_Z_raw, "y_X_raw": y_X_raw,
    }


def _decode_branch(M_H, H_chk, y_bin_in, y_fin_in, p_all, T: int, dec_kind: str, flips_data_list=None, seed_offset: int = 0):
    """
    Returns (e_out, converged_mask).
    For CanonicalRelayBP5 (NO OSD fallback): converged_mask[s] == False marks shot as logical failure!
    """
    import numpy as np
    from scipy import sparse
    from ldpc.bposd_decoder import BpOsdDecoder
    import relay_bp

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
    D = np.empty_like(y_all)
    D[0] = y_all[0]
    D[1:] = y_all[1:] ^ y_all[:-1]
    D_flat = D.transpose(1, 0, 2).reshape(n_sh, (T + 1) * m_chk).astype(np.uint8)

    e_out = np.zeros((n_sh, n_q), dtype=np.uint8)
    conv = np.ones(n_sh, dtype=np.uint8)

    if dec_kind == "CanonicalRelayBP5":
        M_csr = sparse.csr_matrix(M_H, dtype=np.uint8)
        for s in range(n_sh):
            if np.any(D_flat[s]):
                ps = np.ascontiguousarray(np.clip(p_all[s], 1e-10, 0.4999), dtype=np.float64)
                rdec = relay_bp.RelayDecoderF64(
                    M_csr, error_priors=ps,
                    gamma0=0.125, pre_iter=80, num_sets=600, set_max_iter=60,
                    gamma_dist_interval=(-0.24, 0.66), stop_nconv=5, seed=seed_offset + s,
                )
                res = rdec.decode_detailed(D_flat[s])
                if res.success:
                    xh = np.asarray(res.decoding, dtype=np.uint8)
                    e_res = (np.sum(xh[:n_data].reshape(T + 1, n_q), axis=0) % 2).astype(np.uint8)
                else:
                    conv[s] = 0
                    e_res = np.zeros(n_q, dtype=np.uint8)
            else:
                e_res = np.zeros(n_q, dtype=np.uint8)
            e_out[s] = (e_res ^ cum_f[T, s]) if cum_f is not None else e_res
        return e_out, conv

    if dec_kind == "RepoCfg":
        dec = BpOsdDecoder(M_H, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
        p_lo = 1e-10
    elif dec_kind == "TunedMS":
        dec = BpOsdDecoder(M_H, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.90, osd_method="osd_cs", osd_order=7)
        p_lo = 1e-10
    elif dec_kind == "ExactYao":
        dec = BpOsdDecoder(M_H, error_rate=0.05, max_iter=150, bp_method="product_sum", osd_method="osd_cs", osd_order=12)
        p_lo = 1.0 / (1.0 + math.exp(10.0))  # LLR clip = 10.0
    else:
        raise ValueError(f"Unknown dec_kind={dec_kind}")

    for s in range(n_sh):
        if np.any(D_flat[s]):
            dec.update_channel_probs(np.clip(p_all[s], p_lo, 0.4999))
            xh = dec.decode(D_flat[s])
            e_res = (np.sum(xh[:n_data].reshape(T + 1, n_q), axis=0) % 2).astype(np.uint8)
        else:
            e_res = np.zeros(n_q, dtype=np.uint8)
        e_out[s] = (e_res ^ cum_f[T, s]) if cum_f is not None else e_res
    return e_out, conv


def _score_per_shot(sim, eX, eZ, convX, convZ, Hz, Hx, Lz, Lx):
    import numpy as np

    res_X = sim["EX"] ^ eX
    res_Z = sim["EZ"] ^ eZ
    cX = convX.astype(bool)
    cZ = convZ.astype(bool)
    if np.any(cX):
        assert np.all((res_X[cX] @ Hz.T) % 2 == 0), "Syndrome mismatch on converged X-branch!"
    if np.any(cZ):
        assert np.all((res_Z[cZ] @ Hx.T) % 2 == 0), "Syndrome mismatch on converged Z-branch!"
    fx = (~cX) | np.any((res_X @ Lz.T) % 2, axis=1)
    fz = (~cZ) | np.any((res_Z @ Lx.T) % 2, axis=1)
    fails = (fx | fz).astype(np.uint8)
    conv_both = (cX & cZ).astype(np.uint8)
    return fails, conv_both


def _calibrate_kappas(c: dict, T: int, seed: int, ec: float = 0.0, interleaved: bool = False):
    import numpy as np

    rng = np.random.default_rng(seed)
    s0 = 0.02
    n_cal = 400
    mz, n = c["Hz"].shape
    mx = c["Hx"].shape[0]
    noise = _generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_cal, ec=ec)
    Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
    sim_u = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], s0, T, n_cal, ec=ec, interleaved=interleaved)
    sim_s = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], s0, T, n_cal, ec=ec, interleaved=interleaved)
    k0 = math.sqrt(0.25 ** 2 + ec ** 2)
    z_rel_u = np.stack([sim_u["rem_yX"][t] + sim_u["rem_p"][t + 1] @ Hxf.T for t in range(T)])

    def _pack(sim, z_rel=None):
        kq = float(np.std(sim["rem_q"][1:T]) / s0) if T > 1 else float(np.std(sim["rem_q"][1]) / s0)
        kp = float(np.std(sim["rem_p"][1:T]) / s0) if T > 1 else float(np.std(sim["rem_p"][1]) / s0)
        kqT = float(np.std(sim["rem_q"][T]) / s0)
        kpT = float(np.std(sim["rem_p"][T]) / s0)
        out = {
            "k0": k0, "kq": kq, "kp": kp, "kqT": kqT, "kpT": kpT,
            "kZ": float(np.std(sim["y_Z_raw"]) / s0),
            "kX": float(np.std(sim["y_X_raw"]) / s0),
            "k_ind_q": math.sqrt(max(kq ** 2 - float(np.mean(c["Hx"].sum(axis=0))), 1e-4)),
            "k_ind_p": math.sqrt(max(kp ** 2 - float(np.mean(c["Hz"].sum(axis=0))), 1e-4)),
            "k_ind_qT": math.sqrt(max(kqT ** 2 - float(np.mean(c["Hx"].sum(axis=0))), 1e-4)),
            "k_ind_pT": math.sqrt(max(kpT ** 2 - float(np.mean(c["Hz"].sum(axis=0))), 1e-4)),
        }
        if z_rel is not None:
            out["kX_relabel"] = float(np.std(z_rel) / s0)
        return out

    return {"unsigned": _pack(sim_u, z_rel_u), "signed": _pack(sim_s)}


def _build_priors(sim, T: int, kap: dict, sig: float, trA):
    import numpy as np

    nsh = sim["EX"].shape[0]
    f = lambda a: a.transpose(1, 0, 2).reshape(nsh, -1)
    pq_mid = [trA.p_ana_gkp(sim["rem_q"][1:T], kap["kq"] * sig)] if T > 1 else []
    pp_mid = [trA.p_ana_gkp(sim["rem_p"][1:T], kap["kp"] * sig)] if T > 1 else []
    pq = np.concatenate(
        [trA.p_ana_gkp(sim["rem_q"][0], kap["k0"] * sig)]
        + ([f(pq_mid[0])] if pq_mid else [])
        + [trA.p_ana_gkp(sim["rem_q"][T], kap["kqT"] * sig), f(trA.p_ana_gkp(sim["rem_yZ"], kap["kZ"] * sig))],
        axis=1,
    )
    pp = np.concatenate(
        [trA.p_ana_gkp(sim["rem_p"][0], kap["k0"] * sig)]
        + ([f(pp_mid[0])] if pp_mid else [])
        + [trA.p_ana_gkp(sim["rem_p"][T], kap["kpT"] * sig), f(trA.p_ana_gkp(sim["rem_yX"], kap["kX"] * sig))],
        axis=1,
    )
    return pq, pp


def _run_zak_cleaner(sim, c: dict, kap: dict, sig: float, T: int, signed: bool, n_iters: int, damp: float, trA, zk_cpp, sig_xc_base: float):
    import numpy as np
    from scipy.special import logsumexp

    SP = math.sqrt(math.pi)
    Sx = c["Sx"] if signed else c["Hx"].astype(float)
    Sz = c["Sz"] if signed else c["Hz"].astype(float)
    csrx = zk_cpp.DualGraphCSR(Sx)
    csrz = zk_cpp.DualGraphCSR(-Sz)
    nsh, n_q = sim["EX"].shape
    pq_list = [trA.p_ana_gkp(sim["rem_q"][0], kap["k0"] * sig)]
    fq_list = [np.zeros((nsh, n_q), dtype=np.uint8)]
    pp_list = [trA.p_ana_gkp(sim["rem_p"][0], kap["k0"] * sig)]
    fp_list = [np.zeros((nsh, n_q), dtype=np.uint8)]
    yX_bin_cl = sim["y_X_bin"].copy()
    p_yX_slices = []
    Sz_SxT = Sz @ Sx.T
    clean_yX = not signed

    for t in range(1, T + 1):
        si_q = (kap["k_ind_q"] if t < T else kap["k_ind_qT"]) * sig
        si_p = (kap["k_ind_p"] if t < T else kap["k_ind_pT"]) * sig
        _, _, pq_t, fq_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim["rem_q"][t], csrx, 1.0 * sig, si_q, n_iters=n_iters, damp=damp)
        sh_pz, vpz, pp_t, fp_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim["rem_p"][t], csrz, 1.0 * sig, si_p, n_iters=n_iters, damp=damp)
        pq_list.append(pq_t); fq_list.append(fq_t)
        pp_list.append(pp_t); fp_list.append(fp_t)

        if clean_yX:
            leak_est = sh_pz @ Sz_SxT
            diff_yX = sim["rem_yX"][t - 1] - leak_est
            k_yX = np.rint(diff_yX / SP).astype(np.int64)
            yX_bin_cl[t - 1] ^= (np.abs(k_yX) % 2).astype(np.uint8)
            r_cl = diff_yX - k_yX * SP
            v_cl = (sig_xc_base ** 2) + (vpz @ (Sz_SxT ** 2))
            ms_odd = np.array([-3.0, -1.0, 1.0, 3.0]) * SP
            ms_all = np.arange(-3, 4, dtype=np.float64) * SP
            inv = 0.5 / np.maximum(v_cl[..., None], 1e-8)
            p_yX_slices.append(np.clip(np.exp(
                logsumexp(-inv * ((r_cl[..., None] - ms_odd) ** 2), axis=-1) -
                logsumexp(-inv * ((r_cl[..., None] - ms_all) ** 2), axis=-1)
            ), 1e-12, 0.499999))
        else:
            p_yX_slices.append(trA.p_ana_gkp(sim["rem_yX"][t - 1], kap["kX"] * sig))

    f = lambda a: a.transpose(1, 0, 2).reshape(nsh, -1)
    p_q_all = np.concatenate([f(np.stack(pq_list)), f(trA.p_ana_gkp(sim["rem_yZ"], kap["kZ"] * sig))], axis=1)
    p_p_all = np.concatenate([f(np.stack(pp_list)), f(np.stack(p_yX_slices))], axis=1)
    return p_q_all, fq_list, p_p_all, fp_list, yX_bin_cl


def _decode_relabel_branch(c: dict, sim_u: dict, kap_u: dict, sig: float, T: int, dec_kind: str, trA, seed_offset: int = 0):
    import numpy as np

    SP = math.sqrt(math.pi)
    Hx = c["Hx"]
    Hxf = Hx.astype(float)
    nsh = sim_u["EZ"].shape[0]
    z = np.stack([sim_u["rem_yX"][t] + sim_u["rem_p"][t + 1] @ Hxf.T for t in range(T)])
    k = np.rint(z / SP).astype(np.int64)
    zc = z - k * SP
    y_rel = sim_u["y_X_bin"] ^ (np.abs(k) % 2).astype(np.uint8)
    f = lambda a: a.transpose(1, 0, 2).reshape(nsh, -1)
    pp_mid = [f(trA.p_ana_gkp(sim_u["rem_p"][1:T], kap_u["kp"] * sig))] if T > 1 else []
    p_all = np.concatenate(
        [trA.p_ana_gkp(sim_u["rem_p"][0], kap_u["k0"] * sig)]
        + pp_mid
        + [trA.p_ana_gkp(sim_u["rem_p"][T], kap_u["kpT"] * sig), f(trA.p_ana_gkp(zc, kap_u["kX_relabel"] * sig))],
        axis=1,
    )
    M_rel = _relabel_matrix(Hx, T)
    return _decode_branch(M_rel, Hx, y_rel, sim_u["y_X_fin"], p_all, T, dec_kind, flips_data_list=None, seed_offset=seed_offset)


@app.function(image=image, cpu=1.0, memory=1024, timeout=1200)
def worker_sw1_shard(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    import run_wave2_trackA_yuan_universal as trA
    import zk_cpp

    code_name = task["code"]
    T = int(task["T"])
    grid_kind = task["grid_kind"]
    sig = float(task["sigma"])
    shard_id = int(task["shard_id"])
    n_sh = int(task["n_shots"])
    base_seed = int(task["base_seed"])
    kap_pair = task["kappas"]
    kap_u, kap_s = kap_pair["unsigned"], kap_pair["signed"]

    c = _code_builder(code_name)
    Mz, _, _ = trA.build_spacetime_matrix(c["Hz"], T)
    Mx, _, _ = trA.build_spacetime_matrix(c["Hx"], T)
    code_idx = ["BB18", "BB72", "BB144", "Tri48", "Tri84", "Tri108"].index(code_name)
    seed_seq = np.random.SeedSequence([base_seed, code_idx, T, 0 if grid_kind == "baseline" else 1, int(round(sig * 10000)), shard_id])
    rng = np.random.default_rng(seed_seq)

    mz, n = c["Hz"].shape
    mx = c["Hx"].shape[0]
    noise = _generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_sh, ec=0.0)
    Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
    sim_u = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], sig, T, n_sh, ec=0.0)
    sim_s = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], sig, T, n_sh, ec=0.0)

    pq_u, pp_u = _build_priors(sim_u, T, kap_u, sig, trA)
    pq_s, pp_s = _build_priors(sim_s, T, kap_s, sig, trA)

    out_fails: Dict[str, List[int]] = {}
    out_conv: Dict[str, List[int]] = {}
    seed_off = shard_id * n_sh

    if grid_kind == "baseline":
        for arm_name, dk in [
            ("Yao_Analog_RepoCfg", "RepoCfg"),
            ("Yao_Analog_TunedMS", "TunedMS"),
            ("Yao_Analog_ExactYao", "ExactYao"),
            ("Yao_Analog_CanonicalRelayBP5", "CanonicalRelayBP5"),
        ]:
            eX, cX = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, dk, seed_offset=seed_off)
            eZ, cZ = _decode_branch(Mx, c["Hx"], sim_u["y_X_bin"], sim_u["y_X_fin"], pp_u, T, dk, seed_offset=seed_off + 100000)
            fl, cv = _score_per_shot(sim_u, eX, eZ, cX, cZ, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
            out_fails[arm_name] = fl.tolist()
            out_conv[arm_name] = cv.tolist()
    else:
        # Also run Yao_Analog_RepoCfg on advanced points overlapping 2x2 ablation sigmas
        eX_u_repo, cX_u_repo = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "RepoCfg")
        eZ_u_repo, cZ_u_repo = _decode_branch(Mx, c["Hx"], sim_u["y_X_bin"], sim_u["y_X_fin"], pp_u, T, "RepoCfg")
        fl_ur, cv_ur = _score_per_shot(sim_u, eX_u_repo, eZ_u_repo, cX_u_repo, cZ_u_repo, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Yao_Analog_RepoCfg"] = fl_ur.tolist()
        out_conv["Yao_Analog_RepoCfg"] = cv_ur.tolist()

        # Unsigned_Relabel_Analog (reuses eX_u_repo on Z-check branch!)
        eZ_rel, cZ_rel = _decode_relabel_branch(c, sim_u, kap_u, sig, T, "RepoCfg", trA)
        fl_rel, cv_rel = _score_per_shot(sim_u, eX_u_repo, eZ_rel, cX_u_repo, cZ_rel, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Unsigned_Relabel_Analog"] = fl_rel.tolist()
        out_conv["Unsigned_Relabel_Analog"] = cv_rel.tolist()

        # Unsigned_Relabel_CanonicalRelayBP5
        eX_u_ry, cX_u_ry = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "CanonicalRelayBP5", seed_offset=seed_off)
        eZ_rel_ry, cZ_rel_ry = _decode_relabel_branch(c, sim_u, kap_u, sig, T, "CanonicalRelayBP5", trA, seed_offset=seed_off + 100000)
        fl_rr, cv_rr = _score_per_shot(sim_u, eX_u_ry, eZ_rel_ry, cX_u_ry, cZ_rel_ry, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Unsigned_Relabel_CanonicalRelayBP5"] = fl_rr.tolist()
        out_conv["Unsigned_Relabel_CanonicalRelayBP5"] = cv_rr.tolist()

        # Koszul_Analog
        eX_ks, cX_ks = _decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_s, T, "RepoCfg")
        eZ_ks, cZ_ks = _decode_branch(Mx, c["Hx"], sim_s["y_X_bin"], sim_s["y_X_fin"], pp_s, T, "RepoCfg")
        fl_ks, cv_ks = _score_per_shot(sim_s, eX_ks, eZ_ks, cX_ks, cZ_ks, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Koszul_Analog"] = fl_ks.tolist()
        out_conv["Koszul_Analog"] = cv_ks.tolist()

        # PureZak_Unsigned (BB: d=0.45 it=10; Tricycle: d=0.80 it=20 + extra d=0.45 it=10)
        is_tri = (c["family"] == "tricycle")
        pz_it, pz_dp = (20, 0.80) if is_tri else (10, 0.45)
        pq_pz, fq_pz, pp_pz, fp_pz, yX_pz = _run_zak_cleaner(sim_u, c, kap_u, sig, T, False, pz_it, pz_dp, trA, zk_cpp, kap_s["kX"] * sig)
        eX_pz, cX_pz = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_pz, T, "RepoCfg", flips_data_list=fq_pz)
        eZ_pz, cZ_pz = _decode_branch(Mx, c["Hx"], yX_pz, sim_u["y_X_fin"], pp_pz, T, "RepoCfg", flips_data_list=fp_pz)
        fl_pz, cv_pz = _score_per_shot(sim_u, eX_pz, eZ_pz, cX_pz, cZ_pz, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["PureZak_Unsigned"] = fl_pz.tolist()
        out_conv["PureZak_Unsigned"] = cv_pz.tolist()

        if is_tri:
            pq_pz2, fq_pz2, pp_pz2, fp_pz2, yX_pz2 = _run_zak_cleaner(sim_u, c, kap_u, sig, T, False, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
            eX_pz2, cX_pz2 = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_pz2, T, "RepoCfg", flips_data_list=fq_pz2)
            eZ_pz2, cZ_pz2 = _decode_branch(Mx, c["Hx"], yX_pz2, sim_u["y_X_fin"], pp_pz2, T, "RepoCfg", flips_data_list=fp_pz2)
            fl_pz2, cv_pz2 = _score_per_shot(sim_u, eX_pz2, eZ_pz2, cX_pz2, cZ_pz2, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
            out_fails["PureZak_Unsigned_d045_it10"] = fl_pz2.tolist()
            out_conv["PureZak_Unsigned_d045_it10"] = cv_pz2.tolist()

        # KoszulZak (BP-OSD + Canonical Relay-BP-5)
        pq_kz, fq_kz, pp_kz, fp_kz, yX_kz = _run_zak_cleaner(sim_s, c, kap_s, sig, T, True, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
        eX_kz, cX_kz = _decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_kz, T, "RepoCfg", flips_data_list=fq_kz)
        eZ_kz, cZ_kz = _decode_branch(Mx, c["Hx"], yX_kz, sim_s["y_X_fin"], pp_kz, T, "RepoCfg", flips_data_list=fp_kz)
        fl_kz, cv_kz = _score_per_shot(sim_s, eX_kz, eZ_kz, cX_kz, cZ_kz, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["KoszulZak"] = fl_kz.tolist()
        out_conv["KoszulZak"] = cv_kz.tolist()

        eX_kzr, cX_kzr = _decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_kz, T, "CanonicalRelayBP5", flips_data_list=fq_kz, seed_offset=seed_off)
        eZ_kzr, cZ_kzr = _decode_branch(Mx, c["Hx"], yX_kz, sim_s["y_X_fin"], pp_kz, T, "CanonicalRelayBP5", flips_data_list=fp_kz, seed_offset=seed_off + 100000)
        fl_kzr, cv_kzr = _score_per_shot(sim_s, eX_kzr, eZ_kzr, cX_kzr, cZ_kzr, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["KoszulZak_CanonicalRelayBP5"] = fl_kzr.tolist()
        out_conv["KoszulZak_CanonicalRelayBP5"] = cv_kzr.tolist()

    elapsed = time.perf_counter() - t0
    return {
        "code": code_name, "T": T, "grid_kind": grid_kind, "sigma": sig, "shard_id": shard_id,
        "fails": out_fails, "conv": out_conv, "elapsed_sec": elapsed,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=1200)
def worker_sw2_point(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    import run_wave2_trackA_yuan_universal as trA
    import zk_cpp

    mode = task["mode"]  # "noisy_ec" or "interleaved"
    code_name = task["code"]
    T = int(task["T"])
    sig = float(task["sigma"])
    n_sh = int(task["n_shots"])
    ec = float(task["ec"])
    interleaved = (mode == "interleaved")
    base_seed = int(task["base_seed"])
    kap_pair = task["kappas"]
    kap_u, kap_s = kap_pair["unsigned"], kap_pair["signed"]

    c = _code_builder(code_name)
    Mz, _, _ = trA.build_spacetime_matrix(c["Hz"], T)
    Mx, _, _ = trA.build_spacetime_matrix(c["Hx"], T)
    code_idx = 0 if code_name == "BB72" else 1
    seed_seq = np.random.SeedSequence([base_seed, 0 if not interleaved else 1, code_idx, int(round(ec * 100)), int(round(sig * 10000))])
    rng = np.random.default_rng(seed_seq)

    mz, n = c["Hz"].shape
    mx = c["Hx"].shape[0]
    noise = _generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_sh, ec=ec)
    Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
    sim_u = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], sig, T, n_sh, ec=ec, interleaved=interleaved)
    sim_s = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], sig, T, n_sh, ec=ec, interleaved=interleaved)

    pq_u, pp_u = _build_priors(sim_u, T, kap_u, sig, trA)
    pq_s, pp_s = _build_priors(sim_s, T, kap_s, sig, trA)

    out_fails: Dict[str, List[int]] = {}
    # 1. Yao_Analog (unsigned)
    eX_u, cX_u = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "RepoCfg")
    eZ_u, cZ_u = _decode_branch(Mx, c["Hx"], sim_u["y_X_bin"], sim_u["y_X_fin"], pp_u, T, "RepoCfg")
    out_fails["Yao_Analog"] = _score_per_shot(sim_u, eX_u, eZ_u, cX_u, cZ_u, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 2. Unsigned_Relabel_Analog
    eZ_r, cZ_r = _decode_relabel_branch(c, sim_u, kap_u, sig, T, "RepoCfg", trA)
    out_fails["Unsigned_Relabel_Analog"] = _score_per_shot(sim_u, eX_u, eZ_r, cX_u, cZ_r, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 3. Koszul_Analog
    eX_k, cX_k = _decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_s, T, "RepoCfg")
    eZ_k, cZ_k = _decode_branch(Mx, c["Hx"], sim_s["y_X_bin"], sim_s["y_X_fin"], pp_s, T, "RepoCfg")
    out_fails["Koszul_Analog"] = _score_per_shot(sim_s, eX_k, eZ_k, cX_k, cZ_k, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 4. PureZak_Unsigned (for noisy_ec mode)
    if not interleaved:
        pq_p, fq_p, pp_p, fp_p, yX_p = _run_zak_cleaner(sim_u, c, kap_u, sig, T, False, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
        eX_p, cX_p = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_p, T, "RepoCfg", flips_data_list=fq_p)
        eZ_p, cZ_p = _decode_branch(Mx, c["Hx"], yX_p, sim_u["y_X_fin"], pp_p, T, "RepoCfg", flips_data_list=fp_p)
        out_fails["PureZak_Unsigned"] = _score_per_shot(sim_u, eX_p, eZ_p, cX_p, cZ_p, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 5. KoszulZak
    pq_z, fq_z, pp_z, fp_z, yX_z = _run_zak_cleaner(sim_s, c, kap_s, sig, T, True, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
    eX_z, cX_z = _decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_z, T, "RepoCfg", flips_data_list=fq_z)
    eZ_z, cZ_z = _decode_branch(Mx, c["Hx"], yX_z, sim_s["y_X_fin"], pp_z, T, "RepoCfg", flips_data_list=fp_z)
    out_fails["KoszulZak"] = _score_per_shot(sim_s, eX_z, eZ_z, cX_z, cZ_z, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    return {
        "mode": mode, "code": code_name, "ec": ec, "sigma": sig,
        "fails": out_fails, "elapsed_sec": time.perf_counter() - t0,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=1200)
def worker_sw3_surface_shard(task: Dict[str, Any]) -> Dict[str, Any]:
    """High-stat 3D Surface-GKP pure photon loss shard with IndSoft_3D_Passive and exact QL active amplifier (var = gamma/eta)."""
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    from scipy.special import logsumexp
    import pymatching
    import run_wave2_trackB_surface_stress_latency as trB
    import zk_cpp

    SP = math.sqrt(math.pi)
    d = int(task["d"])
    T = d
    g = float(task["gamma"])
    shard_id = int(task["shard_id"])
    n_sh = int(task["n_shots"])
    base_seed = int(task["base_seed"])
    eps = 0.05  # 13 dB
    sigma0_sq = 0.5 * math.tanh(eps)
    even_k = np.arange(-12, 13, 2)
    lw = -eps * (even_k * SP) ** 2
    we = np.exp(lw - logsumexp(lw))

    eta = 1.0 - g
    sq_eta = math.sqrt(eta)
    # Passive variances:
    v_a_p, v_d_p, v_b_p = eta * sigma0_sq + 0.5 * g, 0.5 * g, eta * sigma0_sq + 0.5 * g
    # Physically exact quantum-limited phase-insensitive amplifier (gain G=1/eta):
    # total added noise variance = 0.5*g/eta (loss) + 0.5*g/eta (amplifier vacuum) = g/eta!
    v_a_a, v_d_a, v_b_a = sigma0_sq + g / eta, g / eta, sigma0_sq + g / eta

    H_Z, H_X, S_Z, S_X, L_Z, L_X = trB.build_dual_surface(d)
    m_z, n_q = H_Z.shape
    m_x = H_X.shape[0]
    Hz_3d, Fz_3d = trB.build_3d_st(H_Z, L_Z, T)
    Hx_3d, Fx_3d = trB.build_3d_st(H_X, L_X, T)
    csrx = zk_cpp.DualGraphCSR(S_X)
    csrz = zk_cpp.DualGraphCSR(-S_Z)

    seed_seq = np.random.SeedSequence([base_seed, d, int(round(g * 100000)), shard_id])
    rng = np.random.default_rng(seed_seq)

    kq0 = even_k[rng.choice(len(even_k), size=(n_sh, n_q), p=we)]
    kp0 = even_k[rng.choice(len(even_k), size=(n_sh, n_q), p=we)]
    uq0 = rng.normal(0.0, math.sqrt(sigma0_sq), size=(n_sh, n_q))
    up0 = rng.normal(0.0, math.sqrt(sigma0_sq), size=(n_sh, n_q))
    zd_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T + 1, n_sh, n_q))
    zd_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T + 1, n_sh, n_q))
    amp_d_q = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T + 1, n_sh, n_q))
    amp_d_p = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T + 1, n_sh, n_q))
    ka_q = even_k[rng.choice(len(even_k), size=(T, n_sh, n_q), p=we)]
    ka_p = even_k[rng.choice(len(even_k), size=(T, n_sh, n_q), p=we)]
    ua_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, n_q))
    ua_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, n_q))
    za_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, n_q))
    za_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, n_q))
    amp_a_q = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T, n_sh, n_q))
    amp_a_p = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T, n_sh, n_q))
    uz_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_z))
    zz_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_z))
    amp_zq = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T, n_sh, m_z))
    uz_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_z))
    zz_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_z))
    amp_zp = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T, n_sh, m_z))
    ux_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_x))
    zx_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_x))
    amp_xp = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T, n_sh, m_x))
    ux_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_x))
    zx_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_x))
    amp_xq = rng.normal(0.0, math.sqrt(0.5 * g / eta), size=(T, n_sh, m_x))

    def sim(mode: str):
        qd = kq0 * SP + uq0
        pd = kp0 * SP + up0
        ye_q = np.empty((T + 1, n_sh, n_q))
        ye_p = np.empty((T + 1, n_sh, n_q))
        st_Z = np.empty((T, n_sh, m_z))
        st_X = np.empty((T, n_sh, m_x))
        is_act = (mode == "active_ql")
        sc = sq_eta if is_act else 1.0
        for t in range(T):
            qd = (sq_eta * qd + zd_q[t]) / sc + (amp_d_q[t] if is_act else 0.0)
            pd = (sq_eta * pd + zd_p[t]) / sc + (amp_d_p[t] if is_act else 0.0)
            ez_q = (sq_eta * uz_q[t] + zz_q[t]) / sc + (amp_zq[t] if is_act else 0.0)
            ez_p = (sq_eta * uz_p[t] + zz_p[t]) / sc + (amp_zp[t] if is_act else 0.0)
            st_Z[t] = (qd @ S_Z.T) + ez_q
            pd = pd - (ez_p @ S_Z)
            ex_p = (sq_eta * ux_p[t] + zx_p[t]) / sc + (amp_xp[t] if is_act else 0.0)
            ex_q = (sq_eta * ux_q[t] + zx_q[t]) / sc + (amp_xq[t] if is_act else 0.0)
            st_X[t] = -(pd @ S_X.T) + ex_p
            qd = qd + (ex_q @ S_X)
            if is_act:
                qa = ka_q[t] * SP + ua_q[t] + za_q[t] / sq_eta + amp_a_q[t]
                pa = ka_p[t] * SP + ua_p[t] + za_p[t] / sq_eta + amp_a_p[t]
            else:
                qa = sq_eta * (ka_q[t] * SP + ua_q[t]) + za_q[t]
                pa = sq_eta * (ka_p[t] * SP + ua_p[t]) + za_p[t]
            yq = qd + qa
            yp = pd + pa
            ye_q[t] = yq
            ye_p[t] = yp
            qd = qd - (yq - np.rint(yq / SP) * SP)
            pd = pd - (yp - np.rint(yp / SP) * SP)
        ye_q[T] = (sq_eta * qd + zd_q[T]) / sc + (amp_d_q[T] if is_act else 0.0)
        ye_p[T] = (sq_eta * pd + zd_p[T]) / sc + (amp_d_p[T] if is_act else 0.0)
        return ye_q, ye_p, st_Z, st_X

    def dec_branch(ye, st, H_2d, S_own, S_dual, csr_d, L_2d, H_3d, F_3d, v_a, v_d, v_b, is_pas: bool, kind: str):
        rems = ye - np.rint(ye / SP) * SP
        rem_st = st - np.rint(st / SP) * SP
        b_fin = (np.abs(np.rint(ye[T] / SP).astype(np.int64)) % 2).astype(np.uint8)
        S_h = (np.abs(np.rint(st / SP).astype(np.int64)) % 2).astype(np.uint8)
        chk_deg = H_2d.sum(axis=1)
        c_corr = sq_eta if is_pas else 1.0

        def solve_mwpm(S_in, b_in, w_all_shots, const_w=None):
            S_fin = (b_in @ H_2d.T) % 2
            S_all = np.concatenate([S_in, S_fin[None, :, :]], axis=0)
            D = np.empty_like(S_all)
            D[0] = S_all[0]
            D[1:] = S_all[1:] ^ S_all[:-1]
            D_flat = D.transpose(1, 0, 2).reshape(n_sh, (T + 1) * H_2d.shape[0])
            obs = (b_in @ L_2d) % 2
            if const_w is not None:
                m = pymatching.Matching.from_check_matrix(H_3d, weights=const_w, faults_matrix=F_3d)
                return (m.decode_batch(D_flat)[:, 0] != obs).astype(np.uint8)
            fails = np.zeros(n_sh, dtype=np.uint8)
            for s in range(n_sh):
                if not np.any(D_flat[s]):
                    fails[s] = int(obs[s] != 0)
                    continue
                ms = pymatching.Matching.from_check_matrix(H_3d, weights=w_all_shots[s], faults_matrix=F_3d)
                fails[s] = int(ms.decode(D_flat[s])[0] != obs[s])
            return fails

        v_sp_m = 2.0 * v_a + 2.0 * v_b + v_d
        if kind == "const":
            p_sp = float(np.clip(np.mean(trB.periodic_odd_prob(rems[:T], v_sp_m)), 1e-5, 0.45))
            p_tm = [float(np.clip(np.mean(trB.periodic_odd_prob(rem_st[:, :, c_i], chk_deg[c_i] * (v_a + v_d) + v_a)), 1e-5, 0.45)) for c_i in range(len(chk_deg))]
            cw = np.concatenate([np.full((T + 1) * n_q, math.log((1 - p_sp) / p_sp)), np.tile(np.log((1 - np.array(p_tm)) / np.array(p_tm)), T)])
            return solve_mwpm(S_h, b_fin, None, const_w=cw)

        if kind == "indsoft":
            p_sp = np.empty((T + 1, n_sh, n_q))
            p_sp[0] = 1e-4
            for t in range(1, T):
                p_sp[t] = trB.periodic_odd_prob(rems[t - 1], v_sp_m)
            p1, p2 = trB.periodic_odd_prob(rems[T - 1], v_sp_m), trB.periodic_odd_prob(rems[T], v_a + v_d)
            p_sp[T] = np.clip(p1 * (1 - p2) + (1 - p1) * p2, 1e-9, 0.499)
            p_tm = np.empty((T, n_sh, len(chk_deg)))
            for c_i in range(len(chk_deg)):
                p_tm[:, :, c_i] = trB.periodic_odd_prob(rem_st[:, :, c_i], chk_deg[c_i] * (v_a + v_d) + v_a)
            w = np.clip(np.concatenate([
                np.log((1 - p_sp) / p_sp).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg)),
            ], axis=1), 1e-4, 40.0)
            return solve_mwpm(S_h, b_fin, w)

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
                kfl = np.rint(diff / SP).astype(np.int64)
                rems_cl[t] = diff - kfl * SP
                sp_fl[t] = (np.abs(kfl) % 2).astype(np.uint8)
                v_rb[t] = vs @ (np.abs(S_dual) > 0).astype(np.float64)
                p_sp_cl[t] = pc
            p_sp_cl[T] = trB.periodic_odd_prob(rems[T], v_a + v_d)

        if kind in ("gaussian", "spatial_only"):
            cum_f = np.cumsum(sp_fl, axis=0) % 2
            b_adj = b_fin ^ cum_f[T]
            S_adj = S_h.copy()
            for t in range(1, T):
                S_adj[t] ^= ((cum_f[t - 1] @ H_2d.T) % 2)
            p_e = np.empty((T + 1, n_sh, n_q))
            p_e[0] = 1e-4
            p_e[1:T] = p_sp_cl[0:T - 1]
            p_e[T] = np.clip(p_sp_cl[T - 1] * (1 - p_sp_cl[T]) + (1 - p_sp_cl[T - 1]) * p_sp_cl[T], 1e-9, 0.499)
            p_tm = np.empty((T, n_sh, len(chk_deg)))
            for c_i in range(len(chk_deg)):
                p_tm[:, :, c_i] = trB.periodic_odd_prob(rem_st[:, :, c_i], chk_deg[c_i] * (v_a + v_d) + v_a)
            w = np.clip(np.concatenate([
                np.log((1 - p_e) / p_e).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg)),
            ], axis=1), 1e-4, 40.0)
            return solve_mwpm(S_adj, b_adj, w)

        v_ext = (2.0 * v_b) if kind == "temporal_only" else float(np.mean(v_rb))
        p_odd, e_hat, var_e = zk_cpp.kalman_zak_smoother_cpp(rems_cl, v_a, v_a + v_ext, v_d + v_ext, v_d, c_corr, K_g=25)
        S_cl = S_h.copy()
        p_tm = np.empty((T, n_sh, len(chk_deg)))
        for c_i in range(len(chk_deg)):
            p_tm[0, :, c_i] = trB.periodic_odd_prob(rem_st[0, :, c_i], chk_deg[c_i] * v_a + v_a)
        ms7 = np.arange(-3, 4, dtype=np.float64) * SP
        for t in range(1, T):
            diff_st = rem_st[t] + c_corr * (e_hat[t - 1] @ S_own.T)
            k_st = np.rint(diff_st / SP).astype(np.int64)
            S_cl[t] ^= (np.abs(k_st) % 2).astype(np.uint8)
            r_st_cl = diff_st - k_st * SP
            v_st_cl = (c_corr ** 2) * (var_e[t - 1] @ H_2d.T) + chk_deg[None, :] * v_d + v_a
            d2 = -0.5 * ((r_st_cl[..., None] - ms7) ** 2) / np.maximum(v_st_cl[..., None], 1e-6)
            p_tm[t] = np.clip(np.exp(logsumexp(d2[..., 0::2], axis=-1) - logsumexp(d2, axis=-1)), 1e-9, 1.0 - 1e-9)

        fl_tot = sp_fl ^ (p_odd > 0.5).astype(np.uint8)
        cum_f = np.cumsum(fl_tot, axis=0) % 2
        b_adj = b_fin ^ cum_f[T]
        S_adj = S_cl.copy()
        for t in range(1, T):
            S_adj[t] ^= ((cum_f[t - 1] @ H_2d.T) % 2)
        p_eff = np.where(p_odd > 0.5, 1.0 - p_odd, p_odd)
        p_e = np.empty((T + 1, n_sh, n_q))
        p_e[0] = 1e-4
        p_e[1:T] = p_eff[0:T - 1]
        p_e[T] = np.clip(p_eff[T - 1] * (1 - p_eff[T]) + (1 - p_eff[T - 1]) * p_eff[T], 1e-9, 0.499)
        w = np.clip(np.concatenate([
            np.log((1 - p_e) / p_e).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
            np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg)),
        ], axis=1), 1e-4, 40.0)
        return solve_mwpm(S_adj, b_adj, w)

    ye_qp, ye_pp, st_Zp, st_Xp = sim("passive")
    ye_qa, ye_pa, st_Za, st_Xa = sim("active_ql")

    arm_specs = [
        ("NLP_Hard_3D_Passive", "passive", "const"),
        ("IndSoft_3D_Passive", "passive", "indsoft"),
        ("GaussianLinear_3D_Passive", "passive", "gaussian"),
        ("SpatialOnly_3D_Passive", "passive", "spatial_only"),
        ("TemporalOnly_3D_Passive", "passive", "temporal_only"),
        ("Passive_Spacetime_KalmanZak_3D", "passive", "unified"),
        ("APL_ExactQL_3D_Active", "active_ql", "const"),
        ("IndSoft_ExactQL_3D_Active", "active_ql", "indsoft"),
        ("ActiveAPL_ExactQL_Spacetime_KalmanZak_3D", "active_ql", "unified"),
    ]
    out_fails: Dict[str, List[int]] = {}
    for name, mode, kind in arm_specs:
        is_pas = (mode == "passive")
        ye_q, ye_p, st_Z, st_X = (ye_qp, ye_pp, st_Zp, st_Xp) if is_pas else (ye_qa, ye_pa, st_Za, st_Xa)
        va, vd, vb = (v_a_p, v_d_p, v_b_p) if is_pas else (v_a_a, v_d_a, v_b_a)
        fx = dec_branch(ye_q, st_Z, H_Z, S_Z, S_X, csrx, L_Z, Hz_3d, Fz_3d, va, vd, vb, is_pas, kind)
        fz = dec_branch(ye_p, st_X, H_X, -S_X, -S_Z, csrz, L_X, Hx_3d, Fx_3d, va, vd, vb, is_pas, kind)
        out_fails[name] = ((fx | fz).astype(np.uint8)).tolist()

    return {
        "d": d, "gamma": g, "shard_id": shard_id, "fails": out_fails,
        "elapsed_sec": time.perf_counter() - t0,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=1200)
def worker_sw4_controls_and_x86_latency(base_seed: int) -> Dict[str, Any]:
    """Near-threshold miscalibration on KoszulZak + PureZak, real gated CF auto-bypass + firing curve, and x86_64 latency."""
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    from ldpc.bposd_decoder import BpOsdDecoder
    import pymatching
    import relay_bp
    from scipy import sparse
    import run_wave2_trackA_yuan_universal as trA
    import run_wave2_trackB_surface_stress_latency as trB
    import zk_cpp

    SP = math.sqrt(math.pi)
    c = _code_builder("BB72")
    T = 6
    Mz, _, _ = trA.build_spacetime_matrix(c["Hz"], T)
    Mx, _, _ = trA.build_spacetime_matrix(c["Hx"], T)
    kap = _calibrate_kappas(c, T, base_seed + 1)

    # 1. Near-threshold miscalibration on BOTH KoszulZak and PureZak_Unsigned (N=1,000 paired)
    miscal = {}
    n_mis = 1000
    for true_sig in [0.25, 0.29, 0.31]:
        rng = np.random.default_rng(np.random.SeedSequence([base_seed, 10, int(round(true_sig * 1000))]))
        mz, n = c["Hz"].shape
        mx = c["Hx"].shape[0]
        noise = _generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_mis, ec=0.0)
        Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
        sim_u = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], true_sig, T, n_mis)
        sim_s = _run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], true_sig, T, n_mis)
        miscal[f"{true_sig:.2f}"] = {}
        for fac in [0.5, 0.7, 1.0, 1.3, 1.6]:
            sig_a = true_sig * fac
            pq_k, fq_k, pp_k, fp_k, yX_k = _run_zak_cleaner(sim_s, c, kap["signed"], sig_a, T, True, 10, 0.45, trA, zk_cpp, kap["signed"]["kX"] * sig_a)
            eXk, cXk = _decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_k, T, "RepoCfg", flips_data_list=fq_k)
            eZk, cZk = _decode_branch(Mx, c["Hx"], yX_k, sim_s["y_X_fin"], pp_k, T, "RepoCfg", flips_data_list=fp_k)
            fl_k, _ = _score_per_shot(sim_s, eXk, eZk, cXk, cZk, c["Hz"], c["Hx"], c["Lz"], c["Lx"])

            pq_p, fq_p, pp_p, fp_p, yX_p = _run_zak_cleaner(sim_u, c, kap["unsigned"], sig_a, T, False, 10, 0.45, trA, zk_cpp, kap["signed"]["kX"] * sig_a)
            eXp, cXp = _decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_p, T, "RepoCfg", flips_data_list=fq_p)
            eZp, cZp = _decode_branch(Mx, c["Hx"], yX_p, sim_u["y_X_fin"], pp_p, T, "RepoCfg", flips_data_list=fp_p)
            fl_p, _ = _score_per_shot(sim_u, eXp, eZp, cXp, cZp, c["Hz"], c["Hx"], c["Lz"], c["Lx"])

            miscal[f"{true_sig:.2f}"][f"{fac:.1f}"] = {
                "KoszulZak_ler": float(np.mean(fl_k)),
                "KoszulZak_k": int(np.sum(fl_k)),
                "PureZak_Unsigned_ler": float(np.mean(fl_p)),
                "PureZak_Unsigned_k": int(np.sum(fl_p)),
                "n_shots": n_mis,
            }

    # 2. Real gated CF auto-bypass decode path + 300-batch firing curve (same generator!)
    Sx = c["Sx"]
    Hz = c["Hz"]
    Lz = c["Lz"]
    csrx = zk_cpp.DualGraphCSR(Sx)
    n_q = Sx.shape[1]
    m_x = Sx.shape[0]
    w_cf = 2.0 * math.pi / SP
    pair_u, pair_v, pair_same = [], [], []
    for a in range(m_x):
        js = np.flatnonzero(Sx[a])
        sgs = Sx[a, js]
        for u_i in range(len(js)):
            for v_i in range(u_i + 1, len(js)):
                pair_u.append(int(js[u_i]))
                pair_v.append(int(js[v_i]))
                pair_same.append(1.0 if sgs[u_i] * sgs[v_i] > 0 else -1.0)
    pair_u = np.array(pair_u, dtype=np.int32)
    pair_v = np.array(pair_v, dtype=np.int32)
    pair_same = np.array(pair_same, dtype=np.float64)

    def compute_cf_excess(rems_batch):
        z = np.exp(1j * w_cf * rems_batch)  # (N, n_q)
        c1_sq = float(np.mean(np.abs(np.mean(z, axis=0)) ** 2))
        zu = z[:, pair_u]
        zv = z[:, pair_v]
        prods = np.where(pair_same[None, :] > 0, zu * np.conj(zv), zu * zv)
        pair_mean = float(np.mean(np.real(np.mean(prods, axis=0))))
        return pair_mean - c1_sq

    def gen_coupling_batch(rng_loc, n_sh_loc: int, coup_frac: float, sig_tot: float = 0.36):
        # Same generator for ALL couplings (0% .. 100%) with fixed marginal variance sig_tot^2!
        # Each qubit touches deg=3 X-checks; shared variance per qubit = 3 * sig_sh^2 = coup_frac * sig_tot^2
        v_tot = sig_tot ** 2
        v_sh_per_anc = (coup_frac * v_tot) / 3.0
        v_ind = max((1.0 - coup_frac) * v_tot, 1e-8)
        q_anc = rng_loc.normal(0.0, math.sqrt(v_sh_per_anc), size=(n_sh_loc, m_x)) if v_sh_per_anc > 0 else np.zeros((n_sh_loc, m_x))
        q_ind = rng_loc.normal(0.0, math.sqrt(v_ind), size=(n_sh_loc, n_q))
        q = q_ind + (q_anc @ Sx)
        kq = np.rint(q / SP).astype(np.int64)
        EX = (np.abs(kq) % 2).astype(np.uint8)
        rems = q - kq * SP
        yZ = (EX @ Hz.T) % 2
        return EX, rems, yZ, math.sqrt(v_sh_per_anc), math.sqrt(v_ind)

    dec0 = BpOsdDecoder(Hz, error_rate=0.05, max_iter=50, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)

    def decode_single_round(EX, yZ, p_mat, fl_mat=None):
        errs = 0
        n_loc = EX.shape[0]
        for s in range(n_loc):
            y_s = yZ[s].copy()
            if fl_mat is not None:
                y_s ^= ((fl_mat[s] @ Hz.T) % 2)
            if np.any(y_s):
                dec0.update_channel_probs(np.clip(p_mat[s], 1e-10, 0.4999))
                eh = dec0.decode(y_s)
            else:
                eh = np.zeros(n_q, dtype=np.uint8)
            if fl_mat is not None:
                eh ^= fl_mat[s]
            errs += int(np.any(((EX[s] ^ eh) @ Lz.T) % 2))
        return errs / n_loc

    def decode_with_cf_gate(EX, rems, yZ, sig_tot: float = 0.36, sig_sh_nom: float = 0.20, sig_ind_nom: float = 0.16, thresh: float = 0.02):
        """ACTUAL gated decode path (NOT a ternary over precomputed numbers)."""
        exc = compute_cf_excess(rems)
        if exc < thresh:
            p_mat = trA.p_ana_gkp(rems, sig_tot)
            fl_mat = None
            route = "bypass_indsoft"
        else:
            _, _, p_mat, fl_mat = zk_cpp.zak_dual_ancilla_bp_cpp(rems, csrx, sig_sh_nom, sig_ind_nom, n_iters=10, damp=0.45)
            route = "zak_bp"
        ler = decode_single_round(EX, yZ, p_mat, fl_mat)
        return {"ler": ler, "excess_cf": exc, "route": route}

    cf_curve = {}
    rng_cf = np.random.default_rng(base_seed + 20)
    for N_batch in [300, 400]:
        null_vals = None
        for pct in [0, 10, 20, 30, 50, 100]:
            vals = []
            for _ in range(300):
                _, rems_b, _, _, _ = gen_coupling_batch(rng_cf, N_batch, pct / 100.0)
                vals.append(compute_cf_excess(rems_b))
            arr = np.array(vals)
            if pct == 0:
                null_vals = arr
            z_same_gen = float((np.mean(arr) - np.mean(null_vals)) / max(np.std(null_vals, ddof=1), 1e-12))
            cf_curve[f"N{N_batch}_{pct}pct"] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)),
                "frac_gate_on_ge_0.02": float(np.mean(arr >= 0.02)),
                "z_score_vs_same_gen_null": z_same_gen,
                "n_batches": 300,
            }

    # Real gated decode LER across couplings (N=1,000 paired; N=2,000 at 0% coupling to reconcile trackB vs remediation!)
    cf_gated_ler = {}
    rng_gl = np.random.default_rng(base_seed + 30)
    for pct in [0, 10, 20, 30, 50, 100]:
        n_loc = 2000 if pct == 0 else 1000
        EX_b, rems_b, yZ_b, _, _ = gen_coupling_batch(rng_gl, n_loc, pct / 100.0)
        ler_ind = decode_single_round(EX_b, yZ_b, trA.p_ana_gkp(rems_b, 0.36))
        _, _, p_z, fl_z = zk_cpp.zak_dual_ancilla_bp_cpp(rems_b, csrx, 0.25, 0.16, n_iters=10, damp=0.45)
        ler_naive_zak = decode_single_round(EX_b, yZ_b, p_z, fl_z)
        gated = decode_with_cf_gate(EX_b, rems_b, yZ_b, sig_tot=0.36, sig_sh_nom=0.25, sig_ind_nom=0.16, thresh=0.02)
        cf_gated_ler[f"{pct}pct"] = {
            "n_shots": n_loc,
            "ind_optimal_ler": ler_ind,
            "naive_uncalibrated_zak_ler": ler_naive_zak,
            "gated_actual_path_ler": gated["ler"],
            "gated_excess_cf": gated["excess_cf"],
            "gated_route_taken": gated["route"],
        }

    # 3. x86_64 Accuracy-Matched Dual-Branch Latency (Front-End vs Outer Decoder Separately!)
    lat = {"machine": platform.processor() or platform.machine(), "system": platform.platform()}
    rng_lat = np.random.default_rng(base_seed + 40)

    def time_zak_dual(S_dual_q, S_dual_p, n_iters: int, n_reps: int = 5, n_s: int = 400):
        csr_q = zk_cpp.DualGraphCSR(S_dual_q)
        csr_p = zk_cpp.DualGraphCSR(S_dual_p)
        nq = S_dual_q.shape[1]
        rq = rng_lat.uniform(-0.88, 0.88, size=(n_s, nq))
        rp = rng_lat.uniform(-0.88, 0.88, size=(n_s, nq))
        zk_cpp.zak_dual_ancilla_bp_cpp(rq[:4], csr_q, 0.25, 0.16, n_iters=n_iters, damp=0.45)
        p50_1, p99_1, p50_2, p99_2 = [], [], [], []
        for _ in range(n_reps):
            l1, l2 = [], []
            for s in range(n_s):
                ts = time.perf_counter()
                zk_cpp.zak_dual_ancilla_bp_cpp(rq[s:s+1], csr_q, 0.25, 0.16, n_iters=n_iters, damp=0.45)
                t_mid = time.perf_counter()
                zk_cpp.zak_dual_ancilla_bp_cpp(rp[s:s+1], csr_p, 0.25, 0.16, n_iters=n_iters, damp=0.45)
                t_end = time.perf_counter()
                l1.append(1000.0 * (t_mid - ts))
                l2.append(1000.0 * (t_end - ts))
            p50_1.append(float(np.median(l1))); p99_1.append(float(np.percentile(l1, 99)))
            p50_2.append(float(np.median(l2))); p99_2.append(float(np.percentile(l2, 99)))
        return {
            "single_branch_p50_ms": float(np.median(p50_1)),
            "single_branch_p99_ms": float(np.median(p99_1)),
            "dual_branch_p50_ms": float(np.median(p50_2)),
            "dual_branch_p99_ms": float(np.median(p99_2)),
        }

    for cn in ["BB72", "BB144", "Tri108"]:
        cc = _code_builder(cn)
        lat[f"{cn}_ZakFrontEnd_it10"] = time_zak_dual(cc["Sx"], -cc["Sz"], 10)
        lat[f"{cn}_ZakFrontEnd_it6"] = time_zak_dual(cc["Sx"], -cc["Sz"], 6)

    for d_s in [7, 9]:
        H_Z, H_X, S_Z, S_X, L_Z, L_X = trB.build_dual_surface(d_s)
        nq_s = H_Z.shape[1]
        lat[f"Surface_d{d_s}_ZakFrontEnd_it6"] = time_zak_dual(S_X, -S_Z, 6)
        lat[f"Surface_d{d_s}_ZakFrontEnd_it10"] = time_zak_dual(S_X, -S_Z, 10)
        # Kalman K_g=25 per-round dual-branch
        rems_k = rng_lat.uniform(-0.88, 0.88, size=(d_s + 1, 200, nq_s))
        zk_cpp.kalman_zak_smoother_cpp(rems_k[:, :2, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
        l_k = []
        for s in range(200):
            ts = time.perf_counter()
            zk_cpp.kalman_zak_smoother_cpp(rems_k[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
            zk_cpp.kalman_zak_smoother_cpp(rems_k[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
            l_k.append(1000.0 * (time.perf_counter() - ts) / d_s)
        lat[f"Surface_d{d_s}_KalmanK25_dual_per_round_ms"] = {
            "p50_ms": float(np.median(l_k)), "p99_ms": float(np.percentile(l_k, 99)),
        }

    # Kalman K=25 on BB144 (T=6) dual-branch per round
    rems_bb = rng_lat.uniform(-0.88, 0.88, size=(7, 200, 144))
    zk_cpp.kalman_zak_smoother_cpp(rems_bb[:, :2, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
    l_kbb = []
    for s in range(200):
        ts = time.perf_counter()
        zk_cpp.kalman_zak_smoother_cpp(rems_bb[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
        zk_cpp.kalman_zak_smoother_cpp(rems_bb[:, s:s+1, :], 0.04, 0.06, 0.03, 0.01, 0.985, K_g=25)
        l_kbb.append(1000.0 * (time.perf_counter() - ts) / 6.0)
    lat["BB144_KalmanK25_dual_per_round_ms"] = {
        "p50_ms": float(np.median(l_kbb)), "p99_ms": float(np.percentile(l_kbb, 99)),
    }

    # Outer Decoder per-round dual-branch timing (BB144 T=6 at sigma=0.28 near ~1-5% LER, and Surface d=9 at gamma=0.026)
    cc144 = _code_builder("BB144")
    Mz144, _, _ = trA.build_spacetime_matrix(cc144["Hz"], 6)
    Mx144, _, _ = trA.build_spacetime_matrix(cc144["Hx"], 6)
    kap144 = _calibrate_kappas(cc144, 6, base_seed + 41)
    n_od = 100
    noise144 = _generate_paired_noise(rng_lat, cc144["Hz"].shape[0], cc144["Hx"].shape[0], 144, cc144["lz"], cc144["lx"], 6, n_od)
    sim144 = _run_yao_circuit_from_noise(noise144, cc144["Hx"], cc144["Hz"], cc144["Sx"], cc144["Sz"], cc144["lz"], cc144["lx"], 0.28, 6, n_od)
    pq144, fq144, pp144, fp144, yX144 = _run_zak_cleaner(sim144, cc144, kap144["signed"], 0.28, 6, True, 10, 0.45, trA, zk_cpp, kap144["signed"]["kX"] * 0.28)
    # Time BP-OSD outer decoder per round (both branches)
    t_od_bp = []
    dec_z = BpOsdDecoder(Mz144, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    dec_x = BpOsdDecoder(Mx144, error_rate=0.05, max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=7)
    # Build syndromes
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
    for s in range(n_od):
        ts = time.perf_counter()
        if np.any(Dz144[s]):
            dec_z.update_channel_probs(np.clip(pq144[s], 1e-10, 0.4999)); dec_z.decode(Dz144[s])
        if np.any(Dx144[s]):
            dec_x.update_channel_probs(np.clip(pp144[s], 1e-10, 0.4999)); dec_x.decode(Dx144[s])
        t_od_bp.append(1000.0 * (time.perf_counter() - ts) / 6.0)
    lat["BB144_Outer_BPOSD_MS0625_OSD7_dual_per_round_ms"] = {
        "sigma": 0.28, "p50_ms": float(np.median(t_od_bp)), "p99_ms": float(np.percentile(t_od_bp, 99)),
    }

    Mz_csr, Mx_csr = sparse.csr_matrix(Mz144, dtype=np.uint8), sparse.csr_matrix(Mx144, dtype=np.uint8)
    t_od_ry = []
    for s in range(50):
        ts = time.perf_counter()
        if np.any(Dz144[s]):
            r = relay_bp.RelayDecoderF64(Mz_csr, error_priors=np.ascontiguousarray(np.clip(pq144[s], 1e-10, 0.4999)), gamma0=0.125, pre_iter=80, num_sets=600, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5, seed=s)
            r.decode_detailed(Dz144[s])
        if np.any(Dx144[s]):
            r = relay_bp.RelayDecoderF64(Mx_csr, error_priors=np.ascontiguousarray(np.clip(pp144[s], 1e-10, 0.4999)), gamma0=0.125, pre_iter=80, num_sets=600, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5, seed=s + 1000)
            r.decode_detailed(Dx144[s])
        t_od_ry.append(1000.0 * (time.perf_counter() - ts) / 6.0)
    lat["BB144_Outer_CanonicalRelayBP5_dual_per_round_ms"] = {
        "sigma": 0.28, "p50_ms": float(np.median(t_od_ry)), "p99_ms": float(np.percentile(t_od_ry, 99)),
    }

    # PyMatching outer decoder on Surface d=7, d=9 dual-branch per round
    for d_s in [7, 9]:
        H_Z, H_X, _, _, L_Z, L_X = trB.build_dual_surface(d_s)
        Hz3, Fz3 = trB.build_3d_st(H_Z, L_Z, d_s)
        Hx3, Fx3 = trB.build_3d_st(H_X, L_X, d_s)
        w_z = rng_lat.uniform(1.0, 10.0, size=Hz3.shape[1])
        w_x = rng_lat.uniform(1.0, 10.0, size=Hx3.shape[1])
        dz_vec = (rng_lat.random((100, Hz3.shape[0])) < 0.08).astype(np.uint8)
        dx_vec = (rng_lat.random((100, Hx3.shape[0])) < 0.08).astype(np.uint8)
        t_pm = []
        for s in range(100):
            ts = time.perf_counter()
            pymatching.Matching.from_check_matrix(Hz3, weights=w_z, faults_matrix=Fz3).decode(dz_vec[s])
            pymatching.Matching.from_check_matrix(Hx3, weights=w_x, faults_matrix=Fx3).decode(dx_vec[s])
            t_pm.append(1000.0 * (time.perf_counter() - ts) / d_s)
        lat[f"Surface_d{d_s}_Outer_PyMatching_dual_per_round_ms"] = {
            "p50_ms": float(np.median(t_pm)), "p99_ms": float(np.percentile(t_pm, 99)),
        }

    return {
        "miscalibration": miscal,
        "cf_firing_curve": cf_curve,
        "cf_gated_actual_path": cf_gated_ler,
        "latency_x86_64": lat,
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
        },
        "elapsed_sec": time.perf_counter() - t0,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=600)
def worker_calibrate_kappas(specs: List[Tuple[str, int, int, float, bool]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    import scipy, ldpc, pymatching

    out = {}
    for code_name, T, seed, ec, inter in specs:
        c = _code_builder(code_name)
        key = f"{code_name}_T{T}_ec{ec:.2f}_inter{int(inter)}"
        out[key] = _calibrate_kappas(c, T, seed, ec=ec, interleaved=inter)
    return {
        "kappas": out,
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "ldpc": getattr(ldpc, "__version__", "2.4.1"),
            "pymatching": pymatching.__version__,
        },
        "elapsed_sec": time.perf_counter() - t0,
    }


def _cost_usd(total_cpu_sec: float, gib: float = 1.0) -> float:
    return float(total_cpu_sec * (MODAL_VCPU_RATE + MODAL_GIB_RATE * gib))


@app.local_entrypoint()
def main(sweep: str = "all"):
    sys.path.insert(0, HERE)
    import numpy as np
    import v2_metrics as vm

    with open(PLAN_PATH) as f:
        plan = json.load(f)

    def run_sw2():
        print("=== SWEEP 2: Noisy EC (ec in {0, 0.25, 0.5, 1.0}) + Interleaved Schedule Separation ===", flush=True)
        cfg = plan["sw2_noisy_ec_and_interleaved"]
        cal_specs = []
        for cn in cfg["codes"]:
            for ec_s in cfg["noisy_ec_levels"]:
                cal_specs.append((cn, cfg["T"], cfg["base_seed"] + int(float(ec_s) * 100), float(ec_s), False))
            cal_specs.append((cn, cfg["T"], cfg["base_seed"] + 999, 0.0, True))
        cal_res = worker_calibrate_kappas.remote(cal_specs)
        total_sec = cal_res["elapsed_sec"]
        kaps = cal_res["kappas"]

        tasks = []
        for ec_s, grid in cfg["noisy_ec_levels"].items():
            ec_v = float(ec_s)
            for cn in cfg["codes"]:
                kkey = f"{cn}_T{cfg['T']}_ec{ec_v:.2f}_inter0"
                for sig in grid:
                    tasks.append({
                        "mode": "noisy_ec", "code": cn, "T": cfg["T"], "ec": ec_v,
                        "sigma": sig, "n_shots": cfg["n_shots_per_point"],
                        "base_seed": cfg["base_seed"], "kappas": kaps[kkey],
                    })
        for cn in cfg["codes"]:
            kkey = f"{cn}_T{cfg['T']}_ec0.00_inter1"
            for sig in cfg["interleaved_separation"]["sigmas"]:
                tasks.append({
                    "mode": "interleaved", "code": cn, "T": cfg["T"], "ec": 0.0,
                    "sigma": sig, "n_shots": cfg["n_shots_per_point"],
                    "base_seed": cfg["base_seed"], "kappas": kaps[kkey],
                })

        print(f"Dispatching {len(tasks)} Sweep-2 Modal tasks...", flush=True)
        raw = list(worker_sw2_point.map(tasks))
        total_sec += sum(r["elapsed_sec"] for r in raw)

        # Aggregate noisy_ec & interleaved with paired bootstrap CIs
        noisy_out = {}
        for ec_s, grid in cfg["noisy_ec_levels"].items():
            ec_v = float(ec_s)
            by_code = {cn: {arm: [] for arm in cfg["noisy_ec_arms"]} for cn in cfg["codes"]}
            bits = {cn: {arm: [] for arm in cfg["noisy_ec_arms"]} for cn in cfg["codes"]}
            for cn in cfg["codes"]:
                for sig in grid:
                    rec = next(r for r in raw if r["mode"] == "noisy_ec" and r["code"] == cn and abs(r["ec"] - ec_v) < 1e-6 and abs(r["sigma"] - sig) < 1e-6)
                    for arm in cfg["noisy_ec_arms"]:
                        arr = np.asarray(rec["fails"][arm], dtype=np.uint8)
                        by_code[cn][arm].append(float(np.mean(arr)))
                        bits[cn][arm].append(arr)
            crossings, boot_c = {}, {}
            fixed10, boot_10 = {}, {}
            for arm in cfg["noisy_ec_arms"]:
                crossings[arm], boot_c[arm] = vm.bootstrap_crossing(grid, bits["BB72"][arm], bits["BB144"][arm])
                fixed10[arm], boot_10[arm] = vm.bootstrap_fixed_ler(grid, bits["BB144"][arm], 0.10)
            diffs_10 = {
                "KoszulZak_minus_UnsignedRelabel": vm.bootstrap_diff_summary(fixed10["KoszulZak"]["point"], boot_10["KoszulZak"], fixed10["Unsigned_Relabel_Analog"]["point"], boot_10["Unsigned_Relabel_Analog"]),
                "KoszulAnalog_minus_UnsignedRelabel": vm.bootstrap_diff_summary(fixed10["Koszul_Analog"]["point"], boot_10["Koszul_Analog"], fixed10["Unsigned_Relabel_Analog"]["point"], boot_10["Unsigned_Relabel_Analog"]),
                "KoszulZak_minus_KoszulAnalog": vm.bootstrap_diff_summary(fixed10["KoszulZak"]["point"], boot_10["KoszulZak"], fixed10["Koszul_Analog"]["point"], boot_10["Koszul_Analog"]),
            }
            noisy_out[ec_s] = {
                "sigmas": grid, "ler": by_code,
                "kappas": {cn: kaps[f"{cn}_T{cfg['T']}_ec{ec_v:.2f}_inter0"] for cn in cfg["codes"]},
                "BB144_fixed_10pct_dB": fixed10,
                "BB144_fixed_10pct_diffs_dB": diffs_10,
                "BB72v144_crossing_dB": crossings,
            }

        igrid = cfg["interleaved_separation"]["sigmas"]
        i_arms = ["Yao_Analog", "Unsigned_Relabel_Analog", "Koszul_Analog", "KoszulZak"]
        i_ler = {cn: {arm: [] for arm in i_arms} for cn in cfg["codes"]}
        i_bits = {cn: {arm: [] for arm in i_arms} for cn in cfg["codes"]}
        for cn in cfg["codes"]:
            for sig in igrid:
                rec = next(r for r in raw if r["mode"] == "interleaved" and r["code"] == cn and abs(r["sigma"] - sig) < 1e-6)
                for arm in i_arms:
                    arr = np.asarray(rec["fails"][arm], dtype=np.uint8)
                    i_ler[cn][arm].append(float(np.mean(arr)))
                    i_bits[cn][arm].append(arr)
        i_f10, i_b10 = {}, {}
        for arm in i_arms:
            i_f10[arm], i_b10[arm] = vm.bootstrap_fixed_ler(igrid, i_bits["BB144"][arm], 0.10)
        inter_out = {
            "sigmas": igrid, "ler": i_ler,
            "kappas": {cn: kaps[f"{cn}_T{cfg['T']}_ec0.00_inter1"] for cn in cfg["codes"]},
            "BB144_fixed_10pct_dB": i_f10,
            "BB144_fixed_10pct_diffs_dB": {
                "KoszulAnalog_minus_UnsignedRelabel": vm.bootstrap_diff_summary(i_f10["Koszul_Analog"]["point"], i_b10["Koszul_Analog"], i_f10["Unsigned_Relabel_Analog"]["point"], i_b10["Unsigned_Relabel_Analog"]),
                "KoszulZak_minus_UnsignedRelabel": vm.bootstrap_diff_summary(i_f10["KoszulZak"]["point"], i_b10["KoszulZak"], i_f10["Unsigned_Relabel_Analog"]["point"], i_b10["Unsigned_Relabel_Analog"]),
            },
        }
        res_obj = {
            "plan_id": plan["plan_id"],
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "env": cal_res["env"],
            "n_shots_per_point": cfg["n_shots_per_point"],
            "noisy_ec": noisy_out,
            "interleaved": inter_out,
            "modal_compute": {"vcpu_seconds": total_sec, "gib_seconds": total_sec, "est_cost_usd": _cost_usd(total_sec, 1.0)},
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"SAVED {out_p} | CPU-sec={total_sec:.1f} | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)

    def run_sw3():
        print("=== SWEEP 3: High-Stat 3D Surface-GKP Pure Loss (d=3,5,7,9; N=5k/10k; IndSoft_Passive + Exact QL Active) ===", flush=True)
        cfg = plan["sw3_surface_loss"]
        gammas = cfg["gamma_grid"]
        ds = cfg["distances"]
        n_by_d = {int(k): int(v) for k, v in cfg["n_shots_by_d"].items()}
        shards_by_d = {3: 5, 5: 5, 7: 10, 9: 20}  # 1000/1000/1000/500 shots per shard
        tasks = []
        for g in gammas:
            for d in ds:
                n_sh_tot = n_by_d[d]
                ns = shards_by_d[d]
                per = n_sh_tot // ns
                for sid in range(ns):
                    tasks.append({"d": d, "gamma": g, "shard_id": sid, "n_shots": per, "base_seed": cfg["base_seed"]})
        print(f"Dispatching {len(tasks)} Sweep-3 Modal tasks...", flush=True)
        raw = list(worker_sw3_surface_shard.map(tasks))
        total_sec = sum(r["elapsed_sec"] for r in raw)

        all_arms = cfg["passive_arms"] + cfg["active_exact_ql_arms"]
        ler = {arm: {str(d): [] for d in ds} for arm in all_arms}
        counts = {arm: {str(d): [] for d in ds} for arm in all_arms}
        bits = {arm: {d: [] for d in ds} for arm in all_arms}
        for g in gammas:
            for d in ds:
                shards = sorted([r for r in raw if r["d"] == d and abs(r["gamma"] - g) < 1e-9], key=lambda x: x["shard_id"])
                for arm in all_arms:
                    arr = np.concatenate([np.asarray(s["fails"][arm], dtype=np.uint8) for s in shards])
                    bits[arm][d].append(arr)
                    ler[arm][str(d)].append(float(np.mean(arr)))
                    counts[arm][str(d)].append({"k": int(np.sum(arr)), "n": int(len(arr))})

        pairs = [("d3v9", 3, 9), ("d5v9", 5, 9), ("d7v9", 7, 9), ("d5v7", 5, 7)]
        crossings = {arm: {} for arm in all_arms}
        boot_c = {arm: {} for arm in all_arms}
        for arm in all_arms:
            for pname, d1, d2 in pairs:
                crossings[arm][pname], boot_c[arm][pname] = vm.bootstrap_crossing(gammas, bits[arm][d1], bits[arm][d2], to_db=False)

        diff_vs_indsoft_passive = {}
        for arm in ["Passive_Spacetime_KalmanZak_3D", "SpatialOnly_3D_Passive", "TemporalOnly_3D_Passive", "GaussianLinear_3D_Passive", "NLP_Hard_3D_Passive"]:
            diff_vs_indsoft_passive[arm] = {}
            for pname, _, _ in pairs:
                diff_vs_indsoft_passive[arm][pname] = vm.bootstrap_diff_summary(
                    crossings[arm][pname]["point"], boot_c[arm][pname],
                    crossings["IndSoft_3D_Passive"][pname]["point"], boot_c["IndSoft_3D_Passive"][pname],
                )

        # Fixed-gamma LER comparisons at d=9 for gamma=0.024, 0.028, 0.030
        fixed_gamma_d9 = {}
        for g_tgt in [0.024, 0.028, 0.030]:
            idx = gammas.index(g_tgt)
            fixed_gamma_d9[f"{g_tgt:.3f}"] = {
                "Passive_Spacetime_KalmanZak_3D_vs_IndSoft_3D_Passive": vm.fisher_ablation_test(
                    bits["Passive_Spacetime_KalmanZak_3D"][9][idx], bits["IndSoft_3D_Passive"][9][idx]
                ),
                "Passive_Spacetime_KalmanZak_3D_vs_SpatialOnly_3D_Passive": vm.fisher_ablation_test(
                    bits["Passive_Spacetime_KalmanZak_3D"][9][idx], bits["SpatialOnly_3D_Passive"][9][idx]
                ),
                "Passive_Spacetime_KalmanZak_3D_vs_TemporalOnly_3D_Passive": vm.fisher_ablation_test(
                    bits["Passive_Spacetime_KalmanZak_3D"][9][idx], bits["TemporalOnly_3D_Passive"][9][idx]
                ),
                "Passive_Spacetime_KalmanZak_3D_vs_NLP_Hard_3D_Passive": vm.fisher_ablation_test(
                    bits["Passive_Spacetime_KalmanZak_3D"][9][idx], bits["NLP_Hard_3D_Passive"][9][idx]
                ),
                "ActiveAPL_ExactQL_vs_IndSoft_ExactQL": vm.fisher_ablation_test(
                    bits["ActiveAPL_ExactQL_Spacetime_KalmanZak_3D"][9][idx], bits["IndSoft_ExactQL_3D_Active"][9][idx]
                ),
            }

        res_obj = {
            "plan_id": plan["plan_id"],
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "steane_model_scope": cfg["steane_model_scope"],
            "active_amplifier_model": cfg["active_amplifier_model"],
            "squeezing_db": cfg["squeezing_db"],
            "gammas": gammas,
            "distances": ds,
            "n_shots_by_d": cfg["n_shots_by_d"],
            "ler": ler,
            "counts": counts,
            "crossings_pct": crossings,
            "diff_pct_vs_IndSoft_3D_Passive": diff_vs_indsoft_passive,
            "fixed_gamma_d9_fisher": fixed_gamma_d9,
            "modal_compute": {"vcpu_seconds": total_sec, "gib_seconds": total_sec, "est_cost_usd": _cost_usd(total_sec, 1.0)},
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"SAVED {out_p} | CPU-sec={total_sec:.1f} | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)

    def run_sw4():
        print("=== SWEEP 4: Controls (Near-Threshold Miscal + Real CF Gate) & x86_64 Accuracy-Matched Latency ===", flush=True)
        cfg = plan["sw4_controls_latency"]
        res = worker_sw4_controls_and_x86_latency.remote(cfg["base_seed"])
        total_sec = res["elapsed_sec"]
        res_obj = {
            "plan_id": plan["plan_id"],
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **res,
            "modal_compute": {"vcpu_seconds": total_sec, "gib_seconds": total_sec, "est_cost_usd": _cost_usd(total_sec, 1.0)},
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"SAVED {out_p} | CPU-sec={total_sec:.1f} | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)

    def run_sw1():
        print("=== SWEEP 1: Full Paired High-Stat qLDPC Suite (BB18/72/144 + Tri48/84/108; T=6 & T=d; N=2,000) ===", flush=True)
        cfg = plan["sw1_qldpc_main"]
        cal_specs = []
        all_specs = {**cfg["bb_specs"], **cfg["tricycle_specs"]}
        for cn, sp in all_specs.items():
            for T in sp["T_list"]:
                cal_specs.append((cn, T, cfg["kappa_calibration"]["seed"] + T, 0.0, False))
        cal_res = worker_calibrate_kappas.remote(cal_specs)
        total_sec = cal_res["elapsed_sec"]
        kaps = cal_res["kappas"]

        n_tot = cfg["n_shots_per_point"]
        n_shards = cfg["shards_per_point"]
        per = n_tot // n_shards
        grids = cfg["sigma_grids"]

        def grid_for(cn: str, T: int, gkind: str) -> List[float]:
            if cn.startswith("BB"):
                if T == 6:
                    return grids["bb_T6_baseline"] if gkind == "baseline" else grids["bb_T6_advanced"]
                return grids["bb_Td_baseline"] if gkind == "baseline" else grids["bb_Td_advanced"]
            return grids["tri_baseline"] if gkind == "baseline" else grids["tri_advanced"]

        tasks = []
        for cn, sp in all_specs.items():
            for T in sp["T_list"]:
                kkey = f"{cn}_T{T}_ec0.00_inter0"
                for gkind in ("baseline", "advanced"):
                    for sig in grid_for(cn, T, gkind):
                        for sid in range(n_shards):
                            tasks.append({
                                "code": cn, "T": T, "grid_kind": gkind, "sigma": sig,
                                "shard_id": sid, "n_shots": per, "base_seed": cfg["base_seed"],
                                "kappas": kaps[kkey],
                            })

        print(f"Dispatching {len(tasks)} Sweep-1 Modal shards (2,000 paired shots/point)...", flush=True)
        raw = list(worker_sw1_shard.map(tasks))
        total_sec += sum(r["elapsed_sec"] for r in raw)

        # Group shards cleanly
        grouped: Dict[Tuple[str, int, str, float], List[dict]] = {}
        for r in raw:
            key = (r["code"], r["T"], r["grid_kind"], r["sigma"])
            grouped.setdefault(key, []).append(r)

        # Build per-code-T summary + bit arrays
        ler_store: Dict[str, Any] = {}
        conv_store: Dict[str, Any] = {}
        counts_store: Dict[str, Any] = {}
        bits_store: Dict[Tuple[str, int, str, str], List[np.ndarray]] = {}

        for cn, sp in all_specs.items():
            for T in sp["T_list"]:
                ct_key = f"{cn}_T{T}"
                ler_store[ct_key] = {}
                conv_store[ct_key] = {}
                counts_store[ct_key] = {}
                for gkind in ("baseline", "advanced"):
                    g = grid_for(cn, T, gkind)
                    arms_here = cfg["arms"]["baseline_grid"] if gkind == "baseline" else (
                        ["Yao_Analog_RepoCfg"] + cfg["arms"]["advanced_grid"] + ([cfg["arms"]["tricycle_extra_ablation_arm"]] if cn.startswith("Tri") else [])
                    )
                    for arm in arms_here:
                        arm_key = f"{arm}" if (gkind == "baseline" or arm != "Yao_Analog_RepoCfg") else "Yao_Analog_RepoCfg_advgrid"
                        ler_store[ct_key][arm_key] = {"sigmas": g, "ler": []}
                        conv_store[ct_key][arm_key] = {"sigmas": g, "conv_rate": []}
                        counts_store[ct_key][arm_key] = []
                        bits_store[(cn, T, gkind, arm)] = []
                        for sig in g:
                            shs = sorted(grouped[(cn, T, gkind, sig)], key=lambda x: x["shard_id"])
                            f_arr = np.concatenate([np.asarray(s["fails"][arm], dtype=np.uint8) for s in shs])
                            c_arr = np.concatenate([np.asarray(s["conv"][arm], dtype=np.uint8) for s in shs])
                            bits_store[(cn, T, gkind, arm)].append(f_arr)
                            ler_store[ct_key][arm_key]["ler"].append(float(np.mean(f_arr)))
                            conv_store[ct_key][arm_key]["conv_rate"].append(float(np.mean(c_arr)))
                            counts_store[ct_key][arm_key].append({"sigma": sig, "k": int(np.sum(f_arr)), "n": int(len(f_arr)), "conv": int(np.sum(c_arr))})

        # PRIMARY METRIC: Fixed-LER (10% and 1%) squeezing for BB144 (T=6 and T=12) and Tri108 (T=6 [=d])
        fixed_ler_summary = {}
        for label, cn, T in [("BB144_T6", "BB144", 6), ("BB144_T12", "BB144", 12), ("Tri108_T6", "Tri108", 6)]:
            fixed_ler_summary[label] = {}
            for tgt in [0.10, 0.01]:
                tkey = f"LER_{int(round(tgt * 100))}pct"
                arm_res, arm_boot = {}, {}
                for gkind, arms_list in [("baseline", cfg["arms"]["baseline_grid"]), ("advanced", cfg["arms"]["advanced_grid"])]:
                    g = grid_for(cn, T, gkind)
                    for arm in arms_list:
                        arm_res[arm], arm_boot[arm] = vm.bootstrap_fixed_ler(g, bits_store[(cn, T, gkind, arm)], tgt)
                # Key paired/unpaired differences (remember: within same gkind, identical bootstrap seed = paired; across gkind, independent bootstrap!)
                diffs = {}
                comp_pairs = [
                    ("KoszulZak", "Yao_Analog_RepoCfg"),
                    ("KoszulZak", "Yao_Analog_ExactYao"),
                    ("KoszulZak", "Yao_Analog_TunedMS"),
                    ("KoszulZak", "Yao_Analog_CanonicalRelayBP5"),
                    ("KoszulZak", "Unsigned_Relabel_Analog"),
                    ("KoszulZak", "Koszul_Analog"),
                    ("KoszulZak", "PureZak_Unsigned"),
                    ("Koszul_Analog", "Unsigned_Relabel_Analog"),
                    ("KoszulZak_CanonicalRelayBP5", "Unsigned_Relabel_CanonicalRelayBP5"),
                    ("KoszulZak_CanonicalRelayBP5", "Yao_Analog_CanonicalRelayBP5"),
                    ("Unsigned_Relabel_Analog", "Yao_Analog_RepoCfg"),
                ]
                for a, b in comp_pairs:
                    diffs[f"{a}_minus_{b}"] = vm.bootstrap_diff_summary(arm_res[a]["point"], arm_boot[a], arm_res[b]["point"], arm_boot[b])
                fixed_ler_summary[label][tkey] = {"arms": arm_res, "diffs_dB": diffs}

        # SECONDARY METRIC: Unified finite-size crossings at T=6 and T=d
        cross_summary = {}
        cross_specs = [
            ("BB_T6", [("BB18v144", "BB18", 6, "BB144", 6), ("BB72v144", "BB72", 6, "BB144", 6)]),
            ("BB_Td", [("BB18v144_Td", "BB18", 4, "BB144", 12), ("BB72v144_Td", "BB72", 6, "BB144", 12)]),
            ("Tri_T6", [("Tri48v108", "Tri48", 6, "Tri108", 6), ("Tri84v108", "Tri84", 6, "Tri108", 6)]),
            ("Tri_Td", [("Tri48v108_Td", "Tri48", 4, "Tri108", 6), ("Tri84v108_Td", "Tri84", 5, "Tri108", 6)]),
        ]
        for grp_name, plist in cross_specs:
            cross_summary[grp_name] = {}
            for pname, c1, t1, c2, t2 in plist:
                p_res, p_boot = {}, {}
                for gkind, arms_list in [("baseline", cfg["arms"]["baseline_grid"]), ("advanced", cfg["arms"]["advanced_grid"])]:
                    g1 = grid_for(c1, t1, gkind)
                    g2 = grid_for(c2, t2, gkind)
                    # Intersect grids cleanly (e.g. BB72 T=6 vs BB144 T=12 share common sigmas!)
                    common = sorted(set(g1).intersection(set(g2)))
                    idx1 = [g1.index(x) for x in common]
                    idx2 = [g2.index(x) for x in common]
                    for arm in arms_list:
                        b1 = [bits_store[(c1, t1, gkind, arm)][i] for i in idx1]
                        b2 = [bits_store[(c2, t2, gkind, arm)][i] for i in idx2]
                        p_res[arm], p_boot[arm] = vm.bootstrap_crossing(common, b1, b2)
                p_diffs = {}
                for a, b in [
                    ("KoszulZak", "Yao_Analog_RepoCfg"),
                    ("KoszulZak", "Yao_Analog_ExactYao"),
                    ("KoszulZak", "Yao_Analog_CanonicalRelayBP5"),
                    ("KoszulZak", "Unsigned_Relabel_Analog"),
                    ("KoszulZak", "Koszul_Analog"),
                    ("KoszulZak", "PureZak_Unsigned"),
                    ("Koszul_Analog", "Unsigned_Relabel_Analog"),
                    ("KoszulZak_CanonicalRelayBP5", "Unsigned_Relabel_CanonicalRelayBP5"),
                    ("KoszulZak_CanonicalRelayBP5", "Yao_Analog_CanonicalRelayBP5"),
                ]:
                    p_diffs[f"{a}_minus_{b}"] = vm.bootstrap_diff_summary(p_res[a]["point"], p_boot[a], p_res[b]["point"], p_boot[b])
                cross_summary[grp_name][pname] = {"arms": p_res, "diffs_dB": p_diffs}

        # 2x2 ABLATION TABLE + Fisher exact tests (Audit #2 B1 + Unsigned_Relabel_Analog!)
        ablation_2x2 = {}
        ab_specs = [
            ("BB72", 6, [0.25, 0.28, 0.31]),
            ("BB144", 6, [0.25, 0.28, 0.31]),
            ("Tri48", 6, [0.16, 0.19, 0.22]),
            ("Tri108", 6, [0.16, 0.19, 0.22]),
        ]
        for cn, T, sigs in ab_specs:
            g = grid_for(cn, T, "advanced")
            ablation_2x2[cn] = {}
            for sig in sigs:
                idx = g.index(sig)
                cells = {
                    "Unsigned_Analog": bits_store[(cn, T, "advanced", "Yao_Analog_RepoCfg")][idx],
                    "Unsigned_Relabel_Analog": bits_store[(cn, T, "advanced", "Unsigned_Relabel_Analog")][idx],
                    "Signed_Koszul_Analog": bits_store[(cn, T, "advanced", "Koszul_Analog")][idx],
                    "Unsigned_PureZak": bits_store[(cn, T, "advanced", "PureZak_Unsigned")][idx],
                    "Signed_KoszulZak": bits_store[(cn, T, "advanced", "KoszulZak")][idx],
                }
                if cn.startswith("Tri"):
                    cells["Unsigned_PureZak_d045_it10"] = bits_store[(cn, T, "advanced", "PureZak_Unsigned_d045_it10")][idx]
                ablation_2x2[cn][f"{sig:.2f}"] = {
                    "counts": {k: {"k": int(np.sum(v)), "n": int(len(v)), "ler": float(np.mean(v))} for k, v in cells.items()},
                    "fisher": {
                        "KoszulZak_vs_PureZak": vm.fisher_ablation_test(cells["Signed_KoszulZak"], cells["Unsigned_PureZak"]),
                        "KoszulZak_vs_KoszulAnalog": vm.fisher_ablation_test(cells["Signed_KoszulZak"], cells["Signed_Koszul_Analog"]),
                        "KoszulZak_vs_UnsignedRelabel": vm.fisher_ablation_test(cells["Signed_KoszulZak"], cells["Unsigned_Relabel_Analog"]),
                        "KoszulAnalog_vs_UnsignedRelabel": vm.fisher_ablation_test(cells["Signed_Koszul_Analog"], cells["Unsigned_Relabel_Analog"]),
                        "PureZak_vs_UnsignedRelabel": vm.fisher_ablation_test(cells["Unsigned_PureZak"], cells["Unsigned_Relabel_Analog"]),
                    },
                }

        res_obj = {
            "plan_id": plan["plan_id"],
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "env": cal_res["env"],
            "n_shots_per_point": n_tot,
            "kappas": kaps,
            "ler": ler_store,
            "conv_rates": conv_store,
            "counts": counts_store,
            "fixed_ler_primary": fixed_ler_summary,
            "finite_size_crossings_secondary": cross_summary,
            "ablation_2x2_fisher": ablation_2x2,
            "modal_compute": {"vcpu_seconds": total_sec, "gib_seconds": total_sec, "est_cost_usd": _cost_usd(total_sec, 1.0)},
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"SAVED {out_p} | CPU-sec={total_sec:.1f} | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)

    if sweep in ("all", "sw2"):
        run_sw2()
    if sweep in ("all", "sw3"):
        run_sw3()
    if sweep in ("all", "sw4"):
        run_sw4()
    if sweep in ("all", "sw1"):
        run_sw1()
