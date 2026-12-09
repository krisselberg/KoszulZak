#!/usr/bin/env python3
"""
Modal serverless runner for KoszulZak v2.1 frozen plan (commit 9a78334):
  - exp1: Unsigned_Relabel_Zak hybrid arm ((0.45,10) & (0.80,20)) vs KoszulZak & PureZak
          across Tri48 (T=6,4), Tri108 (T=6), BB72 (T=6), BB144 (T=6,12) in seq_ec0,
          plus BB72/BB144 (T=6) in seq_ec1 and interleaved_ec0 (N=2,000 paired shots/point).
  - exp2: Bidirectional Steane conjugate-quadrature back-action 3D Surface-GKP
          (d=3,5,7,9; T=d; N=4,000/5,000 paired shots/point; untuned v2 passive decoders).

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run benchmarks/modal_v2_1_runner.py --exp exp1
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run benchmarks/modal_v2_1_runner.py --exp exp2
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PLAN_PATH = os.path.join(HERE, "plan_v2_1_hybrid.json")
RESULTS_DIR = os.path.join(ROOT, "results")

MODAL_VCPU_RATE = 0.0000131
MODAL_GIB_RATE = 0.00000222

app = modal.App("koszulzak-v2-1-hybrid")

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
    .add_local_file(os.path.join(HERE, "modal_v2_sweeps.py"), "/app/modal_v2_sweeps.py", copy=True)
    .run_commands("g++ -O3 -std=c++17 -shared -fPIC /app/spacetime_zakkalman_core.cpp -o /app/libspacetime_zk.so")
)


def _decode_relabel_zak_x_branch(c, sim_u, kap_u, sig: float, T: int, n_iters: int, damp: float, trA, zk_cpp, m2, use_zero_flip_analog_sanity: bool = False):
    """
    Exact Unsigned_Relabel_Zak X-branch (Z-errors) on the UNSIGNED circuit:
      - Relabelled X-check: z_t = rem_yX[t] + rem_p[t+1] @ Hx^T (mod sqrt(pi))
      - Data p priors & flips from Zak-BP on DualGraphCSR(-Hz)
      - Exact syndrome update for _relabel_matrix(Hx, T):
          y_adj[t] = y_rel[t] ^ ((cum[t+1] @ Hx.T) % 2) for t < T
          y_fin_adj = y_X_fin ^ ((cum[T] @ Hx.T) % 2)
      - Decode with _relabel_matrix(Hx, T) via RepoCfg BP-OSD and XOR cum[T] back.
    When use_zero_flip_analog_sanity=True, uses analog priors & zero flips -> MUST match Unsigned_Relabel_Analog shot-for-shot!
    """
    import numpy as np

    SP = math.sqrt(math.pi)
    Hx = c["Hx"]
    Hxf = Hx.astype(float)
    Hzf = c["Hz"].astype(float)
    nsh, n_q = sim_u["EZ"].shape

    z = np.stack([sim_u["rem_yX"][t] + sim_u["rem_p"][t + 1] @ Hxf.T for t in range(T)])
    k = np.rint(z / SP).astype(np.int64)
    zc = z - k * SP
    y_rel = sim_u["y_X_bin"] ^ (np.abs(k) % 2).astype(np.uint8)

    pp_list = [trA.p_ana_gkp(sim_u["rem_p"][0], kap_u["k0"] * sig)]
    fp_list = [np.zeros((nsh, n_q), dtype=np.uint8)]
    if use_zero_flip_analog_sanity:
        for t in range(1, T + 1):
            kp_t = kap_u["kp"] if t < T else kap_u["kpT"]
            pp_list.append(trA.p_ana_gkp(sim_u["rem_p"][t], kp_t * sig))
            fp_list.append(np.zeros((nsh, n_q), dtype=np.uint8))
    else:
        csrz_u = zk_cpp.DualGraphCSR(-Hzf)
        for t in range(1, T + 1):
            si_p = (kap_u["k_ind_p"] if t < T else kap_u["k_ind_pT"]) * sig
            _, _, pp_t, fp_t = zk_cpp.zak_dual_ancilla_bp_cpp(sim_u["rem_p"][t], csrz_u, 1.0 * sig, si_p, n_iters=n_iters, damp=damp)
            pp_list.append(pp_t)
            fp_list.append(fp_t)

    cum = np.cumsum(np.stack(fp_list, axis=0), axis=0) % 2  # (T+1, nsh, n_q)
    y_adj = y_rel.copy()
    for t in range(T):
        y_adj[t] ^= ((cum[t + 1] @ Hx.T) % 2)
    y_fin_adj = sim_u["y_X_fin"] ^ ((cum[T] @ Hx.T) % 2)

    f = lambda a: a.transpose(1, 0, 2).reshape(nsh, -1)
    p_all = np.concatenate([
        f(np.stack(pp_list, axis=0)),
        f(trA.p_ana_gkp(zc, kap_u["kX_relabel"] * sig)),
    ], axis=1)
    M_rel = m2._relabel_matrix(Hx, T)
    e_res, conv = m2._decode_branch(M_rel, Hx, y_adj, y_fin_adj, p_all, T, "RepoCfg", flips_data_list=None)
    e_out = (e_res ^ cum[T]).astype(np.uint8)
    return e_out, conv


@app.function(image=image, cpu=1.0, memory=1024, timeout=600, max_containers=80)
def worker_calibrate_and_sanity(specs: List[Tuple[str, int, int, float, bool]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import importlib.metadata
    import platform
    import numpy as np
    import scipy, ldpc, pymatching
    import run_wave2_trackA_yuan_universal as trA
    import zk_cpp
    import modal_v2_sweeps as m2

    kaps = {}
    for cn, T, seed, ec, inter in specs:
        c = m2._code_builder(cn)
        key = f"{cn}_T{T}_ec{ec:.2f}_inter{int(inter)}"
        kaps[key] = m2._calibrate_kappas(c, T, seed, ec=ec, interleaved=inter)

    # Mandatory shot-for-shot sanity check: zero-flip analog mode of Relabel+Zak == Unsigned_Relabel_Analog
    sanity_report = {}
    for cn, sig in [("BB72", 0.25), ("Tri48", 0.19)]:
        c = m2._code_builder(cn)
        T = 6
        n_s = 200
        rng = np.random.default_rng(2026120977 + (0 if cn == "BB72" else 1))
        noise = m2._generate_paired_noise(rng, c["Hz"].shape[0], c["Hx"].shape[0], c["Hx"].shape[1], c["lz"], c["lx"], T, n_s, ec=0.0)
        sim_u = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Hx"].astype(float), c["Hz"].astype(float), c["lz"], c["lx"], sig, T, n_s, ec=0.0)
        kap_u = kaps[f"{cn}_T6_ec0.00_inter0"]["unsigned"]
        eZ_ref, _ = m2._decode_relabel_branch(c, sim_u, kap_u, sig, T, "RepoCfg", trA)
        eZ_chk, _ = _decode_relabel_zak_x_branch(c, sim_u, kap_u, sig, T, 10, 0.45, trA, zk_cpp, m2, use_zero_flip_analog_sanity=True)
        exact_matches = int(np.sum(np.all(eZ_ref == eZ_chk, axis=1)))
        assert exact_matches == n_s, f"Sanity check FAILED on {cn}: {exact_matches}/{n_s}"
        sanity_report[cn] = f"{exact_matches}/{n_s} shot-for-shot identical"

    return {
        "kappas": kaps,
        "sanity_check": sanity_report,
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "ldpc": getattr(ldpc, "__version__", importlib.metadata.version("ldpc")),
            "pymatching": pymatching.__version__,
            "relay_bp": importlib.metadata.version("relay-bp"),
        },
        "elapsed_sec": time.perf_counter() - t0,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=600, max_containers=80)
def worker_exp1_hybrid_shard(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    import run_wave2_trackA_yuan_universal as trA
    import zk_cpp
    import modal_v2_sweeps as m2

    regime = task["regime"]
    cn = task["code"]
    T = int(task["T"])
    ec = float(task["ec"])
    inter = bool(task["interleaved"])
    sig = float(task["sigma"])
    shard_id = int(task["shard_id"])
    n_sh = int(task["n_shots"])
    base_seed = int(task["base_seed"])
    kap_u, kap_s = task["kappas"]["unsigned"], task["kappas"]["signed"]

    c = m2._code_builder(cn)
    Mz, _, _ = trA.build_spacetime_matrix(c["Hz"], T)
    Mx, _, _ = trA.build_spacetime_matrix(c["Hx"], T)
    reg_idx = ["seq_ec0", "seq_ec1", "interleaved_ec0"].index(regime)
    code_idx = ["BB72", "BB144", "Tri48", "Tri108"].index(cn)
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, reg_idx, code_idx, T, int(round(sig * 10000)), shard_id]))

    mz, n = c["Hz"].shape
    mx = c["Hx"].shape[0]
    noise = m2._generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_sh, ec=ec)
    Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
    sim_u = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], sig, T, n_sh, ec=ec, interleaved=inter)
    sim_s = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], sig, T, n_sh, ec=ec, interleaved=inter)

    pq_u, _ = m2._build_priors(sim_u, T, kap_u, sig, trA)
    out_fails: Dict[str, List[int]] = {}

    # 1. Unsigned_Relabel_Analog
    eX_ua, cX_ua = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "RepoCfg")
    eZ_ra, cZ_ra = m2._decode_relabel_branch(c, sim_u, kap_u, sig, T, "RepoCfg", trA)
    out_fails["Unsigned_Relabel_Analog"] = m2._score_per_shot(sim_u, eX_ua, eZ_ra, cX_ua, cZ_ra, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 2 & 4. PureZak(0.45,10) AND Unsigned_Relabel_Zak(0.45,10) (share identical q-branch eX_pz45!)
    pq_45, fq_45, pp_45, fp_45, yX_45 = m2._run_zak_cleaner(sim_u, c, kap_u, sig, T, False, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
    eX_45, cX_45 = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_45, T, "RepoCfg", flips_data_list=fq_45)
    eZ_45, cZ_45 = m2._decode_branch(Mx, c["Hx"], yX_45, sim_u["y_X_fin"], pp_45, T, "RepoCfg", flips_data_list=fp_45)
    out_fails["PureZak_Unsigned_d045_it10"] = m2._score_per_shot(sim_u, eX_45, eZ_45, cX_45, cZ_45, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    eZ_hy45, cZ_hy45 = _decode_relabel_zak_x_branch(c, sim_u, kap_u, sig, T, 10, 0.45, trA, zk_cpp, m2)
    out_fails["Unsigned_Relabel_Zak_d045_it10"] = m2._score_per_shot(sim_u, eX_45, eZ_hy45, cX_45, cZ_hy45, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 3 & 5. PureZak(0.80,20) AND Unsigned_Relabel_Zak(0.80,20) (share identical q-branch eX_pz80!)
    pq_80, fq_80, pp_80, fp_80, yX_80 = m2._run_zak_cleaner(sim_u, c, kap_u, sig, T, False, 20, 0.80, trA, zk_cpp, kap_s["kX"] * sig)
    eX_80, cX_80 = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_80, T, "RepoCfg", flips_data_list=fq_80)
    eZ_80, cZ_80 = m2._decode_branch(Mx, c["Hx"], yX_80, sim_u["y_X_fin"], pp_80, T, "RepoCfg", flips_data_list=fp_80)
    out_fails["PureZak_Unsigned_d080_it20"] = m2._score_per_shot(sim_u, eX_80, eZ_80, cX_80, cZ_80, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    eZ_hy80, cZ_hy80 = _decode_relabel_zak_x_branch(c, sim_u, kap_u, sig, T, 20, 0.80, trA, zk_cpp, m2)
    out_fails["Unsigned_Relabel_Zak_d080_it20"] = m2._score_per_shot(sim_u, eX_80, eZ_hy80, cX_80, cZ_hy80, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    # 6. KoszulZak (signed lift + Zak-BP d=0.45, 10 iters)
    pq_kz, fq_kz, pp_kz, fp_kz, yX_kz = m2._run_zak_cleaner(sim_s, c, kap_s, sig, T, True, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
    eX_kz, cX_kz = m2._decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_kz, T, "RepoCfg", flips_data_list=fq_kz)
    eZ_kz, cZ_kz = m2._decode_branch(Mx, c["Hx"], yX_kz, sim_s["y_X_fin"], pp_kz, T, "RepoCfg", flips_data_list=fp_kz)
    out_fails["KoszulZak"] = m2._score_per_shot(sim_s, eX_kz, eZ_kz, cX_kz, cZ_kz, c["Hz"], c["Hx"], c["Lz"], c["Lx"])[0].tolist()

    return {
        "regime": regime, "code": cn, "T": T, "sigma": sig, "shard_id": shard_id,
        "fails": out_fails, "elapsed_sec": time.perf_counter() - t0,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=600, max_containers=80)
def worker_exp2_surface_bidir_shard(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Passive 3D Surface-GKP with BIDIRECTIONAL Steane conjugate-quadrature back-action (M-S1):
      - q-ancilla's conjugate p-noise kicks data p BEFORE p-readout (var = v_a_p)
      - p-ancilla's conjugate q-noise kicks data q AFTER q-readout (var = v_a_p)
    Decoders left completely untuned (identical to v2 passive decoders).
    """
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
    eps = 0.05
    sigma0_sq = 0.5 * math.tanh(eps)
    even_k = np.arange(-12, 13, 2)
    lw = -eps * (even_k * SP) ** 2
    we = np.exp(lw - logsumexp(lw))

    eta = 1.0 - g
    sq_eta = math.sqrt(eta)
    v_a_p, v_d_p, v_b_p = eta * sigma0_sq + 0.5 * g, 0.5 * g, eta * sigma0_sq + 0.5 * g

    H_Z, H_X, S_Z, S_X, L_Z, L_X = trB.build_dual_surface(d)
    m_z, n_q = H_Z.shape
    m_x = H_X.shape[0]
    Hz_3d, Fz_3d = trB.build_3d_st(H_Z, L_Z, T)
    Hx_3d, Fx_3d = trB.build_3d_st(H_X, L_X, T)
    csrx = zk_cpp.DualGraphCSR(S_X)
    csrz = zk_cpp.DualGraphCSR(-S_Z)

    rng = np.random.default_rng(np.random.SeedSequence([base_seed, d, int(round(g * 100000)), shard_id]))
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
    # Omitted conjugate-quadrature Steane ancilla back-action (variance v_a_p each!)
    conj_p_from_q = rng.normal(0.0, math.sqrt(v_a_p), size=(T, n_sh, n_q))
    conj_q_from_p = rng.normal(0.0, math.sqrt(v_a_p), size=(T, n_sh, n_q))
    uz_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_z))
    zz_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_z))
    uz_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_z))
    zz_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_z))
    ux_p = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_x))
    zx_p = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_x))
    ux_q = rng.normal(0.0, math.sqrt(sigma0_sq), size=(T, n_sh, m_x))
    zx_q = rng.normal(0.0, math.sqrt(0.5 * g), size=(T, n_sh, m_x))

    qd = kq0 * SP + uq0
    pd = kp0 * SP + up0
    ye_q = np.empty((T + 1, n_sh, n_q))
    ye_p = np.empty((T + 1, n_sh, n_q))
    st_Z = np.empty((T, n_sh, m_z))
    st_X = np.empty((T, n_sh, m_x))
    for t in range(T):
        qd = sq_eta * qd + zd_q[t]
        pd = sq_eta * pd + zd_p[t]
        ez_q = sq_eta * uz_q[t] + zz_q[t]
        ez_p = sq_eta * uz_p[t] + zz_p[t]
        st_Z[t] = (qd @ S_Z.T) + ez_q
        pd = pd - (ez_p @ S_Z)
        ex_p = sq_eta * ux_p[t] + zx_p[t]
        ex_q = sq_eta * ux_q[t] + zx_q[t]
        st_X[t] = -(pd @ S_X.T) + ex_p
        qd = qd + (ex_q @ S_X)
        # Bidirectional Steane EC: q-EC kicks pd before p-readout; p-EC kicks qd after q-readout
        qa = sq_eta * (ka_q[t] * SP + ua_q[t]) + za_q[t]
        yq = qd + qa
        ye_q[t] = yq
        qd = qd - (yq - np.rint(yq / SP) * SP)
        pd = pd - conj_p_from_q[t]
        pa = sq_eta * (ka_p[t] * SP + ua_p[t]) + za_p[t]
        yp = pd + pa
        ye_p[t] = yp
        pd = pd - (yp - np.rint(yp / SP) * SP)
        qd = qd + conj_q_from_p[t]
    ye_q[T] = sq_eta * qd + zd_q[T]
    ye_p[T] = sq_eta * pd + zd_p[T]

    def dec_branch(ye, st, H_2d, S_own, S_dual, csr_d, L_2d, H_3d, F_3d, kind: str):
        rems = ye - np.rint(ye / SP) * SP
        rem_st = st - np.rint(st / SP) * SP
        b_fin = (np.abs(np.rint(ye[T] / SP).astype(np.int64)) % 2).astype(np.uint8)
        S_h = (np.abs(np.rint(st / SP).astype(np.int64)) % 2).astype(np.uint8)
        chk_deg = H_2d.sum(axis=1)
        c_corr = sq_eta
        v_a, v_d, v_b = v_a_p, v_d_p, v_b_p

        def solve_mwpm(S_in, b_in, w_all_shots, const_w=None):
            S_fin = (b_in @ H_2d.T) % 2
            S_all = np.concatenate([S_in, S_fin[None, :, :]], axis=0)
            D = np.empty_like(S_all)
            D[0] = S_all[0]; D[1:] = S_all[1:] ^ S_all[:-1]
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
            p_sp = float(np.clip(np.mean(trB.periodic_odd_prob(rems[:T], v_sp_m)), 1e-5, 0.45))
            p_tm = [float(np.clip(np.mean(trB.periodic_odd_prob(rem_st[:, :, c_i], chk_deg[c_i] * (v_a + v_d) + v_a)), 1e-5, 0.45)) for c_i in range(len(chk_deg))]
            cw = np.concatenate([np.full((T + 1) * n_q, math.log((1 - p_sp) / p_sp)), np.tile(np.log((1 - np.array(p_tm)) / np.array(p_tm)), T)])
            return solve_mwpm(S_h, b_fin, None, const_w=cw)

        if kind == "indsoft":
            p_sp = np.empty((T + 1, n_sh, n_q))
            p_sp[0] = 1e-4
            for t in range(1, T): p_sp[t] = trB.periodic_odd_prob(rems[t - 1], v_sp_m)
            p1, p2 = trB.periodic_odd_prob(rems[T - 1], v_sp_m), trB.periodic_odd_prob(rems[T], v_a + v_d)
            p_sp[T] = np.clip(p1 * (1 - p2) + (1 - p1) * p2, 1e-9, 0.499)
            p_tm = np.empty((T, n_sh, len(chk_deg)))
            for c_i in range(len(chk_deg)): p_tm[:, :, c_i] = trB.periodic_odd_prob(rem_st[:, :, c_i], chk_deg[c_i] * (v_a + v_d) + v_a)
            w = np.clip(np.concatenate([
                np.log((1 - p_sp) / p_sp).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg)),
            ], axis=1), 1e-4, 40.0)
            return solve_mwpm(S_h, b_fin, w)

        rems_cl = rems.copy()
        sp_fl = np.zeros((T + 1, n_sh, n_q), dtype=np.uint8)
        v_rb = np.zeros((T, n_sh, n_q), dtype=np.float64)
        p_sp_cl = np.zeros((T + 1, n_sh, n_q), dtype=np.float64)
        if kind in ("spatial_only", "unified"):
            for t in range(T):
                si = math.sqrt((2.0 * v_a) if t == 0 else (2.0 * v_a + v_d))
                sh, vs, pc, _ = zk_cpp.zak_dual_ancilla_bp_cpp(rems[t], csr_d, math.sqrt(v_b), si, n_iters=6, damp=0.5)
                diff = rems[t] - (sh @ S_dual)
                kfl = np.rint(diff / SP).astype(np.int64)
                rems_cl[t] = diff - kfl * SP
                sp_fl[t] = (np.abs(kfl) % 2).astype(np.uint8)
                v_rb[t] = vs @ (np.abs(S_dual) > 0).astype(np.float64)
                p_sp_cl[t] = pc
            p_sp_cl[T] = trB.periodic_odd_prob(rems[T], v_a + v_d)

        if kind == "spatial_only":
            cum_f = np.cumsum(sp_fl, axis=0) % 2
            b_adj = b_fin ^ cum_f[T]
            S_adj = S_h.copy()
            for t in range(1, T): S_adj[t] ^= ((cum_f[t - 1] @ H_2d.T) % 2)
            p_e = np.empty((T + 1, n_sh, n_q)); p_e[0] = 1e-4; p_e[1:T] = p_sp_cl[0:T - 1]
            p_e[T] = np.clip(p_sp_cl[T - 1] * (1 - p_sp_cl[T]) + (1 - p_sp_cl[T - 1]) * p_sp_cl[T], 1e-9, 0.499)
            p_tm = np.empty((T, n_sh, len(chk_deg)))
            for c_i in range(len(chk_deg)): p_tm[:, :, c_i] = trB.periodic_odd_prob(rem_st[:, :, c_i], chk_deg[c_i] * (v_a + v_d) + v_a)
            w = np.clip(np.concatenate([
                np.log((1 - p_e) / p_e).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
                np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg)),
            ], axis=1), 1e-4, 40.0)
            return solve_mwpm(S_adj, b_adj, w)

        v_ext = (2.0 * v_b) if kind == "temporal_only" else float(np.mean(v_rb))
        p_odd, e_hat, var_e = zk_cpp.kalman_zak_smoother_cpp(rems_cl, v_a, v_a + v_ext, v_d + v_ext, v_d, c_corr, K_g=25)
        S_cl = S_h.copy()
        p_tm = np.empty((T, n_sh, len(chk_deg)))
        for c_i in range(len(chk_deg)): p_tm[0, :, c_i] = trB.periodic_odd_prob(rem_st[0, :, c_i], chk_deg[c_i] * v_a + v_a)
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
        for t in range(1, T): S_adj[t] ^= ((cum_f[t - 1] @ H_2d.T) % 2)
        p_eff = np.where(p_odd > 0.5, 1.0 - p_odd, p_odd)
        p_e = np.empty((T + 1, n_sh, n_q)); p_e[0] = 1e-4; p_e[1:T] = p_eff[0:T - 1]
        p_e[T] = np.clip(p_eff[T - 1] * (1 - p_eff[T]) + (1 - p_eff[T - 1]) * p_eff[T], 1e-9, 0.499)
        w = np.clip(np.concatenate([
            np.log((1 - p_e) / p_e).transpose(1, 0, 2).reshape(n_sh, (T + 1) * n_q),
            np.log((1 - p_tm) / p_tm).transpose(1, 0, 2).reshape(n_sh, T * len(chk_deg)),
        ], axis=1), 1e-4, 40.0)
        return solve_mwpm(S_adj, b_adj, w)

    out_fails = {}
    for arm_n, kind in [
        ("NLP_Hard_3D_Passive_Bidir", "const"),
        ("IndSoft_3D_Passive_Bidir", "indsoft"),
        ("SpatialOnly_3D_Passive_Bidir", "spatial_only"),
        ("TemporalOnly_3D_Passive_Bidir", "temporal_only"),
        ("Passive_Spacetime_KalmanZak_3D_Bidir", "unified"),
    ]:
        fx = dec_branch(ye_q, st_Z, H_Z, S_Z, S_X, csrx, L_Z, Hz_3d, Fz_3d, kind)
        fz = dec_branch(ye_p, st_X, H_X, -S_X, -S_Z, csrz, L_X, Hx_3d, Fx_3d, kind)
        out_fails[arm_n] = ((fx | fz).astype(np.uint8)).tolist()

    env_info = None
    if shard_id == 0 and d == 3 and abs(g - 0.010) < 1e-9:
        import importlib.metadata, platform
        env_info = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pymatching": importlib.metadata.version("pymatching"),
            "ldpc": importlib.metadata.version("ldpc"),
            "relay_bp": importlib.metadata.version("relay-bp"),
        }
    return {"d": d, "gamma": g, "shard_id": shard_id, "fails": out_fails, "env": env_info, "elapsed_sec": time.perf_counter() - t0}


@app.local_entrypoint()
def main(exp: str = "exp1"):
    sys.path.insert(0, HERE)
    import numpy as np
    import v2_metrics as vm

    plan = json.load(open(PLAN_PATH))

    if exp == "exp1":
        print("=== V2.1 EXP1: Unsigned_Relabel_Zak Hybrid vs KoszulZak & PureZak (N=2,000 paired) ===", flush=True)
        cfg = plan["exp1_relabel_zak_hybrid"]
        cal_specs = []
        seen_cal = set()
        for rname, rcfg in cfg["regimes"].items():
            for tgt in rcfg["targets"]:
                key = (tgt["code"], tgt["T"], float(rcfg["ec"]), bool(rcfg["interleaved"]))
                if key not in seen_cal:
                    seen_cal.add(key)
                    cal_specs.append((tgt["code"], tgt["T"], cfg["kappa_calibration"]["seed"] + len(cal_specs), float(rcfg["ec"]), bool(rcfg["interleaved"])))
        cal_res = worker_calibrate_and_sanity.remote(cal_specs)
        print("Sanity check:", cal_res["sanity_check"], flush=True)
        total_sec = cal_res["elapsed_sec"]
        kaps = cal_res["kappas"]

        n_tot = cfg["n_shots_per_point"]
        n_shards = cfg["shards_per_point"]
        per = n_tot // n_shards
        arms = cfg["arms"]

        ler_out, counts_out, fixed_out = {}, {}, {}
        bits_store: Dict[Tuple[str, str, int, str], List[np.ndarray]] = {}

        for rname, rcfg in cfg["regimes"].items():
            ec_v = float(rcfg["ec"])
            inter = bool(rcfg["interleaved"])
            ler_out[rname], counts_out[rname], fixed_out[rname] = {}, {}, {}
            for tgt in rcfg["targets"]:
                cn, T, sigs = tgt["code"], int(tgt["T"]), tgt["sigmas"]
                ct_key = f"{cn}_T{T}"
                kkey = f"{cn}_T{T}_ec{ec_v:.2f}_inter{int(inter)}"
                tasks = [
                    {
                        "regime": rname, "code": cn, "T": T, "ec": ec_v, "interleaved": inter,
                        "sigma": sig, "shard_id": sid, "n_shots": per, "base_seed": cfg["base_seed"],
                        "kappas": kaps[kkey],
                    }
                    for sig in sigs for sid in range(n_shards)
                ]
                t0 = time.perf_counter()
                print(f"  [{rname}] {ct_key}: dispatching {len(tasks)} shards...", flush=True)
                raw = list(worker_exp1_hybrid_shard.map(tasks))
                sec = sum(r["elapsed_sec"] for r in raw)
                total_sec += sec
                print(f"    DONE {rname}/{ct_key}: wall={time.perf_counter()-t0:.1f}s cpu={sec:.1f}s est=${sec*(MODAL_VCPU_RATE+MODAL_GIB_RATE):.4f}", flush=True)

                ler_out[rname][ct_key] = {"sigmas": sigs, "arms": {a: [] for a in arms}}
                counts_out[rname][ct_key] = {a: [] for a in arms}
                for a in arms:
                    bits_store[(rname, cn, T, a)] = []
                for sig in sigs:
                    shs = sorted([r for r in raw if abs(r["sigma"] - sig) < 1e-9], key=lambda x: x["shard_id"])
                    for a in arms:
                        arr = np.concatenate([np.asarray(s["fails"][a], dtype=np.uint8) for s in shs])
                        bits_store[(rname, cn, T, a)].append(arr)
                        ler_out[rname][ct_key]["arms"][a].append(float(np.mean(arr)))
                        counts_out[rname][ct_key][a].append({"sigma": sig, "k": int(np.sum(arr)), "n": int(len(arr))})

                # Fixed 10% and 1% LER + paired diffs vs EVERY unsigned Zak arm + best-of unsigned Zak
                fixed_out[rname][ct_key] = {}
                for target_ler in [0.10, 0.01]:
                    tk = f"LER_{int(round(target_ler*100))}pct"
                    arm_r, arm_b = {}, {}
                    for a in arms:
                        arm_r[a], arm_b[a] = vm.bootstrap_fixed_ler(sigs, bits_store[(rname, cn, T, a)], target_ler, seed=2026120999)
                    unsigned_zak_arms = [
                        "Unsigned_Relabel_Zak_d045_it10",
                        "Unsigned_Relabel_Zak_d080_it20",
                        "PureZak_Unsigned_d045_it10",
                        "PureZak_Unsigned_d080_it20",
                    ]
                    valid_u = [a for a in unsigned_zak_arms if arm_r[a]["point"] is not None]
                    best_u = min(valid_u, key=lambda a: arm_r[a]["point"]) if valid_u else None
                    valid_h = [a for a in ["Unsigned_Relabel_Zak_d045_it10", "Unsigned_Relabel_Zak_d080_it20"] if arm_r[a]["point"] is not None]
                    best_h = min(valid_h, key=lambda a: arm_r[a]["point"]) if valid_h else None
                    diffs = {}
                    for comp in unsigned_zak_arms + ["Unsigned_Relabel_Analog"]:
                        diffs[f"KoszulZak_minus_{comp}"] = vm.bootstrap_diff_summary(arm_r["KoszulZak"]["point"], arm_b["KoszulZak"], arm_r[comp]["point"], arm_b[comp])
                    if best_u:
                        diffs["KoszulZak_minus_BestUnsignedZak"] = {
                            "best_arm": best_u,
                            **vm.bootstrap_diff_summary(arm_r["KoszulZak"]["point"], arm_b["KoszulZak"], arm_r[best_u]["point"], arm_b[best_u]),
                        }
                    if best_h:
                        diffs["KoszulZak_minus_BestHybrid"] = {
                            "best_arm": best_h,
                            **vm.bootstrap_diff_summary(arm_r["KoszulZak"]["point"], arm_b["KoszulZak"], arm_r[best_h]["point"], arm_b[best_h]),
                        }
                    fixed_out[rname][ct_key][tk] = {"arms": arm_r, "diffs_dB": diffs}

        # Ablation Fisher tests vs best unsigned comparator at every ablation point (seq_ec0)
        ablation = {}
        for cn, sigs_ab in cfg["ablation_sigmas"].items():
            tgt_cfg = next(t for t in cfg["regimes"]["seq_ec0"]["targets"] if t["code"] == cn and t["T"] == 6)
            g = tgt_cfg["sigmas"]
            ablation[cn] = {}
            for sig in sigs_ab:
                i = g.index(sig)
                cell = {a: bits_store[("seq_ec0", cn, 6, a)][i] for a in arms}
                u_zak = ["Unsigned_Relabel_Zak_d045_it10", "Unsigned_Relabel_Zak_d080_it20", "PureZak_Unsigned_d045_it10", "PureZak_Unsigned_d080_it20"]
                best_u_pt = min(u_zak, key=lambda a: float(np.mean(cell[a])))
                best_h_pt = min(["Unsigned_Relabel_Zak_d045_it10", "Unsigned_Relabel_Zak_d080_it20"], key=lambda a: float(np.mean(cell[a])))
                ablation[cn][f"{sig:.2f}"] = {
                    "counts": {a: {"k": int(np.sum(cell[a])), "n": int(len(cell[a])), "ler": float(np.mean(cell[a]))} for a in arms},
                    "best_unsigned_zak_arm": best_u_pt,
                    "best_hybrid_arm": best_h_pt,
                    "fisher": {
                        "KoszulZak_vs_BestUnsignedZak": vm.fisher_ablation_test(cell["KoszulZak"], cell[best_u_pt]),
                        "KoszulZak_vs_BestHybrid": vm.fisher_ablation_test(cell["KoszulZak"], cell[best_h_pt]),
                        "KoszulZak_vs_UnsignedRelabelAnalog": vm.fisher_ablation_test(cell["KoszulZak"], cell["Unsigned_Relabel_Analog"]),
                        "BestHybrid_vs_UnsignedRelabelAnalog": vm.fisher_ablation_test(cell[best_h_pt], cell["Unsigned_Relabel_Analog"]),
                    },
                }

        # Crossings (Tri48v108 T=6 & T=d; BB72v144 T=6, T=d, ec1, interleaved)
        cross_out = {}
        for cname, rname, c1, t1, c2, t2 in [
            ("Tri48v108_T6", "seq_ec0", "Tri48", 6, "Tri108", 6),
            ("Tri48v108_Td", "seq_ec0", "Tri48", 4, "Tri108", 6),
            ("BB72v144_T6", "seq_ec0", "BB72", 6, "BB144", 6),
            ("BB72v144_Td", "seq_ec0", "BB72", 6, "BB144", 12),
            ("BB72v144_ec1", "seq_ec1", "BB72", 6, "BB144", 6),
            ("BB72v144_interleaved", "interleaved_ec0", "BB72", 6, "BB144", 6),
        ]:
            g1 = next(t for t in cfg["regimes"][rname]["targets"] if t["code"] == c1 and t["T"] == t1)["sigmas"]
            g2 = next(t for t in cfg["regimes"][rname]["targets"] if t["code"] == c2 and t["T"] == t2)["sigmas"]
            common = sorted(set(g1).intersection(set(g2)))
            i1, i2 = [g1.index(x) for x in common], [g2.index(x) for x in common]
            ar, ab = {}, {}
            for a in arms:
                ar[a], ab[a] = vm.bootstrap_crossing(
                    common,
                    [bits_store[(rname, c1, t1, a)][k] for k in i1],
                    [bits_store[(rname, c2, t2, a)][k] for k in i2],
                    seed=2026120999,
                )
            cross_out[cname] = {"arms": ar}

        res_obj = {
            "plan_id": plan["plan_id"],
            "plan_commit_sha": "9a78334f5f86e212661cfaa3c3dda3b363e59fc5",
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "env": cal_res["env"],
            "sanity_check": cal_res["sanity_check"],
            "n_shots_per_point": n_tot,
            "kappas": kaps,
            "ler": ler_out,
            "counts": counts_out,
            "fixed_ler": fixed_out,
            "ablation_fisher": ablation,
            "crossings": cross_out,
            "modal_compute": {
                "vcpu_seconds": total_sec,
                "gib_seconds": total_sec,
                "est_cost_usd": total_sec * (MODAL_VCPU_RATE + MODAL_GIB_RATE),
            },
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"SAVED {out_p} | cpu={total_sec:.1f}s | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)

    elif exp == "exp2":
        print("=== V2.1 EXP2: Bidirectional Steane 3D Surface-GKP (d=3,5,7,9; N=4k/5k; untuned decoders) ===", flush=True)
        cfg = plan["exp2_surface_bidirectional_steane"]
        gammas = cfg["gamma_grid"]
        ds = cfg["distances"]
        n_by_d = {int(k): int(v) for k, v in cfg["n_shots_by_d"].items()}
        shards_by_d = {3: 4, 5: 4, 7: 10, 9: 10}
        tasks = [
            {"d": d, "gamma": g, "shard_id": sid, "n_shots": n_by_d[d] // shards_by_d[d], "base_seed": cfg["base_seed"]}
            for g in gammas for d in ds for sid in range(shards_by_d[d])
        ]
        print(f"Dispatching {len(tasks)} bidirectional-Steane Modal shards...", flush=True)
        raw = list(worker_exp2_surface_bidir_shard.map(tasks))
        total_sec = sum(r["elapsed_sec"] for r in raw)

        arms = cfg["arms"]
        ler = {a: {str(d): [] for d in ds} for a in arms}
        counts = {a: {str(d): [] for d in ds} for a in arms}
        bits = {a: {d: [] for d in ds} for a in arms}
        for g in gammas:
            for d in ds:
                shs = sorted([r for r in raw if r["d"] == d and abs(r["gamma"] - g) < 1e-9], key=lambda x: x["shard_id"])
                for a in arms:
                    arr = np.concatenate([np.asarray(s["fails"][a], dtype=np.uint8) for s in shs])
                    bits[a][d].append(arr)
                    ler[a][str(d)].append(float(np.mean(arr)))
                    counts[a][str(d)].append({"k": int(np.sum(arr)), "n": int(len(arr))})

        pairs = [("d3v9", 3, 9), ("d5v9", 5, 9), ("d7v9", 7, 9)]
        crossings, boot_c = {a: {} for a in arms}, {a: {} for a in arms}
        for a in arms:
            for pn, d1, d2 in pairs:
                crossings[a][pn], boot_c[a][pn] = vm.bootstrap_crossing(gammas, bits[a][d1], bits[a][d2], to_db=False, seed=2026120999)
        diffs = {
            pn: vm.bootstrap_diff_summary(
                crossings["Passive_Spacetime_KalmanZak_3D_Bidir"][pn]["point"], boot_c["Passive_Spacetime_KalmanZak_3D_Bidir"][pn],
                crossings["IndSoft_3D_Passive_Bidir"][pn]["point"], boot_c["IndSoft_3D_Passive_Bidir"][pn],
            )
            for pn, _, _ in pairs
        }
        fixed_d9 = {}
        for gt in [0.014, 0.016, 0.018]:
            idx = gammas.index(gt)
            fixed_d9[f"{gt:.3f}"] = {
                "Unified_vs_IndSoft": vm.fisher_ablation_test(bits["Passive_Spacetime_KalmanZak_3D_Bidir"][9][idx], bits["IndSoft_3D_Passive_Bidir"][9][idx]),
                "Unified_vs_SpatialOnly": vm.fisher_ablation_test(bits["Passive_Spacetime_KalmanZak_3D_Bidir"][9][idx], bits["SpatialOnly_3D_Passive_Bidir"][9][idx]),
                "Unified_vs_TemporalOnly": vm.fisher_ablation_test(bits["Passive_Spacetime_KalmanZak_3D_Bidir"][9][idx], bits["TemporalOnly_3D_Passive_Bidir"][9][idx]),
            }

        res_obj = {
            "plan_id": plan["plan_id"],
            "plan_commit_sha": "9a78334f5f86e212661cfaa3c3dda3b363e59fc5",
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "env": next((r["env"] for r in raw if r.get("env")), None),
            "steane_model": cfg["steane_model"],
            "decoder_tuning": cfg["decoder_tuning"],
            "gammas": gammas,
            "distances": ds,
            "n_shots_by_d": cfg["n_shots_by_d"],
            "ler": ler,
            "counts": counts,
            "crossings_pct": crossings,
            "diff_pct_vs_IndSoft_Bidir": diffs,
            "fixed_gamma_d9_fisher": fixed_d9,
            "modal_compute": {
                "vcpu_seconds": total_sec,
                "gib_seconds": total_sec,
                "est_cost_usd": total_sec * (MODAL_VCPU_RATE + MODAL_GIB_RATE),
            },
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"SAVED {out_p} | cpu={total_sec:.1f}s | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)
