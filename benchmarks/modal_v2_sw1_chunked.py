#!/usr/bin/env python3
"""
Chunked, checkpointed Modal serverless runner for Sweep 1 (BB18/72/144 & Tri48/84/108; T=6 & T=d; N=2,000 paired).
Splits BP-OSD/Zak-BP arms (sw1_bposd) and Canonical Relay-BP-5 arms (sw1_relay) across identical SeedSequence noise
realizations, capped at max_containers=80 to prevent gRPC heartbeat saturation, and merges into results/results_v2_qldpc_main.json.

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run benchmarks/modal_v2_sw1_chunked.py --stage bposd
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run benchmarks/modal_v2_sw1_chunked.py --stage relay
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run benchmarks/modal_v2_sw1_chunked.py --stage merge
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PLAN_PATH = os.path.join(HERE, "plan_v2_referee_remediation.json")
CACHE_DIR = "/tmp/koszulzak_sw1_v2_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

MODAL_VCPU_RATE = 0.0000131
MODAL_GIB_RATE = 0.00000222

app = modal.App("koszulzak-v2-sw1")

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
    .add_local_file(os.path.join(HERE, "modal_v2_sweeps.py"), "/app/modal_v2_sweeps.py", copy=True)
    .run_commands("g++ -O3 -std=c++17 -shared -fPIC /app/spacetime_zakkalman_core.cpp -o /app/libspacetime_zk.so")
)


@app.function(image=image, cpu=1.0, memory=1024, timeout=600, max_containers=80)
def worker_calibrate(specs: List[Tuple[str, int, int]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import platform, numpy as np, scipy, ldpc, pymatching
    import modal_v2_sweeps as m2

    out = {}
    for cn, T, seed in specs:
        c = m2._code_builder(cn)
        out[f"{cn}_T{T}"] = m2._calibrate_kappas(c, T, seed, ec=0.0, interleaved=False)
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


@app.function(image=image, cpu=1.0, memory=1024, timeout=600, max_containers=80)
def worker_bposd_shard(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    import run_wave2_trackA_yuan_universal as trA
    import zk_cpp
    import modal_v2_sweeps as m2

    code_name = task["code"]
    T = int(task["T"])
    grid_kind = task["grid_kind"]
    sig = float(task["sigma"])
    shard_id = int(task["shard_id"])
    n_sh = int(task["n_shots"])
    base_seed = int(task["base_seed"])
    kap_u, kap_s = task["kappas"]["unsigned"], task["kappas"]["signed"]

    c = m2._code_builder(code_name)
    Mz, _, _ = trA.build_spacetime_matrix(c["Hz"], T)
    Mx, _, _ = trA.build_spacetime_matrix(c["Hx"], T)
    code_idx = ["BB18", "BB72", "BB144", "Tri48", "Tri84", "Tri108"].index(code_name)
    seed_seq = np.random.SeedSequence([base_seed, code_idx, T, 0 if grid_kind == "baseline" else 1, int(round(sig * 10000)), shard_id])
    rng = np.random.default_rng(seed_seq)

    mz, n = c["Hz"].shape
    mx = c["Hx"].shape[0]
    noise = m2._generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_sh, ec=0.0)
    Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
    sim_u = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], sig, T, n_sh, ec=0.0)
    sim_s = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], sig, T, n_sh, ec=0.0)

    pq_u, pp_u = m2._build_priors(sim_u, T, kap_u, sig, trA)
    pq_s, pp_s = m2._build_priors(sim_s, T, kap_s, sig, trA)

    out_fails: Dict[str, List[int]] = {}
    out_conv: Dict[str, List[int]] = {}

    if grid_kind == "baseline":
        for arm_name, dk in [
            ("Yao_Analog_RepoCfg", "RepoCfg"),
            ("Yao_Analog_TunedMS", "TunedMS"),
            ("Yao_Analog_ExactYao", "ExactYao"),
        ]:
            eX, cX = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, dk)
            eZ, cZ = m2._decode_branch(Mx, c["Hx"], sim_u["y_X_bin"], sim_u["y_X_fin"], pp_u, T, dk)
            fl, cv = m2._score_per_shot(sim_u, eX, eZ, cX, cZ, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
            out_fails[arm_name] = fl.tolist()
            out_conv[arm_name] = cv.tolist()
    else:
        eX_u, cX_u = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "RepoCfg")
        eZ_u, cZ_u = m2._decode_branch(Mx, c["Hx"], sim_u["y_X_bin"], sim_u["y_X_fin"], pp_u, T, "RepoCfg")
        fl_u, cv_u = m2._score_per_shot(sim_u, eX_u, eZ_u, cX_u, cZ_u, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Yao_Analog_RepoCfg"] = fl_u.tolist()
        out_conv["Yao_Analog_RepoCfg"] = cv_u.tolist()

        eZ_r, cZ_r = m2._decode_relabel_branch(c, sim_u, kap_u, sig, T, "RepoCfg", trA)
        fl_r, cv_r = m2._score_per_shot(sim_u, eX_u, eZ_r, cX_u, cZ_r, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Unsigned_Relabel_Analog"] = fl_r.tolist()
        out_conv["Unsigned_Relabel_Analog"] = cv_r.tolist()

        eX_k, cX_k = m2._decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_s, T, "RepoCfg")
        eZ_k, cZ_k = m2._decode_branch(Mx, c["Hx"], sim_s["y_X_bin"], sim_s["y_X_fin"], pp_s, T, "RepoCfg")
        fl_k, cv_k = m2._score_per_shot(sim_s, eX_k, eZ_k, cX_k, cZ_k, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Koszul_Analog"] = fl_k.tolist()
        out_conv["Koszul_Analog"] = cv_k.tolist()

        is_tri = (c["family"] == "tricycle")
        pz_it, pz_dp = (20, 0.80) if is_tri else (10, 0.45)
        pq_pz, fq_pz, pp_pz, fp_pz, yX_pz = m2._run_zak_cleaner(sim_u, c, kap_u, sig, T, False, pz_it, pz_dp, trA, zk_cpp, kap_s["kX"] * sig)
        eX_pz, cX_pz = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_pz, T, "RepoCfg", flips_data_list=fq_pz)
        eZ_pz, cZ_pz = m2._decode_branch(Mx, c["Hx"], yX_pz, sim_u["y_X_fin"], pp_pz, T, "RepoCfg", flips_data_list=fp_pz)
        fl_pz, cv_pz = m2._score_per_shot(sim_u, eX_pz, eZ_pz, cX_pz, cZ_pz, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["PureZak_Unsigned"] = fl_pz.tolist()
        out_conv["PureZak_Unsigned"] = cv_pz.tolist()

        if is_tri:
            pq_pz2, fq_pz2, pp_pz2, fp_pz2, yX_pz2 = m2._run_zak_cleaner(sim_u, c, kap_u, sig, T, False, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
            eX_pz2, cX_pz2 = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_pz2, T, "RepoCfg", flips_data_list=fq_pz2)
            eZ_pz2, cZ_pz2 = m2._decode_branch(Mx, c["Hx"], yX_pz2, sim_u["y_X_fin"], pp_pz2, T, "RepoCfg", flips_data_list=fp_pz2)
            fl_pz2, cv_pz2 = m2._score_per_shot(sim_u, eX_pz2, eZ_pz2, cX_pz2, cZ_pz2, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
            out_fails["PureZak_Unsigned_d045_it10"] = fl_pz2.tolist()
            out_conv["PureZak_Unsigned_d045_it10"] = cv_pz2.tolist()

        pq_kz, fq_kz, pp_kz, fp_kz, yX_kz = m2._run_zak_cleaner(sim_s, c, kap_s, sig, T, True, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
        eX_kz, cX_kz = m2._decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_kz, T, "RepoCfg", flips_data_list=fq_kz)
        eZ_kz, cZ_kz = m2._decode_branch(Mx, c["Hx"], yX_kz, sim_s["y_X_fin"], pp_kz, T, "RepoCfg", flips_data_list=fp_kz)
        fl_kz, cv_kz = m2._score_per_shot(sim_s, eX_kz, eZ_kz, cX_kz, cZ_kz, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["KoszulZak"] = fl_kz.tolist()
        out_conv["KoszulZak"] = cv_kz.tolist()

    return {
        "code": code_name, "T": T, "grid_kind": grid_kind, "sigma": sig, "shard_id": shard_id,
        "fails": out_fails, "conv": out_conv, "elapsed_sec": time.perf_counter() - t0,
    }


@app.function(image=image, cpu=1.0, memory=1024, timeout=600, max_containers=80)
def worker_relay_subshard(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs Canonical Relay-BP-5 (601 legs, NO OSD fallback) on a slice [lo:hi] of an exact frozen shard's paired noise!
    Small subshards (25 shots) guarantee < 45s per container and zero heartbeat drops.
    """
    t0 = time.perf_counter()
    sys.path.insert(0, "/app")
    import numpy as np
    import run_wave2_trackA_yuan_universal as trA
    import zk_cpp
    import modal_v2_sweeps as m2

    code_name = task["code"]
    T = int(task["T"])
    grid_kind = task["grid_kind"]
    sig = float(task["sigma"])
    shard_id = int(task["shard_id"])
    sub_id = int(task["sub_id"])
    n_full = int(task["n_shots_full"])
    lo = int(task["lo"])
    hi = int(task["hi"])
    base_seed = int(task["base_seed"])
    kap_u, kap_s = task["kappas"]["unsigned"], task["kappas"]["signed"]

    c = m2._code_builder(code_name)
    Mz, _, _ = trA.build_spacetime_matrix(c["Hz"], T)
    Mx, _, _ = trA.build_spacetime_matrix(c["Hx"], T)
    code_idx = ["BB18", "BB72", "BB144", "Tri48", "Tri84", "Tri108"].index(code_name)
    seed_seq = np.random.SeedSequence([base_seed, code_idx, T, 0 if grid_kind == "baseline" else 1, int(round(sig * 10000)), shard_id])
    rng = np.random.default_rng(seed_seq)

    mz, n = c["Hz"].shape
    mx = c["Hx"].shape[0]
    noise = m2._generate_paired_noise(rng, mz, mx, n, c["lz"], c["lx"], T, n_full, ec=0.0)
    Hxf, Hzf = c["Hx"].astype(float), c["Hz"].astype(float)
    sim_u_full = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], Hxf, Hzf, c["lz"], c["lx"], sig, T, n_full, ec=0.0)
    sim_s_full = m2._run_yao_circuit_from_noise(noise, c["Hx"], c["Hz"], c["Sx"], c["Sz"], c["lz"], c["lx"], sig, T, n_full, ec=0.0)

    def _slice(sim):
        return {
            "EX": sim["EX"][lo:hi], "EZ": sim["EZ"][lo:hi],
            "rem_q": sim["rem_q"][:, lo:hi, :], "rem_p": sim["rem_p"][:, lo:hi, :],
            "rem_yZ": sim["rem_yZ"][:, lo:hi, :], "rem_yX": sim["rem_yX"][:, lo:hi, :],
            "y_Z_bin": sim["y_Z_bin"][:, lo:hi, :], "y_X_bin": sim["y_X_bin"][:, lo:hi, :],
            "y_Z_fin": sim["y_Z_fin"][lo:hi], "y_X_fin": sim["y_X_fin"][lo:hi],
            "y_Z_raw": sim["y_Z_raw"][:, lo:hi, :], "y_X_raw": sim["y_X_raw"][:, lo:hi, :],
        }

    sim_u = _slice(sim_u_full)
    sim_s = _slice(sim_s_full)
    pq_u, pp_u = m2._build_priors(sim_u, T, kap_u, sig, trA)

    out_fails: Dict[str, List[int]] = {}
    out_conv: Dict[str, List[int]] = {}
    seed_off = shard_id * n_full + lo

    if grid_kind == "baseline":
        eX, cX = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "CanonicalRelayBP5", seed_offset=seed_off)
        eZ, cZ = m2._decode_branch(Mx, c["Hx"], sim_u["y_X_bin"], sim_u["y_X_fin"], pp_u, T, "CanonicalRelayBP5", seed_offset=seed_off + 100000)
        fl, cv = m2._score_per_shot(sim_u, eX, eZ, cX, cZ, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Yao_Analog_CanonicalRelayBP5"] = fl.tolist()
        out_conv["Yao_Analog_CanonicalRelayBP5"] = cv.tolist()
    else:
        eX_u, cX_u = m2._decode_branch(Mz, c["Hz"], sim_u["y_Z_bin"], sim_u["y_Z_fin"], pq_u, T, "CanonicalRelayBP5", seed_offset=seed_off)
        eZ_r, cZ_r = m2._decode_relabel_branch(c, sim_u, kap_u, sig, T, "CanonicalRelayBP5", trA, seed_offset=seed_off + 100000)
        fl_r, cv_r = m2._score_per_shot(sim_u, eX_u, eZ_r, cX_u, cZ_r, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["Unsigned_Relabel_CanonicalRelayBP5"] = fl_r.tolist()
        out_conv["Unsigned_Relabel_CanonicalRelayBP5"] = cv_r.tolist()

        pq_kz, fq_kz, pp_kz, fp_kz, yX_kz = m2._run_zak_cleaner(sim_s, c, kap_s, sig, T, True, 10, 0.45, trA, zk_cpp, kap_s["kX"] * sig)
        eX_kz, cX_kz = m2._decode_branch(Mz, c["Hz"], sim_s["y_Z_bin"], sim_s["y_Z_fin"], pq_kz, T, "CanonicalRelayBP5", flips_data_list=fq_kz, seed_offset=seed_off)
        eZ_kz, cZ_kz = m2._decode_branch(Mx, c["Hx"], yX_kz, sim_s["y_X_fin"], pp_kz, T, "CanonicalRelayBP5", flips_data_list=fp_kz, seed_offset=seed_off + 100000)
        fl_kz, cv_kz = m2._score_per_shot(sim_s, eX_kz, eZ_kz, cX_kz, cZ_kz, c["Hz"], c["Hx"], c["Lz"], c["Lx"])
        out_fails["KoszulZak_CanonicalRelayBP5"] = fl_kz.tolist()
        out_conv["KoszulZak_CanonicalRelayBP5"] = cv_kz.tolist()

    return {
        "code": code_name, "T": T, "grid_kind": grid_kind, "sigma": sig,
        "shard_id": shard_id, "sub_id": sub_id,
        "fails": out_fails, "conv": out_conv, "elapsed_sec": time.perf_counter() - t0,
    }


@app.local_entrypoint()
def main(stage: str = "bposd"):
    sys.path.insert(0, HERE)
    import numpy as np
    import v2_metrics as vm

    with open(PLAN_PATH) as f:
        plan = json.load(f)
    cfg = plan["sw1_qldpc_main"]
    all_specs = {**cfg["bb_specs"], **cfg["tricycle_specs"]}
    grids = cfg["sigma_grids"]

    def grid_for(cn: str, T: int, gkind: str) -> List[float]:
        if cn.startswith("BB"):
            if T == 6:
                return grids["bb_T6_baseline"] if gkind == "baseline" else grids["bb_T6_advanced"]
            return grids["bb_Td_baseline"] if gkind == "baseline" else grids["bb_Td_advanced"]
        return grids["tri_baseline"] if gkind == "baseline" else grids["tri_advanced"]

    cal_path = os.path.join(CACHE_DIR, "calibration.json")
    if not os.path.exists(cal_path):
        cal_specs = [(cn, T, cfg["kappa_calibration"]["seed"] + T) for cn, sp in all_specs.items() for T in sp["T_list"]]
        cal_res = worker_calibrate.remote(cal_specs)
        with open(cal_path, "w") as f:
            json.dump(cal_res, f, indent=2)
        print(f"Calibrated kappas in {cal_res['elapsed_sec']:.1f}s", flush=True)
    else:
        cal_res = json.load(open(cal_path))
    kaps = cal_res["kappas"]

    n_tot = cfg["n_shots_per_point"]
    n_shards = cfg["shards_per_point"]
    per = n_tot // n_shards

    if stage == "bposd":
        total_sec = 0.0
        for cn, sp in all_specs.items():
            for T in sp["T_list"]:
                ct_key = f"{cn}_T{T}"
                ck_path = os.path.join(CACHE_DIR, f"bposd_{ct_key}.json")
                if os.path.exists(ck_path):
                    d_old = json.load(open(ck_path))
                    total_sec += d_old["elapsed_sec"]
                    print(f"[SKIP cached] {ct_key}", flush=True)
                    continue
                tasks = []
                for gkind in ("baseline", "advanced"):
                    for sig in grid_for(cn, T, gkind):
                        for sid in range(n_shards):
                            tasks.append({
                                "code": cn, "T": T, "grid_kind": gkind, "sigma": sig,
                                "shard_id": sid, "n_shots": per, "base_seed": cfg["base_seed"],
                                "kappas": kaps[ct_key],
                            })
                t0 = time.perf_counter()
                print(f"[BP-OSD] Dispatching {len(tasks)} shards for {ct_key}...", flush=True)
                raw = list(worker_bposd_shard.map(tasks))
                sec = sum(r["elapsed_sec"] for r in raw)
                total_sec += sec
                # Pack by (grid_kind, sigma, arm)
                packed = {}
                for gkind in ("baseline", "advanced"):
                    packed[gkind] = {}
                    for sig in grid_for(cn, T, gkind):
                        shs = sorted([r for r in raw if r["grid_kind"] == gkind and abs(r["sigma"] - sig) < 1e-9], key=lambda x: x["shard_id"])
                        arms = list(shs[0]["fails"].keys())
                        packed[gkind][f"{sig:.4f}"] = {
                            arm: {
                                "fails": [b for s in shs for b in s["fails"][arm]],
                                "conv": [b for s in shs for b in s["conv"][arm]],
                            }
                            for arm in arms
                        }
                with open(ck_path, "w") as f:
                    json.dump({"ct_key": ct_key, "elapsed_sec": sec, "packed": packed}, f)
                print(f"  DONE {ct_key}: wall={time.perf_counter()-t0:.1f}s | cpu_sec={sec:.1f}s | est=${sec*(MODAL_VCPU_RATE+MODAL_GIB_RATE):.4f}", flush=True)
        print(f"ALL BP-OSD DONE! total_cpu_sec={total_sec:.1f}s | est=${total_sec*(MODAL_VCPU_RATE+MODAL_GIB_RATE):.4f}", flush=True)

    elif stage == "relay":
        # Run Canonical Relay-BP-5 (601 legs, NO OSD fallback) cleanly in 20-shot subshards
        # for the 6 primary/crossing (code, T) combos: BB18_T6, BB72_T6, BB144_T6, BB144_T12, Tri48_T6, Tri108_T6
        relay_targets = {("BB18", 6), ("BB72", 6), ("BB144", 6), ("BB144", 12), ("Tri48", 6), ("Tri108", 6)}
        total_sec = 0.0
        sub_sz = 20
        n_sub = per // sub_sz
        for cn, sp in all_specs.items():
            for T in sp["T_list"]:
                if (cn, T) not in relay_targets:
                    continue
                ct_key = f"{cn}_T{T}"
                ck_path = os.path.join(CACHE_DIR, f"relay_{ct_key}.json")
                if os.path.exists(ck_path):
                    d_old = json.load(open(ck_path))
                    total_sec += d_old["elapsed_sec"]
                    print(f"[SKIP cached] relay_{ct_key}", flush=True)
                    continue
                tasks = []
                for gkind in ("baseline", "advanced"):
                    for sig in grid_for(cn, T, gkind):
                        for sid in range(n_shards):
                            for sub_i in range(n_sub):
                                tasks.append({
                                    "code": cn, "T": T, "grid_kind": gkind, "sigma": sig,
                                    "shard_id": sid, "sub_id": sub_i, "n_shots_full": per,
                                    "lo": sub_i * sub_sz, "hi": (sub_i + 1) * sub_sz,
                                    "base_seed": cfg["base_seed"], "kappas": kaps[ct_key],
                                })
                t0 = time.perf_counter()
                print(f"[RELAY-BP-5] Dispatching {len(tasks)} subshards (25 shots each) for {ct_key}...", flush=True)
                # Process in batches of 640 subshards to keep client heartbeat light!
                raw = []
                for b_start in range(0, len(tasks), 640):
                    raw.extend(list(worker_relay_subshard.map(tasks[b_start:b_start + 640])))
                sec = sum(r["elapsed_sec"] for r in raw)
                total_sec += sec
                packed = {}
                for gkind in ("baseline", "advanced"):
                    packed[gkind] = {}
                    for sig in grid_for(cn, T, gkind):
                        shs = sorted(
                            [r for r in raw if r["grid_kind"] == gkind and abs(r["sigma"] - sig) < 1e-9],
                            key=lambda x: (x["shard_id"], x["sub_id"]),
                        )
                        arms = list(shs[0]["fails"].keys())
                        packed[gkind][f"{sig:.4f}"] = {
                            arm: {
                                "fails": [b for s in shs for b in s["fails"][arm]],
                                "conv": [b for s in shs for b in s["conv"][arm]],
                            }
                            for arm in arms
                        }
                with open(ck_path, "w") as f:
                    json.dump({"ct_key": ct_key, "elapsed_sec": sec, "packed": packed}, f)
                print(f"  DONE relay_{ct_key}: wall={time.perf_counter()-t0:.1f}s | cpu_sec={sec:.1f}s | est=${sec*(MODAL_VCPU_RATE+MODAL_GIB_RATE):.4f}", flush=True)
        print(f"ALL RELAY-BP-5 DONE! total_cpu_sec={total_sec:.1f}s | est=${total_sec*(MODAL_VCPU_RATE+MODAL_GIB_RATE):.4f}", flush=True)

    elif stage == "merge":
        # Merge bposd + relay (if present) into results/results_v2_qldpc_main.json with all CIs & Fisher tests!
        total_bposd_sec = 0.0
        total_relay_sec = 0.0
        ler_store, conv_store, counts_store = {}, {}, {}
        bits_store: Dict[Tuple[str, int, str, str], List[np.ndarray]] = {}
        available_arms_by_gkind = {"baseline": set(), "advanced": set()}

        for cn, sp in all_specs.items():
            for T in sp["T_list"]:
                ct_key = f"{cn}_T{T}"
                bp = json.load(open(os.path.join(CACHE_DIR, f"bposd_{ct_key}.json")))
                total_bposd_sec += bp["elapsed_sec"]
                rl_path = os.path.join(CACHE_DIR, f"relay_{ct_key}.json")
                rl = json.load(open(rl_path)) if os.path.exists(rl_path) else None
                if rl:
                    total_relay_sec += rl["elapsed_sec"]

                ler_store[ct_key], conv_store[ct_key], counts_store[ct_key] = {}, {}, {}
                for gkind in ("baseline", "advanced"):
                    g = grid_for(cn, T, gkind)
                    first_sig = f"{g[0]:.4f}"
                    arms_here = list(bp["packed"][gkind][first_sig].keys())
                    if rl and first_sig in rl["packed"][gkind]:
                        arms_here += list(rl["packed"][gkind][first_sig].keys())
                    for arm in arms_here:
                        if not (gkind == "advanced" and arm == "Yao_Analog_RepoCfg") and arm != "PureZak_Unsigned_d045_it10":
                            available_arms_by_gkind[gkind].add(arm)
                        arm_key = arm if not (gkind == "advanced" and arm == "Yao_Analog_RepoCfg") else "Yao_Analog_RepoCfg_advgrid"
                        ler_store[ct_key][arm_key] = {"sigmas": g, "ler": []}
                        conv_store[ct_key][arm_key] = {"sigmas": g, "conv_rate": []}
                        counts_store[ct_key][arm_key] = []
                        bits_store[(cn, T, gkind, arm)] = []
                        for sig in g:
                            sk = f"{sig:.4f}"
                            src = bp["packed"][gkind][sk][arm] if arm in bp["packed"][gkind][sk] else rl["packed"][gkind][sk][arm]
                            f_arr = np.asarray(src["fails"], dtype=np.uint8)
                            c_arr = np.asarray(src["conv"], dtype=np.uint8)
                            bits_store[(cn, T, gkind, arm)].append(f_arr)
                            ler_store[ct_key][arm_key]["ler"].append(float(np.mean(f_arr)))
                            conv_store[ct_key][arm_key]["conv_rate"].append(float(np.mean(c_arr)))
                            counts_store[ct_key][arm_key].append({"sigma": sig, "k": int(np.sum(f_arr)), "n": int(len(f_arr)), "conv": int(np.sum(c_arr))})

        base_arms = [a for a in cfg["arms"]["baseline_grid"] if a in available_arms_by_gkind["baseline"]]
        adv_arms = [a for a in cfg["arms"]["advanced_grid"] if a in available_arms_by_gkind["advanced"]]

        fixed_ler_summary = {}
        for label, cn, T in [("BB144_T6", "BB144", 6), ("BB144_T12", "BB144", 12), ("Tri108_T6", "Tri108", 6)]:
            fixed_ler_summary[label] = {}
            for tgt in [0.10, 0.01]:
                tkey = f"LER_{int(round(tgt * 100))}pct"
                arm_res, arm_boot = {}, {}
                for gkind, alist in [("baseline", base_arms), ("advanced", adv_arms)]:
                    g = grid_for(cn, T, gkind)
                    for arm in alist:
                        arm_res[arm], arm_boot[arm] = vm.bootstrap_fixed_ler(g, bits_store[(cn, T, gkind, arm)], tgt)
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
                    if a in arm_res and b in arm_res:
                        diffs[f"{a}_minus_{b}"] = vm.bootstrap_diff_summary(arm_res[a]["point"], arm_boot[a], arm_res[b]["point"], arm_boot[b])
                fixed_ler_summary[label][tkey] = {"arms": arm_res, "diffs_dB": diffs}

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
                for gkind, alist in [("baseline", base_arms), ("advanced", adv_arms)]:
                    g1, g2 = grid_for(c1, t1, gkind), grid_for(c2, t2, gkind)
                    common = sorted(set(g1).intersection(set(g2)))
                    idx1, idx2 = [g1.index(x) for x in common], [g2.index(x) for x in common]
                    for arm in alist:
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
                    if a in p_res and b in p_res:
                        p_diffs[f"{a}_minus_{b}"] = vm.bootstrap_diff_summary(p_res[a]["point"], p_boot[a], p_res[b]["point"], p_boot[b])
                cross_summary[grp_name][pname] = {"arms": p_res, "diffs_dB": p_diffs}

        ablation_2x2 = {}
        for cn, T, sigs in [("BB72", 6, [0.25, 0.28, 0.31]), ("BB144", 6, [0.25, 0.28, 0.31]), ("Tri48", 6, [0.16, 0.19, 0.22]), ("Tri108", 6, [0.16, 0.19, 0.22])]:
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

        tot_sec = cal_res["elapsed_sec"] + total_bposd_sec + total_relay_sec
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
            "modal_compute": {
                "calibration_vcpu_sec": cal_res["elapsed_sec"],
                "bposd_vcpu_sec": total_bposd_sec,
                "relay_vcpu_sec": total_relay_sec,
                "vcpu_seconds": tot_sec,
                "gib_seconds": tot_sec,
                "est_cost_usd": tot_sec * (MODAL_VCPU_RATE + MODAL_GIB_RATE),
            },
        }
        out_p = os.path.join(ROOT, cfg["output_file"])
        with open(out_p, "w") as f:
            json.dump(res_obj, f, indent=2)
        print(f"MERGED {out_p} | total_cpu_sec={tot_sec:.1f}s | est=${res_obj['modal_compute']['est_cost_usd']:.4f}", flush=True)
