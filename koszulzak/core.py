"""Python ctypes interface to the compiled C++17 KoszulZak core engine."""

import ctypes
import math
import os
import subprocess
import numpy as np
from scipy.special import logsumexp

SQRT_PI = math.sqrt(math.pi)
_HERE = os.path.dirname(os.path.abspath(__file__))
_CPP_DIR = os.path.join(_HERE, "cpp")
_SRC_PATH = os.path.join(_CPP_DIR, "spacetime_zakkalman_core.cpp")
_LIB_PATH = os.path.join(_CPP_DIR, "libspacetime_zk.so")

_LIB = None


def get_lib():
    """Compile (if needed) and load the C++17 shared library."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not os.path.exists(_LIB_PATH) or (
        os.path.exists(_SRC_PATH) and os.path.getmtime(_SRC_PATH) > os.path.getmtime(_LIB_PATH)
    ):
        cc = "clang++" if os.uname().sysname == "Darwin" else "g++"
        cmd = [
            cc,
            "-O3",
            "-std=c++17",
            "-march=native",
            "-shared",
            "-fPIC",
            _SRC_PATH,
            "-o",
            _LIB_PATH,
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(_LIB_PATH)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.zak_dual_ancilla_bp_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_i32p, c_i32p, c_dp, c_i32p, c_i32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
        c_dp, c_dp, c_dp, c_u8p,
    ]
    lib.kalman_zak_smoother_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_dp, c_dp, c_dp,
    ]
    _LIB = lib
    return _LIB


class DualGraphCSR:
    """Sparse CSR representation of a signed dual-stabilizer check matrix S_dual."""

    def __init__(self, S_dual: np.ndarray):
        S_dual = np.asarray(S_dual, dtype=np.float64)
        self.m_dual, self.n_q = S_dual.shape
        self.S_dual = S_dual
        q_row_ptr = [0]
        q_chk_idx = []
        q_sgn = []
        a_edges = [[] for _ in range(self.m_dual)]
        for j in range(self.n_q):
            nz = np.flatnonzero(S_dual[:, j])
            for a in nz:
                eid = len(q_chk_idx)
                q_chk_idx.append(int(a))
                q_sgn.append(float(S_dual[a, j]))
                a_edges[int(a)].append(eid)
            q_row_ptr.append(len(q_chk_idx))
        a_row_ptr = [0]
        a_edge_idx = []
        for a in range(self.m_dual):
            a_edge_idx.extend(a_edges[a])
            a_row_ptr.append(len(a_edge_idx))

        self.nnz = len(q_chk_idx)
        self.q_row_ptr = np.ascontiguousarray(q_row_ptr, dtype=np.int32)
        self.q_chk_idx = np.ascontiguousarray(q_chk_idx, dtype=np.int32)
        self.q_sgn = np.ascontiguousarray(q_sgn, dtype=np.float64)
        self.a_row_ptr = np.ascontiguousarray(a_row_ptr, dtype=np.int32)
        self.a_edge_idx = np.ascontiguousarray(a_edge_idx, dtype=np.int32)


def zak_dual_ancilla_bp_cpp(
    rems: np.ndarray,
    csr: DualGraphCSR,
    sigma_sh: float,
    sigma_ind: float,
    n_iters: int = 10,
    damp: float = 0.45,
):
    """Run compiled C++17 Q=16 periodic Zak-Fourier BP on the dual stabilizer graph."""
    lib = get_lib()
    rems_c = np.ascontiguousarray(rems, dtype=np.float64)
    n_shots, n_q = rems_c.shape
    if n_q != csr.n_q:
        raise ValueError(f"Expected {csr.n_q} data modes, got {n_q}")
    s_hat = np.empty((n_shots, csr.m_dual), dtype=np.float64)
    var_s = np.empty((n_shots, csr.m_dual), dtype=np.float64)
    p_clean = np.empty((n_shots, n_q), dtype=np.float64)
    flips = np.empty((n_shots, n_q), dtype=np.uint8)

    lib.zak_dual_ancilla_bp_c(
        n_shots, n_q, csr.m_dual, csr.nnz,
        rems_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        csr.q_row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        csr.q_chk_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        csr.q_sgn.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        csr.a_row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        csr.a_edge_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        float(sigma_sh), float(sigma_ind), int(n_iters), float(damp),
        s_hat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        var_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p_clean.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flips.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return s_hat, var_s, p_clean, flips


def kalman_zak_smoother_cpp(
    rems_all: np.ndarray,
    v_a: float,
    v_step0: float,
    v_step: float,
    v_stepT: float,
    c_corr: float,
    K_g: int = 27,
):
    """Run compiled C++17 O(T * K^2) exact Forward-Backward Kalman-Zak smoother."""
    lib = get_lib()
    orig_shape = rems_all.shape
    Tp1 = orig_shape[0]
    T = Tp1 - 1
    N_tot = int(np.prod(orig_shape[1:]))
    rems_c = np.ascontiguousarray(rems_all.reshape(Tp1, N_tot), dtype=np.float64)
    p_odd = np.empty((Tp1, N_tot), dtype=np.float64)
    e_hat = np.empty((T, N_tot), dtype=np.float64)
    var_e = np.empty((T, N_tot), dtype=np.float64)

    lib.kalman_zak_smoother_c(
        T, N_tot,
        rems_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(v_a), float(v_step0), float(v_step), float(v_stepT), float(c_corr),
        int(K_g),
        p_odd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        e_hat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        var_e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return (
        p_odd.reshape(orig_shape),
        e_hat.reshape((T,) + orig_shape[1:]),
        var_e.reshape((T,) + orig_shape[1:]),
    )


def gaussian_linear_mmse_baseline(
    rems: np.ndarray, S_dual: np.ndarray, sigma_sh: float, sigma_ind: float
):
    """Unwrapped Gaussian/Mahalanobis linear MMSE baseline on folded residuals."""
    v_sh = max(sigma_sh * sigma_sh, 1e-8)
    v_ind = max(sigma_ind * sigma_ind, 1e-8)
    m_dual = S_dual.shape[0]
    A = S_dual @ S_dual.T + (v_ind / v_sh) * np.eye(m_dual, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    W = A_inv @ S_dual
    s_hat = rems @ W.T
    Sigma_s = v_ind * A_inv
    var_s_diag = np.clip(np.diag(Sigma_s), 1e-6, v_sh)
    var_s = np.broadcast_to(var_s_diag[None, :], s_hat.shape).copy()
    v_eff_q = v_ind + np.sum((S_dual.T @ Sigma_s) * S_dual.T, axis=1)
    diff = rems - (s_hat @ S_dual)
    k_fl = np.rint(diff / SQRT_PI).astype(np.int64)
    r_cl = diff - k_fl * SQRT_PI
    flips = (np.abs(k_fl) % 2).astype(np.uint8)

    ms_odd = np.array([-3.0, -1.0, 1.0, 3.0]) * SQRT_PI
    ms_all = np.arange(-3, 4, dtype=np.float64) * SQRT_PI
    inv_2v = 0.5 / np.maximum(v_eff_q[None, :, None], 1e-8)
    l_odd = logsumexp(-inv_2v * ((r_cl[:, :, None] - ms_odd) ** 2), axis=-1)
    l_all = logsumexp(-inv_2v * ((r_cl[:, :, None] - ms_all) ** 2), axis=-1)
    p_clean = np.clip(np.exp(l_odd - l_all), 1e-12, 0.499999)
    return s_hat, var_s, p_clean, flips


def blind_circular_correlation_stat(rems: np.ndarray, S_dual: np.ndarray) -> float:
    """Centered blind circular characteristic-function excess detecting shared ancilla back-action."""
    w_cf = 2.0 * math.pi / SQRT_PI
    z_cf = np.exp(1j * w_cf * rems)
    c1_sq = float(np.mean(np.abs(np.mean(z_cf, axis=0)) ** 2))
    pair_corrs = []
    for a in range(S_dual.shape[0]):
        cols = np.flatnonzero(S_dual[a])
        if len(cols) < 2:
            continue
        sgn = S_dual[a, cols]
        for u in range(len(cols)):
            for v in range(u + 1, len(cols)):
                if sgn[u] * sgn[v] > 0:
                    pair_corrs.append(float(np.real(np.mean(z_cf[:, cols[u]] * np.conj(z_cf[:, cols[v]])))))
                else:
                    pair_corrs.append(float(np.real(np.mean(z_cf[:, cols[u]] * z_cf[:, cols[v]]))))
    return float(np.mean(pair_corrs)) - c1_sq if pair_corrs else 0.0
