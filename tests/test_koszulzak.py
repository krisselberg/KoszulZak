"""Unit tests for KoszulZak algebraic lifts, C++/NumPy parity, gauge invariance, and null controls."""

import math
import numpy as np
from scipy.special import logsumexp
import pytest

from koszulzak import (
    SQRT_PI,
    DualGraphCSR,
    blind_circular_correlation_stat,
    build_bb_code,
    build_rotated_surface_code,
    build_tricycle_code,
    gaussian_linear_mmse_baseline,
    kalman_zak_smoother_cpp,
    verify_symplectic_lift,
    zak_dual_ancilla_bp_cpp,
)


def _pure_numpy_zak_bp_ref(rems, S_dual, sigma_sh, sigma_ind, n_iters=10, damp=0.45, Q=16):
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
                    G = (prod * ph) if S_dual[a_dst, j] < 0 else (np.conj(prod) * np.conj(ph))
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


def _pure_numpy_kalman_zak_ref(rems_all, v_a, v_step0, v_step, v_stepT, c_corr, K_g=25):
    """Independent direct-exp pure-NumPy Forward-Backward Kalman-Zak smoother."""
    Tp1 = rems_all.shape[0]
    T = Tp1 - 1
    N_tot = int(np.prod(rems_all.shape[1:]))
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
    diff_ij = g[None, :] - c_corr * g[:, None]

    for q in range(N_tot):
        r = rems[:, q]
        pe0 = pe(r[0] - g, v_step0)
        po0 = po(r[0] - g, v_step0)
        alpha = np.empty((T, K_g), dtype=np.float64)
        beta = np.empty((T, K_g), dtype=np.float64)
        a0 = prior * (pe0 + po0)
        alpha[0] = a0 / max(np.sum(a0), 1e-300)

        M_e, M_o = [], []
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

        p_odd[0, q] = np.clip(float(np.sum(prior * po0 * beta[0])) / max(float(np.sum(prior * (pe0 + po0) * beta[0])), 1e-300), 1e-12, 1.0 - 1e-12)
        for t in range(1, T):
            p_odd[t, q] = np.clip(float(alpha[t - 1] @ M_o[t - 1] @ beta[t]) / max(float(alpha[t - 1] @ (M_e[t - 1] + M_o[t - 1]) @ beta[t]), 1e-300), 1e-12, 1.0 - 1e-12)
        p_odd[T, q] = np.clip(float(np.sum(alpha[T - 1] * poT)) / max(float(np.sum(alpha[T - 1] * (peT + poT))), 1e-300), 1e-12, 1.0 - 1e-12)

        for t in range(T):
            w = alpha[t] * beta[t]
            w /= max(np.sum(w), 1e-300)
            mu = float(np.dot(w, g))
            e_hat[t, q] = mu
            var_e[t, q] = max(1e-8, float(np.dot(w, (g - mu) ** 2)))

    return p_odd.reshape(rems_all.shape), e_hat.reshape((T,) + rems_all.shape[1:]), var_e.reshape((T,) + rems_all.shape[1:])


def test_theorem1_bb_symplectic_lifts():
    specs = [
        (3, 3, (1, 0, 2), (1, 0, 2), 18, 4),
        (6, 6, (3, 1, 2), (3, 1, 2), 72, 12),
        (12, 6, (3, 1, 2), (3, 1, 2), 144, 12),
    ]
    for ell, m, ap, bp, n_exp, k_exp in specs:
        Hx, Hz, Lx, Lz, Sx, Sz = build_bb_code(ell, m, ap, bp)
        assert Hx.shape[1] == n_exp
        assert Lz.shape[0] == k_exp
        assert verify_symplectic_lift(Hx, Hz, Sx, Sz)
        assert np.linalg.norm(Hx.astype(float) @ Hz.astype(float).T) > 10.0
        assert np.linalg.norm(Sx @ Sz.T) == 0.0


def test_theorem1_tricycle_symplectic_lifts():
    specs = [
        (2, 2, 4, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 1, 2), (0, 1, 3)], [(0, 1, 0), (1, 1, 1)], 48, 6),
        (2, 2, 7, [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], [(0, 0, 3), (1, 0, 4)], [(0, 1, 0), (0, 1, 4)], 84, 6),
        (3, 3, 4, [(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)], [(0, 2, 1), (2, 1, 3)], [(2, 0, 0), (2, 1, 2)], 108, 6),
    ]
    for ell, m, np_, pa, pb, pc, n_exp, k_exp in specs:
        Hx, Hz, Lx, Lz, Sx, Sz = build_tricycle_code(ell, m, np_, pa, pb, pc)
        assert Hx.shape[1] == n_exp
        assert Lz.shape[0] == k_exp
        assert verify_symplectic_lift(Hx, Hz, Sx, Sz)
        assert np.linalg.norm(Hx.astype(float) @ Hz.astype(float).T) > 30.0
        assert np.linalg.norm(Sx @ Sz.T) == 0.0


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_theorem1_rotated_surface_lifts(d):
    Hz, Hx, Sz, Sx, Lz, Lx = build_rotated_surface_code(d)
    assert verify_symplectic_lift(Hx, Hz, Sx, Sz)
    assert np.all((Hx @ Lz) % 2 == 0)
    assert np.all((Hz @ Lx) % 2 == 0)
    assert int((Lx @ Lz) % 2) == 1


def test_theorem2_modular_gauge_invariance():
    """Shifting a dual ancilla by m*sqrt(pi) leaves folded residuals invariant and changes flip parity by a pure stabilizer."""
    Hx, Hz, Lx, Lz, Sx, Sz = build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))
    csr = DualGraphCSR(Sx)
    rng = np.random.default_rng(12345)
    n_shots = 32
    q_anc = rng.normal(0.0, 0.30, size=(n_shots, Sx.shape[0]))
    q_ind = rng.normal(0.0, 0.15, size=(n_shots, Sx.shape[1]))
    m_shift = rng.integers(-3, 4, size=q_anc.shape)
    q_tot_0 = q_ind + q_anc @ Sx
    q_tot_1 = q_ind + (q_anc + m_shift * SQRT_PI) @ Sx
    r0 = q_tot_0 - np.rint(q_tot_0 / SQRT_PI) * SQRT_PI
    r1 = q_tot_1 - np.rint(q_tot_1 / SQRT_PI) * SQRT_PI
    np.testing.assert_allclose(r0, r1, atol=1e-12)

    s0, v0, p0, f0 = zak_dual_ancilla_bp_cpp(r0, csr, 0.30, 0.15, n_iters=10, damp=0.45)
    s1, v1, p1, f1 = zak_dual_ancilla_bp_cpp(r1, csr, 0.30, 0.15, n_iters=10, damp=0.45)
    np.testing.assert_allclose(s0, s1, atol=1e-12)
    np.testing.assert_allclose(p0, p1, atol=1e-12)
    np.testing.assert_array_equal(f0, f1)

    k0 = (np.abs(np.rint(q_tot_0 / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
    k1 = (np.abs(np.rint(q_tot_1 / SQRT_PI).astype(np.int64)) % 2).astype(np.uint8)
    dk = k0 ^ k1
    assert np.all((dk @ Hz.T) % 2 == 0)
    assert np.all((dk @ Lz.T) % 2 == 0)


def test_cpp_zak_bp_numpy_parity():
    """Verify compiled C++17 FastFFT16 Zak-BP matches independent pure-NumPy O(Q^2) reference to < 1e-12."""
    Hx, Hz, Lx, Lz, Sx, Sz = build_bb_code(3, 3, (1, 0, 2), (1, 0, 2))
    csr = DualGraphCSR(Sx)
    rng = np.random.default_rng(2026)
    rems = rng.uniform(-0.48 * SQRT_PI, 0.48 * SQRT_PI, size=(12, Sx.shape[1]))
    s_c, v_c, p_c, f_c = zak_dual_ancilla_bp_cpp(rems, csr, 0.25, 0.16, n_iters=10, damp=0.45)
    s_p, v_p, p_p, f_p = _pure_numpy_zak_bp_ref(rems, Sx, 0.25, 0.16, n_iters=10, damp=0.45)
    np.testing.assert_allclose(s_c, s_p, atol=1e-12)
    np.testing.assert_allclose(v_c, v_p, atol=1e-12)
    np.testing.assert_allclose(p_c, p_p, atol=1e-12)
    np.testing.assert_array_equal(f_c, f_p)


def test_cpp_kalman_zak_numpy_parity():
    """Verify compiled C++17 PeriodicGaussLUT Kalman-Zak matches direct-exp NumPy reference within LUT accuracy (< 2e-4)."""
    rng = np.random.default_rng(2027)
    rems = rng.uniform(-0.48 * SQRT_PI, 0.48 * SQRT_PI, size=(7, 8, 9))
    c_corr = math.sqrt(0.97)
    p_c, e_c, v_c = kalman_zak_smoother_cpp(rems, 0.03, 0.06, 0.09, 0.06, c_corr, K_g=25)
    p_p, e_p, v_p = _pure_numpy_kalman_zak_ref(rems, 0.03, 0.06, 0.09, 0.06, c_corr, K_g=25)
    np.testing.assert_allclose(p_c, p_p, atol=2e-4)
    np.testing.assert_allclose(e_c, e_p, atol=2e-4)
    np.testing.assert_allclose(v_c, v_p, atol=2e-4)


def test_cpp_zak_bp_zero_noise_and_bounds():
    Hx, Hz, Lx, Lz, Sx, Sz = build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))
    csr = DualGraphCSR(Sx)
    r_zero = np.zeros((16, Sx.shape[1]), dtype=np.float64)
    s_hat, var_s, p_clean, flips = zak_dual_ancilla_bp_cpp(r_zero, csr, 0.25, 0.15, n_iters=10, damp=0.45)
    np.testing.assert_allclose(s_hat, 0.0, atol=1e-12)
    assert np.all(flips == 0)
    assert np.all((p_clean > 0.0) & (p_clean < 0.05))
    assert np.all(np.isfinite(var_s)) and np.all(var_s > 0.0)


def test_cpp_kalman_zak_zero_noise_and_symmetry():
    T, n_shots, n_q = 6, 8, 18
    c_corr = math.sqrt(0.97)
    r_zero = np.zeros((T + 1, n_shots, n_q), dtype=np.float64)
    p_odd, e_hat, var_e = kalman_zak_smoother_cpp(r_zero, 0.03, 0.06, 0.09, 0.06, c_corr, K_g=25)
    assert p_odd.shape == (T + 1, n_shots, n_q)
    assert e_hat.shape == (T, n_shots, n_q)
    assert var_e.shape == (T, n_shots, n_q)
    np.testing.assert_allclose(e_hat, 0.0, atol=1e-12)
    assert np.all((p_odd > 0.0) & (p_odd < 0.05))

    rng = np.random.default_rng(7)
    r_rand = rng.uniform(-0.4 * SQRT_PI, 0.4 * SQRT_PI, size=(T + 1, n_shots, n_q))
    p1, e1, v1 = kalman_zak_smoother_cpp(r_rand, 0.04, 0.08, 0.12, 0.08, c_corr, K_g=25)
    p2, e2, v2 = kalman_zak_smoother_cpp(-r_rand, 0.04, 0.08, 0.12, 0.08, c_corr, K_g=25)
    np.testing.assert_allclose(p1, p2, atol=1e-11)
    np.testing.assert_allclose(e1, -e2, atol=1e-11)
    np.testing.assert_allclose(v1, v2, atol=1e-11)


def test_blind_circular_cf_separates_independent_vs_coupled():
    Hx, Hz, Lx, Lz, Sx, Sz = build_bb_code(6, 6, (3, 1, 2), (3, 1, 2))
    rng = np.random.default_rng(42)
    n_shots = 300
    q_ind_only = rng.normal(0.0, 0.28, size=(n_shots, Sx.shape[1]))
    r_ind = q_ind_only - np.rint(q_ind_only / SQRT_PI) * SQRT_PI
    stat_null = blind_circular_correlation_stat(r_ind, Sx)
    q_anc = rng.normal(0.0, 0.25, size=(n_shots, Sx.shape[0]))
    q_loc = rng.normal(0.0, 0.15, size=(n_shots, Sx.shape[1]))
    q_cpl = q_loc + q_anc @ Sx
    r_cpl = q_cpl - np.rint(q_cpl / SQRT_PI) * SQRT_PI
    stat_cpl = blind_circular_correlation_stat(r_cpl, Sx)
    assert abs(stat_null) < 0.02
    assert stat_cpl > 0.05


def test_gaussian_linear_baseline_shapes_and_finiteness():
    Hx, Hz, Lx, Lz, Sx, Sz = build_bb_code(3, 3, (1, 0, 2), (1, 0, 2))
    rng = np.random.default_rng(99)
    r = rng.uniform(-0.5 * SQRT_PI, 0.5 * SQRT_PI, size=(20, Sx.shape[1]))
    s_hat, var_s, p_clean, flips = gaussian_linear_mmse_baseline(r, Sx, 0.25, 0.18)
    assert s_hat.shape == (20, Sx.shape[0])
    assert var_s.shape == (20, Sx.shape[0])
    assert p_clean.shape == (20, Sx.shape[1])
    assert flips.shape == (20, Sx.shape[1])
    assert np.all(np.isfinite(p_clean)) and np.all((p_clean > 0.0) & (p_clean < 0.5))


def test_kalman_kg_gt_64_safe():
    """Verify kalman_zak_smoother_cpp supports K_g > 64 without stack overflow."""
    rng = np.random.default_rng(101)
    rems = rng.uniform(-0.4 * SQRT_PI, 0.4 * SQRT_PI, size=(5, 4, 6))
    p_odd, e_hat, var_e = kalman_zak_smoother_cpp(rems, 0.03, 0.06, 0.09, 0.06, math.sqrt(0.97), K_g=75)
    assert p_odd.shape == (5, 4, 6)
    assert np.all(np.isfinite(p_odd)) and np.all(np.isfinite(e_hat)) and np.all(np.isfinite(var_e))


def test_unified_crossing_rejects_zero_ties():
    """Verify the single unified crossing estimator ignores 0=0 tie intervals and detects strict crossings above LER floor."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
    import v2_metrics as vm

    sig = [0.16, 0.18, 0.20, 0.22, 0.24]
    y_small = [0.0, 0.002, 0.05, 0.15, 0.30]
    y_large = [0.0, 0.0, 0.02, 0.20, 0.45]
    res = vm.unified_crossing(sig, y_small, y_large)
    assert res is not None
    assert 0.20 < res["sigma_th"] < 0.22
    # Pure 0 -> tiny below floor must NOT trigger a bogus crossing
    assert vm.unified_crossing(sig, [0.0, 0.0, 0.005, 0.004, 0.003], [0.0, 0.0, 0.0, 0.005, 0.006]) is None
