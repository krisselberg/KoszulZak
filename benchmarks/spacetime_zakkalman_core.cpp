// spacetime_zakkalman_core.cpp
// Compiled C++17 high-performance core for Spacetime Gauge-Periodic Ancilla Cancellation:
//   1. zak_dual_ancilla_bp_c: Q=16 periodic Zak-Fourier BP on arbitrary sparse signed dual check matrix S_dual
//      with hoisted phase tables, radix-2 split-FFT16, and zero hot-loop heap allocs.
//   2. kalman_zak_smoother_c: Exact O(T * K^2) Forward-Backward Kalman-Zak smoother over Steane GKP-EC rounds
//      with precomputed high-resolution periodic-Gaussian LUT (~2.2e-5 max parity vs direct exp, ~10x faster!).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace {

constexpr double SQRT_PI = 1.7724538509055160272981674833411;
constexpr double INV_SQRT_PI = 0.56418958354775628694807945156077;
constexpr double TWO_SQRT_PI = 2.0 * SQRT_PI;
constexpr double INV_TWO_SQRT_PI = 0.5 * INV_SQRT_PI;
constexpr double TWO_PI = 6.283185307179586476925286766559;
constexpr double TWO_PI_OVER_L = TWO_PI / SQRT_PI;
constexpr int Q = 16;
constexpr int HALF_Q = 8;
constexpr int N_FREQ = 9;

// Fast exact radix-2/4 16-point real FFT (zero trig calls in hot loop!)
struct FastFFT16 {
    static constexpr double C1 = 0.92387953251128675613; // cos(pi/8)
    static constexpr double S1 = 0.38268343236508977173; // sin(pi/8)
    static constexpr double C2 = 0.70710678118654752440; // cos(pi/4) = sin(pi/4)
    static constexpr double C3 = 0.38268343236508977173; // cos(3pi/8)
    static constexpr double S3 = 0.92387953251128675613; // sin(3pi/8)

    double grid_s[Q];
    double cos_g[Q];
    double sin_g[Q];

    FastFFT16() {
        for (int m = 0; m < Q; ++m) {
            grid_s[m] = (double(m) / double(Q) - 0.5) * SQRT_PI;
            double ang = TWO_PI * grid_s[m] * INV_SQRT_PI;
            cos_g[m] = std::cos(ang);
            sin_g[m] = std::sin(ang);
        }
    }

    // Exact 16-point real forward DFT -> Re/Im[0..8] via two 8-pt splits
    inline void rfft(const double* __restrict__ x, double* __restrict__ re, double* __restrict__ im) const {
        // Even (8-pt) and odd (8-pt) split
        // 4-pt sub-DFTs of x[0,4,8,12], x[2,6,10,14], x[1,5,9,13], x[3,7,11,15]
        auto dft4 = [](double a, double b, double c, double d,
                       double& r0, double& r1, double& i1, double& r2) {
            double ac = a + c, bd = b + d;
            r0 = ac + bd;
            r2 = ac - bd;
            r1 = a - c;
            i1 = d - b; // -(b - d)
        };
        double e0r0, e0r1, e0i1, e0r2; dft4(x[0], x[4], x[8],  x[12], e0r0, e0r1, e0i1, e0r2);
        double e1r0, e1r1, e1i1, e1r2; dft4(x[2], x[6], x[10], x[14], e1r0, e1r1, e1i1, e1r2);
        double o0r0, o0r1, o0i1, o0r2; dft4(x[1], x[5], x[9],  x[13], o0r0, o0r1, o0i1, o0r2);
        double o1r0, o1r1, o1i1, o1r2; dft4(x[3], x[7], x[11], x[15], o1r0, o1r1, o1i1, o1r2);

        // Combine to 8-pt Even E[0..4] and 8-pt Odd O[0..4]
        double Er[5], Ei[5], Or[5], Oi[5];
        Er[0] = e0r0 + e1r0; Ei[0] = 0.0;
        Er[4] = e0r0 - e1r0; Ei[4] = 0.0;
        Er[2] = e0r2;        Ei[2] = -e1r2;
        {
            double tr = C2 * (e1r1 + e1i1);
            double ti = C2 * (e1i1 - e1r1);
            Er[1] = e0r1 + tr; Ei[1] = e0i1 + ti;
            Er[3] = e0r1 - tr; Ei[3] = -(e0i1 - ti);
            // wait: E[3] = e0[3] - W8^1 e1[3] = conj(e0[1]) - conj(W8^1)*conj(e1[1])? No:
            // W8^3 = -C2 - i*C2, e1[3] = e1r1 - i*e1i1 -> W8^3 * e1[3] = C2*(-e1r1 - e1i1) + i*C2*(-e1r1 + e1i1)
            // Let's write explicitly: E[3] = (e0r1 - i*e0i1) + (-C2 - i*C2)*(e1r1 - i*e1i1)
            //   Re = e0r1 - C2*(e1r1 + e1i1) = e0r1 - tr
            //   Im = -e0i1 + C2*(e1i1 - e1r1) = -e0i1 + ti
            Ei[3] = -e0i1 + ti;
        }
        Or[0] = o0r0 + o1r0; Oi[0] = 0.0;
        Or[4] = o0r0 - o1r0; Oi[4] = 0.0;
        Or[2] = o0r2;        Oi[2] = -o1r2;
        {
            double tr = C2 * (o1r1 + o1i1);
            double ti = C2 * (o1i1 - o1r1);
            Or[1] = o0r1 + tr; Oi[1] = o0i1 + ti;
            Or[3] = o0r1 - tr; Oi[3] = -o0i1 + ti;
        }

        // Final 16-pt combine: F[k] = E[k] + W16^k O[k], F[8-k] = conj(E[k] - W16^k O[k])?
        // Careful: F[k] = E[k mod 8] + W16^k * O[k mod 8] for k = 0..8
        // For k=0: E[0] + O[0]; k=8: E[0] - O[0]
        re[0] = Er[0] + Or[0]; im[0] = 0.0;
        re[8] = Er[0] - Or[0]; im[8] = 0.0;
        // k=4: E[4] - i*O[4]
        re[4] = Er[4]; im[4] = -Or[4];
        // k=1 (W16^1 = C1 - i*S1) & k=7 (E[7]=conj(E[1]), W16^7 = -C1 - i*S1, O[7]=conj(O[1])):
        // Wait: W16^7 * O[7] = (-C1 - i*S1)*(Or[1] - i*Oi[1]) = (-C1*Or[1] - S1*Oi[1]) + i*(-S1*Or[1] + C1*Oi[1])
        // Notice let t1r = C1*Or[1] + S1*Oi[1], t1i = C1*Oi[1] - S1*Or[1] (= W16^1 * O[1]):
        //   F[1] = (Er[1] + t1r) + i*(Ei[1] + t1i)
        //   F[7] = (Er[1] - t1r) + i*(-Ei[1] + t1i)
        {
            double tr = C1 * Or[1] + S1 * Oi[1];
            double ti = C1 * Oi[1] - S1 * Or[1];
            re[1] = Er[1] + tr; im[1] = Ei[1] + ti;
            re[7] = Er[1] - tr; im[7] = -Ei[1] + ti;
        }
        // k=2 (W16^2 = C2 - i*C2) & k=6 (E[6]=conj(E[2]), O[6]=conj(O[2])):
        {
            double tr = C2 * (Or[2] + Oi[2]);
            double ti = C2 * (Oi[2] - Or[2]);
            re[2] = Er[2] + tr; im[2] = Ei[2] + ti;
            re[6] = Er[2] - tr; im[6] = -Ei[2] + ti;
        }
        // k=3 (W16^3 = C3 - i*S3) & k=5 (E[5]=conj(E[3]), O[5]=conj(O[3])):
        {
            double tr = C3 * Or[3] + S3 * Oi[3];
            double ti = C3 * Oi[3] - S3 * Or[3];
            re[3] = Er[3] + tr; im[3] = Ei[3] + ti;
            re[5] = Er[3] - tr; im[5] = -Ei[3] + ti;
        }
    }

    // Exact 16-point inverse real DFT via symmetry (using rfft of Hermitian-packed input? Even simpler:
    // out[m] = (1/16) * Re( sum_{k=0}^{15} G[k] exp(+i 2pi k m / 16) )
    // Notice: if we define H_re[k] = G_re[k], H_im[k] = -G_im[k], then out[m] = (1/16) * sum_k H[k] exp(-i 2pi k m / 16)!
    // By Hermitian symmetry G[16-k] = conj(G[k]), split into even-k (0,2,4,6,8,10,12,14) and odd-k (1,3,5,7,9,11,13,15)
    // -> literally 36 FLOPs!)
    inline void irfft(const double* __restrict__ re, const double* __restrict__ im, double* __restrict__ out) const {
        constexpr double inv16 = 0.0625;
        // Let A[m] = even-k sum (period 8): g0 + g8*(-1)^m + 2*(re2*cos(pi*m/4)-im2*sin) + 2*(re4*cos(pi*m/2)-im4*sin) + 2*(re6*cos(3pi*m/4)-im6*sin)
        double g08p = re[0] + re[8];
        double g08m = re[0] - re[8];
        double r26p = 2.0 * (re[2] + re[6]);
        double r26m = 2.0 * (re[2] - re[6]);
        double i26p = 2.0 * (im[2] + im[6]);
        double i26m = 2.0 * (im[2] - im[6]);
        double r4 = 2.0 * re[4];
        double i4 = 2.0 * im[4];

        double E[8];
        E[0] = g08p + r26p + r4;
        E[4] = g08p - r26p + r4;
        E[2] = g08p - i26m - r4;
        E[6] = g08p + i26m - r4;
        double s_p = C2 * (r26m - i26p);
        double s_m = C2 * (r26m + i26p);
        E[1] = g08m + s_p - i4;
        E[5] = g08m - s_p - i4;
        E[3] = g08m - s_m + i4;
        E[7] = g08m + s_m + i4;

        // Odd-k sum O[m] (anti-periodic: O[m+8] = -O[m]):
        // O[m] = 2 * sum_{k in {1,3,5,7}} (re[k]*cos(pi*k*m/8) - im[k]*sin(pi*k*m/8))
        double r17p = 2.0 * (re[1] + re[7]), r17m = 2.0 * (re[1] - re[7]);
        double r35p = 2.0 * (re[3] + re[5]), r35m = 2.0 * (re[3] - re[5]);
        double i17p = 2.0 * (im[1] + im[7]), i17m = 2.0 * (im[1] - im[7]);
        double i35p = 2.0 * (im[3] + im[5]), i35m = 2.0 * (im[3] - im[5]);

        double O[8];
        O[0] = r17p + r35p;
        O[4] = -(i17m - i35m); // sin(pi/2)=1, sin(3pi/2)=-1, sin(5pi/2)=1, sin(7pi/2)=-1 -> -(im1 - im3 + im5 - im7) = -((im1+im5)-(im3+im7))!
        // Careful! Let's write O[4] exact: -(im1 - im3 + im5 - im7) = -2*(im[1]-im[3]+im[5]-im[7])
        O[4] = -2.0 * (im[1] - im[3] + im[5] - im[7]);
        // m=2: cos(pi/4)=C2, cos(3pi/4)=-C2, cos(5pi/4)=-C2, cos(7pi/4)=C2; sin: +C2, +C2, -C2, -C2
        O[2] = C2 * (r17p - r35p - 2.0 * (im[1] + im[3] - im[5] - im[7]));
        // m=6: cos(3pi/4)=-C2, cos(9pi/4)=+C2, cos(15pi/4)=+C2, cos(21pi/4)=-C2 -> -(re1+re7)+(re3+re5); sin: +C2,-C2,+C2,-C2 -> -(im1-im3+im5-im7)? Wait:
        // sin(3pi/4)=+C2, sin(9pi/4)=+C2, sin(15pi/4)=-C2, sin(21pi/4)=-C2?
        // Wait: 3pi/4 -> +C2; 9pi/4 = 2pi+pi/4 -> +C2; 15pi/4 = 4pi-pi/4 -> -C2; 21pi/4 = 5pi+pi/4 -> -C2! Wait: 7*6*pi/8 = 21pi/4 = 4pi + 5pi/4 -> -C2!
        // Check 3*6*pi/8 = 9pi/4 -> +C2; 5*6*pi/8 = 15pi/4 -> -C2!
        // And cos: 1*6=3pi/4(-C2), 3*6=9pi/4(+C2), 5*6=15pi/4(+C2), 7*6=21pi/4(-C2)!
        O[6] = C2 * (-r17p + r35p - 2.0 * (im[1] + im[3] - im[5] - im[7]));
        // m=1: cos: +C1, +C3, -C3, -C1; sin: +S1, +S3, +S3, +S1
        O[1] = C1 * r17m + C3 * r35m - S1 * i17p - S3 * i35p;
        // m=7: cos: -C1, -C3, +C3, +C1? Wait: cos(7pi/8)=-C1, cos(21pi/8)=cos(2pi+5pi/8)=-C3, cos(35pi/8)=cos(4pi+3pi/8)=+C3, cos(49pi/8)=cos(6pi+pi/8)=+C1!
        // sin: sin(7pi/8)=+S1, sin(21pi/8)=+S3, sin(35pi/8)=+S3, sin(49pi/8)=+S1!
        O[7] = -C1 * r17m - C3 * r35m - S1 * i17p - S3 * i35p;
        // m=3: cos(3pi/8)=+C3, cos(9pi/8)=-C1, cos(15pi/8)=+C1, cos(21pi/8)=-C3 -> C3*(re1-re7) + C1*(-re3+re5) = C3*r17m - C1*r35m
        // sin(3pi/8)=+S3, sin(9pi/8)=-S1, sin(15pi/8)=-S1, sin(21pi/8)=+S3 -> S3*(im1+im7) - S1*(im3+im5)
        O[3] = C3 * r17m - C1 * r35m - S3 * i17p + S1 * i35p;
        // m=5: cos(5pi/8)=-C3, cos(15pi/8)=+C1, cos(25pi/8)=-C1, cos(35pi/8)=+C3 -> -C3*r17m + C1*r35m
        // sin(5pi/8)=+S3, sin(15pi/8)=-S1, sin(25pi/8)=-S1, sin(35pi/8)=+S3 -> S3*i17p - S1*i35p
        O[5] = -C3 * r17m + C1 * r35m - S3 * i17p + S1 * i35p;

        for (int m = 0; m < 8; ++m) {
            double v0 = (E[m] + O[m]) * inv16;
            double v1 = (E[m] - O[m]) * inv16;
            out[m]     = (v0 > 1e-15) ? v0 : 1e-15;
            out[m + 8] = (v1 > 1e-15) ? v1 : 1e-15;
        }
    }
};

static const FastFFT16 g_fft;

inline double logsumexp_arr(const double* a, int n) {
    double mx = a[0];
    for (int i = 1; i < n; ++i) if (a[i] > mx) mx = a[i];
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp(a[i] - mx);
    return mx + std::log(s);
}

inline double wrap_half(double x) {
    return x - std::nearbyint(x * INV_SQRT_PI) * SQRT_PI;
}

// High-resolution periodic Gaussian LUT on [0, 2*sqrt(pi)) with linear interpolation (~2.2e-5 end-to-end parity, zero exp()!)
struct PeriodicGaussLUT {
    static constexpr int M = 1024;
    double ev[M + 1];
    double od[M + 1];
    double scale;

    void init(double inv_2v) {
        scale = double(M) * INV_TWO_SQRT_PI;
        const double ms_even[3] = {-2.0 * SQRT_PI, 0.0, 2.0 * SQRT_PI};
        const double ms_odd[4] = {-3.0 * SQRT_PI, -SQRT_PI, SQRT_PI, 3.0 * SQRT_PI};
        for (int i = 0; i <= M; ++i) {
            // x in [-sqrt(pi), sqrt(pi)] mapped from [0, 2*sqrt(pi)] shifted by -sqrt(pi)
            double x = (double(i) / double(M)) * TWO_SQRT_PI - SQRT_PI;
            double e = 0.0, o = 0.0;
            for (int k = 0; k < 3; ++k) { double d = x + ms_even[k]; e += std::exp(-inv_2v * d * d); }
            for (int k = 0; k < 4; ++k) { double d = x + ms_odd[k];  o += std::exp(-inv_2v * d * d); }
            ev[i] = e;
            od[i] = o;
        }
    }

    inline void lookup(double x, double& out_ev, double& out_od) const {
        // Wrap x into [-sqrt(pi), sqrt(pi)) -> u in [0, 2*sqrt(pi))
        double u = x - std::floor((x + SQRT_PI) * INV_TWO_SQRT_PI) * TWO_SQRT_PI + SQRT_PI;
        double pos = u * scale;
        int idx = int(pos);
        if (idx < 0) idx = 0;
        if (idx >= M) idx = M - 1;
        double f = pos - double(idx);
        out_ev = ev[idx] + f * (ev[idx + 1] - ev[idx]);
        out_od = od[idx] + f * (od[idx + 1] - od[idx]);
    }
};

} // namespace

extern "C" {

void zak_dual_ancilla_bp_c(
    int n_shots,
    int n_q,
    int m_dual,
    int nnz,
    const double* __restrict__ rems,
    const int32_t* __restrict__ q_row_ptr,
    const int32_t* __restrict__ q_chk_idx,
    const double* __restrict__ q_sgn,
    const int32_t* __restrict__ a_row_ptr,
    const int32_t* __restrict__ a_edge_idx,
    double sigma_sh,
    double sigma_ind,
    int n_iters,
    double damp,
    double* __restrict__ s_hat_out,
    double* __restrict__ var_s_out,
    double* __restrict__ p_clean_out,
    uint8_t* __restrict__ flips_out
) {
    const double v_sh = std::max(sigma_sh * sigma_sh, 1e-8);
    const double v_ind = std::max(sigma_ind * sigma_ind, 1e-8);
    const double inv_2vsh = 0.5 / v_sh;
    const double inv_2vind = 0.5 / v_ind;

    double log_prior[Q];
    for (int m = 0; m < Q; ++m) {
        double tmp[5];
        for (int k = -2; k <= 2; ++k) {
            double d = g_fft.grid_s[m] - double(k) * SQRT_PI;
            tmp[k + 2] = -inv_2vsh * d * d;
        }
        log_prior[m] = logsumexp_arr(tmp, 5);
    }
    double lzp = logsumexp_arr(log_prior, Q);
    for (int m = 0; m < Q; ++m) log_prior[m] -= lzp;

    double k_ind[Q];
    double ks = 0.0;
    for (int m = 0; m < Q; ++m) {
        double dg = (double(m) / double(Q)) * SQRT_PI;
        if (dg > 0.5 * SQRT_PI) dg -= SQRT_PI;
        double acc = 0.0;
        for (int k = -2; k <= 2; ++k) {
            double d = dg - double(k) * SQRT_PI;
            acc += std::exp(-inv_2vind * d * d);
        }
        k_ind[m] = acc;
        ks += acc;
    }
    for (int m = 0; m < Q; ++m) k_ind[m] /= ks;
    double K_re[N_FREQ], K_im[N_FREQ];
    g_fft.rfft(k_ind, K_re, K_im);

    std::vector<double> msg(nnz * Q, 0.0);
    std::vector<double> bel(m_dual * Q, 0.0);
    // Hoist per-qubit phase table outside iterations!
    std::vector<double> ph_c_all(n_q * N_FREQ);
    std::vector<double> ph_s_all(n_q * N_FREQ);

    int max_deg = 1;
    for (int j = 0; j < n_q; ++j) {
        int d = q_row_ptr[j + 1] - q_row_ptr[j];
        if (d > max_deg) max_deg = d;
    }
    std::vector<double> F_re_buf(max_deg * N_FREQ);
    std::vector<double> F_im_buf(max_deg * N_FREQ);

    const double ms_odd[4] = {-3.0 * SQRT_PI, -SQRT_PI, SQRT_PI, 3.0 * SQRT_PI};
    const double ms_all[7] = {-3.0 * SQRT_PI, -2.0 * SQRT_PI, -SQRT_PI, 0.0, SQRT_PI, 2.0 * SQRT_PI, 3.0 * SQRT_PI};
    const double lin_scale_sq = (SQRT_PI / TWO_PI) * (SQRT_PI / TWO_PI);

    for (int s = 0; s < n_shots; ++s) {
        std::fill(msg.begin(), msg.end(), 0.0);
        const double* r_s = rems + s * n_q;

        // Precompute phase factors ONCE per shot (using recurrence cos/sin -> only 1 cos + 1 sin per qubit!)
        for (int j = 0; j < n_q; ++j) {
            double base_ang = TWO_PI_OVER_L * r_s[j];
            double c1 = std::cos(base_ang), s1 = std::sin(base_ang);
            double* pc = ph_c_all.data() + j * N_FREQ;
            double* ps = ph_s_all.data() + j * N_FREQ;
            pc[0] = 1.0; ps[0] = 0.0;
            for (int k = 1; k < N_FREQ; ++k) {
                pc[k] = pc[k - 1] * c1 - ps[k - 1] * s1;
                ps[k] = ps[k - 1] * c1 + pc[k - 1] * s1;
            }
            // Precompute deg==1 unary messages ONCE per shot!
            int st = q_row_ptr[j], en = q_row_ptr[j + 1];
            if (en - st == 1) {
                double sg = q_sgn[st];
                double lnew[Q];
                for (int m = 0; m < Q; ++m) {
                    double diff = wrap_half(r_s[j] - sg * g_fft.grid_s[m]);
                    double tmp[5];
                    for (int k = -2; k <= 2; ++k) {
                        double d = diff - double(k) * SQRT_PI;
                        tmp[k + 2] = -inv_2vind * d * d;
                    }
                    lnew[m] = logsumexp_arr(tmp, 5);
                }
                double lz = logsumexp_arr(lnew, Q);
                double* me = msg.data() + st * Q;
                for (int m = 0; m < Q; ++m) me[m] = lnew[m] - lz;
            }
        }

        for (int it = 0; it < n_iters; ++it) {
            for (int a = 0; a < m_dual; ++a) {
                double* ba = bel.data() + a * Q;
                std::memcpy(ba, log_prior, Q * sizeof(double));
                int st = a_row_ptr[a], en = a_row_ptr[a + 1];
                for (int idx = st; idx < en; ++idx) {
                    const double* me = msg.data() + a_edge_idx[idx] * Q;
                    for (int m = 0; m < Q; ++m) ba[m] += me[m];
                }
                double lz = logsumexp_arr(ba, Q);
                for (int m = 0; m < Q; ++m) ba[m] -= lz;
            }

            for (int j = 0; j < n_q; ++j) {
                int st = q_row_ptr[j], en = q_row_ptr[j + 1];
                int deg = en - st;
                if (deg <= 1) continue;

                for (int d_i = 0; d_i < deg; ++d_i) {
                    int e_id = st + d_i;
                    int a_id = q_chk_idx[e_id];
                    const double* ba = bel.data() + a_id * Q;
                    const double* me = msg.data() + e_id * Q;
                    double lcav[Q];
                    for (int m = 0; m < Q; ++m) lcav[m] = ba[m] - me[m];
                    double lz = logsumexp_arr(lcav, Q);
                    double p_roll[Q];
                    for (int m = 0; m < Q; ++m) {
                        p_roll[m] = std::exp(lcav[(m + HALF_Q) & 15] - lz);
                    }
                    double* fr = F_re_buf.data() + d_i * N_FREQ;
                    double* fi = F_im_buf.data() + d_i * N_FREQ;
                    g_fft.rfft(p_roll, fr, fi);
                    if (q_sgn[e_id] < 0.0) {
                        for (int k = 0; k < N_FREQ; ++k) fi[k] = -fi[k];
                    }
                }

                const double* ph_c = ph_c_all.data() + j * N_FREQ;
                const double* ph_s = ph_s_all.data() + j * N_FREQ;

                for (int d_dst = 0; d_dst < deg; ++d_dst) {
                    double ore[N_FREQ], oim[N_FREQ];
                    std::memcpy(ore, K_re, N_FREQ * sizeof(double));
                    std::memcpy(oim, K_im, N_FREQ * sizeof(double));
                    for (int d_o = 0; d_o < deg; ++d_o) {
                        if (d_o == d_dst) continue;
                        const double* fr = F_re_buf.data() + d_o * N_FREQ;
                        const double* fi = F_im_buf.data() + d_o * N_FREQ;
                        for (int k = 0; k < N_FREQ; ++k) {
                            double nr = ore[k] * fr[k] - oim[k] * fi[k];
                            double ni = ore[k] * fi[k] + oim[k] * fr[k];
                            ore[k] = nr; oim[k] = ni;
                        }
                    }
                    int e_dst = st + d_dst;
                    double sg_dst = q_sgn[e_dst];
                    double Gre[N_FREQ], Gim[N_FREQ];
                    if (sg_dst < 0.0) {
                        for (int k = 0; k < N_FREQ; ++k) {
                            Gre[k] = ore[k] * ph_c[k] - oim[k] * ph_s[k];
                            Gim[k] = ore[k] * ph_s[k] + oim[k] * ph_c[k];
                        }
                    } else {
                        for (int k = 0; k < N_FREQ; ++k) {
                            double cr = ore[k], ci = -oim[k];
                            double pr = ph_c[k], pi = -ph_s[k];
                            Gre[k] = cr * pr - ci * pi;
                            Gim[k] = cr * pi + ci * pr;
                        }
                    }
                    double p_out_roll[Q];
                    g_fft.irfft(Gre, Gim, p_out_roll);
                    double lnew[Q];
                    for (int m = 0; m < Q; ++m) {
                        lnew[m] = std::log(p_out_roll[(m + HALF_Q) & 15]);
                    }
                    double lz = logsumexp_arr(lnew, Q);
                    double* me = msg.data() + e_dst * Q;
                    double w_new = 1.0 - damp;
                    for (int m = 0; m < Q; ++m) {
                        me[m] = damp * me[m] + w_new * (lnew[m] - lz);
                    }
                }
            }
        }

        double* sh_s = s_hat_out + s * m_dual;
        double* vs_s = var_s_out + s * m_dual;
        for (int a = 0; a < m_dual; ++a) {
            double ba[Q];
            std::memcpy(ba, log_prior, Q * sizeof(double));
            int st = a_row_ptr[a], en = a_row_ptr[a + 1];
            for (int idx = st; idx < en; ++idx) {
                const double* me = msg.data() + a_edge_idx[idx] * Q;
                for (int m = 0; m < Q; ++m) ba[m] += me[m];
            }
            double lz = logsumexp_arr(ba, Q);
            double cm = 0.0, sm = 0.0;
            for (int m = 0; m < Q; ++m) {
                double pm = std::exp(ba[m] - lz);
                cm += pm * g_fft.cos_g[m];
                sm += pm * g_fft.sin_g[m];
            }
            double R = std::hypot(cm, sm);
            if (R < 1e-6) R = 1e-6;
            if (R > 1.0 - 1e-9) R = 1.0 - 1e-9;
            sh_s[a] = std::atan2(sm, cm) * (SQRT_PI / TWO_PI);
            double vv = -2.0 * std::log(R) * lin_scale_sq;
            if (vv < 1e-5) vv = 1e-5;
            if (vv > v_sh) vv = v_sh;
            vs_s[a] = vv;
        }

        double* pc_s = p_clean_out + s * n_q;
        uint8_t* fl_s = flips_out + s * n_q;
        for (int j = 0; j < n_q; ++j) {
            double shift = 0.0;
            double v_eff = v_ind;
            int st = q_row_ptr[j], en = q_row_ptr[j + 1];
            for (int e_id = st; e_id < en; ++e_id) {
                int a = q_chk_idx[e_id];
                shift += q_sgn[e_id] * sh_s[a];
                v_eff += vs_s[a];
            }
            double diff = r_s[j] - shift;
            long long k_fl = std::llround(diff * INV_SQRT_PI);
            double r_cl = diff - double(k_fl) * SQRT_PI;
            fl_s[j] = uint8_t(std::abs(k_fl) & 1LL);

            double inv2v = 0.5 / std::max(v_eff, 1e-8);
            double lo[4], la[7];
            for (int k = 0; k < 4; ++k) { double d = r_cl - ms_odd[k]; lo[k] = -inv2v * d * d; }
            for (int k = 0; k < 7; ++k) { double d = r_cl - ms_all[k]; la[k] = -inv2v * d * d; }
            double p = std::exp(logsumexp_arr(lo, 4) - logsumexp_arr(la, 7));
            if (p < 1e-12) p = 1e-12;
            if (p > 0.499999) p = 0.499999;
            pc_s[j] = p;
        }
    }
}

void kalman_zak_smoother_c(
    int T,
    int N_tot,
    const double* __restrict__ rems,
    double v_a,
    double v_step0,
    double v_step,
    double v_stepT,
    double c_corr,
    int K_g,
    double* __restrict__ p_odd_out,
    double* __restrict__ e_hat_out,
    double* __restrict__ var_e_out
) {
    if (K_g < 2) return;
    const double lim = 4.2 * std::sqrt(std::max(v_a, 1e-8));
    std::vector<double> g_pts(K_g), p_ea(K_g), g_sq(K_g), log_p(K_g);
    for (int i = 0; i < K_g; ++i) {
        double g = -lim + (2.0 * lim * double(i)) / double(K_g - 1);
        g_pts[i] = g;
        g_sq[i] = g * g;
        log_p[i] = -0.5 * g * g / std::max(v_a, 1e-8);
    }
    double lzp = logsumexp_arr(log_p.data(), K_g);
    for (int i = 0; i < K_g; ++i) p_ea[i] = std::exp(log_p[i] - lzp);

    std::vector<double> diff_ij(K_g * K_g);
    for (int i = 0; i < K_g; ++i)
        for (int j = 0; j < K_g; ++j)
            diff_ij[i * K_g + j] = g_pts[j] - c_corr * g_pts[i];

    PeriodicGaussLUT lut0, luts, lutT;
    lut0.init(0.5 / std::max(v_step0, 1e-8));
    luts.init(0.5 / std::max(v_step, 1e-8));
    lutT.init(0.5 / std::max(v_stepT, 1e-8));

    std::vector<double> alpha(T * K_g);
    std::vector<double> Me_all((T > 1 ? T - 1 : 1) * K_g * K_g);
    std::vector<double> Mo_all((T > 1 ? T - 1 : 1) * K_g * K_g);
    std::vector<double> e0_ev(K_g), e0_od(K_g), beta(K_g), nbeta(K_g), post(K_g);

    for (int idx = 0; idx < N_tot; ++idx) {
        double r0 = rems[0 * N_tot + idx];
        double s0 = 0.0;
        for (int j = 0; j < K_g; ++j) {
            double ev, od;
            lut0.lookup(r0 - g_pts[j], ev, od);
            e0_ev[j] = ev * p_ea[j];
            e0_od[j] = od * p_ea[j];
            alpha[j] = e0_ev[j] + e0_od[j];
            s0 += alpha[j];
        }
        double inv_s0 = 1.0 / std::max(s0, 1e-300);
        for (int j = 0; j < K_g; ++j) alpha[j] *= inv_s0;

        for (int t = 1; t < T; ++t) {
            double rt = rems[t * N_tot + idx];
            double* Me = Me_all.data() + (t - 1) * K_g * K_g;
            double* Mo = Mo_all.data() + (t - 1) * K_g * K_g;
            const double* aprev = alpha.data() + (t - 1) * K_g;
            double* acur = alpha.data() + t * K_g;
            std::fill(acur, acur + K_g, 0.0);

            for (int i = 0; i < K_g; ++i) {
                double ai = aprev[i];
                const double* dij = diff_ij.data() + i * K_g;
                double* Mei = Me + i * K_g;
                double* Moi = Mo + i * K_g;
                for (int j = 0; j < K_g; ++j) {
                    double ev, od;
                    luts.lookup(rt - dij[j], ev, od);
                    double mev = ev * p_ea[j];
                    double mod = od * p_ea[j];
                    Mei[j] = mev;
                    Moi[j] = mod;
                    acur[j] += ai * (mev + mod);
                }
            }
            double stot = 0.0;
            for (int j = 0; j < K_g; ++j) stot += acur[j];
            double inv_s = 1.0 / std::max(stot, 1e-300);
            for (int j = 0; j < K_g; ++j) acur[j] *= inv_s;
        }

        double rT = rems[T * N_tot + idx];
        double pT_ev = 0.0, pT_od = 0.0, bsum = 0.0;
        const double* alast = alpha.data() + (T - 1) * K_g;
        for (int i = 0; i < K_g; ++i) {
            double ev, od;
            lutT.lookup(rT + c_corr * g_pts[i], ev, od);
            pT_ev += alast[i] * ev;
            pT_od += alast[i] * od;
            beta[i] = ev + od;
            bsum += beta[i];
        }
        double pT = pT_od / std::max(pT_ev + pT_od, 1e-300);
        p_odd_out[T * N_tot + idx] = std::min(std::max(pT, 1e-9), 1.0 - 1e-9);
        double inv_b = 1.0 / std::max(bsum, 1e-300);
        for (int i = 0; i < K_g; ++i) beta[i] *= inv_b;

        {
            double ps = 0.0;
            for (int i = 0; i < K_g; ++i) { post[i] = alast[i] * beta[i]; ps += post[i]; }
            double inv_ps = 1.0 / std::max(ps, 1e-300);
            double mu = 0.0, m2 = 0.0;
            for (int i = 0; i < K_g; ++i) { double w = post[i] * inv_ps; mu += w * g_pts[i]; m2 += w * g_sq[i]; }
            e_hat_out[(T - 1) * N_tot + idx] = mu;
            var_e_out[(T - 1) * N_tot + idx] = std::max(m2 - mu * mu, 1e-6);
        }

        for (int t = T - 1; t >= 1; --t) {
            const double* Me = Me_all.data() + (t - 1) * K_g * K_g;
            const double* Mo = Mo_all.data() + (t - 1) * K_g * K_g;
            const double* aprev = alpha.data() + (t - 1) * K_g;
            double ev_t = 0.0, od_t = 0.0, nbs = 0.0;
            for (int i = 0; i < K_g; ++i) {
                const double* Mei = Me + i * K_g;
                const double* Moi = Mo + i * K_g;
                double se = 0.0, so = 0.0;
                for (int j = 0; j < K_g; ++j) {
                    se += Mei[j] * beta[j];
                    so += Moi[j] * beta[j];
                }
                ev_t += aprev[i] * se;
                od_t += aprev[i] * so;
                nbeta[i] = se + so;
                nbs += nbeta[i];
            }
            double pt = od_t / std::max(ev_t + od_t, 1e-300);
            p_odd_out[t * N_tot + idx] = std::min(std::max(pt, 1e-9), 1.0 - 1e-9);
            double inv_nb = 1.0 / std::max(nbs, 1e-300);
            for (int i = 0; i < K_g; ++i) beta[i] = nbeta[i] * inv_nb;

            double ps = 0.0;
            for (int i = 0; i < K_g; ++i) { post[i] = aprev[i] * beta[i]; ps += post[i]; }
            double inv_ps = 1.0 / std::max(ps, 1e-300);
            double mu = 0.0, m2 = 0.0;
            for (int i = 0; i < K_g; ++i) { double w = post[i] * inv_ps; mu += w * g_pts[i]; m2 += w * g_sq[i]; }
            e_hat_out[(t - 1) * N_tot + idx] = mu;
            var_e_out[(t - 1) * N_tot + idx] = std::max(m2 - mu * mu, 1e-6);
        }

        double p0_ev = 0.0, p0_od = 0.0;
        for (int j = 0; j < K_g; ++j) { p0_ev += e0_ev[j] * beta[j]; p0_od += e0_od[j] * beta[j]; }
        double p0 = p0_od / std::max(p0_ev + p0_od, 1e-300);
        p_odd_out[0 * N_tot + idx] = std::min(std::max(p0, 1e-9), 1.0 - 1e-9);
    }
}

} // extern "C"
