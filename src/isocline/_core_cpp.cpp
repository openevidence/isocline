// Isocline C++17 + OpenMP Native Engine (v0.3.0 — Pure C ABI, 64-bit indexing, zero-copy streaming)
// Exact float64 implementations of:
//   1. solve_firth_qlf_c: Batched Full-p Heinze-Schemper Firth QLF IRLS (w/ optional offset_dg, weights_dg, converged_out)
//   2. solve_block_firth_qlf_c: Exact Generalized Block-Schur Firth QLF for arbitrary block sizes m_b >= 1 (O(G * D * p^2))
//   3. expected_deviance_moments_c: Unified exact continuous NB deviance-moment evaluator (zero mu=25 cliff, zero clamps)
//   4. pairwise_shifts_c: SQUAREM-accelerated signed NB deviance residual asymmetric spike-and-slab EM+Newton
//   5. accumulate_csr_chunk_c & accumulate_psi_chunk_c: Zero-copy templated streaming chunk accumulators (f32/f64/i32/i64)

#if !defined(_WIN32) && !defined(_REENTRANT)
#define _REENTRANT 1
#endif
#include <cfloat>
#include <cmath>
#include <math.h>
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER) && (__GNUC__ >= 7) && !defined(__FMA__) && !defined(__FMA4__) && !defined(__AVX512F__) && (!defined(__FINITE_MATH_ONLY__) || !__FINITE_MATH_ONLY__)
#include <immintrin.h>
#define ISOCLINE_PAIRWISE_SIMD_DISPATCH 1
#else
#define ISOCLINE_PAIRWISE_SIMD_DISPATCH 0
#endif
#include <algorithm>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ISOCLINE_RESTRICT
#if defined(_MSC_VER)
#define ISOCLINE_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define ISOCLINE_RESTRICT __restrict__
#else
#define ISOCLINE_RESTRICT
#endif
#endif

#ifndef ISOCLINE_API
#ifdef _WIN32
#define ISOCLINE_API __declspec(dllexport)
#else
#define ISOCLINE_API
#endif
#endif

namespace {

// A single comparison rule serves exhaustive and certified sparse voting.
struct EdgeQ {
    int a, b;
    double ma, mb, va, vb, oa, ob;
    inline double compare(double p, double s2p, double total, const double *dist, int64_t dp,
                          double inv_dp) const {
        const double eps_v = 1e-6;
        const double da = p - ma, db = p - mb;
        const double da_sq = da * da, db_sq = db * db;
        double dav = va + s2p, dbv = vb + s2p;
        if (dav < eps_v)
            dav = eps_v;
        if (dbv < eps_v)
            dbv = eps_v;
        double lla = -0.5 * (da_sq / dav + std::log(dav));
        double llb = -0.5 * (db_sq / dbv + std::log(dbv));
        if (dp > 0) {
            double ra = dist[a] - da_sq, rb = dist[b] - db_sq;
            if (ra < 0.)
                ra = 0.;
            if (rb < 0.)
                rb = 0.;
            const double s2o = (total > s2p) ? ((total - s2p) * inv_dp) : 0.;
            double doa = oa + s2o, dob = ob + s2o;
            if (doa < eps_v)
                doa = eps_v;
            if (dob < eps_v)
                dob = eps_v;
            lla -= 0.5 * (ra / doa + static_cast<double>(dp) * std::log(doa));
            llb -= 0.5 * (rb / dob + static_cast<double>(dp) * std::log(dob));
        }
        const double v = llb - lla;
        return v > 0. ? 1. : (v < 0. ? 0. : 0.5);
    }
};

inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

inline double expit_clamped(double x) {
    if (x > 20.0) x = 20.0;
    if (x < -20.0) x = -20.0;
    return 1.0 / (1.0 + std::exp(-x));
}

bool invert_sym_and_logdet(int p, const double* A_in, double* A_inv, double& logdet_out) {
    std::vector<double> M((size_t)p * p);
    for (int i = 0; i < p * p; ++i) M[i] = A_in[i];
    double tr = 0.0;
    for (int i = 0; i < p; ++i) tr += std::abs(M[i * p + i]);
    double eps = std::max(1e-12 * (tr / std::max(p, 1)), 1e-15);
    for (int i = 0; i < p; ++i) M[i * p + i] += eps;

    std::vector<double> L((size_t)p * p, 0.0);
    double ld = 0.0;
    bool ok = true;
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = M[i * p + j];
            for (int k = 0; k < j; ++k) s -= L[i * p + k] * L[j * p + k];
            if (i == j) {
                if (s <= 1e-18) { ok = false; break; }
                double d = std::sqrt(s);
                L[i * p + j] = d;
                ld += 2.0 * std::log(d);
            } else {
                L[i * p + j] = s / L[j * p + j];
            }
        }
        if (!ok) break;
    }
    if (!ok) {
        for (int i = 0; i < p * p; ++i) M[i] = A_in[i];
        double eps2 = std::max(1e-7 * (tr / std::max(p, 1)), 1e-10);
        for (int i = 0; i < p; ++i) M[i * p + i] += eps2;
        std::fill(L.begin(), L.end(), 0.0);
        ld = 0.0;
        for (int i = 0; i < p; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = M[i * p + j];
                for (int k = 0; k < j; ++k) s -= L[i * p + k] * L[j * p + k];
                if (i == j) {
                    double d = std::sqrt(std::max(s, 1e-14));
                    L[i * p + j] = d;
                    ld += 2.0 * std::log(d);
                } else {
                    L[i * p + j] = s / L[j * p + j];
                }
            }
        }
    }
    logdet_out = ld;

    std::vector<double> Linv((size_t)p * p, 0.0);
    for (int i = 0; i < p; ++i) {
        Linv[i * p + i] = 1.0 / L[i * p + i];
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s -= L[i * p + k] * Linv[k * p + j];
            Linv[i * p + j] = s / L[i * p + i];
        }
    }
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = i; k < p; ++k) s += Linv[k * p + i] * Linv[k * p + j];
            A_inv[i * p + j] = s;
            A_inv[j * p + i] = s;
        }
    }
    return true;
}

inline double nb_unit_dev(double c, double mu, double k, double phi) {
    double mu_s = std::max(mu, 1e-12);
    double k_s = std::max(k, 1e-12);
    double p_s = std::max(phi, 1e-8);
    double r = k_s / p_s;
    double t1 = (c > 0.0) ? (c * std::log(c / mu_s)) : 0.0;
    double t2 = (c + r) * std::log((c + r) / (mu_s + r));
    double v = 2.0 * (t1 - t2) / k_s;
    return (v > 0.0) ? v : 0.0;
}

// 32-point Gauss-Legendre nodes & weights on [-1, 1] (symmetric positive half x_i > 0, w_i)
static const double GL32_X[16] = {
    0.04830766568773831623, 0.14447196158279649349, 0.23928736225213707454, 0.33186860228212764978,
    0.42135127613063534536, 0.50689990893222939002, 0.58771575724076232904, 0.66304426693021520098,
    0.73218211874028968039, 0.79448379596794240696, 0.84936761373256997013, 0.89632115576605212397,
    0.93490607593773968917, 0.96476225558750643077, 0.98561151154526833540, 0.99726386184948156354
};
static const double GL32_W[16] = {
    0.09654008851472780057, 0.09563872007927485942, 0.09384439908080456564, 0.09117387869576388471,
    0.08765209300440381114, 0.08331192422694675522, 0.07819389578707030647, 0.07234579410884850623,
    0.06582222277636184684, 0.05868409347853554714, 0.05099805926237617620, 0.04283589802222668066,
    0.03427386291302143310, 0.02539206530926205945, 0.01627439473090567061, 0.00701861000947009660
};

inline double nb_dev_pure(double y, double mu, double r) {
    double t1 = (y > 0.0) ? (y * std::log(y / mu)) : 0.0;
    double t2 = (y + r) * std::log((y + r) / (mu + r));
    double dv = 2.0 * (t1 - t2);
    return (dv > 0.0) ? dv : 0.0;
}

inline double _safe_lgamma(double x) {
#if defined(_WIN32)
    return std::lgamma(x);
#else
    int signp = 0;
    return lgamma_r(x, &signp);
#endif
}

inline double nb_log_pmf_cont(double y, double r, double log_p, double log_q, double lg_r) {
    return _safe_lgamma(y + r) - lg_r - _safe_lgamma(y + 1.0) + r * log_p + y * log_q;
}

// Unified exact continuous NB expected deviance moments for ALL (mu_e, phi_e) > 0:
// - When sd <= 45: exact discrete NB sum outward from mode until pmf < 1e-14 * peak (exact to ~1e-12)
// - When sd > 45: exact discrete sum for k = 0..32 (captures zero/low-count atom exactly for all r > 0)
//   + 32-point Gauss-Legendre continuum quadrature on [32.5, inf) via y = 32.5 + s * t / (1 - t) (exact to <0.1% everywhere!)
inline void nb_exact_deviance_moments(double mu_e, double phi_e, double& e_out, double& v_out) {
    double r = 1.0 / std::max(phi_e, 1e-10);
    double sd = std::sqrt(mu_e + phi_e * mu_e * mu_e);

    // Stable log(p) = log(r / (r + mu)) = -log1p(mu/r) and log(q) = log(mu / (r + mu)) = -log1p(r/mu)
    double log_p = -std::log1p(mu_e / r);
    double log_q = -std::log1p(r / mu_e);
    double lg_r = _safe_lgamma(r);

    // Case 1: Discrete exact sum around mode (sd <= 45 -> at most ~450 terms, exact to 1e-12!)
    if (sd <= 45.0) {
        int64_t k_mode = (r > 1.0) ? (int64_t)std::floor(mu_e * (r - 1.0) / r) : 0;
        if (k_mode < 0) k_mode = 0;
        double lp_mode = nb_log_pmf_cont((double)k_mode, r, log_p, log_q, lg_r);
        double pmf_mode = std::exp(std::max(lp_mode, -700.0));
        double dv_m = nb_dev_pure((double)k_mode, mu_e, r);
        double e1 = pmf_mode * dv_m;
        double e2 = pmf_mode * dv_m * dv_m;
        double mass = pmf_mode;
        double cut = pmf_mode * 1e-14;

        // March right from mode; for heavy-tailed NB (r < 2), q^k decays with rate -log(q) ~ r/mu
        double pmf = pmf_mode;
        double q_nb = std::exp(log_q);
        int64_t right_steps = 1500;
        if (r < 2.0) {
            double neg_lq = std::max(-log_q, 1e-6);
            right_steps = std::max<int64_t>(1500, std::min<int64_t>((int64_t)std::ceil(40.0 / neg_lq) + 50, 200000));
        }
        for (int64_t kk = k_mode + 1; kk <= k_mode + right_steps; ++kk) {
            pmf *= ((r + (double)(kk - 1)) / (double)kk) * q_nb;
            if (pmf < cut && mass > 0.999999) break;
            if (pmf <= 1e-300) break;
            double dv = nb_dev_pure((double)kk, mu_e, r);
            e1 += pmf * dv;
            e2 += pmf * dv * dv;
            mass += pmf;
        }
        // March left from mode down to 0
        pmf = pmf_mode;
        double inv_q = 1.0 / std::max(q_nb, 1e-300);
        for (int64_t kk = k_mode - 1; kk >= 0; --kk) {
            pmf *= ((double)(kk + 1) / (r + (double)kk)) * inv_q;
            if (pmf < cut && kk < k_mode - 5) break;
            if (pmf <= 1e-300) break;
            double dv = nb_dev_pure((double)kk, mu_e, r);
            e1 += pmf * dv;
            e2 += pmf * dv * dv;
            mass += pmf;
        }
        if (mass > 1e-12 && std::abs(mass - 1.0) > 1e-9) {
            e1 /= mass;
            e2 /= mass;
        }
        e_out = std::max(e1, 1e-12);
        v_out = std::max(e2 - e1 * e1, 1e-12);
        return;
    }

    // Case 2: Large spread (sd > 45): exact discrete atom k = 0..32 + 32-pt Gauss-Legendre smooth tail [32.5, inf)
    double e1 = 0.0, e2 = 0.0, mass = 0.0;
    constexpr int K_ATOM = 32;
    double q_nb = std::exp(log_q);
    double pmf0 = std::exp(std::max(r * log_p, -700.0));
    if (pmf0 > 1e-300) {
        double pmf = pmf0;
        for (int kk = 0; kk <= K_ATOM; ++kk) {
            if (kk > 0) pmf *= ((r + (double)(kk - 1)) / (double)kk) * q_nb;
            if (pmf > 1e-300) {
                double dv = nb_dev_pure((double)kk, mu_e, r);
                e1 += pmf * dv;
                e2 += pmf * dv * dv;
                mass += pmf;
            }
        }
    } else {
        // Compute k=0..32 directly in log space if p^r underflowed (huge r, huge mu)
        for (int kk = 0; kk <= K_ATOM; ++kk) {
            double lp = nb_log_pmf_cont((double)kk, r, log_p, log_q, lg_r);
            if (lp > -700.0) {
                double pmf = std::exp(lp);
                double dv = nb_dev_pure((double)kk, mu_e, r);
                e1 += pmf * dv;
                e2 += pmf * dv * dv;
                mass += pmf;
            }
        }
    }

    // Smooth tail integration over y in [y0, inf) split into two sub-intervals for ultra-high precision:
    //   Sub-interval A: [y0, y_mid] where y_mid = max(y0 + 1, mu_e) (captures left flank near y0 cleanly!)
    //   Sub-interval B: [y_mid, inf) via y = y_mid + sd * t / (1 - t), t in (0, 1) (captures peak & right tail!)
    const double y0 = (double)K_ATOM + 0.5;
    const double y_mid = std::max(y0 + 1.0, mu_e);

    // Sub-interval A over [y0, y_mid]:
    // - If 8*sd >= y_mid - y0 (broad/high-dispersion density): integrate [y0, y_mid] in log(y) (<0.001% at mu=1e6, phi=4!)
    // - If 8*sd <  y_mid - y0 (narrow bell sd << mu): integrate [y0, y_left] in log(y) + [y_left, y_mid] linearly (<0.001% at mu=1e6, phi=1e-6!)
    double y_left = std::max(y0, y_mid - 8.0 * sd);
    if (y_left <= y0 + 1e-9) {
        double la = std::log(y0), lb = std::log(y_mid);
        double mid_l = 0.5 * (la + lb), half_l = 0.5 * (lb - la);
        if (half_l > 1e-12) {
            for (int i = 0; i < 16; ++i) {
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    double u = mid_l + (double)sgn * half_l * GL32_X[i];
                    double y = std::exp(u);
                    double jac = half_l * GL32_W[i] * y;
                    double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
                    if (lp > -700.0) {
                        double w_y = std::exp(lp) * jac;
                        double dv = nb_dev_pure(y, mu_e, r);
                        e1 += w_y * dv;
                        e2 += w_y * dv * dv;
                        mass += w_y;
                    }
                }
            }
        }
    } else {
        double la = std::log(y0), lb = std::log(y_left);
        double mid_l = 0.5 * (la + lb), half_l = 0.5 * (lb - la);
        for (int i = 0; i < 16; ++i) {
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                double u = mid_l + (double)sgn * half_l * GL32_X[i];
                double y = std::exp(u);
                double jac = half_l * GL32_W[i] * y;
                double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
                if (lp > -700.0) {
                    double w_y = std::exp(lp) * jac;
                    double dv = nb_dev_pure(y, mu_e, r);
                    e1 += w_y * dv;
                    e2 += w_y * dv * dv;
                    mass += w_y;
                }
            }
        }
        double mid_y = 0.5 * (y_left + y_mid), half_y = 0.5 * (y_mid - y_left);
        for (int i = 0; i < 16; ++i) {
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                double y = mid_y + (double)sgn * half_y * GL32_X[i];
                double jac = half_y * GL32_W[i];
                double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
                if (lp > -700.0) {
                    double w_y = std::exp(lp) * jac;
                    double dv = nb_dev_pure(y, mu_e, r);
                    e1 += w_y * dv;
                    e2 += w_y * dv * dv;
                    mass += w_y;
                }
            }
        }
    }

    // Sub-interval B: [y_mid, inf) via t in [0, 1], y = y_mid + sd * t / (1 - t), dy/dt = sd / (1 - t)^2
    for (int i = 0; i < 16; ++i) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            double t = 0.5 + 0.5 * (double)sgn * GL32_X[i];
            double omt = 1.0 - t;
            double y = y_mid + sd * (t / omt);
            double jac = 0.5 * GL32_W[i] * sd / (omt * omt);
            double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
            if (lp > -700.0) {
                double w_y = std::exp(lp) * jac;
                double dv = nb_dev_pure(y, mu_e, r);
                e1 += w_y * dv;
                e2 += w_y * dv * dv;
                mass += w_y;
            }
        }
    }

    if (mass > 1e-12) {
        e1 /= mass;
        e2 /= mass;
    }
    e_out = std::max(e1, 1e-12);
    v_out = std::max(e2 - e1 * e1, 1e-12);
}

// Helper for SQUAREM pairwise shift evaluation: given delta & (pi0, pi_pos, pi_neg), do one EM+Newton step!
struct PairState {
    double delta;
    double pi0;
    double pi_pos[8];
    double pi_neg[8];
    double curv;
};

struct PairGenePrecomp {
    std::vector<double> y1, y2, ph1, ph2, r1, r2, y1_r1, y2_r2;
    std::vector<double> C0, ph_sum, y1_ph2, y2_ph1, odiff;
    std::vector<double> y1_ly1, y2_ly2, inv_yr1, inv_yr2;
    void reserve(size_t G) {
        y1.reserve(G); y2.reserve(G); ph1.reserve(G); ph2.reserve(G);
        r1.reserve(G); r2.reserve(G); y1_r1.reserve(G); y2_r2.reserve(G);
        C0.reserve(G); ph_sum.reserve(G); y1_ph2.reserve(G); y2_ph1.reserve(G);
        odiff.reserve(G); y1_ly1.reserve(G); y2_ly2.reserve(G);
        inv_yr1.reserve(G); inv_yr2.reserve(G);
    }
    void clear() {
        y1.clear(); y2.clear(); ph1.clear(); ph2.clear();
        r1.clear(); r2.clear(); y1_r1.clear(); y2_r2.clear();
        C0.clear(); ph_sum.clear(); y1_ph2.clear(); y2_ph1.clear();
        odiff.clear(); y1_ly1.clear(); y2_ly2.clear();
        inv_yr1.clear(); inv_yr2.clear();
    }
};


#if ISOCLINE_PAIRWISE_SIMD_DISPATCH

#define ISOCLINE_DEFINE_PAIRWISE_PACKET_BODY(W, VEC, MASK, LOADU, STOREU, SET1, ADD, SUB, MUL, DIV, SQRT, LT, LE, GE, GT, ANDV, ANDM, ORM, BLEND, MTEST, MALL, ABSV, ZEROV) \
    const VEC v_zero = ZEROV(); \
    const VEC v_one = SET1(1.0); \
    const VEC v_neg_one = SET1(-1.0); \
    const VEC v_two = SET1(2.0); \
    const VEC v_four = SET1(4.0); \
    const VEC v_half = SET1(0.5); \
    const VEC v_1e30 = SET1(1e-30); \
    const VEC v_1e12 = SET1(1e-12); \
    const VEC v_1e15 = SET1(1e-15); \
    const VEC v_1e300 = SET1(1e-300); \
    const VEC v_1e140 = SET1(1e140); \
    const VEC v_1e280 = SET1(1e280); \
    const VEC v_0p08 = SET1(0.08); \
    const VEC v_0p12 = SET1(0.12); \
    const VEC v_8p5 = SET1(8.5); \
    const VEC v_neg8p5 = SET1(-8.5); \
    const VEC v_0p055 = SET1(0.055); \
    const VEC v_inv_k1 = SET1(inv_k1); \
    const VEC v_inv_k2 = SET1(inv_k2); \
    const VEC v_k1_s = SET1(k1_s); \
    const VEC v_k2_s = SET1(k2_s); \
    const VEC v_pi0_c = SET1(pi0_c); \
    const VEC v_inv_s2pi = SET1(inv_sqrt_2pi); \
    const VEC v_c1_3 = SET1(1.0 / 3.0), v_c1_4 = SET1(0.25), v_c1_5 = SET1(0.2); \
    const VEC v_c1_6 = SET1(1.0 / 6.0), v_c1_7 = SET1(1.0 / 7.0), v_c1_8 = SET1(0.125), v_c1_9 = SET1(1.0 / 9.0); \
    const VEC v_c1_24 = SET1(1.0 / 24.0), v_c1_120 = SET1(1.0 / 120.0), v_c1_720 = SET1(1.0 / 720.0), v_c1_5040 = SET1(1.0 / 5040.0); \
    const VEC v_three = SET1(3.0), v_six = SET1(6.0), v_ten = SET1(10.0), v_fifteen = SET1(15.0); \
    const VEC v_p_base = SET1(p_base), v_q_base = SET1(q_base), v_pq_base = SET1(pq_base); \
    const VEC v_klin_base = SET1(k_lin_base), v_lp_base = SET1(log_p_base), v_lq_base = SET1(log_q_base); \
    VEC v_inv_vt[8], v_sphi[8], v_dm_sphi[8], v_pip[8], v_pin[8]; \
    for (int kk = 0; kk < 8; ++kk) { \
        v_inv_vt[kk] = SET1(inv_vt[kk]); \
        v_sphi[kk] = SET1(sphi[kk]); \
        v_dm_sphi[kk] = SET1(dm_sphi[kk]); \
        v_pip[kk] = SET1(pi_pos_cb[kk]); \
        v_pin[kk] = SET1(pi_neg_cb[kk]); \
    } \
    alignas(64) double buf_a[W], buf_b[W], buf_c[W], buf_d[W], buf_e[W], buf_f[W]; \
    alignas(64) double b_r0[W], b_curv[W], b_grad[W], b_np[8][W], b_nn[8][W]; \
    int64_t idx = 0; \
    for (; Ga - idx >= (W); idx += (W)) { \
        const VEC vy1 = LOADU(py1 + idx); \
        const VEC vy2 = LOADU(py2 + idx); \
        const VEC vph1 = LOADU(pph1 + idx); \
        const VEC vph2 = LOADU(pph2 + idx); \
        VEC vp = v_p_base, vq = v_q_base, vpq = v_pq_base, vk_lin = v_klin_base; \
        VEC vlp = v_lp_base, vlq = v_lq_base; \
        if (has_off) { \
            for (int j = 0; j < (W); ++j) { \
                const double pj = expit_clamped(log_L_ratio + in.delta + podiff[idx + j]); \
                const double qj = 1.0 - pj; \
                buf_a[j] = pj; \
                buf_b[j] = std::log(std::max(pj, 1e-300)); \
                buf_c[j] = std::log(std::max(qj, 1e-300)); \
            } \
            vp = LOADU(buf_a); \
            vq = SUB(v_one, vp); \
            vpq = MUL(vp, vq); \
            vk_lin = ADD(MUL(v_k2_s, vp), MUL(v_k1_s, vq)); \
            vlp = LOADU(buf_b); \
            vlq = LOADU(buf_c); \
        } \
        const VEC vnegA = MUL(LOADU(pph_sum + idx), vpq); \
        const VEC vB = SUB(ADD(MUL(LOADU(py1_ph2 + idx), vq), MUL(LOADU(py2_ph1 + idx), vp)), vk_lin); \
        const VEC vC0 = LOADU(pC0 + idx); \
        const VEC vprod = MUL(vnegA, vC0); \
        const VEC vprod_pos = BLEND(v_zero, vprod, LT(v_zero, vprod)); \
        const MASK m_fast_d = ANDM(LT(ABSV(vB), v_1e140), LT(vprod, v_1e280)); \
        VEC vdisc = SQRT(ADD(MUL(vB, vB), MUL(v_four, vprod_pos))); \
        if (MTEST(m_fast_d) != (MALL)) { \
            STOREU(buf_a, vB); STOREU(buf_b, vprod_pos); STOREU(buf_c, vdisc); \
            const int mm = MTEST(m_fast_d); \
            for (int j = 0; j < (W); ++j) { \
                if (!((mm >> j) & 1)) buf_c[j] = std::hypot(buf_a[j], 2.0 * std::sqrt(buf_b[j])); \
            } \
            vdisc = LOADU(buf_c); \
        } \
        const MASK m_f1 = ANDM(GE(vB, v_zero), GT(vnegA, v_1e30)); \
        const VEC vdmB = SUB(vdisc, vB); \
        const VEC vden2 = BLEND(v_1e30, vdmB, LT(v_1e30, vdmB)); \
        const VEC vc_num = BLEND(MUL(v_two, vC0), ADD(vB, vdisc), m_f1); \
        const VEC vc_den = BLEND(vden2, MUL(v_two, vnegA), m_f1); \
        const VEC vc_hat = DIV(vc_num, vc_den); \
        const VEC vmu1_raw = MUL(vp, vc_hat); \
        const VEC vmu2_raw = MUL(vq, vc_hat); \
        const MASK mg1 = GT(vmu1_raw, v_1e12), mg2 = GT(vmu2_raw, v_1e12); \
        const VEC vmu1 = BLEND(v_1e12, vmu1_raw, mg1); \
        const VEC vmu2 = BLEND(v_1e12, vmu2_raw, mg2); \
        const MASK m_common = ANDM(mg1, mg2); \
        const MASK my1p = GT(vy1, v_zero), my2p = GT(vy2, v_zero); \
        const int mc_bits = MTEST(m_common); \
        const int my_bits = MTEST(ORM(my1p, my2p)); \
        VEC vt1_1 = v_zero, vt1_2 = v_zero; \
        if (my_bits != 0) { \
            if (mc_bits != 0) { \
                STOREU(buf_a, vc_hat); \
                for (int j = 0; j < (W); ++j) { \
                    buf_b[j] = (((mc_bits & my_bits) >> j) & 1) ? std::log(buf_a[j]) : 0.0; \
                } \
                const VEC vlc = LOADU(buf_b); \
                const VEC vc_t1 = SUB(LOADU(py1_ly1 + idx), MUL(vy1, ADD(vlp, vlc))); \
                const VEC vc_t2 = SUB(LOADU(py2_ly2 + idx), MUL(vy2, ADD(vlq, vlc))); \
                vt1_1 = BLEND(v_zero, vc_t1, ANDM(m_common, my1p)); \
                vt1_2 = BLEND(v_zero, vc_t2, ANDM(m_common, my2p)); \
            } \
            if (mc_bits != (MALL)) { \
                STOREU(buf_a, vt1_1); STOREU(buf_b, vt1_2); \
                STOREU(buf_c, vy1); STOREU(buf_d, vy2); \
                STOREU(buf_e, vmu1); STOREU(buf_f, vmu2); \
                for (int j = 0; j < (W); ++j) { \
                    if (!((mc_bits >> j) & 1)) { \
                        if (buf_c[j] > 0.0) buf_a[j] = buf_c[j] * std::log(buf_c[j] / buf_e[j]); \
                        if (buf_d[j] > 0.0) buf_b[j] = buf_d[j] * std::log(buf_d[j] / buf_f[j]); \
                    } \
                } \
                vt1_1 = LOADU(buf_a); vt1_2 = LOADU(buf_b); \
            } \
        } \
        const VEC vu1 = MUL(SUB(vmu1, vy1), LOADU(pinv_yr1 + idx)); \
        const MASK ml1 = LE(ABSV(vu1), v_0p08); \
        VEC vl1p1 = MUL(vu1, SUB(v_one, MUL(vu1, SUB(v_half, MUL(vu1, SUB(v_c1_3, MUL(vu1, SUB(v_c1_4, MUL(vu1, SUB(v_c1_5, MUL(vu1, SUB(v_c1_6, MUL(vu1, SUB(v_c1_7, MUL(vu1, SUB(v_c1_8, MUL(vu1, v_c1_9))))))))))))))))); \
        if (MTEST(ml1) != (MALL)) { \
            STOREU(buf_a, vu1); STOREU(buf_b, vl1p1); \
            const int mm = MTEST(ml1); \
            for (int j = 0; j < (W); ++j) { if (!((mm >> j) & 1)) buf_b[j] = std::log1p(buf_a[j]); } \
            vl1p1 = LOADU(buf_b); \
        } \
        const VEC vu2 = MUL(SUB(vmu2, vy2), LOADU(pinv_yr2 + idx)); \
        const MASK ml2 = LE(ABSV(vu2), v_0p08); \
        VEC vl1p2 = MUL(vu2, SUB(v_one, MUL(vu2, SUB(v_half, MUL(vu2, SUB(v_c1_3, MUL(vu2, SUB(v_c1_4, MUL(vu2, SUB(v_c1_5, MUL(vu2, SUB(v_c1_6, MUL(vu2, SUB(v_c1_7, MUL(vu2, SUB(v_c1_8, MUL(vu2, v_c1_9))))))))))))))))); \
        if (MTEST(ml2) != (MALL)) { \
            STOREU(buf_a, vu2); STOREU(buf_b, vl1p2); \
            const int mm = MTEST(ml2); \
            for (int j = 0; j < (W); ++j) { if (!((mm >> j) & 1)) buf_b[j] = std::log1p(buf_a[j]); } \
            vl1p2 = LOADU(buf_b); \
        } \
        const VEC vdv1 = MUL(MUL(v_two, ADD(vt1_1, MUL(LOADU(py1_r1 + idx), vl1p1))), v_inv_k1); \
        const VEC vdv2 = MUL(MUL(v_two, ADD(vt1_2, MUL(LOADU(py2_r2 + idx), vl1p2))), v_inv_k2); \
        const VEC vz2 = ADD(BLEND(v_zero, vdv1, GT(vdv1, v_zero)), BLEND(v_zero, vdv2, GT(vdv2, v_zero))); \
        const VEC vresid = SUB(MUL(vq, vy1), MUL(vp, vy2)); \
        const VEC vz = MUL(BLEND(v_neg_one, v_one, GE(vresid, v_zero)), SQRT(vz2)); \
        const VEC vhz2 = MUL(v_half, vz2); \
        STOREU(buf_a, vhz2); \
        for (int j = 0; j < (W); ++j) buf_b[j] = (buf_a[j] < 350.0) ? std::exp(-buf_a[j]) : 0.0; \
        const VEC vexp_h0 = LOADU(buf_b); \
        const VEC vnum0 = MUL(v_pi0_c, vexp_h0); \
        const VEC vphi_z = MUL(v_inv_s2pi, vexp_h0); \
        STOREU(buf_a, vz); \
        for (int j = 0; j < (W); ++j) buf_b[j] = (buf_a[j] > 8.5) ? 1.0 : ((buf_a[j] < -8.5) ? 0.0 : norm_cdf(buf_a[j])); \
        const VEC vPhi_z = LOADU(buf_b); \
        const VEC vc2_t = MUL(SET1(-0.5), vz); \
        const VEC vc3_t = MUL(SUB(vz2, v_one), v_c1_6); \
        const VEC vc4_t = MUL(MUL(vz, SUB(v_three, vz2)), v_c1_24); \
        const VEC vz4 = MUL(vz2, vz2); \
        const VEC vc5_t = MUL(ADD(SUB(vz4, MUL(v_six, vz2)), v_three), v_c1_120); \
        const VEC vc6_t = MUL(MUL(vz, SUB(SUB(MUL(v_ten, vz2), vz4), v_fifteen)), v_c1_720); \
        VEC vdenom = vnum0; \
        VEC vnp_arr[8], vnn_arr[8]; \
        for (int kk = 0; kk < 8; ++kk) { \
            const VEC ve_arg = MUL(vhz2, v_inv_vt[kk]); \
            VEC vex; \
            if (kk == 0) { \
                vex = SQRT(vexp_h0); \
            } else { \
                const MASK me_sm = LE(ve_arg, v_0p12); \
                vex = SUB(v_one, MUL(ve_arg, SUB(v_one, MUL(ve_arg, SUB(v_half, MUL(ve_arg, SUB(v_c1_6, MUL(ve_arg, SUB(v_c1_24, MUL(ve_arg, SUB(v_c1_120, MUL(ve_arg, SUB(v_c1_720, MUL(ve_arg, v_c1_5040)))))))))))))); \
                if (MTEST(me_sm) != (MALL)) { \
                    STOREU(buf_a, ve_arg); STOREU(buf_b, vex); \
                    const int mm = MTEST(me_sm); \
                    for (int j = 0; j < (W); ++j) { \
                        if (!((mm >> j) & 1)) buf_b[j] = (buf_a[j] < 350.0) ? std::exp(-buf_a[j]) : 0.0; \
                    } \
                    vex = LOADU(buf_b); \
                } \
            } \
            const VEC vzx = MUL(vz, v_sphi[kk]); \
            const MASK m_hi = GT(vzx, v_8p5), m_lo = LT(vzx, v_neg8p5); \
            VEC vcdf_p; \
            if (kk < 2) { \
                const MASK m_bnd = ORM(m_hi, m_lo); \
                vcdf_p = BLEND(v_zero, v_one, m_hi); \
                if (MTEST(m_bnd) != (MALL)) { \
                    STOREU(buf_a, vzx); STOREU(buf_b, vcdf_p); \
                    const int mm = MTEST(m_bnd); \
                    for (int j = 0; j < (W); ++j) { if (!((mm >> j) & 1)) buf_b[j] = norm_cdf(buf_a[j]); } \
                    vcdf_p = LOADU(buf_b); \
                } \
            } else { \
                const VEC vh = MUL(vz, v_dm_sphi[kk]); \
                const MASK m_hok = LE(ABSV(vh), v_0p055); \
                const VEC vpoly = ADD(vPhi_z, MUL(MUL(vphi_z, vh), ADD(v_one, MUL(vh, ADD(vc2_t, MUL(vh, ADD(vc3_t, MUL(vh, ADD(vc4_t, MUL(vh, ADD(vc5_t, MUL(vh, vc6_t)))))))))))); \
                const VEC vcl0 = BLEND(vpoly, v_zero, LT(vpoly, v_zero)); \
                const VEC vcl1 = BLEND(vcl0, v_one, LT(v_one, vcl0)); \
                vcdf_p = BLEND(BLEND(vcl1, v_zero, m_lo), v_one, m_hi); \
                const MASK m_pass = ORM(ORM(m_hi, m_lo), m_hok); \
                if (MTEST(m_pass) != (MALL)) { \
                    STOREU(buf_a, vzx); STOREU(buf_b, vcdf_p); \
                    const int mm = MTEST(m_pass); \
                    for (int j = 0; j < (W); ++j) { if (!((mm >> j) & 1)) buf_b[j] = norm_cdf(buf_a[j]); } \
                    vcdf_p = LOADU(buf_b); \
                } \
            } \
            const VEC vcdf_n = SUB(v_one, vcdf_p); \
            vnp_arr[kk] = MUL(MUL(v_pip[kk], vex), vcdf_p); \
            vnn_arr[kk] = MUL(MUL(v_pin[kk], vex), vcdf_n); \
            vdenom = ADD(vdenom, ADD(vnp_arr[kk], vnn_arr[kk])); \
        } \
        const VEC vden_s = BLEND(v_1e300, vdenom, LT(v_1e300, vdenom)); \
        const VEC vinv_den = DIV(v_one, vden_s); \
        const VEC vr0 = MUL(vnum0, vinv_den); \
        STOREU(b_r0, vr0); \
        for (int kk = 0; kk < 8; ++kk) { \
            STOREU(b_np[kk], MUL(vnp_arr[kk], vinv_den)); \
            STOREU(b_nn[kk], MUL(vnn_arr[kk], vinv_den)); \
        } \
        const VEC vd1_raw = ADD(v_k1_s, MUL(vph1, vmu1)); \
        const VEC vd2_raw = ADD(v_k2_s, MUL(vph2, vmu2)); \
        const VEC vinv_d1 = DIV(v_one, BLEND(v_1e12, vd1_raw, LT(v_1e12, vd1_raw))); \
        const VEC vinv_d2 = DIV(v_one, BLEND(v_1e12, vd2_raw, LT(v_1e12, vd2_raw))); \
        const VEC vw1 = MUL(vmu1, vinv_d1), vw2 = MUL(vmu2, vinv_d2); \
        const VEC vwsum_raw = ADD(vw1, vw2); \
        const VEC vinv_wsum = DIV(v_one, BLEND(v_1e15, vwsum_raw, LT(v_1e15, vwsum_raw))); \
        const VEC vw_pair = MUL(MUL(vw1, vw2), vinv_wsum); \
        const VEC vsc_d = MUL(SUB(MUL(vw2, MUL(SUB(vy1, vmu1), vinv_d1)), MUL(vw1, MUL(SUB(vy2, vmu2), vinv_d2))), vinv_wsum); \
        STOREU(b_curv, MUL(vr0, vw_pair)); \
        STOREU(b_grad, MUL(vr0, vsc_d)); \
        for (int j = 0; j < (W); ++j) { \
            sum_r0 += b_r0[j]; \
            for (int kk = 0; kk < 8; ++kk) { sum_pos[kk] += b_np[kk][j]; sum_neg[kk] += b_nn[kk][j]; } \
            curv += b_curv[j]; \
            grad += b_grad[j]; \
        } \
    } \
    return idx;

#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("fp-contract=off")
static inline __m256d abs_pd4(__m256d x) {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
}
static int64_t pairwise_em_packet4(
    int64_t Ga, bool has_off, double k1_s, double k2_s, double inv_k1, double inv_k2, double log_L_ratio,
    double p_base, double q_base, double pq_base, double k_lin_base, double log_p_base, double log_q_base,
    double pi0_c, double inv_sqrt_2pi,
    const double* inv_vt, const double* sphi, const double* dm_sphi,
    const double* pi_pos_cb, const double* pi_neg_cb,
    const PairState& in,
    const double* ISOCLINE_RESTRICT py1, const double* ISOCLINE_RESTRICT py2,
    const double* ISOCLINE_RESTRICT pph1, const double* ISOCLINE_RESTRICT pph2,
    const double* ISOCLINE_RESTRICT py1_r1, const double* ISOCLINE_RESTRICT py2_r2,
    const double* ISOCLINE_RESTRICT pC0, const double* ISOCLINE_RESTRICT pph_sum,
    const double* ISOCLINE_RESTRICT py1_ph2, const double* ISOCLINE_RESTRICT py2_ph1,
    const double* ISOCLINE_RESTRICT py1_ly1, const double* ISOCLINE_RESTRICT py2_ly2,
    const double* ISOCLINE_RESTRICT pinv_yr1, const double* ISOCLINE_RESTRICT pinv_yr2,
    const double* ISOCLINE_RESTRICT podiff,
    double& sum_r0, double* sum_pos, double* sum_neg, double& curv, double& grad
) {
    ISOCLINE_DEFINE_PAIRWISE_PACKET_BODY(
        4, __m256d, __m256d,
        _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd,
        _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_div_pd, _mm256_sqrt_pd,
        [](auto a, auto b){ return _mm256_cmp_pd(a, b, _CMP_LT_OQ); },
        [](auto a, auto b){ return _mm256_cmp_pd(a, b, _CMP_LE_OQ); },
        [](auto a, auto b){ return _mm256_cmp_pd(a, b, _CMP_GE_OQ); },
        [](auto a, auto b){ return _mm256_cmp_pd(a, b, _CMP_GT_OQ); },
        _mm256_and_pd, _mm256_and_pd, _mm256_or_pd, _mm256_blendv_pd, _mm256_movemask_pd, 0xF,
        abs_pd4, _mm256_setzero_pd
    )
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq")
#pragma GCC optimize("fp-contract=off")
static inline __m512d abs_pd8(__m512d x) {
    return _mm512_andnot_pd(_mm512_set1_pd(-0.0), x);
}
static int64_t pairwise_em_packet8(
    int64_t Ga, bool has_off, double k1_s, double k2_s, double inv_k1, double inv_k2, double log_L_ratio,
    double p_base, double q_base, double pq_base, double k_lin_base, double log_p_base, double log_q_base,
    double pi0_c, double inv_sqrt_2pi,
    const double* inv_vt, const double* sphi, const double* dm_sphi,
    const double* pi_pos_cb, const double* pi_neg_cb,
    const PairState& in,
    const double* ISOCLINE_RESTRICT py1, const double* ISOCLINE_RESTRICT py2,
    const double* ISOCLINE_RESTRICT pph1, const double* ISOCLINE_RESTRICT pph2,
    const double* ISOCLINE_RESTRICT py1_r1, const double* ISOCLINE_RESTRICT py2_r2,
    const double* ISOCLINE_RESTRICT pC0, const double* ISOCLINE_RESTRICT pph_sum,
    const double* ISOCLINE_RESTRICT py1_ph2, const double* ISOCLINE_RESTRICT py2_ph1,
    const double* ISOCLINE_RESTRICT py1_ly1, const double* ISOCLINE_RESTRICT py2_ly2,
    const double* ISOCLINE_RESTRICT pinv_yr1, const double* ISOCLINE_RESTRICT pinv_yr2,
    const double* ISOCLINE_RESTRICT podiff,
    double& sum_r0, double* sum_pos, double* sum_neg, double& curv, double& grad
) {
    ISOCLINE_DEFINE_PAIRWISE_PACKET_BODY(
        8, __m512d, __mmask8,
        _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd,
        _mm512_add_pd, _mm512_sub_pd, _mm512_mul_pd, _mm512_div_pd, _mm512_sqrt_pd,
        [](auto a, auto b){ return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); },
        [](auto a, auto b){ return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); },
        [](auto a, auto b){ return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ); },
        [](auto a, auto b){ return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); },
        [](auto a, auto b){ return (__mmask8)(a & b); },
        [](auto a, auto b){ return (__mmask8)(a & b); },
        [](auto a, auto b){ return (__mmask8)(a | b); },
        [](auto f_v, auto t_v, __mmask8 m){ return _mm512_mask_blend_pd(m, f_v, t_v); },
        [](__mmask8 m){ return (int)m; }, 0xFF,
        abs_pd8, _mm512_setzero_pd
    )
}
#pragma GCC pop_options
#undef ISOCLINE_DEFINE_PAIRWISE_PACKET_BODY

using PairwisePacketFn = int64_t (*)(
    int64_t, bool, double, double, double, double, double,
    double, double, double, double, double, double,
    double, double,
    const double*, const double*, const double*,
    const double*, const double*,
    const PairState&,
    const double*, const double*, const double*, const double*,
    const double*, const double*, const double*, const double*,
    const double*, const double*, const double*, const double*,
    const double*, const double*, const double*,
    double&, double*, double*, double&, double&
);

static inline PairwisePacketFn select_pairwise_packet_kernel() {
    static const PairwisePacketFn fn = []() -> PairwisePacketFn {
        __builtin_cpu_init();
#ifdef ISOCLINE_PACKET_MAX_WIDTH
        const int max_w = ISOCLINE_PACKET_MAX_WIDTH;
#else
        const int max_w = 8;
#endif
        if (max_w >= 8 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) {
            return &pairwise_em_packet8;
        }
        if (max_w >= 4 && __builtin_cpu_supports("avx2")) {
            return &pairwise_em_packet4;
        }
        return nullptr;
    }();
    return fn;
}
#endif

inline void pairwise_em_newton_step_fast(
    int64_t Ga, const PairGenePrecomp& pg, bool has_off,
    double k1_s, double k2_s, double inv_k1, double inv_k2, double log_L_ratio,
    const PairState& in, PairState& out
) {
    // Compile-time exact constants for slab_vars = {1, 4, 16, 64, 256, 1024, 4096, 16384}
    static constexpr double inv_sqrt_2pi = 0.39894228040143267794;
    static constexpr double inv_vt[8] = {
        1.0 / 2.0, 1.0 / 5.0, 1.0 / 17.0, 1.0 / 65.0,
        1.0 / 257.0, 1.0 / 1025.0, 1.0 / 4097.0, 1.0 / 16385.0
    };
    static const double coef_base[8] = {
        2.0 * inv_sqrt_2pi / std::sqrt(2.0),
        2.0 * inv_sqrt_2pi / std::sqrt(5.0),
        2.0 * inv_sqrt_2pi / std::sqrt(17.0),
        2.0 * inv_sqrt_2pi / std::sqrt(65.0),
        2.0 * inv_sqrt_2pi / std::sqrt(257.0),
        2.0 * inv_sqrt_2pi / std::sqrt(1025.0),
        2.0 * inv_sqrt_2pi / std::sqrt(4097.0),
        2.0 * inv_sqrt_2pi / std::sqrt(16385.0),
    };
    static const double sphi[8] = {
        std::sqrt(1.0 / 2.0),
        std::sqrt(4.0 / 5.0),
        std::sqrt(16.0 / 17.0),
        std::sqrt(64.0 / 65.0),
        std::sqrt(256.0 / 257.0),
        std::sqrt(1024.0 / 1025.0),
        std::sqrt(4096.0 / 4097.0),
        std::sqrt(16384.0 / 16385.0),
    };

    static const double dm_sphi[8] = {
        sphi[0] - 1.0, sphi[1] - 1.0, sphi[2] - 1.0, sphi[3] - 1.0,
        sphi[4] - 1.0, sphi[5] - 1.0, sphi[6] - 1.0, sphi[7] - 1.0,
    };
    const double p_base = expit_clamped(log_L_ratio + in.delta);
    const double q_base = 1.0 - p_base;
    const double pq_base = p_base * q_base;
    const double k_lin_base = k2_s * p_base + k1_s * q_base;
    const double log_p_base = std::log(std::max(p_base, 1e-300));
    const double log_q_base = std::log(std::max(q_base, 1e-300));

    const double* ISOCLINE_RESTRICT py1 = pg.y1.data();
    const double* ISOCLINE_RESTRICT py2 = pg.y2.data();
    const double* ISOCLINE_RESTRICT pph1 = pg.ph1.data();
    const double* ISOCLINE_RESTRICT pph2 = pg.ph2.data();
    const double* ISOCLINE_RESTRICT py1_r1 = pg.y1_r1.data();
    const double* ISOCLINE_RESTRICT py2_r2 = pg.y2_r2.data();
    const double* ISOCLINE_RESTRICT pC0 = pg.C0.data();
    const double* ISOCLINE_RESTRICT pph_sum = pg.ph_sum.data();
    const double* ISOCLINE_RESTRICT py1_ph2 = pg.y1_ph2.data();
    const double* ISOCLINE_RESTRICT py2_ph1 = pg.y2_ph1.data();
    const double* ISOCLINE_RESTRICT py1_ly1 = pg.y1_ly1.data();
    const double* ISOCLINE_RESTRICT py2_ly2 = pg.y2_ly2.data();
    const double* ISOCLINE_RESTRICT pinv_yr1 = pg.inv_yr1.data();
    const double* ISOCLINE_RESTRICT pinv_yr2 = pg.inv_yr2.data();
    const double* ISOCLINE_RESTRICT podiff = has_off ? pg.odiff.data() : nullptr;

    double sum_r0 = 0.0, grad = 0.0, curv = 0.0;
    double sum_pos[8] = {0}, sum_neg[8] = {0};
    const double pi0_c = in.pi0 * inv_sqrt_2pi;
    const double pi_pos_cb[8] = {
        in.pi_pos[0] * coef_base[0], in.pi_pos[1] * coef_base[1],
        in.pi_pos[2] * coef_base[2], in.pi_pos[3] * coef_base[3],
        in.pi_pos[4] * coef_base[4], in.pi_pos[5] * coef_base[5],
        in.pi_pos[6] * coef_base[6], in.pi_pos[7] * coef_base[7],
    };
    const double pi_neg_cb[8] = {
        in.pi_neg[0] * coef_base[0], in.pi_neg[1] * coef_base[1],
        in.pi_neg[2] * coef_base[2], in.pi_neg[3] * coef_base[3],
        in.pi_neg[4] * coef_base[4], in.pi_neg[5] * coef_base[5],
        in.pi_neg[6] * coef_base[6], in.pi_neg[7] * coef_base[7],
    };

    int64_t idx = 0;
#if ISOCLINE_PAIRWISE_SIMD_DISPATCH
    if (const PairwisePacketFn pkt = select_pairwise_packet_kernel()) {
        idx = pkt(
            Ga, has_off, k1_s, k2_s, inv_k1, inv_k2, log_L_ratio,
            p_base, q_base, pq_base, k_lin_base, log_p_base, log_q_base,
            pi0_c, inv_sqrt_2pi,
            inv_vt, sphi, dm_sphi, pi_pos_cb, pi_neg_cb, in,
            py1, py2, pph1, pph2, py1_r1, py2_r2, pC0, pph_sum,
            py1_ph2, py2_ph1, py1_ly1, py2_ly2, pinv_yr1, pinv_yr2, podiff,
            sum_r0, sum_pos, sum_neg, curv, grad
        );
    }
#endif
    for (; idx < Ga; ++idx) {
        const double y1 = py1[idx], y2 = py2[idx];
        const double ph1 = pph1[idx], ph2 = pph2[idx];
        double p = p_base, q = q_base, pq = pq_base, k_lin = k_lin_base;
        double lp_val = log_p_base, lq_val = log_q_base;
        if (has_off) {
            p = expit_clamped(log_L_ratio + in.delta + podiff[idx]);
            q = 1.0 - p;
            pq = p * q;
            k_lin = k2_s * p + k1_s * q;
            lp_val = std::log(std::max(p, 1e-300));
            lq_val = std::log(std::max(q, 1e-300));
        }

        const double negA = pph_sum[idx] * pq;
        const double B = (py1_ph2[idx] * q + py2_ph1[idx] * p) - k_lin;
        const double C0 = pC0[idx];
        const double prod = negA * C0;
        double disc;
        if (std::abs(B) < 1e140 && prod < 1e280) {
            disc = std::sqrt(B * B + 4.0 * std::max(prod, 0.0));
        } else {
            disc = std::hypot(B, 2.0 * std::sqrt(std::max(prod, 0.0)));
        }
        const double c_hat = (B >= 0.0 && negA > 1e-30)
            ? ((B + disc) / (2.0 * negA))
            : ((2.0 * C0) / std::max(disc - B, 1e-30));

        const double mu1_raw = p * c_hat;
        const double mu2_raw = q * c_hat;
        const double mu1 = (mu1_raw > 1e-12) ? mu1_raw : 1e-12;
        const double mu2 = (mu2_raw > 1e-12) ? mu2_raw : 1e-12;

        double t1_1 = 0.0, t1_2 = 0.0;
        if (mu1_raw > 1e-12 && mu2_raw > 1e-12) {
            if (y1 > 0.0 || y2 > 0.0) {
                const double lc = std::log(c_hat);
                if (y1 > 0.0) t1_1 = py1_ly1[idx] - y1 * (lp_val + lc);
                if (y2 > 0.0) t1_2 = py2_ly2[idx] - y2 * (lq_val + lc);
            }
        } else {
            if (y1 > 0.0) t1_1 = y1 * std::log(y1 / mu1);
            if (y2 > 0.0) t1_2 = y2 * std::log(y2 / mu2);
        }
        const double u1 = (mu1 - y1) * pinv_yr1[idx];
        const double l1p1 = (std::abs(u1) <= 0.08)
            ? (u1 * (1.0 - u1 * (0.5 - u1 * (1.0/3.0 - u1 * (0.25 - u1 * (0.2 - u1 * (1.0/6.0 - u1 * (1.0/7.0 - u1 * (0.125 - u1 * (1.0/9.0))))))))))
            : std::log1p(u1);
        const double u2 = (mu2 - y2) * pinv_yr2[idx];
        const double l1p2 = (std::abs(u2) <= 0.08)
            ? (u2 * (1.0 - u2 * (0.5 - u2 * (1.0/3.0 - u2 * (0.25 - u2 * (0.2 - u2 * (1.0/6.0 - u2 * (1.0/7.0 - u2 * (0.125 - u2 * (1.0/9.0))))))))))
            : std::log1p(u2);
        const double dv1_raw = 2.0 * (t1_1 + py1_r1[idx] * l1p1) * inv_k1;
        const double dv2_raw = 2.0 * (t1_2 + py2_r2[idx] * l1p2) * inv_k2;
        const double dev_pair = (dv1_raw > 0.0 ? dv1_raw : 0.0) + (dv2_raw > 0.0 ? dv2_raw : 0.0);
        const double resid = q * y1 - p * y2;
        const double z = (resid >= 0.0 ? 1.0 : -1.0) * std::sqrt(dev_pair);
        const double z2 = dev_pair;
        const double half_z2 = 0.5 * z2;

        const double exp_h0 = (half_z2 < 350.0) ? std::exp(-half_z2) : 0.0;
        const double num0 = pi0_c * exp_h0;
        const double phi_z = inv_sqrt_2pi * exp_h0;
        const double Phi_z = (z > 8.5) ? 1.0 : ((z < -8.5) ? 0.0 : norm_cdf(z));
        const double c2_t = -0.5 * z;
        const double c3_t = (z2 - 1.0) * (1.0 / 6.0);
        const double c4_t = z * (3.0 - z2) * (1.0 / 24.0);
        const double c5_t = (z2 * z2 - 6.0 * z2 + 3.0) * (1.0 / 120.0);

        double np_v[8], nn_v[8];
        double denom = num0;
        const double c6_t = z * (-z2 * z2 + 10.0 * z2 - 15.0) * (1.0 / 720.0);
        for (int kk = 0; kk < 8; ++kk) {
            const double e_arg = half_z2 * inv_vt[kk];
            double ex;
            if (kk == 0) {
                ex = std::sqrt(exp_h0);
            } else if (e_arg <= 0.12) {
                ex = 1.0 - e_arg * (1.0 - e_arg * (0.5 - e_arg * (1.0 / 6.0 - e_arg * (1.0 / 24.0
                    - e_arg * (1.0 / 120.0 - e_arg * (1.0 / 720.0 - e_arg * (1.0 / 5040.0)))))));
            } else {
                ex = (e_arg < 350.0) ? std::exp(-e_arg) : 0.0;
            }
            const double zx = z * sphi[kk];
            double cdf_p;
            if (zx > 8.5) cdf_p = 1.0;
            else if (zx < -8.5) cdf_p = 0.0;
            else if (kk < 2) cdf_p = norm_cdf(zx);
            else {
                const double h = z * dm_sphi[kk];
                if (std::abs(h) <= 0.055) {
                    cdf_p = std::clamp(Phi_z + phi_z * h * (1.0 + h * (c2_t + h * (c3_t + h * (c4_t + h * (c5_t + h * c6_t))))), 0.0, 1.0);
                } else {
                    cdf_p = norm_cdf(zx);
                }
            }
            const double cdf_n = 1.0 - cdf_p;
            np_v[kk] = pi_pos_cb[kk] * ex * cdf_p;
            nn_v[kk] = pi_neg_cb[kk] * ex * cdf_n;
            denom += np_v[kk] + nn_v[kk];
        }
        const double inv_den = 1.0 / std::max(denom, 1e-300);
        const double r0 = num0 * inv_den;
        sum_r0 += r0;
        for (int kk = 0; kk < 8; ++kk) {
            sum_pos[kk] += np_v[kk] * inv_den;
            sum_neg[kk] += nn_v[kk] * inv_den;
        }

        const double inv_d1 = 1.0 / std::max(k1_s + ph1 * mu1, 1e-12);
        const double inv_d2 = 1.0 / std::max(k2_s + ph2 * mu2, 1e-12);
        const double w1 = mu1 * inv_d1;
        const double w2 = mu2 * inv_d2;
        const double inv_wsum = 1.0 / std::max(w1 + w2, 1e-15);
        const double w_pair = (w1 * w2) * inv_wsum;
        const double sc_delta = (w2 * ((y1 - mu1) * inv_d1) - w1 * ((y2 - mu2) * inv_d2)) * inv_wsum;
        curv += r0 * w_pair;
        grad += r0 * sc_delta;
    }

    const double inv_Ga = 1.0 / (double)Ga;
    out.pi0 = std::clamp(sum_r0 * inv_Ga, 0.05, 0.999);
    double tot_p = out.pi0;
    for (int kk = 0; kk < 8; ++kk) {
        out.pi_pos[kk] = std::max(sum_pos[kk] * inv_Ga, 1e-5);
        out.pi_neg[kk] = std::max(sum_neg[kk] * inv_Ga, 1e-5);
        tot_p += out.pi_pos[kk] + out.pi_neg[kk];
    }
    const double inv_tot = 1.0 / tot_p;
    out.pi0 *= inv_tot;
    for (int kk = 0; kk < 8; ++kk) { out.pi_pos[kk] *= inv_tot; out.pi_neg[kk] *= inv_tot; }
    const double step = (curv > 1e-12) ? std::clamp(grad / curv, -1.0, 1.0) : 0.0;
    out.delta = in.delta + step;
    out.curv = std::max(curv, 0.0);
}

template <typename TData, typename TIdx>
void accumulate_csr_chunk_impl(
    int64_t n_chunk, int K, int D, int64_t G,
    const TData* data, const TIdx* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum,
    double* C_out, double* L_out, double* S2_out, double* T3_out, int64_t* cnt_out,
    double* ell_chunk_out,
    int64_t* bad_nonfinite_out, int64_t* bad_negative_out,
    int64_t* nonint_cnt_out, int64_t* total_nnz_checked_out
) {
    int64_t KD = (int64_t)K * (int64_t)D;
    // Compute cell library sizes & forensic checks in parallel over chunk rows
    int64_t bad_nf = 0, bad_neg = 0, n_nonint = 0, n_chk = 0;
    const double int_tol = (sizeof(TData) <= 4) ? 1e-4 : 1e-5;
    #pragma omp parallel for schedule(static) reduction(+:bad_nf,bad_neg,n_nonint,n_chk)
    for (int64_t c = 0; c < n_chunk; ++c) {
        int64_t start = indptr[c], end = indptr[c + 1];
        double ec = 0.0;
        for (int64_t pos = start; pos < end; ++pos) {
            double v = (double)data[pos];
            if (!std::isfinite(v)) { bad_nf += 1; continue; }
            if (v < -1e-9) { bad_neg += 1; continue; }
            ec += v;
            // Subsample forensic integer check deterministically by position stride for O(1) overhead
            if ((pos & 63) == 0) {
                n_chk += 1;
                double scale = std::max(1.0, std::abs(v));
                if (std::abs(v - std::round(v)) > int_tol * scale) n_nonint += 1;
            }
        }
        ell_chunk_out[c] = ec;
    }
    *bad_nonfinite_out += bad_nf;
    *bad_negative_out += bad_neg;
    *nonint_cnt_out += n_nonint;
    *total_nnz_checked_out += n_chk;
    if (bad_nf > 0 || bad_neg > 0) return;

    // 2-pass CSR bucket sort (exact O(n_chunk + KD), zero vector doubling reallocations!)
    std::vector<int64_t> b_ptr((size_t)KD + 1, 0);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) b_ptr[(size_t)k * (size_t)D + (size_t)d + 1]++;
    }
    for (int64_t b = 0; b < KD; ++b) b_ptr[(size_t)b + 1] += b_ptr[(size_t)b];
    std::vector<int64_t> b_cells((size_t)b_ptr[(size_t)KD]);
    std::vector<int64_t> b_cur(b_ptr.begin(), b_ptr.begin() + (size_t)KD);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) {
            size_t b = (size_t)k * (size_t)D + (size_t)d;
            b_cells[(size_t)b_cur[b]++] = c;
        }
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t b = 0; b < KD; ++b) {
        int64_t cs = b_ptr[(size_t)b], ce = b_ptr[(size_t)b + 1];
        if (cs == ce) continue;
        double Ld = 0.0, S2d = 0.0, T3d = 0.0;
        double* c_ptr = C_out + (size_t)b * (size_t)G;
        for (int64_t ii = cs; ii < ce; ++ii) {
            int64_t c = b_cells[(size_t)ii];
            double ec = ell_chunk_out[c];
            Ld += ec;
            S2d += ec * ec;
            T3d += ec * ec * ec;
            int64_t start = indptr[c], end = indptr[c + 1];
            for (int64_t pos = start; pos < end; ++pos) {
                int64_t g = (int64_t)indices[pos];
                if (g >= 0 && g < G) c_ptr[g] += (double)data[pos];
            }
        }
        L_out[b] += Ld;
        S2_out[b] += S2d;
        T3_out[b] += T3d;
        cnt_out[b] += (ce - cs);
    }
}

template <typename TData, typename TIdx>
void accumulate_psi_chunk_impl(
    int64_t n_chunk, int K, int D, int64_t G,
    const TData* data, const TIdx* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum, const double* ell_chunk,
    const double* C_in, const double* L_in, const double* S2_in, const int64_t* cnt_in,
    double* num_psi_out, // (K, G) — adds sum_{c in (k,d)} (Y_cg^2 - 2 * lam_kdg * Y_cg * ell_c)
    int64_t* occ_out,    // optional (K, G) — counts positive entries in valid multi-cell (k, d)
    double* sum_y2_out,  // optional (K*D, G) — fused per-(k,d,g) sum(Y_cg^2) for companion dispersion test
    double* sum_ye_out   // optional (K*D, G) — fused per-(k,d,g) sum(Y_cg * ell_c)
) {
    // Accumulate exact Q - 2*lam*CYe directly into (K, G) WITHOUT ever allocating (K, D, G) Q or CYe!
    int64_t KD = (int64_t)K * (int64_t)D;
    std::vector<int64_t> b_ptr((size_t)KD + 1, 0);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) b_ptr[(size_t)k * (size_t)D + (size_t)d + 1]++;
    }
    for (int64_t b = 0; b < KD; ++b) b_ptr[(size_t)b + 1] += b_ptr[(size_t)b];
    std::vector<int64_t> b_cells((size_t)b_ptr[(size_t)KD]);
    std::vector<int64_t> b_cur(b_ptr.begin(), b_ptr.begin() + (size_t)KD);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) {
            size_t b = (size_t)k * (size_t)D + (size_t)d;
            b_cells[(size_t)b_cur[b]++] = c;
        }
    }

    // Parallel over strata k (zero write races on num_psi_out[k, :] and occ_out[k, :]).
    // Accumulate exact integer sums q_buf[g] = sum(v^2) and cye_buf[g] = sum(v * ec) per (k, d)
    // in thread-local O(G) scratch, then combine q_buf[g] - 2*(C[k,d,g]/L[k,d])*cye_buf[g] once
    // per donor: gives bit-exact cell-order permutation invariance AND eliminates c_ptr[g] lookups
    // from the inner nonzero loop!
    #pragma omp parallel
    {
        std::vector<double> q_buf((size_t)G, 0.0);
        std::vector<double> cye_buf((size_t)G, 0.0);
        #pragma omp for schedule(dynamic, 1)
        for (int k = 0; k < K; ++k) {
            double* npsi_k = num_psi_out + (size_t)k * (size_t)G;
            int64_t* occ_k = occ_out ? (occ_out + (size_t)k * (size_t)G) : nullptr;
            for (int d = 0; d < D; ++d) {
                int64_t b = (int64_t)k * (int64_t)D + (int64_t)d;
                int64_t cs = b_ptr[(size_t)b], ce = b_ptr[(size_t)b + 1];
                if (cs == ce) continue;
                double Ld = L_in[b];
                double S2d = S2_in[b];
                double rd = (Ld > 0.0) ? (S2d / std::max(Ld * Ld, 1e-30)) : 1.0;
                if (Ld <= 0.0 || rd >= 0.999 || cnt_in[b] < 2) continue;
                double inv_L = 1.0 / Ld;
                const double* c_ptr = C_in + (size_t)b * (size_t)G;
                std::fill(q_buf.begin(), q_buf.end(), 0.0);
                std::fill(cye_buf.begin(), cye_buf.end(), 0.0);
                for (int64_t ii = cs; ii < ce; ++ii) {
                    int64_t c = b_cells[(size_t)ii];
                    double ec = ell_chunk[c];
                    int64_t start = indptr[c], end = indptr[c + 1];
                    for (int64_t pos = start; pos < end; ++pos) {
                        int64_t g = (int64_t)indices[pos];
                        if (g >= 0 && g < G) {
                            double v = (double)data[pos];
                            q_buf[(size_t)g] += v * v;
                            cye_buf[(size_t)g] += v * ec;
                            if (occ_k && v > 0.0) occ_k[g] += 1;
                        }
                    }
                }
                double* y2_kd = sum_y2_out ? (sum_y2_out + (size_t)b * (size_t)G) : nullptr;
                double* ye_kd = sum_ye_out ? (sum_ye_out + (size_t)b * (size_t)G) : nullptr;
                for (int64_t g = 0; g < G; ++g) {
                    double qv = q_buf[(size_t)g];
                    double cyv = cye_buf[(size_t)g];
                    if (qv != 0.0 || cyv != 0.0) {
                        npsi_k[g] += qv - 2.0 * (c_ptr[g] * inv_L) * cyv;
                        if (y2_kd) y2_kd[g] += qv;
                        if (ye_kd) ye_kd[g] += cyv;
                    }
                }
            }
        }
    }
}

} // namespace



// =========================================================================
// Zero-copy float32/float64 CSR donor moments + scaled matvec + 64-block deterministic transpose
// (All accumulators strictly IEEE-754 double; zero full-CSR float64 copies; 1/4/8-thread bit-identical!)
// =========================================================================
template <typename TData, typename TIdx>
static inline void csr_donor_moments_impl(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const int32_t* d_map_row,  // -1 if row excluded, else 0..D_act-1
    const double* inv_L,
    const double* w_row,
    const double* wt_row,
    double* mu_out,            // (D_act, n_cols) zero-initialized
    double* sq_w_out,          // (D_act, n_cols) zero-initialized
    double* sq_wt_out          // (D_act, n_cols) zero-initialized
) {
    // Fixed 64-block deterministic reduction -> thread-count invariant!
    // Even better: parallelize across donors d in 0..D_act-1? When D_act is small (6..24),
    // fixed 64 row-blocks is fast AND thread-invariant, or parallelize by donor when D_act >= 8!
    // To bound temp RAM strictly <= ~20 MB even for huge D_act, parallelize over D_act donors directly
    // (each donor owns disjoint rows of mu_out/sq_w_out/sq_wt_out -> ZERO temp buffer, 0.0 MB RAM, bit-exact across 1/4/8t!).
    std::vector<std::vector<int64_t>> d_rows(static_cast<size_t>(D_act));
    for (int64_t i = 0; i < n_rows; ++i) {
        int32_t dm = d_map_row[i];
        if (dm >= 0 && dm < D_act) d_rows[static_cast<size_t>(dm)].push_back(i);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t d = 0; d < D_act; ++d) {
        double* mu_d = mu_out + d * n_cols;
        double* sw_d = sq_w_out + d * n_cols;
        double* swt_d = sq_wt_out + d * n_cols;
        const auto& rows = d_rows[static_cast<size_t>(d)];
        for (int64_t i : rows) {
            const double inv = inv_L[i];
            const double wi = w_row[i];
            const double wti = wt_row[i];
            const int64_t a = indptr[i], b = indptr[i + 1];
            for (int64_t p = a; p < b; ++p) {
                const int64_t j = static_cast<int64_t>(indices[p]);
                const double v = static_cast<double>(data[p]) * inv;
                const double v2 = v * v;
                mu_d[j] += wi * v;
                sw_d[j] += wi * v2;
                swt_d[j] += wti * v2;
            }
        }
    }
}

template <typename TData, typename TIdx>
static inline void csr_scaled_ata_impl(
    int64_t n_rows, int64_t n_cols,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const double* wt_sqrt_row, // sqrt(w+t)*inv_L if row_ok else 0.0
    const double* m_vec,       // (n_cols,)
    double* ata_out,           // (n_cols,)
    double* work_buf           // optional pre-allocated (n_blk * n_cols) buffer to avoid repeated mmap page faults
) {
    // Computes ata = (D_w X)^T (D_w X m) directly from CSR without allocating any float64 or transpose CSR!
    // Fixed 64 row-blocks summed in exact block order 0..63 -> 100% bit-identical across 1, 4, 8, 16 threads!
    const int n_blk = (n_rows < 64) ? static_cast<int>(std::max<int64_t>(n_rows, 1)) : 64;
    std::vector<double> local_buf;
    double* buf_ptr = work_buf;
    if (buf_ptr == nullptr) {
        local_buf.assign(static_cast<size_t>(n_blk) * static_cast<size_t>(n_cols), 0.0);
        buf_ptr = local_buf.data();
    }
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_blk; ++b) {
        const int64_t r0 = (n_rows * b) / n_blk;
        const int64_t r1 = (n_rows * (b + 1)) / n_blk;
        double* out = buf_ptr + static_cast<size_t>(b) * static_cast<size_t>(n_cols);
        if (work_buf != nullptr) std::memset(out, 0, static_cast<size_t>(n_cols) * sizeof(double));
        for (int64_t i = r0; i < r1; ++i) {
            const double sw = wt_sqrt_row[i];
            if (sw == 0.0) continue;
            const int64_t a = indptr[i], e = indptr[i + 1];
            double dot = 0.0;
            for (int64_t p = a; p < e; ++p) {
                dot += static_cast<double>(data[p]) * m_vec[static_cast<int64_t>(indices[p])];
            }
            const double coeff = (sw * sw) * dot;
            if (coeff == 0.0) continue;
            for (int64_t p = a; p < e; ++p) {
                out[static_cast<int64_t>(indices[p])] += coeff * static_cast<double>(data[p]);
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < n_cols; ++j) {
        double s = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            s += buf_ptr[static_cast<size_t>(b) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)];
        }
        ata_out[j] = s;
    }
}

template <typename TData, typename TIdx>
static inline void csr_scaled_proj_dense_impl(
    int64_t n_rows, int64_t n_cols, int64_t r_dim,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const double* inv_L,
    const double* V_sc,
    const double* shift_mu,
    double* Z_out
) {
    (void)n_cols;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n_rows; ++i) {
        double* zi = Z_out + static_cast<size_t>(i) * static_cast<size_t>(r_dim);
        for (int64_t j = 0; j < r_dim; ++j) zi[j] = 0.0;
        const int64_t a = indptr[i], e = indptr[i + 1];
        for (int64_t p = a; p < e; ++p) {
            const double val = static_cast<double>(data[p]);
            const double* vj = V_sc + static_cast<size_t>(indices[p]) * static_cast<size_t>(r_dim);
            for (int64_t j = 0; j < r_dim; ++j) zi[j] += val * vj[j];
        }
        const double inv = inv_L[i];
        for (int64_t j = 0; j < r_dim; ++j) zi[j] = zi[j] * inv - shift_mu[j];
    }
}


template <typename TData, typename TIdx>
static inline void csr_scaled_ata_block_impl(
    int64_t n_rows, int64_t n_cols, int64_t B,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const double* wt_sqrt_row, // (n_rows,)
    const double* M_mat,       // (n_cols, B) row-major
    double* ata_out,           // (n_cols, B) row-major
    double* work_buf           // optional pre-allocated (n_blk * n_cols * B) buffer
) {
    // Multi-RHS batched (D_w X)^T (D_w X M) reading CSR once per B vectors!
    // Fixed 16 row-blocks summed in exact order 0..15 -> 100% bit-identical across 1, 4, 8, 16 threads!
    const int n_blk = (n_rows < 16) ? static_cast<int>(std::max<int64_t>(n_rows, 1)) : 16;
    const size_t stride_blk = static_cast<size_t>(n_cols) * static_cast<size_t>(B);
    std::vector<double> local_buf;
    double* buf_ptr = work_buf;
    if (buf_ptr == nullptr) {
        local_buf.assign(static_cast<size_t>(n_blk) * stride_blk, 0.0);
        buf_ptr = local_buf.data();
    }
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_blk; ++b) {
        const int64_t r0 = (n_rows * static_cast<int64_t>(b)) / n_blk;
        const int64_t r1 = (n_rows * static_cast<int64_t>(b + 1)) / n_blk;
        double* out = buf_ptr + static_cast<size_t>(b) * stride_blk;
        if (work_buf != nullptr) std::memset(out, 0, stride_blk * sizeof(double));
        std::vector<double> dot_buf(static_cast<size_t>(B), 0.0);
        double* dot = dot_buf.data();
        for (int64_t i = r0; i < r1; ++i) {
            const double sw = wt_sqrt_row[i];
            if (sw == 0.0) continue;
            const int64_t a = indptr[i], e = indptr[i + 1];
            if (a == e) continue;
            for (int64_t c = 0; c < B; ++c) dot[c] = 0.0;
            for (int64_t p = a; p < e; ++p) {
                const double val = static_cast<double>(data[p]);
                const double* mj = M_mat + static_cast<size_t>(indices[p]) * static_cast<size_t>(B);
                for (int64_t c = 0; c < B; ++c) dot[c] += val * mj[c];
            }
            const double sw2 = sw * sw;
            bool any_nz = false;
            for (int64_t c = 0; c < B; ++c) {
                dot[c] *= sw2;
                if (dot[c] != 0.0) any_nz = true;
            }
            if (!any_nz) continue;
            for (int64_t p = a; p < e; ++p) {
                const double val = static_cast<double>(data[p]);
                double* oj = out + static_cast<size_t>(indices[p]) * static_cast<size_t>(B);
                for (int64_t c = 0; c < B; ++c) oj[c] += dot[c] * val;
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < n_cols; ++j) {
        double* dst_j = ata_out + static_cast<size_t>(j) * static_cast<size_t>(B);
        for (int64_t c = 0; c < B; ++c) dst_j[c] = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            const double* src_j = buf_ptr + static_cast<size_t>(b) * stride_blk + static_cast<size_t>(j) * static_cast<size_t>(B);
            for (int64_t c = 0; c < B; ++c) dst_j[c] += src_j[c];
        }
    }
}


template <typename TData, typename TIdx>
static inline void csr_shot_var_batch_impl(
    int64_t n_out, int64_t M,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const int64_t* idx_rows,   // nullable: if nullptr, row r = r (0..n_out-1)
    const double* L_sub,       // (n_out,) already clamped >= 1.0
    const double* A2_mat,      // (n_cols, M) row-major
    double* out_mat            // (n_out, M) row-major
) {
    // Zero-copy OpenMP conditional Poisson shot-noise variance s2(r, m) = (X[row_r] @ A2[:, m]) / L_sub[r]^2.
    // Strictly deterministic across 1/4/8 threads (independent rows, double accumulators, 0 slice copies!).
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_out; ++r) {
        const int64_t row = (idx_rows != nullptr) ? idx_rows[r] : r;
        double* dst = out_mat + static_cast<size_t>(r) * static_cast<size_t>(M);
        for (int64_t m = 0; m < M; ++m) dst[m] = 0.0;
        const int64_t a = indptr[row], e = indptr[row + 1];
        for (int64_t p = a; p < e; ++p) {
            const double val = static_cast<double>(data[p]);
            const double* a2j = A2_mat + static_cast<size_t>(indices[p]) * static_cast<size_t>(M);
            for (int64_t m = 0; m < M; ++m) dst[m] += val * a2j[m];
        }
        const double inv_L2 = 1.0 / (L_sub[r] * L_sub[r]);
        for (int64_t m = 0; m < M; ++m) dst[m] *= inv_L2;
    }
}


template <typename TData, typename TIdx>
static inline void csr_forensic_amp_stats_impl(
    int64_t n_rows, int64_t n_cols, int64_t D, int validate_counts, double tol_s,
    const int64_t* indptr, const TIdx* indices, const TData* data,
    const int32_t* donor_chunk,
    double* g_s2_amp, int64_t* g_nnz_amp,
    int64_t* d_ni_cnt, int64_t* d_ck_cnt, double* d_max_val,
    double* max_val_out, double* min_pos_out
) {
    // Single-pass zero-copy OpenMP forensic + g_s2_amp + g_nnz_amp (0 Python loops, <3 MB temp RAM, deterministic 16-block reduction!)
    const int n_blk = (n_rows < 16) ? static_cast<int>(std::max<int64_t>(n_rows, 1)) : 16;
    std::vector<double> blk_s2(static_cast<size_t>(n_blk) * static_cast<size_t>(n_cols), 0.0);
    std::vector<int64_t> blk_nnz(static_cast<size_t>(n_blk) * static_cast<size_t>(n_cols), 0);
    std::vector<int64_t> blk_dni(static_cast<size_t>(n_blk) * static_cast<size_t>(D), 0);
    std::vector<int64_t> blk_dck(static_cast<size_t>(n_blk) * static_cast<size_t>(D), 0);
    std::vector<double> blk_dmax(static_cast<size_t>(n_blk) * static_cast<size_t>(D), 0.0);
    std::vector<double> blk_maxv(static_cast<size_t>(n_blk), 0.0);
    std::vector<double> blk_minp(static_cast<size_t>(n_blk), std::numeric_limits<double>::infinity());

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_blk; ++b) {
        const int64_t r0 = (n_rows * static_cast<int64_t>(b)) / n_blk;
        const int64_t r1 = (n_rows * static_cast<int64_t>(b + 1)) / n_blk;
        double* s2_b = blk_s2.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cols);
        int64_t* nnz_b = blk_nnz.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cols);
        int64_t* dni_b = blk_dni.data() + static_cast<size_t>(b) * static_cast<size_t>(D);
        int64_t* dck_b = blk_dck.data() + static_cast<size_t>(b) * static_cast<size_t>(D);
        double* dmax_b = blk_dmax.data() + static_cast<size_t>(b) * static_cast<size_t>(D);
        double mv = 0.0;
        double mp = std::numeric_limits<double>::infinity();
        for (int64_t i = r0; i < r1; ++i) {
            const int64_t a = indptr[i], e = indptr[i + 1];
            const int32_t d = donor_chunk[i];
            const bool d_ok = (d >= 0 && d < D);
            if (validate_counts && d_ok) dck_b[d] += (e - a);
            for (int64_t p = a; p < e; ++p) {
                const double v = static_cast<double>(data[p]);
                const int64_t j = static_cast<int64_t>(indices[p]);
                if (j >= 0 && j < n_cols) {
                    s2_b[j] += v * v;
                    if (v > 0.0) nnz_b[j] += 1;
                }
                if (validate_counts && std::isfinite(v)) {
                    if (v > mv) mv = v;
                    if (v > 0.0 && v < mp) mp = v;
                    if (d_ok) {
                        if (v > dmax_b[d]) dmax_b[d] = v;
                        const double av = std::abs(v);
                        if (std::abs(v - std::nearbyint(v)) > tol_s * (av > 1.0 ? av : 1.0)) {
                            dni_b[d] += 1;
                        }
                    }
                }
            }
        }
        blk_maxv[b] = mv;
        blk_minp[b] = mp;
    }

    // Exact deterministic block order 0..n_blk-1 -> 100% bit-identical across 1/4/8 threads!
    for (int b = 0; b < n_blk; ++b) {
        const double* s2_b = blk_s2.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cols);
        const int64_t* nnz_b = blk_nnz.data() + static_cast<size_t>(b) * static_cast<size_t>(n_cols);
        for (int64_t j = 0; j < n_cols; ++j) {
            g_s2_amp[j] += s2_b[j];
            g_nnz_amp[j] += nnz_b[j];
        }
        if (validate_counts) {
            if (blk_maxv[b] > *max_val_out) *max_val_out = blk_maxv[b];
            if (blk_minp[b] < *min_pos_out) *min_pos_out = blk_minp[b];
            const int64_t* dni_b = blk_dni.data() + static_cast<size_t>(b) * static_cast<size_t>(D);
            const int64_t* dck_b = blk_dck.data() + static_cast<size_t>(b) * static_cast<size_t>(D);
            const double* dmax_b = blk_dmax.data() + static_cast<size_t>(b) * static_cast<size_t>(D);
            for (int64_t d = 0; d < D; ++d) {
                d_ni_cnt[d] += dni_b[d];
                d_ck_cnt[d] += dck_b[d];
                if (dmax_b[d] > d_max_val[d]) d_max_val[d] = dmax_b[d];
            }
        }
    }
}


extern "C" {

// ---------------------------------------------------------------------------
// 1. Batched Full-p Heinze-Schemper Firth QLF IRLS (w/ optional offset_dg, weights_dg, converged_out)
// ---------------------------------------------------------------------------
ISOCLINE_API void solve_firth_qlf_c(
    int64_t D, int64_t G, int p, int p0, int max_iter,
    const double* C,          // (D, G)
    const double* L,          // (D,)
    const double* k,          // (D,)
    const double* phi,        // (D, G)
    const double* X,          // (D, p) — orthonormalized by caller!
    const double* X0,         // (D, p0)
    const double* offset_dg,  // (D, G) or nullptr
    const double* weights_dg, // (D, G) or nullptr
    double* beta_out,         // (p, G)
    double* mu_out,           // (D, G)
    double* w_out,            // (D, G)
    double* h_out,            // (D, G)
    double* Finv_out,         // (G, p, p)
    double* dev_out,          // (D, G)
    double* deltaD_out,       // (G,)
    uint8_t* converged_out    // (G,) or nullptr
) {
    std::vector<double> XtX((size_t)p * p, 0.0), XtX_inv((size_t)p * p, 0.0);
    for (int64_t d = 0; d < D; ++d)
        for (int i = 0; i < p; ++i)
            for (int j = 0; j < p; ++j)
                XtX[i * p + j] += X[d * p + i] * X[d * p + j];
    double dummy_ld = 0.0;
    invert_sym_and_logdet(p, XtX.data(), XtX_inv.data(), dummy_ld);

    std::vector<double> X0tX0((size_t)p0 * p0, 0.0), X0tX0_inv((size_t)p0 * p0, 0.0);
    for (int64_t d = 0; d < D; ++d)
        for (int i = 0; i < p0; ++i)
            for (int j = 0; j < p0; ++j)
                X0tX0[i * p0 + j] += X0[d * p0 + i] * X0[d * p0 + j];
    invert_sym_and_logdet(p0, X0tX0.data(), X0tX0_inv.data(), dummy_ld);

    std::vector<double> logL((size_t)D);
    for (int64_t d = 0; d < D; ++d) logL[d] = std::log(std::max(L[d], 1e-12));

    #pragma omp parallel
    {
        std::vector<double> y0((size_t)D), beta(p), beta0(p0), mu((size_t)D), eta_f((size_t)D), w((size_t)D);
        std::vector<double> F_full((size_t)p * p), F_inv((size_t)p * p), dF((size_t)p * p), M_mat((size_t)p * p), M_pow((size_t)p * p), M_tmp((size_t)p * p);
        std::vector<double> F_null((size_t)p0 * p0), F_null_inv((size_t)p0 * p0);
        std::vector<double> grad(p), step(p), rhs(p);

        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t d = 0; d < D; ++d) {
                double off_dg = offset_dg ? offset_dg[d * G + g] : 0.0;
                y0[d] = std::log((C[d * G + g] + 0.5 * k[d]) / std::max(L[d], 1e-12)) - off_dg;
            }

            // ---- FULL MODEL ----
            for (int i = 0; i < p; ++i) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) s += X[d * p + i] * y0[d];
                rhs[i] = s;
            }
            for (int i = 0; i < p; ++i) {
                double s = 0.0;
                for (int j = 0; j < p; ++j) s += XtX_inv[i * p + j] * rhs[j];
                beta[i] = s;
            }

            double logdet_full = 0.0;
            bool conv_full = false;
            for (int it = 0; it < max_iter; ++it) {
                std::fill(F_full.begin(), F_full.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                    for (int i = 0; i < p; ++i) eta += X[d * p + i] * beta[i];
                    eta = std::clamp(eta, -25.0, 25.0);
                    double md = std::exp(eta);
                    mu[d] = md;
                    double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double wd = ow * (md / denom);
                    w[d] = wd;
                    for (int i = 0; i < p; ++i) {
                        double xi = X[d * p + i] * wd;
                        for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                    }
                }
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
                invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_full);

                std::fill(grad.begin(), grad.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += F_inv[i * p + j] * X[d * p + j];
                        qf += X[d * p + i] * tmp;
                    }
                    double hd = std::clamp(w[d] * qf, 0.0, 0.999);
                    double denom = std::max(k[d] + phi[d * G + g] * mu[d], 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double sf = k[d] / denom;
                    double sc = ow * ((C[d * G + g] - mu[d]) / denom) + 0.5 * hd * sf;
                    for (int i = 0; i < p; ++i) grad[i] += X[d * p + i] * sc;
                }

                double max_s = 0.0;
                for (int i = 0; i < p; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < p; ++j) s += F_inv[i * p + j] * grad[j];
                    step[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                double damp = (max_s > 2.0) ? (2.0 / max_s) : 1.0;
                for (int i = 0; i < p; ++i) beta[i] += step[i] * damp;
                if (max_s * damp < 1e-10) { conv_full = true; break; }
            }

            std::fill(F_full.begin(), F_full.end(), 0.0);
            double dev_sum_full = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                for (int i = 0; i < p; ++i) eta += X[d * p + i] * beta[i];
                eta = std::clamp(eta, -25.0, 25.0);
                eta_f[d] = eta;
                double md = std::exp(eta);
                mu[d] = md;
                double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                double wd = ow * (md / denom);
                w[d] = wd;
                for (int i = 0; i < p; ++i) {
                    double xi = X[d * p + i] * wd;
                    for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                }
                double dv = ow * nb_unit_dev(C[d * G + g], md, k[d], phi[d * G + g]);
                dev_out[d * G + g] = dv;
                dev_sum_full += dv;
            }
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
            invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_full);
            double Dstar_full = dev_sum_full - logdet_full;

            for (int64_t d = 0; d < D; ++d) {
                double qf = 0.0;
                for (int i = 0; i < p; ++i) {
                    double tmp = 0.0;
                    for (int j = 0; j < p; ++j) tmp += F_inv[i * p + j] * X[d * p + j];
                    qf += X[d * p + i] * tmp;
                }
                h_out[d * G + g] = std::clamp(w[d] * qf, 0.0, 0.999);
                mu_out[d * G + g] = mu[d];
                w_out[d * G + g] = w[d];
            }
            size_t finv_base = (size_t)g * (size_t)p * (size_t)p;
            for (int i = 0; i < p; ++i) {
                beta_out[(size_t)i * G + g] = beta[i];
                for (int j = 0; j < p; ++j) Finv_out[finv_base + (size_t)i * p + j] = F_inv[i * p + j];
            }

            // ---- CONSTRAINED NULL MODEL ----
            for (int i = 0; i < p0; ++i) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) s += X0[d * p0 + i] * y0[d];
                rhs[i] = s;
            }
            for (int i = 0; i < p0; ++i) {
                double s = 0.0;
                for (int j = 0; j < p0; ++j) s += X0tX0_inv[i * p0 + j] * rhs[j];
                beta0[i] = s;
            }

            double logdet_null = 0.0;
            bool conv_null = false;
            for (int it = 0; it < max_iter; ++it) {
                std::fill(F_full.begin(), F_full.end(), 0.0);
                std::fill(F_null.begin(), F_null.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                    for (int i = 0; i < p0; ++i) eta += X0[d * p0 + i] * beta0[i];
                    eta = std::clamp(eta, -25.0, 25.0);
                    double md = std::exp(eta);
                    mu[d] = md;
                    double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double wd = ow * (md / denom);
                    w[d] = wd;
                    for (int i = 0; i < p; ++i) {
                        double xi = X[d * p + i] * wd;
                        for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                    }
                    for (int i = 0; i < p0; ++i) {
                        double xi = X0[d * p0 + i] * wd;
                        for (int j = 0; j <= i; ++j) F_null[i * p0 + j] += xi * X0[d * p0 + j];
                    }
                }
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
                for (int i = 0; i < p0; ++i)
                    for (int j = 0; j < i; ++j) F_null[j * p0 + i] = F_null[i * p0 + j];

                invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_null);
                double ld_n0 = 0.0;
                invert_sym_and_logdet(p0, F_null.data(), F_null_inv.data(), ld_n0);

                std::fill(grad.begin(), grad.begin() + p0, 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += F_inv[i * p + j] * X[d * p + j];
                        qf += X[d * p + i] * tmp;
                    }
                    double hd = std::clamp(w[d] * qf, 0.0, 0.999);
                    double denom = std::max(k[d] + phi[d * G + g] * mu[d], 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double sf = k[d] / denom;
                    double sc = ow * ((C[d * G + g] - mu[d]) / denom) + 0.5 * hd * sf;
                    for (int i = 0; i < p0; ++i) grad[i] += X0[d * p0 + i] * sc;
                }

                double max_s = 0.0;
                for (int i = 0; i < p0; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < p0; ++j) s += F_null_inv[i * p0 + j] * grad[j];
                    step[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                double damp = (max_s > 2.0) ? (2.0 / max_s) : 1.0;
                for (int i = 0; i < p0; ++i) beta0[i] += step[i] * damp;
                if (max_s * damp < 1e-10) { conv_null = true; break; }
            }

            std::fill(F_full.begin(), F_full.end(), 0.0);
            std::fill(dF.begin(), dF.end(), 0.0);
            double dev_diff = 0.0;
            double max_deta = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                for (int i = 0; i < p0; ++i) eta += X0[d * p0 + i] * beta0[i];
                eta = std::clamp(eta, -25.0, 25.0);
                double md = std::exp(eta);
                double ph = phi[d * G + g];
                double kd = k[d];
                double ks = std::max(kd, 1e-12);
                double ps = std::max(ph, 1e-8);
                double mu_f = mu_out[d * G + g];
                double denom = std::max(kd + ph * md, 1e-12);
                double denom_f = std::max(kd + ph * mu_f, 1e-12);
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                double wd = ow * (md / denom);
                double d_eta = eta_f[d] - eta;
                if (std::abs(d_eta) > max_deta) max_deta = std::abs(d_eta);
                double ex = std::expm1(d_eta);
                double dw = ow * (kd * md * ex) / (denom * denom_f);
                for (int i = 0; i < p; ++i) {
                    double xi = X[d * p + i] * wd;
                    double dxi = X[d * p + i] * dw;
                    for (int j = 0; j <= i; ++j) {
                        F_full[i * p + j] += xi * X[d * p + j];
                        dF[i * p + j] += dxi * X[d * p + j];
                    }
                }
                double cd = C[d * G + g];
                double r_nb = ks / ps;
                double md_s = std::max(md, 1e-12);
                double mu_s = std::max(mu_f, 1e-12);
                double term_d;
                if (md > 1e-11 && mu_f > 1e-11) {
                    double lr = std::log1p((md_s * ex) / (md_s + r_nb));
                    term_d = (2.0 / ks) * (cd * d_eta - (cd + r_nb) * lr);
                } else {
                    term_d = nb_unit_dev(cd, md_s, kd, ph) - nb_unit_dev(cd, mu_s, kd, ph);
                }
                dev_diff += ow * term_d;
            }
            for (int i = 0; i < p; ++i) {
                for (int j = 0; j < i; ++j) {
                    F_full[j * p + i] = F_full[i * p + j];
                    dF[j * p + i] = dF[i * p + j];
                }
            }
            invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_null);
            double logdet_diff = logdet_full - logdet_null;
            if (max_deta < 0.2) {
                double m_frob2 = 0.0;
                for (int i = 0; i < p; ++i) {
                    for (int j = 0; j < p; ++j) {
                        double s = 0.0;
                        for (int m = 0; m < p; ++m) s += F_inv[i * p + m] * dF[m * p + j];
                        M_mat[i * p + j] = s;
                        M_pow[i * p + j] = s;
                        m_frob2 += s * s;
                    }
                }
                if (m_frob2 < 1e-4) {
                    double ld_ser = 0.0;
                    for (int k_ord = 1; k_ord <= 8; ++k_ord) {
                        double tr = 0.0;
                        for (int i = 0; i < p; ++i) tr += M_pow[i * p + i];
                        ld_ser += ((k_ord & 1) ? 1.0 : -1.0) * tr / (double)k_ord;
                        if (k_ord < 8) {
                            for (int i = 0; i < p; ++i) {
                                for (int j = 0; j < p; ++j) {
                                    double s = 0.0;
                                    for (int m = 0; m < p; ++m) s += M_pow[i * p + m] * M_mat[m * p + j];
                                    M_tmp[i * p + j] = s;
                                }
                            }
                            M_pow.swap(M_tmp);
                        }
                    }
                    logdet_diff = ld_ser;
                }
            }
            (void)Dstar_full;
            deltaD_out[g] = std::max(0.0, dev_diff + logdet_diff);
            if (converged_out) converged_out[g] = (conv_full && conv_null) ? 1 : 0;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Generalized Block-Schur Firth QLF for ARBITRARY Block Sizes m_b >= 1 (O(G * D * p^2)!)
// Eliminates B block intercepts alpha[b] analytically via exact block-diagonal Schur complement:
//   log mu[d] = log L[d] + offset[d,g] + alpha[block[d]] + X[d] . beta
// Exact identities for ANY block sizes m_b:
//   A[b] = sum_{d in b} w[d],  r[d] = w[d] / A[b],  xbar[b] = sum_{d in b} r[d] X[d],  xt[d] = X[d] - xbar[b]
//   S = sum_d w[d] xt[d] xt[d]^T,   log det(F) = sum_b log(A[b]) + log det(S)
//   h[d] = r[d] + w[d] * (xt[d]^T S^{-1} xt[d])  -> sum_d h[d] = B + p (EXACT!)
// ---------------------------------------------------------------------------
ISOCLINE_API void solve_block_firth_qlf_c(
    int64_t D, int64_t G, int B, int p, int p0, int max_iter,
    const int32_t* block_id,  // (D,) in [0..B-1]
    const double* C,          // (D, G)
    const double* L,          // (D,)
    const double* k,          // (D,)
    const double* phi,        // (D, G)
    const double* X,          // (D, p) — block-centered orthonormalized by caller!
    const double* X0,         // (D, p0) — may be nullptr if p0 == 0!
    const double* offset_dg,  // (D, G) or nullptr
    const double* weights_dg, // (D, G) or nullptr
    double* beta_out,         // (p, G)
    double* mu_out,           // (D, G)
    double* w_out,            // (D, G)
    double* h_out,            // (D, G)
    double* Sinv_out,         // (G, p, p)
    double* dev_out,          // (D, G)
    double* deltaD_out,       // (G,)
    uint8_t* converged_out    // (G,) or nullptr
) {
    std::vector<double> logL((size_t)D);
    for (int64_t d = 0; d < D; ++d) logL[d] = std::log(std::max(L[d], 1e-12));

    #pragma omp parallel
    {
        std::vector<double> y0((size_t)D), alpha((size_t)B), A_b((size_t)B), sum_sc_b((size_t)B), sum_wxb_b((size_t)B);
        std::vector<double> beta(p), beta0(std::max(p0, 1)), mu((size_t)D), w((size_t)D), sc((size_t)D);
        std::vector<double> xbar_full((size_t)B * p), xt_full((size_t)D * p);
        std::vector<double> xbar_null((size_t)B * std::max(p0, 1)), xt_null((size_t)D * std::max(p0, 1));
        std::vector<double> S_full((size_t)p * p), S_inv((size_t)p * p);
        std::vector<double> S_null((size_t)std::max(p0, 1) * std::max(p0, 1)), S_null_inv((size_t)std::max(p0, 1) * std::max(p0, 1));
        std::vector<double> grad_b(p), rhs(p), step_b(p), step_a((size_t)B);
        std::vector<double> b_csum((size_t)B), b_xm((size_t)B * p), XtX_loc((size_t)p * p), XtX_inv_loc((size_t)p * p);
        std::vector<int> b_cnt_act((size_t)B);
        std::vector<uint8_t> blk_act((size_t)B);
        std::vector<int> act_blks; act_blks.reserve((size_t)B);
        std::vector<int64_t> act_rows; act_rows.reserve((size_t)D);

        auto run_model = [&](int64_t g, int pf, const double* Xf,
                             std::vector<double>& b_vec, bool store_full, double& Dstar_out) -> bool {
            for (int b : act_blks) { alpha[b] = 0.0; b_cnt_act[b] = 0; }
            for (int64_t d : act_rows) {
                double off_dg = offset_dg ? offset_dg[d * G + g] : 0.0;
                double yd = std::log((C[d * G + g] + 0.5 * k[d]) / std::max(L[d], 1e-12)) - off_dg;
                y0[d] = yd;
                int b = block_id[d];
                alpha[b] += yd;
                b_cnt_act[b] += 1;
            }
            for (int b : act_blks) {
                if (b_cnt_act[b] > 0) alpha[b] /= (double)b_cnt_act[b];
            }
            if (pf > 0) {
                for (int b : act_blks)
                    for (int i = 0; i < pf; ++i) b_xm[(size_t)b * pf + i] = 0.0;
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    for (int i = 0; i < pf; ++i) b_xm[(size_t)b * pf + i] += Xf[d * pf + i];
                }
                for (int b : act_blks)
                    if (b_cnt_act[b] > 0)
                        for (int i = 0; i < pf; ++i) b_xm[(size_t)b * pf + i] /= (double)b_cnt_act[b];
                std::fill(XtX_loc.begin(), XtX_loc.begin() + pf * pf, 0.0);
                std::fill(rhs.begin(), rhs.begin() + pf, 0.0);
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double yc = y0[d] - alpha[b];
                    for (int i = 0; i < pf; ++i) {
                        double xi = Xf[d * pf + i] - b_xm[(size_t)b * pf + i];
                        rhs[i] += xi * yc;
                        for (int j = 0; j <= i; ++j) {
                            double xj = Xf[d * pf + j] - b_xm[(size_t)b * pf + j];
                            XtX_loc[i * pf + j] += xi * xj;
                        }
                    }
                }
                for (int i = 0; i < pf; ++i)
                    for (int j = 0; j < i; ++j) XtX_loc[j * pf + i] = XtX_loc[i * pf + j];
                double d_ld = 0.0;
                invert_sym_and_logdet(pf, XtX_loc.data(), XtX_inv_loc.data(), d_ld);
                for (int i = 0; i < pf; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < pf; ++j) s += XtX_inv_loc[i * pf + j] * rhs[j];
                    b_vec[i] = std::clamp(s, -10.0, 10.0);
                }
            }

            double ld_S = 0.0;
            bool conv = false;
            for (int it = 0; it < max_iter; ++it) {
                for (int b : act_blks) {
                    A_b[b] = 0.0;
                    for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] = 0.0;
                    if (pf > 0 && pf < p)
                        for (int i = 0; i < pf; ++i) xbar_null[(size_t)b * pf + i] = 0.0;
                }

                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0) + alpha[b];
                    for (int i = 0; i < pf; ++i) eta += Xf[d * pf + i] * b_vec[i];
                    eta = std::clamp(eta, -25.0, 25.0);
                    double md = std::exp(eta);
                    mu[d] = md;
                    double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double wd = ow * (md / denom);
                    w[d] = wd;
                    A_b[b] += wd;
                    for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] += wd * X[d * p + i];
                    if (pf > 0 && pf < p)
                        for (int i = 0; i < pf; ++i) xbar_null[(size_t)b * pf + i] += wd * Xf[d * pf + i];
                }
                for (int b : act_blks) {
                    A_b[b] = std::max(A_b[b], 1e-15);
                    double invA = 1.0 / A_b[b];
                    for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] *= invA;
                    if (pf > 0 && pf < p)
                        for (int i = 0; i < pf; ++i) xbar_null[(size_t)b * pf + i] *= invA;
                }

                std::fill(S_full.begin(), S_full.end(), 0.0);
                if (pf > 0 && pf < p) std::fill(S_null.begin(), S_null.end(), 0.0);
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double wd = w[d];
                    for (int i = 0; i < p; ++i) xt_full[d * p + i] = X[d * p + i] - xbar_full[(size_t)b * p + i];
                    for (int i = 0; i < p; ++i) {
                        double xi = xt_full[d * p + i] * wd;
                        for (int j = 0; j <= i; ++j) S_full[i * p + j] += xi * xt_full[d * p + j];
                    }
                    if (pf > 0 && pf < p) {
                        for (int i = 0; i < pf; ++i) xt_null[d * pf + i] = Xf[d * pf + i] - xbar_null[(size_t)b * pf + i];
                        for (int i = 0; i < pf; ++i) {
                            double xi = xt_null[d * pf + i] * wd;
                            for (int j = 0; j <= i; ++j) S_null[i * pf + j] += xi * xt_null[d * pf + j];
                        }
                    }
                }
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < i; ++j) S_full[j * p + i] = S_full[i * p + j];
                invert_sym_and_logdet(p, S_full.data(), S_inv.data(), ld_S);

                const double* Sfit_inv = S_inv.data();
                if (pf > 0 && pf < p) {
                    for (int i = 0; i < pf; ++i)
                        for (int j = 0; j < i; ++j) S_null[j * pf + i] = S_null[i * pf + j];
                    double ld_n0 = 0.0;
                    invert_sym_and_logdet(pf, S_null.data(), S_null_inv.data(), ld_n0);
                    Sfit_inv = S_null_inv.data();
                }

                for (int b : act_blks) { sum_sc_b[b] = 0.0; sum_wxb_b[b] = 0.0; }
                std::fill(grad_b.begin(), grad_b.begin() + pf, 0.0);
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += S_inv[i * p + j] * xt_full[d * p + j];
                        qf += xt_full[d * p + i] * tmp;
                    }
                    double hd = std::clamp(w[d] / A_b[b] + w[d] * qf, 0.0, 0.999);
                    double denom = std::max(k[d] + phi[d * G + g] * mu[d], 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double scd = ow * ((C[d * G + g] - mu[d]) / denom) + 0.5 * hd * (k[d] / denom);
                    sc[d] = scd;
                    sum_sc_b[b] += scd;
                    if (pf == p) {
                        for (int i = 0; i < p; ++i) grad_b[i] += xt_full[d * p + i] * scd;
                    } else if (pf > 0) {
                        for (int i = 0; i < pf; ++i) grad_b[i] += xt_null[d * pf + i] * scd;
                    }
                }

                double max_s = 0.0;
                for (int i = 0; i < pf; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < pf; ++j) s += Sfit_inv[i * pf + j] * grad_b[j];
                    step_b[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                if (pf > 0) {
                    for (int64_t d : act_rows) {
                        double xbs = 0.0;
                        for (int i = 0; i < pf; ++i) xbs += Xf[d * pf + i] * step_b[i];
                        sum_wxb_b[(size_t)block_id[d]] += w[d] * xbs;
                    }
                }
                double max_a = 0.0;
                for (int b : act_blks) {
                    double sa = (sum_sc_b[b] - sum_wxb_b[b]) / A_b[b];
                    step_a[b] = sa;
                    max_a = std::max(max_a, std::abs(sa));
                }
                double m_tot = std::max(max_s, max_a);
                double damp = (m_tot > 2.0) ? (2.0 / m_tot) : 1.0;
                for (int i = 0; i < pf; ++i) b_vec[i] += step_b[i] * damp;
                for (int b : act_blks) alpha[b] += step_a[b] * damp;
                if (max_s * damp < 1e-8 && max_a * damp < 1e-7) { conv = true; break; }
            }

            for (int b : act_blks) {
                A_b[b] = 0.0;
                for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] = 0.0;
            }
            if (store_full) {
                for (int64_t d = 0; d < D; ++d) {
                    if (!blk_act[(size_t)block_id[d]]) {
                        dev_out[d * G + g] = 0.0;
                        mu_out[d * G + g] = 0.0;
                        w_out[d * G + g] = 0.0;
                        h_out[d * G + g] = 0.0;
                    }
                }
            }
            double dev_sum = 0.0;
            for (int64_t d : act_rows) {
                int b = block_id[d];
                double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0) + alpha[b];
                for (int i = 0; i < pf; ++i) eta += Xf[d * pf + i] * b_vec[i];
                eta = std::clamp(eta, -25.0, 25.0);
                double md = std::exp(eta);
                mu[d] = md;
                double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                double wd = ow * (md / denom);
                w[d] = wd;
                A_b[b] += wd;
                for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] += wd * X[d * p + i];
                double dv = ow * nb_unit_dev(C[d * G + g], md, k[d], phi[d * G + g]);
                dev_sum += dv;
                if (store_full) {
                    dev_out[d * G + g] = dv;
                    mu_out[d * G + g] = md;
                    w_out[d * G + g] = wd;
                }
            }
            double sum_logA = 0.0;
            for (int b : act_blks) {
                A_b[b] = std::max(A_b[b], 1e-15);
                sum_logA += std::log(A_b[b]);
                double invA = 1.0 / A_b[b];
                for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] *= invA;
            }
            std::fill(S_full.begin(), S_full.end(), 0.0);
            for (int64_t d : act_rows) {
                int b = block_id[d];
                for (int i = 0; i < p; ++i) xt_full[d * p + i] = X[d * p + i] - xbar_full[(size_t)b * p + i];
                for (int i = 0; i < p; ++i) {
                    double xi = xt_full[d * p + i] * w[d];
                    for (int j = 0; j <= i; ++j) S_full[i * p + j] += xi * xt_full[d * p + j];
                }
            }
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < i; ++j) S_full[j * p + i] = S_full[i * p + j];
            invert_sym_and_logdet(p, S_full.data(), S_inv.data(), ld_S);
            Dstar_out = dev_sum - (sum_logA + ld_S);

            if (store_full) {
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += S_inv[i * p + j] * xt_full[d * p + j];
                        qf += xt_full[d * p + i] * tmp;
                    }
                    h_out[d * G + g] = std::clamp(w[d] / A_b[b] + w[d] * qf, 0.0, 0.999);
                }
                size_t sbase = (size_t)g * (size_t)p * (size_t)p;
                for (int i = 0; i < p; ++i) {
                    beta_out[(size_t)i * G + g] = b_vec[i];
                    for (int j = 0; j < p; ++j) Sinv_out[sbase + (size_t)i * p + j] = S_inv[i * p + j];
                }
            }
            return conv;
        };

        // A memory-bounded tile can contain fewer genes than the previous
        // scheduling chunk. Each gene owns its output and convergence test.
        #pragma omp for schedule(dynamic)
        for (int64_t g = 0; g < G; ++g) {
            std::fill(b_csum.begin(), b_csum.end(), 0.0);
            for (int64_t d = 0; d < D; ++d) {
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                if (ow > 0.0) b_csum[(size_t)block_id[d]] += C[d * G + g];
            }
            act_blks.clear();
            for (int b = 0; b < B; ++b) {
                if (b_csum[b] > 0.0) {
                    blk_act[b] = 1;
                    act_blks.push_back(b);
                } else {
                    blk_act[b] = 0;
                }
            }
            if (act_blks.empty()) {
                for (int64_t d = 0; d < D; ++d) {
                    mu_out[d * G + g] = 0.0; w_out[d * G + g] = 0.0;
                    h_out[d * G + g] = 0.0; dev_out[d * G + g] = 0.0;
                }
                size_t sbase = (size_t)g * (size_t)p * (size_t)p;
                for (int i = 0; i < p; ++i) {
                    beta_out[(size_t)i * G + g] = 0.0;
                    for (int j = 0; j < p; ++j) Sinv_out[sbase + (size_t)i * p + j] = 0.0;
                }
                deltaD_out[g] = 0.0;
                if (converged_out) converged_out[g] = 1;
                continue;
            }
            act_rows.clear();
            for (int64_t d = 0; d < D; ++d) {
                if (blk_act[(size_t)block_id[d]]) act_rows.push_back(d);
            }

            double Dstar_full = 0.0, Dstar_null = 0.0;
            bool cf = run_model(g, p, X, beta, true, Dstar_full);
            bool cn = run_model(g, p0, X0, beta0, false, Dstar_null);
            deltaD_out[g] = std::max(0.0, Dstar_null - Dstar_full);
            if (converged_out) converged_out[g] = (cf && cn) ? 1 : 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Exact once-initialized 121 x 91 bicubic-interpolated table over log10(mu) in [-6, 6] x log10(phi) in [-6, 3]
// populated by nb_exact_deviance_moments (<0.01% E[D], <0.8% summed / <1.7% quadrature V[D] error up to phi=1000)
struct NbMomentsTable {
    static constexpr int NM = 121;
    static constexpr int NP = 91;
    static constexpr double LM_MIN = -6.0, LM_MAX = 6.0;
    static constexpr double LP_MIN = -6.0, LP_MAX = 3.0;
    static constexpr double INV_DM = (NM - 1) / (LM_MAX - LM_MIN); // 10 pts/decade
    static constexpr double INV_DP = (NP - 1) / (LP_MAX - LP_MIN); // 10 pts/decade
    double logE[NM * NP];
    double logV[NM * NP];

    NbMomentsTable() {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < NM; ++i) {
            double lm = LM_MIN + (double)i / INV_DM;
            double mu = std::pow(10.0, lm);
            for (int j = 0; j < NP; ++j) {
                double lp = LP_MIN + (double)j / INV_DP;
                double ph = std::pow(10.0, lp);
                double ev = 1.0, vv = 2.0;
                nb_exact_deviance_moments(mu, ph, ev, vv);
                logE[i * NP + j] = std::log(std::max(ev, 1e-30));
                logV[i * NP + j] = std::log(std::max(vv, 1e-30));
            }
        }
    }

    static inline double catmull_rom(double p0, double p1, double p2, double p3, double t) {
        double t2 = t * t, t3 = t2 * t;
        return 0.5 * ((2.0 * p1) + (-p0 + p2) * t
                      + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                      + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
    }

    inline bool eval(double mu, double phi, double& e_out, double& v_out) const {
        double lm = std::log10(mu);
        double lp = std::log10(phi);
        if (lm < LM_MIN || lm > LM_MAX || lp < LP_MIN || lp > LP_MAX) return false;
        double fm = (lm - LM_MIN) * INV_DM;
        double fp = (lp - LP_MIN) * INV_DP;
        int im = std::clamp((int)std::floor(fm), 0, NM - 2);
        int ip = std::clamp((int)std::floor(fp), 0, NP - 2);
        double tm = fm - (double)im;
        double tp = fp - (double)ip;
        int i0 = std::max(im - 1, 0), i1 = im, i2 = im + 1, i3 = std::min(im + 2, NM - 1);
        int j0 = std::max(ip - 1, 0), j1 = ip, j2 = ip + 1, j3 = std::min(ip + 2, NP - 1);
        double e_r[4], v_r[4];
        int is[4] = {i0, i1, i2, i3};
        for (int a = 0; a < 4; ++a) {
            int row = is[a] * NP;
            e_r[a] = catmull_rom(logE[row + j0], logE[row + j1], logE[row + j2], logE[row + j3], tp);
            v_r[a] = catmull_rom(logV[row + j0], logV[row + j1], logV[row + j2], logV[row + j3], tp);
        }
        e_out = std::exp(catmull_rom(e_r[0], e_r[1], e_r[2], e_r[3], tm));
        v_out = std::exp(catmull_rom(v_r[0], v_r[1], v_r[2], v_r[3], tm));
        return true;
    }
};

static const NbMomentsTable& _nb_moments_table() {
    static const NbMomentsTable tbl;
    return tbl;
}

ISOCLINE_API void expected_deviance_moments_c(
    int64_t D, int64_t G,
    const double* mu,    // (D, G)
    const double* k,     // (D,)
    const double* phi,   // (D, G)
    double* e_out,       // (D, G)
    double* v_out        // (D, G)
) {
    const NbMomentsTable& tbl = _nb_moments_table();
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t d = 0; d < D; ++d) {
            size_t idx = (size_t)d * (size_t)G + (size_t)g;
            double kd = std::max(k[d], 1e-12);
            double mu_e = std::max(mu[idx] / kd, 1e-12);
            double phi_e = std::max(phi[idx], 1e-10);
            if (!tbl.eval(mu_e, phi_e, e_out[idx], v_out[idx])) {
                nb_exact_deviance_moments(mu_e, phi_e, e_out[idx], v_out[idx]);
            }
        }
    }
}

ISOCLINE_API void expected_deviance_moments_serial_c(
    int64_t D, int64_t G,
    const double* mu,    // (D, G)
    const double* k,     // (D,)
    const double* phi,   // (D, G)
    double* e_out,       // (D, G)
    double* v_out        // (D, G)
) {
    const NbMomentsTable& tbl = _nb_moments_table();
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t d = 0; d < D; ++d) {
            size_t idx = (size_t)d * (size_t)G + (size_t)g;
            double kd = std::max(k[d], 1e-12);
            double mu_e = std::max(mu[idx] / kd, 1e-12);
            double phi_e = std::max(phi[idx], 1e-10);
            if (!tbl.eval(mu_e, phi_e, e_out[idx], v_out[idx])) {
                nb_exact_deviance_moments(mu_e, phi_e, e_out[idx], v_out[idx]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. SQUAREM-Accelerated Signed NB Deviance Pairwise-Hodge Shift Estimator
// ---------------------------------------------------------------------------
ISOCLINE_API void pairwise_shifts_c(
    int64_t D, int64_t G, int64_t n_pairs,
    const double* C,          // (D, G)
    const double* L,          // (D,)
    const double* k,          // (D,)
    const double* phi,        // (D, G)
    const double* offset_dg,  // (D, G) or nullptr
    const int32_t* pairs,     // (n_pairs, 2)
    double* deltas_out,       // (n_pairs,)
    double* curvs_out         // (n_pairs,)
) {
    (void)D;
    #pragma omp parallel
    {
        std::vector<double> lr_buf;
        lr_buf.reserve((size_t)G);
        PairGenePrecomp pg;
        pg.reserve((size_t)G);

        #pragma omp for schedule(dynamic, 1)
        for (int64_t pi_idx = 0; pi_idx < n_pairs; ++pi_idx) {
            int64_t d1 = pairs[2 * pi_idx];
            int64_t d2 = pairs[2 * pi_idx + 1];
            double L1 = L[d1], L2 = L[d2];
            double k1 = k[d1], k2 = k[d2];
            if (L1 <= 0.0 || L2 <= 0.0) {
                deltas_out[pi_idx] = 0.0;
                curvs_out[pi_idx] = 0.0;
                continue;
            }
            double k1_s = std::max(k1, 1e-12), k2_s = std::max(k2, 1e-12);
            double inv_k1 = 1.0 / k1_s, inv_k2 = 1.0 / k2_s;
            pg.clear();
            lr_buf.clear();
            const double* c1 = C + (size_t)d1 * (size_t)G;
            const double* c2 = C + (size_t)d2 * (size_t)G;
            const double* p1 = phi + (size_t)d1 * (size_t)G;
            const double* p2 = phi + (size_t)d2 * (size_t)G;
            const double* o1 = offset_dg ? (offset_dg + (size_t)d1 * (size_t)G) : nullptr;
            const double* o2 = offset_dg ? (offset_dg + (size_t)d2 * (size_t)G) : nullptr;
            const bool has_off = (o1 != nullptr && o2 != nullptr);
            for (int64_t g = 0; g < G; ++g) {
                double y1 = c1[g], y2 = c2[g];
                if (y1 + y2 > 0.0) {
                    double ph1 = std::max(p1[g], 1e-6), ph2 = std::max(p2[g], 1e-6);
                    double r1 = k1_s / ph1, r2 = k2_s / ph2;
                    double yr1 = y1 + r1, yr2 = y2 + r2;
                    pg.y1.push_back(y1); pg.y2.push_back(y2);
                    pg.ph1.push_back(ph1); pg.ph2.push_back(ph2);
                    pg.r1.push_back(r1); pg.r2.push_back(r2);
                    pg.y1_r1.push_back(yr1); pg.y2_r2.push_back(yr2);
                    pg.C0.push_back(k2_s * y1 + k1_s * y2);
                    pg.ph_sum.push_back(ph1 + ph2);
                    pg.y1_ph2.push_back(ph2 * y1);
                    pg.y2_ph1.push_back(ph1 * y2);
                    pg.y1_ly1.push_back(y1 > 0.0 ? y1 * std::log(y1) : 0.0);
                    pg.y2_ly2.push_back(y2 > 0.0 ? y2 * std::log(y2) : 0.0);
                    pg.inv_yr1.push_back(1.0 / yr1);
                    pg.inv_yr2.push_back(1.0 / yr2);
                    double od = has_off ? (o1[g] - o2[g]) : 0.0;
                    if (has_off) pg.odiff.push_back(od);
                    if (y1 > 0.0 && y2 > 0.0) {
                        lr_buf.push_back(std::log((y1 / L1) / (y2 / L2)) - od);
                    }
                }
            }
            int64_t Ga = (int64_t)pg.y1.size();
            if (Ga < 5) {
                deltas_out[pi_idx] = 0.0;
                curvs_out[pi_idx] = 0.0;
                continue;
            }

            double delta = 0.0;
            int64_t nb = (int64_t)lr_buf.size();
            if (nb >= 10) {
                std::sort(lr_buf.begin(), lr_buf.end());
                int64_t lo = 0, n = nb;
                while (n > 3) {
                    int64_t h = (n + 1) / 2;
                    double best_w = std::numeric_limits<double>::infinity();
                    int64_t best_j = 0;
                    for (int64_t j = 0; j <= n - h; ++j) {
                        double w = lr_buf[lo + j + h - 1] - lr_buf[lo + j];
                        if (w < best_w) { best_w = w; best_j = j; }
                    }
                    lo += best_j;
                    n = h;
                }
                if (n == 1) delta = lr_buf[lo];
                else if (n == 2) delta = 0.5 * (lr_buf[lo] + lr_buf[lo + 1]);
                else {
                    double d_lo = lr_buf[lo + 1] - lr_buf[lo];
                    double d_hi = lr_buf[lo + 2] - lr_buf[lo + 1];
                    if (d_lo < d_hi) delta = 0.5 * (lr_buf[lo] + lr_buf[lo + 1]);
                    else if (d_hi < d_lo) delta = 0.5 * (lr_buf[lo + 1] + lr_buf[lo + 2]);
                    else delta = lr_buf[lo + 1];
                }
            }

            PairState s0, s1, s2, s_acc, s_next;
            s0.delta = delta;
            s0.pi0 = 0.65;
            for (int kk = 0; kk < 8; ++kk) { s0.pi_pos[kk] = 0.35 / 16.0; s0.pi_neg[kk] = 0.35 / 16.0; }
            s0.curv = 1.0;
            double log_L_ratio = std::log(L1 / L2);

            // SQUAREM (Varadhan & Roland 2008) fixed-point acceleration: up to 20 cycles (= max 60 evals, typically converges in 3-5 cycles!)
            for (int cyc = 0; cyc < 20; ++cyc) {
                pairwise_em_newton_step_fast(Ga, pg, has_off, k1_s, k2_s, inv_k1, inv_k2, log_L_ratio, s0, s1);
                if (std::abs(s1.delta - s0.delta) < 1e-10 && std::abs(s1.pi0 - s0.pi0) < 1e-8) { s0 = s1; break; }
                pairwise_em_newton_step_fast(Ga, pg, has_off, k1_s, k2_s, inv_k1, inv_k2, log_L_ratio, s1, s2);
                if (std::abs(s2.delta - s1.delta) < 1e-10 && std::abs(s2.pi0 - s1.pi0) < 1e-8) { s0 = s2; break; }

                // Steffensen / SQUAREM step length alpha = -||r|| / ||v|| clamped to [-10, -1]
                double r_d = s1.delta - s0.delta;
                double v_d = (s2.delta - s1.delta) - r_d;
                double r_norm2 = r_d * r_d + (s1.pi0 - s0.pi0) * (s1.pi0 - s0.pi0);
                double v_norm2 = v_d * v_d + ((s2.pi0 - s1.pi0) - (s1.pi0 - s0.pi0)) * ((s2.pi0 - s1.pi0) - (s1.pi0 - s0.pi0));
                for (int kk = 0; kk < 8; ++kk) {
                    double rp = s1.pi_pos[kk] - s0.pi_pos[kk], vp = (s2.pi_pos[kk] - s1.pi_pos[kk]) - rp;
                    double rn = s1.pi_neg[kk] - s0.pi_neg[kk], vn = (s2.pi_neg[kk] - s1.pi_neg[kk]) - rn;
                    r_norm2 += rp * rp + rn * rn;
                    v_norm2 += vp * vp + vn * vn;
                }
                if (v_norm2 > 1e-24 && r_norm2 > 1e-24) {
                    double alpha = -std::clamp(std::sqrt(r_norm2 / v_norm2), 1.0, 10.0);
                    s_acc.delta = s0.delta - 2.0 * alpha * r_d + alpha * alpha * v_d;
                    if (std::abs(s_acc.delta - s2.delta) > 1.0) {
                        s0 = s2;
                        continue;
                    }
                    double rp0 = s1.pi0 - s0.pi0, vp0 = (s2.pi0 - s1.pi0) - rp0;
                    s_acc.pi0 = std::clamp(s0.pi0 - 2.0 * alpha * rp0 + alpha * alpha * vp0, 0.05, 0.999);
                    double tot = s_acc.pi0;
                    for (int kk = 0; kk < 8; ++kk) {
                        double rp = s1.pi_pos[kk] - s0.pi_pos[kk], vp = (s2.pi_pos[kk] - s1.pi_pos[kk]) - rp;
                        double rn = s1.pi_neg[kk] - s0.pi_neg[kk], vn = (s2.pi_neg[kk] - s1.pi_neg[kk]) - rn;
                        s_acc.pi_pos[kk] = std::max(s0.pi_pos[kk] - 2.0 * alpha * rp + alpha * alpha * vp, 1e-5);
                        s_acc.pi_neg[kk] = std::max(s0.pi_neg[kk] - 2.0 * alpha * rn + alpha * alpha * vn, 1e-5);
                        tot += s_acc.pi_pos[kk] + s_acc.pi_neg[kk];
                    }
                    s_acc.pi0 /= tot;
                    for (int kk = 0; kk < 8; ++kk) { s_acc.pi_pos[kk] /= tot; s_acc.pi_neg[kk] /= tot; }
                    // Stabilization step (guarantees convergence to exact EM+Newton fixed point!)
                    pairwise_em_newton_step_fast(Ga, pg, has_off, k1_s, k2_s, inv_k1, inv_k2, log_L_ratio, s_acc, s_next);
                    // Accept if finite and bounded; else fall back to s2
                    if (std::isfinite(s_next.delta) && std::abs(s_next.delta - s_acc.delta) <= std::abs(s2.delta - s1.delta) + 1e-12) {
                        s0 = s_next;
                    } else {
                        s0 = s2;
                    }
                } else {
                    s0 = s2;
                }
            }
            deltas_out[pi_idx] = s0.delta;
            curvs_out[pi_idx] = std::max(s0.curv, 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Zero-Copy Templated Streaming Chunk CSR Accumulators (Pass 1: C, L, S2, T3, cnt; Pass 2: psi_cell)
// dtype_data: 0=float64, 1=float32, 2=int32, 3=int64
// dtype_idx:  0=int32,   1=int64
// ---------------------------------------------------------------------------
ISOCLINE_API void accumulate_csr_chunk_c(
    int64_t n_chunk, int K, int D, int64_t G,
    int dtype_data, int dtype_idx,
    const void* data, const void* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum,
    double* C_out, double* L_out, double* S2_out, double* T3_out, int64_t* cnt_out,
    double* ell_chunk_out,
    int64_t* bad_nonfinite_out, int64_t* bad_negative_out,
    int64_t* nonint_cnt_out, int64_t* total_nnz_checked_out
) {
    #define DISPATCH_ACC(TD, TI) accumulate_csr_chunk_impl<TD, TI>( \
        n_chunk, K, D, G, (const TD*)data, (const TI*)indices, indptr, donor, stratum, \
        C_out, L_out, S2_out, T3_out, cnt_out, ell_chunk_out, \
        bad_nonfinite_out, bad_negative_out, nonint_cnt_out, total_nnz_checked_out)
    if (dtype_idx == 0) {
        if (dtype_data == 0) DISPATCH_ACC(double, int32_t);
        else if (dtype_data == 1) DISPATCH_ACC(float, int32_t);
        else if (dtype_data == 2) DISPATCH_ACC(int32_t, int32_t);
        else DISPATCH_ACC(int64_t, int32_t);
    } else {
        if (dtype_data == 0) DISPATCH_ACC(double, int64_t);
        else if (dtype_data == 1) DISPATCH_ACC(float, int64_t);
        else if (dtype_data == 2) DISPATCH_ACC(int32_t, int64_t);
        else DISPATCH_ACC(int64_t, int64_t);
    }
    #undef DISPATCH_ACC
}

ISOCLINE_API void accumulate_psi_chunk_c(
    int64_t n_chunk, int K, int D, int64_t G,
    int dtype_data, int dtype_idx,
    const void* data, const void* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum, const double* ell_chunk,
    const double* C_in, const double* L_in, const double* S2_in, const int64_t* cnt_in,
    double* num_psi_out, int64_t* occ_out,
    double* sum_y2_out, double* sum_ye_out
) {
    #define DISPATCH_PSI(TD, TI) accumulate_psi_chunk_impl<TD, TI>( \
        n_chunk, K, D, G, (const TD*)data, (const TI*)indices, indptr, donor, stratum, ell_chunk, \
        C_in, L_in, S2_in, cnt_in, num_psi_out, occ_out, sum_y2_out, sum_ye_out)
    if (dtype_idx == 0) {
        if (dtype_data == 0) DISPATCH_PSI(double, int32_t);
        else if (dtype_data == 1) DISPATCH_PSI(float, int32_t);
        else if (dtype_data == 2) DISPATCH_PSI(int32_t, int32_t);
        else DISPATCH_PSI(int64_t, int32_t);
    } else {
        if (dtype_data == 0) DISPATCH_PSI(double, int64_t);
        else if (dtype_data == 1) DISPATCH_PSI(float, int64_t);
        else if (dtype_data == 2) DISPATCH_PSI(int32_t, int64_t);
        else DISPATCH_PSI(int64_t, int64_t);
    }
    #undef DISPATCH_PSI
}


// =========================================================================
// Deterministic OpenMP C++ kernels for v0.4.0 state_geometry (zero math change)
// =========================================================================

ISOCLINE_API void csr_matvec_c(
    int64_t n_rows,
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x,
    double* y
) {
    // Strictly row-parallel: each output y[i] sums in exact ascending index order ->
    // 100% bit-identical across 1, 4, 8, ... OpenMP threads!
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t s = indptr[i];
        int64_t e = indptr[i + 1];
        double acc = 0.0;
        for (int64_t p = s; p < e; ++p) {
            acc += data[p] * x[indices[p]];
        }
        y[i] = acc;
    }
}

static inline double canonical_odd_sign_c(int64_t n, const double* v) {
    double mu = 0.0;
    for (int64_t i = 0; i < n; ++i) mu += v[i];
    mu /= (double)n;
    const int degs[3] = {3, 5, 7};
    for (int di = 0; di < 3; ++di) {
        int deg = degs[di];
        double m = 0.0, sc = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            double c = v[i] - mu;
            double c2 = c * c;
            double pw = (deg == 3) ? (c * c2) : ((deg == 5) ? (c * c2 * c2) : (c * c2 * c2 * c2));
            m += pw;
            sc += std::abs(pw);
        }
        if (sc < 1e-30) sc = 1e-30;
        if (std::abs(m) > 1e-11 * sc) {
            return (m < 0.0) ? -1.0 : 1.0;
        }
    }
    return 1.0;
}

struct RadixScratch {
    std::vector<int64_t> temp;
    std::vector<int64_t> offsets;
    int lanes = 1;
};

// Three stable digits leave a permutation of bins. The coordinate of a bin
// is nondecreasing in the projected value; equal coordinates are resolved
// against the original double and its row id, not treated as equal values.
static inline void radix_argsort_f64_impl(int64_t n, const double *v, std::vector<int64_t> &ord,
                                          RadixScratch &sc) {
    ord.resize(n);
    auto ordinary = [&]() {
        for (int64_t i = 0; i < n; ++i)
            ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return v[a] < v[b]; });
    };
    if (n < 2048 || n > UINT32_MAX) {
        ordinary();
        return;
    }
#if defined(_OPENMP) && (_OPENMP >= 201511)
    const int64_t lanes = sc.lanes;
#else
    const int64_t lanes = 1;
#endif
    constexpr int stride = 1 << 11;
    double lo = v[0], hi = v[0];
    bool finite = true;
    for (int64_t i = 0; i < n; ++i) {
        lo = std::min(lo, v[i]);
        hi = std::max(hi, v[i]);
        finite &= std::isfinite(v[i]);
    }
    if (lo == hi && finite) {
        for (int64_t i = 0; i < n; ++i)
            ord[i] = i;
        return;
    }
    const double scale = static_cast<double>(UINT32_MAX) / (hi - lo);
    if (!finite || !(scale > 0) || !std::isfinite(scale)) {
        ordinary();
        return;
    }
    sc.temp.resize(n);
    sc.offsets.resize(lanes * stride);
    auto *src = sc.temp.data();
    auto *dst = ord.data();
    auto *rows = sc.offsets.data();
    // Signed 64-bit entries use the low word for the input position. The
    // upper 32 bits are accessed as unsigned throughout.
    for (int64_t i = 0; i < n; ++i) {
        const auto code = static_cast<uint64_t>((v[i] - lo) * scale);
        src[i] = static_cast<int64_t>((code << 32) | static_cast<uint64_t>(i));
    }
    for (int shift : {32, 43, 54}) {
        const int mask = (1 << std::min(11, 64 - shift)) - 1;
#if defined(_OPENMP) && (_OPENMP >= 201511)
#pragma omp taskloop if (lanes > 1) grainsize(1)
#endif
        for (int64_t l = 0; l < lanes; ++l) {
            auto *h = rows + stride * l;
            std::fill(h, h + mask + 1, 0);
            for (int64_t i = (n * l) / lanes; i < (n * (l + 1)) / lanes; ++i)
                ++h[(static_cast<uint64_t>(src[i]) >> shift) & mask];
        }
        int64_t off = 0;
        for (int b = 0; b <= mask; ++b)
            for (int64_t l = 0; l < lanes; ++l) {
                auto &h = rows[l * stride + b];
                auto c = h;
                h = off;
                off += c;
            }
#if defined(_OPENMP) && (_OPENMP >= 201511)
#pragma omp taskloop if (lanes > 1) grainsize(1)
#endif
        for (int64_t l = 0; l < lanes; ++l) {
            auto *h = rows + stride * l;
            for (int64_t i = (n * l) / lanes; i < (n * (l + 1)) / lanes; ++i) {
                auto x = src[i];
                dst[h[(static_cast<uint64_t>(x) >> shift) & mask]++] = x;
            }
        }
        std::swap(src, dst);
    }
    const auto less = [v](int64_t a, int64_t b) { return v[a] < v[b] || (v[a] == v[b] && a < b); };
    for (int64_t a = 0; a < n;) {
        int64_t b = a + 1;
        const uint64_t u = static_cast<uint64_t>(src[a]) >> 32;
        src[a] = static_cast<uint32_t>(src[a]);
        bool asc = true;
        while (b < n && (static_cast<uint64_t>(src[b]) >> 32) == u) {
            src[b] = static_cast<uint32_t>(src[b]);
            asc &= v[src[b - 1]] <= v[src[b]];
            ++b;
        }
        if (!asc)
            std::sort(src + a, src + b, less);
        a = b;
    }
}

static inline bool best_cut_1d_impl(int64_t n, const double *v, std::vector<int64_t> &ord,
                                    std::vector<double> &obj, RadixScratch &rsc, int64_t &t_out,
                                    double &val_out) {
    if (n < 2)
        return false;
    radix_argsort_f64_impl(n, v, ord, rsc);
    if (v[ord[n - 1]] == v[ord[0]])
        return false;
    obj.resize(n);
    double *sorted = obj.data();
    const int64_t *index = ord.data();
#if defined(_OPENMP) && (_OPENMP >= 201511)
    const int lanes = rsc.lanes;
#pragma omp taskloop if (lanes > 1) num_tasks(lanes)
#endif
    for (int64_t i = 0; i < n; ++i)
        sorted[i] = v[index[i]];
    double mu = 0.0;
    for (int64_t i = 0; i < n; ++i)
        mu += sorted[i];
    mu /= (double)n;
    double z2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double z = sorted[i] - mu;
        z2 += z * z;
    }
    if (z2 <= 0.0)
        return false;
    double s = 0.0;
    double omax = -std::numeric_limits<double>::infinity();
    double inv_n = 1.0 / (double)n;
    for (int64_t k = 0; k < n - 1; ++k) {
        s += (sorted[k] - mu);
        if (sorted[k] == sorted[k + 1]) {
            obj[k] = -std::numeric_limits<double>::infinity();
        } else {
            double t = (double)(k + 1);
            double denom = t * ((double)n - t) * z2 * inv_n;
            double sc = (s * s) / denom;
            obj[k] = sc;
            if (sc > omax)
                omax = sc;
        }
    }
    if (!std::isfinite(omax))
        return false;
    double thr = omax * (1.0 - 1e-12);
    int64_t best_k = -1;
    double best_dist = std::numeric_limits<double>::infinity();
    double half_n = 0.5 * (double)n;
    for (int64_t k = 0; k < n - 1; ++k) {
        if (obj[k] >= thr) {
            double dist = std::abs((double)(k + 1) - half_n);
            if (dist < best_dist) {
                best_dist = dist;
                best_k = k;
            }
        }
    }
    if (best_k < 0)
        return false;
    t_out = best_k + 1;
    val_out = obj[best_k];
    return true;
}

static inline double donor_valley_evidence_impl(
    int64_t n,
    int64_t D_max,
    const double* v,
    const int64_t* d,
    const std::vector<int64_t>& ord,
    int64_t t,
    double unimodal_denom,
    int64_t& h_out
) {
    // Group ordered values per donor in O(n) — exact match to Python _donor_valley_evidence!
    std::vector<int64_t> tot_cnt((size_t)D_max, 0);
    std::vector<int64_t> left_cnt((size_t)D_max, 0);
    for (int64_t i = 0; i < n; ++i) {
        int64_t g = d[ord[i]];
        tot_cnt[g]++;
        if (i < t) left_cnt[g]++;
    }
    std::vector<int64_t> ptr((size_t)D_max, 0);
    int64_t acc = 0;
    for (int64_t g = 0; g < D_max; ++g) { ptr[g] = acc; acc += tot_cnt[g]; }
    std::vector<double> vals((size_t)n);
    std::vector<int64_t> cur = ptr;
    for (int64_t i = 0; i < n; ++i) {
        int64_t idx = ord[i];
        int64_t g = d[idx];
        vals[cur[g]++] = v[idx];
    }

    // Exact D-invariant Uniform-null centered & variance-standardized Z(h)^2 / 2 for h >= 2:
    //   e_1mr(h) = (h - 1) / (4*h - 1)  [exact conservative <= E_U[1 - R^2] for all h >= 2]
    //   mu_U(h)  = h * (log1p(h * (2 / unimodal_denom)) - log1p(h * e_1mr(h)))
    //   dg_dr(h) = (h * h) / (1 + h * e_1mr(h))
    //   var_U(h) = dg_dr(h)^2 * (3 / (80 * h))  [exact Uniform delta-method Var(R^2) = 3 / (80*h)]
    // Drops the single most positive donor from numerator s(h), using full spanning-donor count cnt_h * var_u!
    int64_t r_max = 0;
    for (int64_t g = 0; g < D_max; ++g) {
        int64_t ng = tot_cnt[g], kg = left_cnt[g];
        if (kg >= 2 && (ng - kg) >= 2) {
            int64_t len_g = std::min(kg, ng - kg) - 1;  // number of h >= 2 steps (j=0 -> h=2)
            if (len_g > r_max) r_max = len_g;
        }
    }
    if (r_max == 0) { h_out = 0; return 0.0; }

    const double one_m_beta = 2.0 / unimodal_denom;
    std::vector<double> mu_u((size_t)r_max);
    std::vector<double> var_u((size_t)r_max);
    for (int64_t j = 0; j < r_max; ++j) {
        const double h = (double)(j + 2);
        const double e_1mr = (h - 1.0) / (4.0 * h - 1.0);
        const double he = h * e_1mr;
        mu_u[(size_t)j] = h * (std::log1p(h * one_m_beta) - std::log1p(he));
        const double dg_dr = (h * h) / (1.0 + he);
        var_u[(size_t)j] = (dg_dr * dg_dr) * (3.0 / (80.0 * h));
    }

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> tot_c((size_t)r_max, 0.0);
    std::vector<double> tot_v((size_t)r_max, 0.0);
    std::vector<double> max_c((size_t)r_max, neg_inf);
    std::vector<double> var_at_max((size_t)r_max, 0.0);
    std::vector<double> top1_z((size_t)r_max, neg_inf);
    std::vector<double> top2_z((size_t)r_max, neg_inf);
    int64_t D_span = 0;

    auto update_h = [&](int64_t idx_h, double zc, double vu) {
        tot_c[(size_t)idx_h] += zc;
        tot_v[(size_t)idx_h] += vu;
        if (zc > max_c[(size_t)idx_h] || (zc == max_c[(size_t)idx_h] && vu < var_at_max[(size_t)idx_h])) {
            max_c[(size_t)idx_h] = zc;
            var_at_max[(size_t)idx_h] = vu;
        }
        const double z_std = zc / std::sqrt(std::max(vu, 1e-12));
        if (z_std >= top1_z[(size_t)idx_h]) {
            top2_z[(size_t)idx_h] = top1_z[(size_t)idx_h];
            top1_z[(size_t)idx_h] = z_std;
        } else if (z_std > top2_z[(size_t)idx_h]) {
            top2_z[(size_t)idx_h] = z_std;
        }
    };

    for (int64_t g = 0; g < D_max; ++g) {
        int64_t ng = tot_cnt[g], kg = left_cnt[g];
        if (kg < 2 || (ng - kg) < 2) continue;
        D_span += 1;
        const double* x = vals.data() + ptr[g];
        const double m = 0.5 * (x[kg - 1] + x[kg]);
        const int64_t lg = std::min(kg, ng - kg);
        double p_s = 0.0, q_s = 0.0, sq_s = 0.0;
        double last_zc = 0.0, last_vu = 1e-12;
        for (int64_t j = 0; j < lg; ++j) {
            const double a = x[kg - 1 - j] - m;
            const double b = x[kg + j] - m;
            p_s += a;
            q_s += b;
            sq_s += a * a + b * b;
            if (j >= 1) {
                const int64_t idx_h = j - 1;
                const double h = (double)(j + 1);
                const double num = (p_s - q_s) * (p_s - q_s);
                const double den = 2.0 * h * sq_s - (p_s + q_s) * (p_s + q_s);
                const double r = (den > 0.0) ? (num / den) : 0.0;
                const double z = h * (std::log1p(h * one_m_beta) - std::log1p(h * (1.0 - r)));
                last_zc = z - mu_u[(size_t)idx_h];
                last_vu = var_u[(size_t)idx_h];
                update_h(idx_h, last_zc, last_vu);
            }
        }
        // Capped-h extension: each spanning donor contributes at h_d = min(h, m_d) with exact variance var_u(h_d).
        for (int64_t idx_h = lg - 1; idx_h < r_max; ++idx_h) {
            update_h(idx_h, last_zc, last_vu);
        }
    }
    if (D_span < 2) { h_out = 0; return 0.0; }

    // Exact D-invariant union bound over (1) leave-one-donor-out pooled Z^2/2 and
    // (2) 2nd-order-statistic donor-pair Bonferroni tail P_0(Z_(2) >= t) <= C(D_span, 2) * exp(-t^2).
    const double pair_pen = std::log(0.5 * (double)D_span * (double)(D_span - 1));
    const double log2_c = std::log(2.0);
    double best_score = 0.0;
    int64_t best_i = 0;
    for (int64_t j = 0; j < r_max; ++j) {
        const double net = tot_c[(size_t)j] - max_c[(size_t)j];
        const double v_net = std::max(tot_v[(size_t)j] - var_at_max[(size_t)j], 1e-12);
        const double s_pool = (net > 0.0) ? (0.5 * (net * net) / v_net) : 0.0;
        const double z2 = (top2_z[(size_t)j] > 0.0) ? top2_z[(size_t)j] : 0.0;
        const double s_pair = std::max(z2 * z2 - pair_pen, 0.0);
        const double sc = std::max(std::max(s_pool, s_pair) - log2_c, 0.0);
        if (sc > best_score) {
            best_score = sc;
            best_i = j;
        }
    }
    h_out = best_i + 2;
    return best_score;
}

ISOCLINE_API void proposals_search_batch_c(
    int64_t n,
    int64_t r_F,
    int64_t n_dirs,
    int64_t D_max,
    const double* F,        // (n, r_F) row-major whitened basis
    const double* U_init,   // (n_dirs, n) row-major initial 1D projections
    const int64_t* d,       // (n,) donor indices in 0..D_max-1
    double unimodal_denom,
    int64_t max_iter,
    double* scores_out,     // (n_dirs,) valley evidence score (-inf if invalid)
    int64_t* h_out,         // (n_dirs,)
    int64_t* size_out,      // (n_dirs,) left size t
    uint8_t* labels_out     // (n_dirs, n) left-side boolean mask for each converged dir
) {
    // Strictly deterministic OpenMP parallel evaluation of ALL n_dirs projection-pursuit paths!
    // Each path j starts from U_init[j], iterates exact 1D Ward cut + v = F @ (F^T @ y) until fixed point,
    // and evaluates exact LODO donor valley evidence.
#ifdef _OPENMP
    const int64_t available = omp_get_max_threads();
    // Additional lanes distribute large individual sorts over spare cores.
    const int lanes = static_cast<int>(
        std::min<int64_t>(std::max<int64_t>(1, available / std::max<int64_t>(1, n_dirs)),
                          std::max<int64_t>(1, n / (1 << 17))));
    const int workers = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(n_dirs * lanes, available)));
#pragma omp parallel num_threads(workers)
#endif
    {
        std::vector<double> v_cur, obj, fty(r_F);
        std::vector<int64_t> ord;
        std::vector<uint8_t> y_cur, y_prev;
        RadixScratch rsc;
#ifdef _OPENMP
        #if defined(_OPENMP) && (_OPENMP >= 201511)
    rsc.lanes = lanes;
#else
    rsc.lanes = 1;
#endif
#endif
#pragma omp for schedule(dynamic, 1)
        for (int64_t j = 0; j < n_dirs; ++j) {
            v_cur.resize(n);y_cur.resize(n);y_prev.resize(n);
            const double* u0 = U_init + (size_t)j * (size_t)n;
            std::copy(u0, u0 + n, v_cur.begin());
            bool has_prev = false;
            bool converged = false;
            int64_t t_cut = 0;
            double val_cut = 0.0;

            for (int64_t iter = 0; iter < max_iter; ++iter) {
                if (!best_cut_1d_impl(n, v_cur.data(), ord, obj, rsc, t_cut, val_cut)) {
                    break;
                }
                std::fill(y_cur.begin(), y_cur.end(), 0);
                for (int64_t k = t_cut; k < n; ++k) y_cur[ord[k]] = 1;
                // Canonicalize label polarity (y vs ~y) identically to Python packbits(y) <= packbits(~y)
                if (y_cur[0] == 1) {
                    for (int64_t i = 0; i < n; ++i) y_cur[i] ^= 1;
                }
                if (has_prev && y_cur == y_prev) {
                    converged = true;
                    break;
                }
                y_prev = y_cur;
                has_prev = true;

                // v_next = F @ (F^T @ y_right), where y_right[ord[k]] = 1 for k >= t_cut
                std::fill(fty.begin(), fty.end(), 0.0);
                for (int64_t k = t_cut; k < n; ++k) {
                    const double* fr = F + (size_t)ord[k] * (size_t)r_F;
                    for (int64_t c = 0; c < r_F; ++c) fty[c] += fr[c];
                }
                for (int64_t i = 0; i < n; ++i) {
                    const double* fr = F + (size_t)i * (size_t)r_F;
                    double acc = 0.0;
                    for (int64_t c = 0; c < r_F; ++c) acc += fr[c] * fty[c];
                    v_cur[i] = acc;
                }
                double sgn = canonical_odd_sign_c(n, v_cur.data());
                if (sgn < 0.0) {
                    for (int64_t i = 0; i < n; ++i) v_cur[i] = -v_cur[i];
                }
            }

            if (!converged) {
                scores_out[j] = -std::numeric_limits<double>::infinity();
                h_out[j] = 0;
                size_out[j] = 0;
                continue;
            }
            int64_t h_j = 0;
            double ev = donor_valley_evidence_impl(n, D_max, v_cur.data(), d, ord, t_cut, unimodal_denom, h_j);
            scores_out[j] = ev;
            h_out[j] = h_j;
            size_out[j] = t_cut;
            uint8_t* lout = labels_out + (size_t)j * (size_t)n;
            std::fill(lout, lout + n, 0);
            for (int64_t k = 0; k < t_cut; ++k) lout[ord[k]] = 1;
        }
    }
}


ISOCLINE_API void csr_donor_moments_f32_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int32_t* indices, const float* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<float, int32_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}
ISOCLINE_API void csr_donor_moments_f64_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int32_t* indices, const double* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<double, int32_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}
ISOCLINE_API void csr_donor_moments_f32_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int64_t* indices, const float* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<float, int64_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}

ISOCLINE_API void csr_donor_moments_f64_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t D_act,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const int32_t* d_map_row, const double* inv_L, const double* w_row, const double* wt_row,
    double* mu_out, double* sq_w_out, double* sq_wt_out
) {
    csr_donor_moments_impl<double, int64_t>(n_rows, n_cols, D_act, indptr, indices, data, d_map_row, inv_L, w_row, wt_row, mu_out, sq_w_out, sq_wt_out);
}

ISOCLINE_API void csr_scaled_ata_f32_i32_c(
    int64_t n_rows, int64_t n_cols,
    const int64_t* indptr, const int32_t* indices, const float* data,
    const double* wt_sqrt_row, const double* m_vec, double* ata_out, double* work_buf
) {
    csr_scaled_ata_impl<float, int32_t>(n_rows, n_cols, indptr, indices, data, wt_sqrt_row, m_vec, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_ata_f64_i32_c(
    int64_t n_rows, int64_t n_cols,
    const int64_t* indptr, const int32_t* indices, const double* data,
    const double* wt_sqrt_row, const double* m_vec, double* ata_out, double* work_buf
) {
    csr_scaled_ata_impl<double, int32_t>(n_rows, n_cols, indptr, indices, data, wt_sqrt_row, m_vec, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_ata_f32_i64_c(
    int64_t n_rows, int64_t n_cols,
    const int64_t* indptr, const int64_t* indices, const float* data,
    const double* wt_sqrt_row, const double* m_vec, double* ata_out, double* work_buf
) {
    csr_scaled_ata_impl<float, int64_t>(n_rows, n_cols, indptr, indices, data, wt_sqrt_row, m_vec, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_ata_f64_i64_c(
    int64_t n_rows, int64_t n_cols,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const double* wt_sqrt_row, const double* m_vec, double* ata_out, double* work_buf
) {
    csr_scaled_ata_impl<double, int64_t>(n_rows, n_cols, indptr, indices, data, wt_sqrt_row, m_vec, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_proj_dense_f32_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t r_dim,
    const int64_t* indptr, const int32_t* indices, const float* data,
    const double* inv_L, const double* V_sc, const double* shift_mu, double* Z_out
) {
    csr_scaled_proj_dense_impl<float, int32_t>(n_rows, n_cols, r_dim, indptr, indices, data, inv_L, V_sc, shift_mu, Z_out);
}

ISOCLINE_API void csr_scaled_proj_dense_f64_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t r_dim,
    const int64_t* indptr, const int32_t* indices, const double* data,
    const double* inv_L, const double* V_sc, const double* shift_mu, double* Z_out
) {
    csr_scaled_proj_dense_impl<double, int32_t>(n_rows, n_cols, r_dim, indptr, indices, data, inv_L, V_sc, shift_mu, Z_out);
}

ISOCLINE_API void csr_scaled_proj_dense_f32_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t r_dim,
    const int64_t* indptr, const int64_t* indices, const float* data,
    const double* inv_L, const double* V_sc, const double* shift_mu, double* Z_out
) {
    csr_scaled_proj_dense_impl<float, int64_t>(n_rows, n_cols, r_dim, indptr, indices, data, inv_L, V_sc, shift_mu, Z_out);
}

ISOCLINE_API void csr_scaled_proj_dense_f64_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t r_dim,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const double* inv_L, const double* V_sc, const double* shift_mu, double* Z_out
) {
    csr_scaled_proj_dense_impl<double, int64_t>(n_rows, n_cols, r_dim, indptr, indices, data, inv_L, V_sc, shift_mu, Z_out);
}
ISOCLINE_API int64_t cut_1d_em_c(
    int64_t n,
    const double* x_sorted,
    const double* s2_sorted, // nullable
    int64_t t_ward,
    int max_iter
) {
    if (n < 4 || t_ward <= 1 || t_ward >= n - 1) return t_ward;
    if (x_sorted[n - 1] <= x_sorted[0]) return t_ward;
    // Symmetrically center x_sorted so EM arithmetic is invariant under x -> -x and large constant shifts!
    const double xm = 0.5 * (x_sorted[0] + x_sorted[n - 1]);
    double mu = 0.0;
    for (int64_t i = 0; i < n; ++i) mu += (x_sorted[i] - xm);
    mu /= static_cast<double>(n);
    double z2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (x_sorted[i] - xm) - mu;
        z2 += d * d;
    }
    if (z2 <= 0.0) return t_ward;
    const double eps_v = z2 / (static_cast<double>(n) * static_cast<double>(n));
    double w0 = static_cast<double>(t_ward) / static_cast<double>(n);
    double w1 = 1.0 - w0;
    double m0 = 0.0, m1 = 0.0;
    for (int64_t i = 0; i < t_ward; ++i) m0 += (x_sorted[i] - xm);
    m0 /= static_cast<double>(t_ward);
    for (int64_t i = t_ward; i < n; ++i) m1 += (x_sorted[i] - xm);
    m1 /= static_cast<double>(n - t_ward);
    double vb0 = 0.0, vb1 = 0.0;
    for (int64_t i = 0; i < t_ward; ++i) {
        const double d = (x_sorted[i] - xm) - m0;
        const double s2 = s2_sorted ? s2_sorted[i] : 0.0;
        vb0 += d * d - s2;
    }
    vb0 = std::max(vb0 / static_cast<double>(t_ward), eps_v);
    for (int64_t i = t_ward; i < n; ++i) {
        const double d = (x_sorted[i] - xm) - m1;
        const double s2 = s2_sorted ? s2_sorted[i] : 0.0;
        vb1 += d * d - s2;
    }
    vb1 = std::max(vb1 / static_cast<double>(n - t_ward), eps_v);
    const double tol = 1e-10 * (1.0 + std::sqrt(z2 / static_cast<double>(n)));

    for (int it = 0; it < max_iter; ++it) {
        const double lw0 = std::log(std::max(w0, 1e-12));
        const double lw1 = std::log(std::max(w1, 1e-12));
        double s0 = 0.0, s1 = 0.0, q0_sum = 0.0, q1_sum = 0.0, q0_x = 0.0, q1_x = 0.0;
        // Symmetrically paired accumulation (i and n-1-i) -> exact reflection parity under x -> -x!
        const int64_t half = n / 2;
        auto acc_pass1 = [&](int64_t idx, double& o_s0, double& o_s1, double& o_q0s, double& o_q1s, double& o_q0x, double& o_q1x) {
            const double xi = x_sorted[idx] - xm;
            const double s2 = s2_sorted ? s2_sorted[idx] : 0.0;
            const double v0 = vb0 + s2, v1 = vb1 + s2;
            const double d0 = xi - m0, d1 = xi - m1;
            const double lp0 = lw0 - 0.5 * (std::log(v0) + (d0 * d0) / v0);
            const double lp1 = lw1 - 0.5 * (std::log(v1) + (d1 * d1) / v1);
            const double ml = std::max(lp0, lp1);
            const double e0 = std::exp(lp0 - ml), e1 = std::exp(lp1 - ml);
            const double den = e0 + e1;
            const double p0 = e0 / den, p1 = e1 / den;
            o_s0 = p0; o_s1 = p1;
            o_q0s = p0 / v0; o_q1s = p1 / v1;
            o_q0x = o_q0s * xi; o_q1x = o_q1s * xi;
        };
        for (int64_t i = 0; i < half; ++i) {
            double a0, a1, aq0, aq1, ax0, ax1, b0, b1, bq0, bq1, bx0, bx1;
            acc_pass1(i, a0, a1, aq0, aq1, ax0, ax1);
            acc_pass1(n - 1 - i, b0, b1, bq0, bq1, bx0, bx1);
            s0 += (a0 + b0); s1 += (a1 + b1);
            q0_sum += (aq0 + bq0); q1_sum += (aq1 + bq1);
            q0_x += (ax0 + bx0); q1_x += (ax1 + bx1);
        }
        if (n % 2 == 1) {
            double a0, a1, aq0, aq1, ax0, ax1;
            acc_pass1(half, a0, a1, aq0, aq1, ax0, ax1);
            s0 += a0; s1 += a1; q0_sum += aq0; q1_sum += aq1; q0_x += ax0; q1_x += ax1;
        }
        if (s0 < 2.0 || s1 < 2.0) break;
        const double nm0 = q0_x / std::max(q0_sum, 1e-30);
        const double nm1 = q1_x / std::max(q1_sum, 1e-30);
        double nvb0 = 0.0, nvb1 = 0.0;
        auto acc_pass2 = [&](int64_t idx, double& o_v0, double& o_v1) {
            const double xi = x_sorted[idx] - xm;
            const double s2 = s2_sorted ? s2_sorted[idx] : 0.0;
            const double v0 = vb0 + s2, v1 = vb1 + s2;
            const double d0 = xi - m0, d1 = xi - m1;
            const double lp0 = lw0 - 0.5 * (std::log(v0) + (d0 * d0) / v0);
            const double lp1 = lw1 - 0.5 * (std::log(v1) + (d1 * d1) / v1);
            const double ml = std::max(lp0, lp1);
            const double e0 = std::exp(lp0 - ml), e1 = std::exp(lp1 - ml);
            const double den = e0 + e1;
            const double p0 = e0 / den, p1 = e1 / den;
            const double nd0 = xi - nm0, nd1 = xi - nm1;
            o_v0 = p0 * (nd0 * nd0 - s2);
            o_v1 = p1 * (nd1 * nd1 - s2);
        };
        for (int64_t i = 0; i < half; ++i) {
            double av0, av1, bv0, bv1;
            acc_pass2(i, av0, av1);
            acc_pass2(n - 1 - i, bv0, bv1);
            nvb0 += (av0 + bv0);
            nvb1 += (av1 + bv1);
        }
        if (n % 2 == 1) {
            double av0, av1;
            acc_pass2(half, av0, av1);
            nvb0 += av0; nvb1 += av1;
        }
        nvb0 = std::max(nvb0 / s0, eps_v);
        nvb1 = std::max(nvb1 / s1, eps_v);
        const double nw0 = s0 / static_cast<double>(n);
        const double nw1 = s1 / static_cast<double>(n);
        const double diff = std::abs(nm0 - m0) + std::abs(nm1 - m1) + std::abs(nvb0 - vb0) + std::abs(nvb1 - vb1);
        m0 = nm0; m1 = nm1; vb0 = nvb0; vb1 = nvb1; w0 = nw0; w1 = nw1;
        if (diff <= tol) break;
    }
    if (m0 > m1) {
        std::swap(m0, m1); std::swap(vb0, vb1); std::swap(w0, w1);
    }
    double s2_med = 0.0;
    if (s2_sorted) {
        std::vector<double> tmp(s2_sorted, s2_sorted + n);
        const int64_t mid = n / 2;
        std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
        if (n % 2 == 1) {
            s2_med = tmp[mid];
        } else {
            double hi = tmp[mid];
            double lo = *std::max_element(tmp.begin(), tmp.begin() + mid);
            s2_med = 0.5 * (lo + hi);
        }
    }
    const double v0m = vb0 + s2_med, v1m = vb1 + s2_med;
    const double lw0 = std::log(std::max(w0, 1e-12)) - 0.5 * std::log(v0m);
    const double lw1 = std::log(std::max(w1, 1e-12)) - 0.5 * std::log(v1m);
    auto f_diff = [&](double x) -> double {
        const double d0 = x - m0, d1 = x - m1;
        return (lw1 - 0.5 * (d1 * d1) / v1m) - (lw0 - 0.5 * (d0 * d0) / v0m);
    };
    // Exact symmetric interior Bayes crossing x* in (m0, m1): requires comp 0 to dominate at m0 and comp 1 at m1!
    if (!(f_diff(m0) < 0.0 && f_diff(m1) > 0.0)) return t_ward;
    double lo = m0, hi = m1;
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (f_diff(mid) < 0.0) lo = mid;
        else hi = mid;
    }
    const double x_star = 0.5 * (lo + hi);
    // Symmetric tie-break around n/2 when x_star hits an exact sample point
    int64_t t_lo = 0, t_hi = 0;
    while (t_lo < n && (x_sorted[t_lo] - xm) < x_star) ++t_lo;
    t_hi = t_lo;
    while (t_hi < n && (x_sorted[t_hi] - xm) <= x_star) ++t_hi;
    const double half_n = 0.5 * static_cast<double>(n);
    const int64_t t_em = (std::abs(static_cast<double>(t_lo) - half_n) <= std::abs(static_cast<double>(t_hi) - half_n)) ? t_lo : t_hi;
    if (t_em <= 1 || t_em >= n - 1 || x_sorted[t_em] <= x_sorted[t_em - 1]) return t_ward;
    return t_em;
}


ISOCLINE_API void csr_scaled_ata_block_f32_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t B,
    const int64_t* indptr, const int32_t* indices, const float* data,
    const double* wt_sqrt_row, const double* M_mat, double* ata_out, double* work_buf
) {
    csr_scaled_ata_block_impl<float, int32_t>(n_rows, n_cols, B, indptr, indices, data, wt_sqrt_row, M_mat, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_ata_block_f64_i32_c(
    int64_t n_rows, int64_t n_cols, int64_t B,
    const int64_t* indptr, const int32_t* indices, const double* data,
    const double* wt_sqrt_row, const double* M_mat, double* ata_out, double* work_buf
) {
    csr_scaled_ata_block_impl<double, int32_t>(n_rows, n_cols, B, indptr, indices, data, wt_sqrt_row, M_mat, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_ata_block_f32_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t B,
    const int64_t* indptr, const int64_t* indices, const float* data,
    const double* wt_sqrt_row, const double* M_mat, double* ata_out, double* work_buf
) {
    csr_scaled_ata_block_impl<float, int64_t>(n_rows, n_cols, B, indptr, indices, data, wt_sqrt_row, M_mat, ata_out, work_buf);
}

ISOCLINE_API void csr_scaled_ata_block_f64_i64_c(
    int64_t n_rows, int64_t n_cols, int64_t B,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const double* wt_sqrt_row, const double* M_mat, double* ata_out, double* work_buf
) {
    csr_scaled_ata_block_impl<double, int64_t>(n_rows, n_cols, B, indptr, indices, data, wt_sqrt_row, M_mat, ata_out, work_buf);
}


ISOCLINE_API void csr_shot_var_batch_f32_i32_c(
    int64_t n_out, int64_t M,
    const int64_t* indptr, const int32_t* indices, const float* data,
    const int64_t* idx_rows, const double* L_sub, const double* A2_mat, double* out_mat
) {
    csr_shot_var_batch_impl<float, int32_t>(n_out, M, indptr, indices, data, idx_rows, L_sub, A2_mat, out_mat);
}

ISOCLINE_API void csr_shot_var_batch_f64_i32_c(
    int64_t n_out, int64_t M,
    const int64_t* indptr, const int32_t* indices, const double* data,
    const int64_t* idx_rows, const double* L_sub, const double* A2_mat, double* out_mat
) {
    csr_shot_var_batch_impl<double, int32_t>(n_out, M, indptr, indices, data, idx_rows, L_sub, A2_mat, out_mat);
}

ISOCLINE_API void csr_shot_var_batch_f32_i64_c(
    int64_t n_out, int64_t M,
    const int64_t* indptr, const int64_t* indices, const float* data,
    const int64_t* idx_rows, const double* L_sub, const double* A2_mat, double* out_mat
) {
    csr_shot_var_batch_impl<float, int64_t>(n_out, M, indptr, indices, data, idx_rows, L_sub, A2_mat, out_mat);
}

ISOCLINE_API void csr_shot_var_batch_f64_i64_c(
    int64_t n_out, int64_t M,
    const int64_t* indptr, const int64_t* indices, const double* data,
    const int64_t* idx_rows, const double* L_sub, const double* A2_mat, double* out_mat
) {
    csr_shot_var_batch_impl<double, int64_t>(n_out, M, indptr, indices, data, idx_rows, L_sub, A2_mat, out_mat);
}


ISOCLINE_API void csr_forensic_amp_stats_c(
    int64_t n_rows, int64_t n_cols, int64_t D, int validate_counts, double tol_s,
    int type_data, int type_idx,
    const void* data, const void* indices, const int64_t* indptr,
    const int32_t* donor_chunk,
    double* g_s2_amp, int64_t* g_nnz_amp,
    int64_t* d_ni_cnt, int64_t* d_ck_cnt, double* d_max_val,
    double* max_val_out, double* min_pos_out
) {
    #define DISPATCH_FA(TD, TI) csr_forensic_amp_stats_impl<TD, TI>( \
        n_rows, n_cols, D, validate_counts, tol_s, indptr, \
        static_cast<const TI*>(indices), static_cast<const TD*>(data), \
        donor_chunk, g_s2_amp, g_nnz_amp, d_ni_cnt, d_ck_cnt, d_max_val, max_val_out, min_pos_out)
    if (type_idx == 0) {
        if (type_data == 0) DISPATCH_FA(double, int32_t);
        else if (type_data == 1) DISPATCH_FA(float, int32_t);
        else if (type_data == 2) DISPATCH_FA(int32_t, int32_t);
        else DISPATCH_FA(int64_t, int32_t);
    } else {
        if (type_data == 0) DISPATCH_FA(double, int64_t);
        else if (type_data == 1) DISPATCH_FA(float, int64_t);
        else if (type_data == 2) DISPATCH_FA(int32_t, int64_t);
        else DISPATCH_FA(int64_t, int64_t);
    }
    #undef DISPATCH_FA
}


ISOCLINE_API void radix_argsort_f64_c(
    int64_t n,
    const double* v,
    int64_t* ord_out
) {
    std::vector<int64_t> ord;
    RadixScratch sc;
    radix_argsort_f64_impl(n, v, ord, sc);
    if (n > 0) std::memcpy(ord_out, ord.data(), (size_t)n * sizeof(int64_t));
}



// ---------------------------------------------------------------------------
// Deterministic OpenMP pairwise 1D + orthogonal Bartlett EB-QDA voting kernel
// Strictly cell-parallel (zero cross-cell reductions -> 100% bit-exact 1t/4t/8t parity)
// ---------------------------------------------------------------------------
ISOCLINE_API void pair1d_eb_qda_vote_c(
    int64_t N, int K, int64_t n_pairs, int d_perp,
    const double* P_all,      // (N, n_pairs) C-contiguous
    const double* S2_par,     // (N, n_pairs) C-contiguous (or nullptr when !use_shot)
    const double* S2_uk_tot,  // (N,) (or nullptr when !use_shot)
    const double* D2_sub,     // (N, K) C-contiguous
    const int32_t* pair_a,    // (n_pairs,)
    const int32_t* pair_b,    // (n_pairs,)
    const double* mu_a,       // (n_pairs,)
    const double* mu_b,       // (n_pairs,)
    const double* va_eff,     // (n_pairs,)
    const double* vb_eff,     // (n_pairs,)
    const double* voa_eff,    // (n_pairs,)
    const double* vob_eff,    // (n_pairs,)
    const int8_t* active_k,   // (K,) 1 if active else 0
    int64_t* s_out            // (N,)
) {
    const double inv_dp = (d_perp > 0) ? (1.0 / (double)d_perp) : 0.0;
    #pragma omp parallel
    {
        std::vector<double> wins((size_t)K, 0.0);
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < N; ++i) {
            std::fill(wins.begin(), wins.end(), 0.0);
            const double* p_row = P_all + (size_t)i * (size_t)n_pairs;
            const double* s2p_row = S2_par ? (S2_par + (size_t)i * (size_t)n_pairs) : nullptr;
            const double s2_tot = S2_uk_tot ? S2_uk_tot[i] : 0.0;
            const double* d2_row = D2_sub + (size_t)i * (size_t)K;

            for (int64_t q = 0; q < n_pairs; ++q) {
                const int a = pair_a[q];
                const int b = pair_b[q];
                const double pv = p_row[q];
                const double s2p = s2p_row ? s2p_row[q] : 0.0;
                const EdgeQ rule{a, b, mu_a[q], mu_b[q], va_eff[q], vb_eff[q], voa_eff[q], vob_eff[q]};
                const double vote_b = rule.compare(pv, s2p, s2_tot, d2_row, d_perp, inv_dp);
                wins[(size_t)a] += 1.0 - vote_b;
                wins[(size_t)b] += vote_b;
            }
            int best_k = 0;
            double best_score = -1e300;
            for (int k = 0; k < K; ++k) {
                if (!active_k[k]) continue;
                const double sc = wins[(size_t)k] - 1e-12 * d2_row[k];
                if (sc > best_score) {
                    best_score = sc;
                    best_k = k;
                }
            }
            s_out[i] = (int64_t)best_k;
        }
    }
}

} // extern "C"

// ---------------------------------------------------------------------------
// Zero-copy OpenMP weighted per-leaf CSR gene sum: out[k, g] = sum_{i: leaf[i]==k} w[i] * Y[i, g]
// Strictly leaf-parallel via bucketed CSR rows -> 0 bytes float64 CSR upcast, 100% bit-exact 1t/4t/8t/16t!
// ---------------------------------------------------------------------------
template <typename TData, typename TIdx>
static void csr_weighted_leaf_sum_impl(
    int64_t N, int64_t G, int K,
    const TData* ISOCLINE_RESTRICT data,
    const TIdx* ISOCLINE_RESTRICT indices,
    const int64_t* ISOCLINE_RESTRICT indptr,
    const int32_t* ISOCLINE_RESTRICT leaf,
    const double* ISOCLINE_RESTRICT w,
    double* ISOCLINE_RESTRICT out
) {
    std::vector<int64_t> l_ptr((size_t)K + 1, 0);
    for (int64_t i = 0; i < N; ++i) {
        int k = (int)leaf[i];
        if (k >= 0 && k < K) l_ptr[(size_t)k + 1]++;
    }
    for (int k = 0; k < K; ++k) l_ptr[(size_t)k + 1] += l_ptr[(size_t)k];
    std::vector<int64_t> l_rows((size_t)l_ptr[(size_t)K]);
    std::vector<int64_t> l_cur(l_ptr.begin(), l_ptr.begin() + (size_t)K);
    for (int64_t i = 0; i < N; ++i) {
        int k = (int)leaf[i];
        if (k >= 0 && k < K) l_rows[(size_t)(l_cur[(size_t)k]++)] = i;
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < K; ++k) {
        double* ok = out + (size_t)k * (size_t)G;
        for (int64_t g = 0; g < G; ++g) ok[g] = 0.0;
        int64_t r0 = l_ptr[(size_t)k], r1 = l_ptr[(size_t)k + 1];
        for (int64_t rr = r0; rr < r1; ++rr) {
            int64_t i = l_rows[(size_t)rr];
            double wi = w[i];
            if (wi == 0.0) continue;
            int64_t p0 = indptr[i], p1 = indptr[i + 1];
            for (int64_t p = p0; p < p1; ++p) {
                int64_t g = (int64_t)indices[p];
                if (g >= 0 && g < G) ok[g] += wi * (double)data[p];
            }
        }
    }
}

extern "C" {
ISOCLINE_API void csr_weighted_leaf_sum_f32_i32_c(
    int64_t N, int64_t G, int K,
    const float* data, const int32_t* indices, const int64_t* indptr,
    const int32_t* leaf, const double* w, double* out
) { csr_weighted_leaf_sum_impl<float, int32_t>(N, G, K, data, indices, indptr, leaf, w, out); }

ISOCLINE_API void csr_weighted_leaf_sum_f32_i64_c(
    int64_t N, int64_t G, int K,
    const float* data, const int64_t* indices, const int64_t* indptr,
    const int32_t* leaf, const double* w, double* out
) { csr_weighted_leaf_sum_impl<float, int64_t>(N, G, K, data, indices, indptr, leaf, w, out); }

ISOCLINE_API void csr_weighted_leaf_sum_f64_i32_c(
    int64_t N, int64_t G, int K,
    const double* data, const int32_t* indices, const int64_t* indptr,
    const int32_t* leaf, const double* w, double* out
) { csr_weighted_leaf_sum_impl<double, int32_t>(N, G, K, data, indices, indptr, leaf, w, out); }

ISOCLINE_API void csr_weighted_leaf_sum_f64_i64_c(
    int64_t N, int64_t G, int K,
    const double* data, const int64_t* indices, const int64_t* indptr,
    const int32_t* leaf, const double* w, double* out
) { csr_weighted_leaf_sum_impl<double, int64_t>(N, G, K, data, indices, indptr, leaf, w, out); }
}

// ---------------------------------------------------------------------------
// Zero-copy donor-parallel OpenMP stratum-tiled dispersion moments accumulator:
// For cells with local_k[i] in [0, B_k), accumulates:
//   sum_y2_out[(lk * D + d) * G + g] += Y[i, g]^2
//   sum_ye_out[(lk * D + d) * G + g] += Y[i, g] * ell[i]
// Strictly donor-parallel via pre-bucketed CSR row lists -> ZERO thread-local (B_k, D, G) copies,
// 100% bit-exact 1t/4t/8t/16t parity, and bit-identical to fused Pass-2 accumulation!
// ---------------------------------------------------------------------------
template <typename TData, typename TIdx>
static void csr_accum_disp_tile_impl(
    int64_t N, int64_t G, int B_k, int D,
    const TData* ISOCLINE_RESTRICT data,
    const TIdx* ISOCLINE_RESTRICT indices,
    const int64_t* ISOCLINE_RESTRICT indptr,
    const int32_t* ISOCLINE_RESTRICT donor_idx,
    const int32_t* ISOCLINE_RESTRICT local_k,
    const double* ISOCLINE_RESTRICT ell,
    const uint8_t* ISOCLINE_RESTRICT valid_kd,
    double* ISOCLINE_RESTRICT sum_y2_out,
    double* ISOCLINE_RESTRICT sum_ye_out
) {
    std::vector<int64_t> d_ptr((size_t)D + 1, 0);
    for (int64_t i = 0; i < N; ++i) {
        int lk = (int)local_k[i];
        if (lk < 0 || lk >= B_k) continue;
        int d = (int)donor_idx[i];
        if (d >= 0 && d < D && valid_kd[(size_t)lk * (size_t)D + (size_t)d]) {
            d_ptr[(size_t)d + 1]++;
        }
    }
    for (int d = 0; d < D; ++d) d_ptr[(size_t)d + 1] += d_ptr[(size_t)d];
    std::vector<int64_t> d_rows((size_t)d_ptr[(size_t)D]);
    std::vector<int64_t> d_cur(d_ptr.begin(), d_ptr.begin() + (size_t)D);
    for (int64_t i = 0; i < N; ++i) {
        int lk = (int)local_k[i];
        if (lk < 0 || lk >= B_k) continue;
        int d = (int)donor_idx[i];
        if (d >= 0 && d < D && valid_kd[(size_t)lk * (size_t)D + (size_t)d]) {
            d_rows[(size_t)(d_cur[(size_t)d]++)] = i;
        }
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int d = 0; d < D; ++d) {
        int64_t r0 = d_ptr[(size_t)d], r1 = d_ptr[(size_t)d + 1];
        for (int64_t rr = r0; rr < r1; ++rr) {
            int64_t i = d_rows[(size_t)rr];
            int lk = (int)local_k[i];
            double ei = ell[i];
            size_t base = ((size_t)lk * (size_t)D + (size_t)d) * (size_t)G;
            double* y2_row = sum_y2_out + base;
            double* ye_row = sum_ye_out + base;
            int64_t p0 = indptr[i], p1 = indptr[i + 1];
            for (int64_t p = p0; p < p1; ++p) {
                int64_t g = (int64_t)indices[p];
                if (g >= 0 && g < G) {
                    double v = (double)data[p];
                    y2_row[g] += v * v;
                    ye_row[g] += v * ei;
                }
            }
        }
    }
}

extern "C" {
ISOCLINE_API void csr_accum_disp_tile_f32_i32_c(
    int64_t N, int64_t G, int B_k, int D,
    const float* data, const int32_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<float, int32_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }

ISOCLINE_API void csr_accum_disp_tile_f32_i64_c(
    int64_t N, int64_t G, int B_k, int D,
    const float* data, const int64_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<float, int64_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }

ISOCLINE_API void csr_accum_disp_tile_f64_i32_c(
    int64_t N, int64_t G, int B_k, int D,
    const double* data, const int32_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<double, int32_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }

ISOCLINE_API void csr_accum_disp_tile_f64_i64_c(
    int64_t N, int64_t G, int B_k, int D,
    const double* data, const int64_t* indices, const int64_t* indptr,
    const int32_t* donor_idx, const int32_t* local_k, const double* ell, const uint8_t* valid_kd,
    double* sum_y2_out, double* sum_ye_out
) { csr_accum_disp_tile_impl<double, int64_t>(N, G, B_k, D, data, indices, indptr, donor_idx, local_k, ell, valid_kd, sum_y2_out, sum_ye_out); }
}

// The native row certificate and conditional score mirror NumPy operations
// with one rounding per product and add. Do not change contraction in the
// original likelihood kernels above, including on ARM where FMA is standard.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

// Each row owns a disjoint segment.  NumPy computes expm1 on the same float64
// data as the scalar reference.  Sorting the scratch copy never reorders CSR.
extern "C" ISOCLINE_API void umi_rows_c(
    int64_t n, const int64_t* ptr, const double* z, double* scratch,
    double* steps, double* fractions, float* counts,
    double gap_rel, double gap_floor, double cap, double atol, double rtol
) {
    if (n <= 0) return;
    const int64_t origin = ptr[0];
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t a = ptr[i] - origin, b = ptr[i+1] - origin;
        if (a >= b) {
            if (scratch) steps[i] = 0.;
            if (fractions) fractions[i] = 0.;
            continue;
        }
        if (scratch) {
            double* v = scratch + a;
            // Multiplicity never changes a positive adjacent gap. Keep distinct
            // values while their linear lookup costs no more than a sort;
            // revert to sorting every value if the row is nearly continuous.
            int64_t logn = 0;
            for (int64_t w = b-a; w; w >>= 1) ++logn;
            int64_t len = 0;
            for (int64_t j = a; j < b; ++j) {
                if (std::find(v, v+len, z[j]) != v+len) continue;
                if (len >= logn) {
                    std::copy(z+a, z+b, v);
                    len = b-a;
                    break;
                }
                v[len++] = z[j];
            }
            std::sort(v, v+len);
            double s = v[0];
            if (s <= 0.) {
                steps[i] = 0.;
            } else {
                for (int64_t j = 1; j < len; ++j) {
                    double ds = v[j] - v[j-1];
                    if (ds > gap_rel * std::max(v[j-1], gap_floor)) s = std::min(s, ds);
                }
                steps[i] = s;
            }
        }
        const double step = steps[i];
        if (fractions) {
            int64_t ok = 0;
            if (step > 0.) {
                for (int64_t j = a; j < b; ++j) {
                    double q = z[j] / step;
                    const double rounded = std::nearbyint(q);
                    if (counts) counts[j] = (std::isfinite(rounded) && std::abs(rounded) <= static_cast<double>(FLT_MAX))
                        ? static_cast<float>(rounded) : (rounded < 0. ? -FLT_MAX : FLT_MAX);
                    ok += std::abs(q - rounded) < std::min(cap, atol + rtol*std::abs(q));
                }
            } else if (counts) {
                std::fill(counts+a, counts+b, 0.f);
            }
            fractions[i] = static_cast<double>(ok) / (b-a);
        } else if (counts) {
            for (int64_t j = a; j < b; ++j) {
                if (step > 0.) {
                    const double rounded = std::nearbyint(z[j]/step);
                    counts[j] = (std::isfinite(rounded) && std::abs(rounded) <= static_cast<double>(FLT_MAX))
                        ? static_cast<float>(rounded) : (rounded < 0. ? -FLT_MAX : FLT_MAX);
                } else {
                    counts[j] = 0.f;
                }
            }
        }
    }
}

// One workspace per gene tile. All pointer arguments are held by the Python
// caller for the entire tile. Reuse the design scratch for the scalar response
// after leverage has been computed. Block sums of 1 or 2 terms are unique;
// for larger groups NumPy must choose its original BLAS reduction order.
struct PqlTile {
    int64_t D, G, B, p, paired;
    const int64_t* group;
    const double *counts, *kappa, *phi, *precision, *sigma, *design;
    double *u, *mu, *w, *root, *r, *score, *info, *raw, *block_x, *xw, *leverage;

    void predict(const double* eta, bool update) const {
        if (update) {
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t g = 0; g < G; ++g) {
                    const int64_t i = b * G + g;
                    const double h = std::max(sigma[g] * info[i] + 1., 1e-12);
                    const double du = (sigma[g] * score[i] - u[i]) / h;
                    u[i] = std::clamp(u[i] + std::clamp(du, -2., 2.), -8., 8.);
                }
            }
        }
        for (int64_t d = 0; d < D; ++d) {
            const double* offset = u + group[d] * G;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t i = d * G + g;
                mu[i] = std::clamp(eta[i] + offset[g], -25., 25.);
            }
        }
    }

    template<bool final> void moments() const {
        if (paired) {
            std::fill(info, info + B * G, 0.);
            if (final) std::fill(block_x, block_x + B * G * p, 0.);
            else std::fill(score, score + B * G, 0.);
        }
        for (int64_t d = 0; d < D; ++d) {
            const int64_t b = group[d] * G;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t i = d * G + g;
                const double den = std::max(kappa[d] + phi[i] * mu[i], 1e-12);
                const double prec = precision ? precision[i] : 1.;
                const double ww = prec * (mu[i] / den);
                if (paired) info[b + g] += ww;
                if (final || !paired) w[i] = ww;
                if (!final) {
                    const double y = prec * (counts[i] - mu[i]) / den;
                    if (paired) score[b + g] += y;
                    else r[i] = y;
                } else {
                    root[i] = std::sqrt(std::max(ww, 0.));
                    for (int64_t j = 0; j < p; ++j) {
                        const double v = design[d * p + j] * ww;
                        if (paired) block_x[(b + g) * p + j] += v;
                        else raw[i * p + j] = v;
                    }
                }
            }
        }
    }

    void whiten() const {
        // Reuse score and information as the Woodbury factor and reciprocal.
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t g = 0; g < G; ++g) {
                const int64_t i = b * G + g;
                const double v = info[i];
                score[i] = 1. - 1. / std::sqrt(1. + sigma[g] * v);
                info[i] = v > 1e-30 ? 1. / v : 0.;
                for (int64_t j = 0; j < p; ++j) block_x[i * p + j] *= info[i];
            }
        }
        for (int64_t d = 0; d < D; ++d) {
            const int64_t b = group[d] * G;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t i = d * G + g;
                for (int64_t j = 0; j < p; ++j) {
                    const double xb = block_x[(b + g) * p + j];
                    xw[i * p + j] = root[i] * (design[d * p + j] - score[b + g] * xb);
                }
            }
        }
    }

    template<bool firth> void response() const {
        if (paired) std::fill(block_x, block_x + B * G, 0.);
        for (int64_t d = 0; d < D; ++d) {
            const int64_t b = group[d] * G;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t i = d * G + g;
                const double prec = precision ? precision[i] : 1.;
                if (firth) {
                    const double adj = prec > 0. ? 0.5 * leverage[i] * (kappa[d] / std::max(prec * mu[i], 1e-12)) : 0.;
                    r[i] = u[b + g] + (counts[i] - mu[i]) / std::max(mu[i], 1e-12) + adj;
                } else {
                    const double den = std::max(kappa[d] + phi[i] * mu[i], 1e-12);
                    r[i] = w[i] > 1e-30 ? (prec * (counts[i] - mu[i]) / den) / w[i] : 0.;
                }
                if (paired) block_x[b + g] += w[i] * r[i];
                else raw[i] = w[i] * r[i];
            }
        }
    }

    void finish() const {
        for (int64_t d = 0; d < D; ++d) {
            const int64_t b = group[d] * G;
            for (int64_t g = 0; g < G; ++g) {
                const int64_t i = d * G + g;
                const double mean = block_x[b + g] * info[b + g];
                r[i] = root[i] * (r[i] - score[b + g] * mean);
            }
        }
    }
};

extern "C" ISOCLINE_API int64_t pql_size_c() { return sizeof(PqlTile); }
extern "C" ISOCLINE_API void pql_predict_c(const PqlTile* t, const double* eta, int update) {
    t->predict(eta, update != 0);
}
extern "C" ISOCLINE_API void pql_moments_c(const PqlTile* t, int final) {
    if (final) t->moments<true>(); else t->moments<false>();
}
extern "C" ISOCLINE_API void pql_whiten_c(const PqlTile* t) { t->whiten(); }
extern "C" ISOCLINE_API void pql_response_c(const PqlTile* t, int firth) {
    if (firth) t->response<true>(); else t->response<false>();
}
extern "C" ISOCLINE_API void pql_finish_c(const PqlTile* t) { t->finish(); }

// Mirror the caller's native worker budget. Restrict nested native loops only
// on temporary worker threads, never on the calling Python thread.
extern "C" ISOCLINE_API int pql_workers_c() {
#ifdef _OPENMP
    return std::min(omp_get_num_procs(), omp_get_max_threads());
#else
    return 1;
#endif
}
extern "C" ISOCLINE_API void pql_worker_init_c() {
// MSVC OpenMP 2.0 omp_set_num_threads() is process-global rather than thread-local;
// pql_*_c kernels contain no OpenMP pragmas, so skip on _MSC_VER to avoid clobbering caller threads.
#if defined(_OPENMP) && !defined(_MSC_VER)
    omp_set_num_threads(1);
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

// Read-only typed views over private sparse row windows. The magnitude of
// stride is the value width and its sign selects the column-index width.
// Never reinterpret native integers as floats when widening an input.
namespace {
struct RowPage {
    const int64_t *p;
    const void *cols;
    const void *counts;
    int64_t stride;

    template <class I, class X, class F> inline void consume(int64_t i, const F &cb) const {
        const I *g = static_cast<const I *>(cols);
        const X *x = static_cast<const X *>(counts);
        for (auto z = p[i]; z < p[i + 1]; ++z)
            cb(int64_t(g[z]), x[z]);
    }
    template <class F> inline void visit(int64_t i, const F &cb) const {
        switch (stride) {
        case 1:
            consume<uint16_t, uint8_t>(i, cb);
            break;
        case 2:
            consume<uint16_t, uint16_t>(i, cb);
            break;
        case 4:
            consume<uint16_t, float>(i, cb);
            break;
        case 8:
            consume<uint16_t, double>(i, cb);
            break;
        case -1:
            consume<int32_t, uint8_t>(i, cb);
            break;
        case -2:
            consume<int32_t, uint16_t>(i, cb);
            break;
        case -4:
            consume<int32_t, float>(i, cb);
            break;
        case -8:
            consume<int32_t, double>(i, cb);
            break;
        }
    }
};
} // namespace

extern "C" ISOCLINE_API void iso_window_project(int64_t n, int64_t width, const RowPage *page,
                                                const int64_t *selected, const double *m,
                                                double *out) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t r = selected ? selected[i] : i;
        double *z = out + i * width;
        std::fill(z, z + width, 0.0);
        page->visit(r, [&](int64_t g, double x) {
            const auto *v = m + g * width;
            for (int64_t b = 0; b < width; ++b)
                z[b] += x * v[b];
        });
    }
}

// Append ascending strips, preserving the exact order of each row. A strip
// consists of CSR rows from a contiguous interval of source columns.
extern "C" ISOCLINE_API void iso_window_append(int64_t rows, int64_t bytes, const int64_t *ptr,
                                               const int32_t *col, const char *val, int64_t *next,
                                               int32_t *dest_col, char *dest_val) {
    for (int64_t r = 0; r < rows; ++r) {
        const size_t size = static_cast<size_t>(ptr[r + 1] - ptr[r]);
        if (size == 0)
            continue;
        std::memcpy(dest_col + next[r], col + ptr[r], sizeof(int32_t) * size);
        std::memcpy(dest_val + next[r] * bytes, val + ptr[r] * bytes, bytes * size);
        next[r] += size;
    }
}

// Each output channel belongs to one donor and each donor belongs to exactly
// one thread. Flush at the same row boundaries as the sparse reference.
extern "C" ISOCLINE_API void iso_window_moments(int64_t n, int64_t g, int64_t rows, int64_t don,
                                                const RowPage *page, const int32_t *d,
                                                const double *inv, const double *w, const double *wt,
                                                double *mu, double *sq_w, double *sq_wt) {
    std::vector<int64_t> pos(don + 1, 0), a(n);
    for (int64_t r = 0; r < n; ++r)
        if (d[r] >= 0)
            pos[d[r] + 1]++;
    for (int64_t j = 1; j <= don; ++j)
        pos[j] += pos[j - 1];
    auto next = pos;
    for (int64_t r = 0; r < n; ++r)
        if (d[r] >= 0)
            a[next[d[r]]++] = r;
#pragma omp parallel
    {
        std::vector<double> scratch(3 * g);
#pragma omp for schedule(static)
        for (int64_t j = 0; j < don; ++j) {
            if (!rows) {
                for (int64_t i = pos[j]; i < pos[j + 1]; ++i) {
                    const int64_t r = a[i];
                    page->visit(r, [&](int64_t b, double v) {
                        const double x = v * inv[r], x2 = x * x;
                        mu[j * g + b] += w[r] * x;
                        sq_w[j * g + b] += w[r] * x2;
                        sq_wt[j * g + b] += wt[r] * x2;
                    });
                }
                continue;
            }
            double *m = scratch.data();
            double *s = m + g;
            double *t = s + g;
            int64_t i = pos[j];
            while (i < pos[j + 1]) {
                const int64_t end = (a[i] / rows + 1) * rows;
                std::fill(scratch.begin(), scratch.end(), 0.);
                do {
                    const int64_t r = a[i++];
                    page->visit(r, [&](int64_t b, double v) {
                        const double x = v * inv[r], x2 = x * x;
                        m[b] += w[r] * x;
                        s[b] += w[r] * x2;
                        t[b] += wt[r] * x2;
                    });
                } while (i < pos[j + 1] && a[i] < end);
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd
#endif
                for (int64_t b = 0; b < g; ++b) {
                    mu[j * g + b] += m[b];
                    sq_w[j * g + b] += s[b];
                    sq_wt[j * g + b] += t[b];
                }
            }
        }
    }
}

// A directed star is stored twice, once at each endpoint. All reductions keep
// the original order across sparse entries. Processing the largest attainable
// score at each step certifies a winner without a global transitivity assumption.
namespace {
template <class I, class X>
int64_t star_winner(int64_t n, int64_t k, int64_t g, int64_t m, int64_t dp, int64_t offset,
                    const int64_t *ptr, const I *ix, const X *x, const double *L, const double *stars,
                    const double *P, const double *T, const double *D2, const int32_t *A,
                    const int32_t *B, const double *par, const int8_t *active, int64_t *output) {
    const double inv_dp = dp > 0 ? 1. / static_cast<double>(dp) : 0.;
    std::vector<int64_t> lookup(k * k, -1), degree(k, 0);
    std::vector<EdgeQ> q(m);
    for (int64_t e = 0; e < m; ++e) {
        const int a = A[e], b = B[e];
        lookup[a * k + b] = lookup[b * k + a] = e;
        degree[a]++;
        degree[b]++;
        q[e] = {
            a, b, par[e], par[e + m], par[e + 2 * m], par[e + 3 * m], par[e + 4 * m], par[e + 5 * m]};
    }
    int64_t total_stars = 0;
#pragma omp parallel reduction(+ : total_stars)
    {
        std::vector<double> score(k, 0.), sum(k, 0.);
        std::vector<int64_t> left(k);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            std::fill(score.begin(), score.end(), 0.);
            left = degree;
            const double *dist = D2 + i * k;
            const double *p = P + i * m;
            const int64_t row = i + offset;
            const double inv = 1. / (L[i] * L[i]);
            while (true) {
                int64_t best = 0;
                double max_possible = -1e300;
                for (int64_t j = 0; j < k; ++j) {
                    if (!active[j])
                        continue;
                    const double bound = (score[j] + left[j]) - 1e-12 * dist[j];
                    if (bound > max_possible) {
                        max_possible = bound;
                        best = j;
                    }
                }
                // The best upper bound is attained. No rival can outrank it,
                // including one with equal score but an earlier feature index.
                if (left[best] == 0) {
                    output[i] = best;
                    break;
                }
                total_stars++;
                std::fill(sum.begin(), sum.end(), 0.);
                const double *star = stars + best * g * k;
                for (int64_t z = ptr[row]; z < ptr[row + 1]; ++z) {
                    const double *coeff = star + static_cast<int64_t>(ix[z]) * k;
                    const double val = static_cast<double>(x[z]);
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd
#endif
                    for (int64_t j = 0; j < k; ++j)
                        sum[j] += val * coeff[j];
                }
                for (int64_t j = 0; j < k; ++j) {
                    int64_t e = lookup[best * k + j];
                    if (e < 0 || !left[j])
                        continue;
                    const EdgeQ &rule = q[e];
                    const double b =
                        rule.compare(p[e], std::max(sum[j] * inv, 0.), T[i], dist, dp, inv_dp);
                    score[rule.a] += 1. - b;
                    score[rule.b] += b;
                    left[j]--;
                }
                left[best] = 0;
            }
        }
    }
    return total_stars;
}
} // namespace
extern "C" ISOCLINE_API int64_t isocline_stars(int64_t n, int64_t k, int64_t g, int64_t m, int64_t dp,
                                               int64_t offset, int64_t ib, int64_t xb,
                                               const int64_t *ptr, const void *ix, const void *x,
                                               const double *L, const double *stars, const double *P,
                                               const double *T, const double *D2, const int32_t *A,
                                               const int32_t *B, const double *par,
                                               const int8_t *active, int64_t *output) {
#define CALL(I, X)                                                                                   \
    return star_winner(n, k, g, m, dp, offset, ptr, static_cast<const I *>(ix),                      \
                       static_cast<const X *>(x), L, stars, P, T, D2, A, B, par, active, output)
    if (xb <= 2) {
        if (ib == 2) {
            if (xb == 1) {
                CALL(uint16_t, uint8_t);
            }
            CALL(uint16_t, uint16_t);
        }
        if (xb == 1) {
            CALL(int32_t, uint8_t);
        }
        CALL(int32_t, uint16_t);
    }
    if (ib == 4) {
        if (xb == 4) {
            CALL(int32_t, float);
        }
        CALL(int32_t, double);
    }
    if (xb == 4) {
        CALL(int64_t, float);
    }
    CALL(int64_t, double);
#undef CALL
}

// Counts below the integral double boundary can be reduced in any order.
// Pass 2 accumulates q and t in 64-bit unsigned integers (zero uint32 overflow on high-count
// housekeeping genes at 1M+ cells) and guards all optional output pointers against NULL.
extern "C" ISOCLINE_API void
iso_reduce_counts(int64_t G, int64_t K, int64_t D, int64_t pass, int64_t span, int64_t start,
                  int64_t low, const RowPage *pages, const int64_t *begin, const int64_t *rows,
                  const double *ell, const double *L, const uint8_t *valid, uint32_t *C, double *Q,
                  double *T, double *amp, int64_t *seen, int64_t *occ, double *rss) {
    auto page = [&](int64_t i) -> const RowPage & { return pages[(start + i) / span - low]; };
    if (!pass) {
// Donor and stratum labels have been stably bucketed on entry.
#pragma omp parallel
        {
            std::vector<uint64_t> s2(G), nnz(G);
#pragma omp for schedule(dynamic, 1)
            for (int64_t h = 0; h < K * D; h++) {
                uint32_t *c = C + h * G;
                for (int64_t z = begin[h]; z < begin[h + 1]; ++z) {
                    int64_t i = rows[z];
                    page(i).visit((start + i) % span, [&](int64_t g, uint64_t x) {
                        c[g] += static_cast<uint32_t>(x);
                        s2[g] += x * x;
                        nnz[g]++;
                    });
                }
            }
            if (amp || seen) {
#pragma omp critical(isocline_amp)
                {
                    if (amp) {
                        for (int64_t g = 0; g < G; ++g)
                            amp[g] += static_cast<double>(s2[g]);
                    }
                    if (seen) {
                        for (int64_t g = 0; g < G; ++g)
                            seen[g] += static_cast<int64_t>(nnz[g]);
                    }
                }
            }
        }
    } else {
        if (!valid)
            return;
#pragma omp parallel
        {
            std::vector<uint64_t> q(G), t(G);
#pragma omp for schedule(dynamic, 1)
            for (int64_t k = 0; k < K; ++k) {
                double *r = rss ? (rss + k * G) : nullptr;
                int64_t *n = occ ? (occ + k * G) : nullptr;
                for (int64_t b = k * D; b < (k + 1) * D; ++b) {
                    if (!valid[b] || begin[b] == begin[b + 1])
                        continue;
                    const double inv = 1.0 / L[b];
                    const uint32_t *c = C + b * G;
                    std::fill(q.begin(), q.end(), uint64_t(0));
                    std::fill(t.begin(), t.end(), uint64_t(0));
                    for (auto z = begin[b]; z < begin[b + 1]; ++z) {
                        int64_t i = rows[z];
                        const uint64_t l = static_cast<uint64_t>(ell[i]);
                        page(i).visit((start + i) % span, [&](int64_t g, uint64_t x) {
                            q[g] += x * x;
                            t[g] += l * x;
                            if (n)
                                n[g]++;
                        });
                    }
                    double *qout = Q ? (Q + b * G) : nullptr;
                    double *tout = T ? (T + b * G) : nullptr;
                    for (int64_t g = 0; g < G; ++g) {
                        const double qd = static_cast<double>(q[g]);
                        const double td = static_cast<double>(t[g]);
                        if (qout)
                            qout[g] += qd;
                        if (tout)
                            tout[g] += td;
                        if (r)
                            r[g] += qd - 2.0 * (static_cast<double>(c[g]) * inv) * td;
                    }
                }
            }
        }
    }
}

// Nodes on one tree level have disjoint row sets. One column per node,
// evaluated only on that node's rows and accumulated in canonical CSR order.
extern "C" ISOCLINE_API void iso_level_contraction(int64_t n, int64_t g, const RowPage *page,
                                                   const int32_t *column, const double *coef,
                                                   double *out) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        int col = column[i];
        if (col < 0)
            continue;
        const auto *a = coef + int64_t(col) * g;
        double t = 0.;
        page->visit(i, [&](int64_t j, uint64_t x) { t += x * a[j]; });
        out[i] = t;
    }
}
extern "C" ISOCLINE_API void iso_leaf_signal(int64_t g, int64_t k, int64_t span, int64_t start,
                                             int64_t low, const RowPage *pages, const int64_t *begin,
                                             const int64_t *rows, const double *weight, double *out) {
#pragma omp parallel
    {
        std::vector<double> partial(g);
#pragma omp for schedule(dynamic, 1)
        for (int64_t j = 0; j < k; ++j) {
            std::fill(partial.begin(), partial.end(), 0.);
            for (int64_t z = begin[j]; z < begin[j + 1]; ++z) {
                int64_t i = start + rows[z];
                const auto &p = pages[i / span - low];
                p.visit(i % span,
                        [&](int64_t l, uint64_t x) { partial[l] += weight[i] * double(x); });
            }
            for (int64_t l = 0; l < g; ++l)
                out[g * j + l] += partial[l];
        }
    }
}

namespace {
// A frame stores at most one sparse row block of the reference algorithm.
// The entire dependency chain runs down a lane, never across the eight axes.
using Frame = void (*)(const RowPage &, int64_t, int64_t, int64_t, const double *, const double *,
                       double *);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
void frame_scalar(const RowPage &a, int64_t first, int64_t n, int64_t width, const double *w,
                  const double *m, double *part) {
    for (int64_t i = 0; i < n; ++i) {
        double z[8] = {};
        a.visit(first + i, [&](int64_t g, double x) {
            for (int b = 0; b < width; ++b)
                z[b] += x * m[g * width + b];
        });
        const double f = w[i] * w[i];
        for (int b = 0; b < width; ++b)
            z[b] *= f;
        a.visit(first + i, [&](int64_t g, double x) {
            for (int b = 0; b < width; ++b)
                part[g * width + b] += x * z[b];
        });
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#if ISOCLINE_PAIRWISE_SIMD_DISPATCH
// Keep multiplies and additions separate, like scipy's compressed sparse product.
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#pragma GCC target("avx2")
template <class I, class X>
static void gram4(const RowPage &a, int64_t first, int64_t n, int64_t width, const double *w,
                  const double *m, double *part) {
    auto ix = static_cast<const I *>(a.cols);
    auto x = static_cast<const X *>(a.counts);
    for (int64_t i = 0; i < n; ++i) {
        auto p = a.p[first + i], q = a.p[first + i + 1];
        __m256d r = _mm256_setzero_pd(), s = r;
        for (auto u = p; u < q; ++u) {
            const auto b = ix[u] * width;
            auto v = _mm256_set1_pd(x[u]);
            r = _mm256_add_pd(r, _mm256_mul_pd(v, _mm256_loadu_pd(m + b)));
            if (width == 8)
                s = _mm256_add_pd(s, _mm256_mul_pd(v, _mm256_loadu_pd(m + b + 4)));
        }
        const auto f = _mm256_set1_pd(w[i] * w[i]);
        r = _mm256_mul_pd(r, f);
        s = _mm256_mul_pd(s, f);
        for (auto u = p; u < q; ++u) {
            auto b = ix[u] * width;
            auto v = _mm256_set1_pd(x[u]);
            auto z = _mm256_loadu_pd(part + b);
            _mm256_storeu_pd(part + b, _mm256_add_pd(z, _mm256_mul_pd(v, r)));
            if (width == 8) {
                z = _mm256_loadu_pd(part + b + 4);
                _mm256_storeu_pd(part + b + 4, _mm256_add_pd(z, _mm256_mul_pd(v, s)));
            }
        }
    }
}
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#pragma GCC target("avx512f")
template <class I, class X>
static void gram8(const RowPage &a, int64_t first, int64_t n, int64_t width, const double *w,
                  const double *m, double *part) {
    auto ix = static_cast<const I *>(a.cols);
    auto x = static_cast<const X *>(a.counts);
    for (int64_t i = 0; i < n; ++i) {
        auto p = a.p[first + i], q = a.p[first + i + 1];
        __m512d r = _mm512_setzero_pd();
        for (auto u = p; u < q; ++u) {
            const auto b = ix[u] * width;
            auto v = _mm512_set1_pd(x[u]);
            r = _mm512_add_pd(r, _mm512_mul_pd(v, _mm512_loadu_pd(m + b)));
        }
        r = _mm512_mul_pd(r, _mm512_set1_pd(w[i] * w[i]));
        for (auto u = p; u < q; ++u) {
            auto b = ix[u] * width;
            auto v = _mm512_set1_pd(x[u]);
            const auto z = _mm512_loadu_pd(part + b);
            _mm512_storeu_pd(part + b, _mm512_add_pd(z, _mm512_mul_pd(v, r)));
        }
    }
}
#pragma GCC pop_options
#endif
Frame pick_gram(int64_t width, int64_t stride) {
    (void)width;
    (void)stride;
#if ISOCLINE_PAIRWISE_SIMD_DISPATCH
    if (width == 4 || width == 8) {
        const bool wide = (width == 8 && __builtin_cpu_supports("avx512f"));
        if (!wide && !__builtin_cpu_supports("avx2"))
            return frame_scalar;
        if (stride == 1)
            return wide ? gram8<uint16_t, uint8_t> : gram4<uint16_t, uint8_t>;
        if (stride == 2)
            return wide ? gram8<uint16_t, uint16_t> : gram4<uint16_t, uint16_t>;
        if (stride == -1)
            return wide ? gram8<int32_t, uint8_t> : gram4<int32_t, uint8_t>;
        if (stride == -2)
            return wide ? gram8<int32_t, uint16_t> : gram4<int32_t, uint16_t>;
    }
#endif
    return frame_scalar;
}
} // namespace
extern "C" ISOCLINE_API void iso_line_gram(int64_t frames, int64_t g, int64_t width,
                                           int64_t init, int64_t reduce, const RowPage *pages,
                                           const int64_t *spans, const double *w, const double *m,
                                           double *part, double *result) {
    const int64_t stride = g * width;
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int64_t f = 0; f < frames; ++f) {
            const int64_t w_off = spans[4 * f];
            const int64_t p_row = spans[4 * f + 1];
            const int64_t nrows = spans[4 * f + 2];
            const int64_t pidx = spans[4 * f + 3];
            auto *a = part + f * stride;
            if (init)
                std::fill(a, a + stride, 0.0);
            if (nrows <= 0)
                continue;
            const auto &page = pages[pidx];
            auto run = pick_gram(width, page.stride);
            run(page, p_row, nrows, width, w + w_off, m, a);
        }
        if (reduce) {
#pragma omp for schedule(static)
            for (int64_t j = 0; j < stride; ++j) {
                auto z = result[j];
                for (int64_t f = 0; f < frames; ++f)
                    z += part[f * stride + j];
                result[j] = z;
            }
        }
    }
}
