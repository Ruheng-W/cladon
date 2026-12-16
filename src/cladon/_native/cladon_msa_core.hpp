#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <limits>
#include <tuple>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cladon {

static inline float fast_logaddexp(float a, float b) {
    if (a < -1e20f) return b;
    if (b < -1e20f) return a;
    float mx = a > b ? a : b;
    float diff = std::fabs(a - b);
    if (diff > 20.0f) return mx;
    return mx + std::log1pf(std::exp(-diff));
}

static inline float logaddexp3(float a, float b, float c) {
    return fast_logaddexp(fast_logaddexp(a, b), c);
}

static inline float logaddexp5(float a, float b, float c, float d, float e) {
    return fast_logaddexp(logaddexp3(a, b, c), fast_logaddexp(d, e));
}

// Sparse CSR row-major matrix of match posteriors P[L1 x L2]
struct SparsePost {
    int L1 = 0, L2 = 0;
    std::vector<int> row_ptr;   // size L1 + 1
    std::vector<int> col_idx;
    std::vector<float> vals;
    float logZ = 0.0f;
    float mean_max_p = 0.0f;
};

struct PairHMMParams {
    // 2-component bi-affine gap probabilities (short micro-indels + long loop/domain insertions)
    float delta1 = 0.030f;
    float eps1   = 0.68f;
    float delta2 = 0.006f;
    float eps2   = 0.94f;
};

// Continuous, strictly monotone, zero-tail-trim Karlin-Altschul Bayes-null scale solver:
// Finds the unique positive root beta in [BETA_LO, BETA_HI] of the strictly convex cumulant
// generating function f(beta) = log( (1/n) * sum_k exp(beta * s_k) ) = 0 over ALL sampled
// off-diagonal residue pairs (zero tail truncation, zero estimator cliff at mean == 0!).
// Behavior is globally continuous and monotone in the null mean:
//   - If f'(0) = mean >= 0 (positive drift): f(beta) > 0 for all beta > 0 -> smoothly approaches BETA_LO.
//   - If f(BETA_HI) <= 0 (all/nearly-all negative): smoothly saturates at BETA_HI.
//   - Otherwise unique root in (BETA_LO, BETA_HI) solved to 1e-6 by exact bisection.
static inline float solve_karlin_altschul_beta(const float* S_raw, int L1, int L2) {
    constexpr double BETA_LO = 0.15;
    constexpr double BETA_HI = 4.50;
    if (L1 <= 0 || L2 <= 0) return 1.0f;

    int step1 = std::max(1, L1 / 64);
    int step2 = std::max(1, L2 / 64);
    std::vector<double> vals;
    vals.reserve(4096);
    for (int i = 0; i < L1; i += step1) {
        const float* row = S_raw + (size_t)i * L2;
        for (int j = 0; j < L2; j += step2) {
            if (L1 > 20 && L2 > 20) {
                double rel_i = (double)i / L1;
                double rel_j = (double)j / L2;
                if (std::fabs(rel_i - rel_j) < 0.08) continue;
            }
            vals.push_back((double)row[j]);
        }
    }
    int n = (int)vals.size();
    if (n < 4) return 1.0f;

    double mx = vals[0];
    for (int k = 1; k < n; ++k) if (vals[k] > mx) mx = vals[k];

    auto eval_cgf = [&](double b) -> double {
        double shift = b * mx;
        double s0 = 0.0;
        for (int k = 0; k < n; ++k) s0 += std::exp(b * vals[k] - shift);
        return std::log(s0 / n) + shift;
    };

    double f_lo = eval_cgf(BETA_LO);
    if (f_lo >= 0.0) return (float)BETA_LO;
    double f_hi = eval_cgf(BETA_HI);
    if (f_hi <= 0.0) return (float)BETA_HI;

    // Exact bracketed bisection on strictly convex f(b): guaranteed global convergence & monotonicity!
    double lo = BETA_LO, hi = BETA_HI;
    for (int it = 0; it < 36; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_cgf(mid) < 0.0) lo = mid;
        else                     hi = mid;
        if (hi - lo < 1e-5) break;
    }
    return (float)(0.5 * (lo + hi));
}

// Compute time-calibrated multi-channel log-odds matrix S[L1 x L2] for protein or nucleotide sequences:
//   - Discrete CTMC sequence log-odds: log M_seq(t)[a_i, a_j]
//   - Exact Bayesian soft-3Di LLR:     log(q3_i^T M_3di(rho*t) q3_j)
//   - Exact Soding PSSM co-emission:   log(sum_a qp_i(a) * qp_j(a) / pi_a)
//   - Hyperspherical EBA bidirectional row/col Z-score on continuous pLM embeddings
//   - Calibrated to exact off-diagonal Karlin-Altschul Bayes-null scale E[exp(beta*S)] = 1
static void compute_multichannel_scores(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,          // [L, 20] or nullptr for DNA
    const float* zp_1, const float* zp_2,          // [L, D_emb] or nullptr for DNA
    const float* qp_1, const float* qp_2,          // [L, 20] or nullptr
    const float* M_seq, int A_dim,                 // [A_dim, A_dim] = P(t) * diag(pi)^{-1}
    const float* M_3di,                            // [20, 20] = P_3di(rho*t) * diag(pi_3di)^{-1} or nullptr
    int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    bool calibrate_ka,
    std::vector<float>& S_out,
    float* out_beta = nullptr
) {
    S_out.assign((size_t)L1 * L2, 0.0f);
    if (L1 <= 0 || L2 <= 0) {
        if (out_beta) *out_beta = 1.0f;
        return;
    }

    std::vector<float> logM_seq((size_t)A_dim * A_dim);
    for (int i = 0; i < A_dim * A_dim; ++i) {
        logM_seq[i] = std::log(std::max(M_seq[i], 1e-12f));
    }

    std::vector<float> V3;
    if (w_3di > 0.0f && q3_1 && q3_2 && M_3di) {
        V3.resize((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = q3_2 + (size_t)j * 20;
            float* vj = V3.data() + (size_t)j * 20;
            for (int s = 0; s < 20; ++s) {
                const float* mr = M_3di + (size_t)s * 20;
                float acc = 0.0f;
                for (int k = 0; k < 20; ++k) acc += mr[k] * qj[k];
                vj[s] = acc;
            }
        }
    }

    // Soding (2005) profile-profile co-emission kernel using LG stationary AA frequencies
    std::vector<float> Vp;
    if (w_pssm > 0.0f && qp_1 && qp_2 && A_dim == 20) {
        static constexpr float INV_PI_LG[20] = {
            1.0f/0.079066f, 1.0f/0.012937f, 1.0f/0.053052f, 1.0f/0.071586f, 1.0f/0.042302f,
            1.0f/0.057337f, 1.0f/0.022355f, 1.0f/0.062157f, 1.0f/0.064600f, 1.0f/0.099081f,
            1.0f/0.022951f, 1.0f/0.041977f, 1.0f/0.044040f, 1.0f/0.040767f, 1.0f/0.055941f,
            1.0f/0.061197f, 1.0f/0.053287f, 1.0f/0.069147f, 1.0f/0.012066f, 1.0f/0.034155f
        };
        Vp.resize((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = qp_2 + (size_t)j * 20;
            float* vj = Vp.data() + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) vj[a] = qj[a] * INV_PI_LG[a];
        }
    }

    // Hyperspherical cosine + EBA bidirectional row/col Z-score standardization on continuous pLM channel
    std::vector<float> S_eba;
    if (w_emb > 0.0f && zp_1 && zp_2 && D_emb > 0) {
        auto build_sphere = [&](int L, const float* zp) {
            std::vector<float> E((size_t)L * D_emb);
            for (int i = 0; i < L; ++i) {
                const float* zi = zp + (size_t)i * D_emb;
                float* dst = E.data() + (size_t)i * D_emb;
                float zn = 0.0f;
                for (int m = 0; m < D_emb; ++m) zn += zi[m] * zi[m];
                float izn = 1.0f / std::sqrt(std::max(zn, 1e-8f));
                for (int m = 0; m < D_emb; ++m) dst[m] = zi[m] * izn;
            }
            return E;
        };
        std::vector<float> E1 = build_sphere(L1, zp_1);
        std::vector<float> E2 = build_sphere(L2, zp_2);

        S_eba.resize((size_t)L1 * L2);
        std::vector<double> rsum(L1, 0.0), rsum2(L1, 0.0), csum(L2, 0.0), csum2(L2, 0.0);
        for (int i = 0; i < L1; ++i) {
            const float* e1 = E1.data() + (size_t)i * D_emb;
            float* srow = S_eba.data() + (size_t)i * L2;
            double rs = 0.0, rs2 = 0.0;
            for (int j = 0; j < L2; ++j) {
                const float* e2 = E2.data() + (size_t)j * D_emb;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int d = 0; d < D_emb; ++d) dot += e1[d] * e2[d];
                srow[j] = dot;
                double v = (double)dot;
                rs += v; rs2 += v * v;
                csum[j] += v; csum2[j] += v * v;
            }
            rsum[i] = rs; rsum2[i] = rs2;
        }
        std::vector<float> rmu(L1), rinv(L1), cmu(L2), cinv(L2);
        for (int i = 0; i < L1; ++i) {
            double m = rsum[i] / L2;
            double v = std::max(1e-6, rsum2[i] / L2 - m * m);
            rmu[i] = (float)m; rinv[i] = (float)(1.0 / std::sqrt(v));
        }
        for (int j = 0; j < L2; ++j) {
            double m = csum[j] / L1;
            double v = std::max(1e-6, csum2[j] / L1 - m * m);
            cmu[j] = (float)m; cinv[j] = (float)(1.0 / std::sqrt(v));
        }
        for (int i = 0; i < L1; ++i) {
            float* srow = S_eba.data() + (size_t)i * L2;
            float m1 = rmu[i], iv1 = rinv[i];
            for (int j = 0; j < L2; ++j) {
                float c = srow[j];
                srow[j] = 0.5f * ((c - m1) * iv1 + (c - cmu[j]) * cinv[j]) - 0.5f;
            }
        }
    }

    for (int i = 0; i < L1; ++i) {
        float* row = S_out.data() + (size_t)i * L2;
        int a1 = aa1[i];
        const float* lm_row = (a1 < A_dim) ? (logM_seq.data() + (size_t)a1 * A_dim) : nullptr;
        const float* q3i = V3.empty() ? nullptr : (q3_1 + (size_t)i * 20);
        const float* qpi = Vp.empty() ? nullptr : (qp_1 + (size_t)i * 20);
        const float* eba_row = S_eba.empty() ? nullptr : (S_eba.data() + (size_t)i * L2);

        for (int j = 0; j < L2; ++j) {
            float sc = 0.0f;
            if (w_seq > 0.0f && lm_row && aa2[j] < A_dim) {
                sc += w_seq * lm_row[aa2[j]];
            }
            if (q3i) {
                const float* vj = V3.data() + (size_t)j * 20;
                float d = 0.0f;
                #pragma omp simd reduction(+:d)
                for (int s = 0; s < 20; ++s) d += q3i[s] * vj[s];
                sc += w_3di * std::log(std::max(d, 1e-12f));
            }
            if (qpi) {
                const float* vj = Vp.data() + (size_t)j * 20;
                float d = 0.0f;
                #pragma omp simd reduction(+:d)
                for (int a = 0; a < 20; ++a) d += qpi[a] * vj[a];
                sc += w_pssm * std::log(std::max(d, 1e-12f));
            }
            if (eba_row) {
                sc += w_emb * eba_row[j];
            }
            row[j] = sc;
        }
    }

    float beta = 1.0f;
    if (calibrate_ka) {
        beta = solve_karlin_altschul_beta(S_out.data(), L1, L2);
        for (size_t idx = 0; idx < S_out.size(); ++idx) S_out[idx] *= beta;
    }
    if (out_beta) *out_beta = beta;
}

struct PairEMCounts {
    double m_to_m = 0.0;
    double m_to_g1 = 0.0;
    double g1_to_g1 = 0.0;
    double g1_to_m = 0.0;
    double m_to_g2 = 0.0;
    double g2_to_g2 = 0.0;
    double g2_to_m = 0.0;
};

// Global 5-state Bi-Affine Pair-HMM Forward-Backward (short micro-indels + long domain/loop indels).
// Handles empty sequences (L1 == 0 || L2 == 0) safely without out-of-bounds access.
static SparsePost run_biaffine_pair_hmm(
    const float* S, int L1, int L2,
    const PairHMMParams& prm,
    const float* coil1, const float* coil2,
    float prune_eta = 1e-3f,
    PairEMCounts* em_out = nullptr,
    const int* band_lo = nullptr,
    const int* band_hi = nullptr
) {
    SparsePost sp;
    sp.L1 = L1;
    sp.L2 = L2;
    sp.row_ptr.assign(L1 + 1, 0);
    if (L1 <= 0 || L2 <= 0) {
        return sp;
    }

    constexpr float NEG_INF = -1e30f;
    const int W = L2 + 1;
    const size_t SZ = (size_t)(L1 + 1) * W;

    float d1_base = std::clamp(prm.delta1, 1e-4f, 0.20f);
    float d2_base = std::clamp(prm.delta2, 1e-5f, 0.08f);
    float e1 = std::clamp(prm.eps1, 0.05f, 0.96f);
    float e2 = std::clamp(prm.eps2, 0.50f, 0.995f);

    float log_e1 = std::log(e1);
    float log_1me1 = std::log(1.0f - e1);
    float log_e2 = std::log(e2);
    float log_1me2 = std::log(1.0f - e2);

    std::vector<float> d1_i(L1 + 1), d2_i(L1 + 1), ld1_i(L1 + 1), ld2_i(L1 + 1);
    std::vector<float> d1_j(L2 + 1), d2_j(L2 + 1), ld1_j(L2 + 1), ld2_j(L2 + 1);
    for (int i = 0; i <= L1; ++i) {
        float c = (coil1 && i > 0) ? std::clamp(coil1[i - 1], 0.35f, 2.5f) : 1.0f;
        d1_i[i] = std::min(0.22f, d1_base * c);
        d2_i[i] = std::min(0.08f, d2_base * c);
        ld1_i[i] = std::log(d1_i[i]);
        ld2_i[i] = std::log(d2_i[i]);
    }
    for (int j = 0; j <= L2; ++j) {
        float c = (coil2 && j > 0) ? std::clamp(coil2[j - 1], 0.35f, 2.5f) : 1.0f;
        d1_j[j] = std::min(0.22f, d1_base * c);
        d2_j[j] = std::min(0.08f, d2_base * c);
        ld1_j[j] = std::log(d1_j[j]);
        ld2_j[j] = std::log(d2_j[j]);
    }
    // Symmetric normalized M->M probability so outgoing transitions from M(i-1,j-1) sum strictly to 1.0
    auto log_mm = [&](int i, int j) -> float {
        float stay = 1.0f - (d1_i[i] + d2_i[i] + d1_j[j] + d2_j[j]);
        return std::log(std::max(0.1f, stay));
    };

    std::vector<float> fM(SZ, NEG_INF), fI1(SZ, NEG_INF), fD1(SZ, NEG_INF), fI2(SZ, NEG_INF), fD2(SZ, NEG_INF);
    fM[0] = 0.0f;
    for (int i = 1; i <= L1; ++i) {
        fI1[(size_t)i * W] = ld1_i[1] + log_e1 * (i - 1);
        fI2[(size_t)i * W] = ld2_i[1] + log_e2 * (i - 1);
    }
    for (int j = 1; j <= L2; ++j) {
        fD1[j] = ld1_j[1] + log_e1 * (j - 1);
        fD2[j] = ld2_j[1] + log_e2 * (j - 1);
    }

    for (int i = 1; i <= L1; ++i) {
        int jlo = band_lo ? std::max(1, band_lo[i - 1] + 1) : 1;
        int jhi = band_hi ? std::min(L2, band_hi[i - 1] + 1) : L2;
        size_t r_cur = (size_t)i * W;
        size_t r_prv = (size_t)(i - 1) * W;
        const float* srow = S + (size_t)(i - 1) * L2;
        float li1 = ld1_i[i];
        float li2 = ld2_i[i];
        for (int j = jlo; j <= jhi; ++j) {
            size_t idx = r_cur + j;
            size_t idx_diag = r_prv + (j - 1);
            size_t idx_up   = r_prv + j;
            size_t idx_left = r_cur + (j - 1);

            float from_m  = fM[idx_diag]  + log_mm(i, j);
            float from_i1 = fI1[idx_diag] + log_1me1;
            float from_d1 = fD1[idx_diag] + log_1me1;
            float from_i2 = fI2[idx_diag] + log_1me2;
            float from_d2 = fD2[idx_diag] + log_1me2;
            fM[idx] = srow[j - 1] + logaddexp5(from_m, from_i1, from_d1, from_i2, from_d2);

            fI1[idx] = fast_logaddexp(fM[idx_up] + li1, fI1[idx_up] + log_e1);
            fI2[idx] = fast_logaddexp(fM[idx_up] + li2, fI2[idx_up] + log_e2);

            fD1[idx] = fast_logaddexp(fM[idx_left] + ld1_j[j], fD1[idx_left] + log_e1);
            fD2[idx] = fast_logaddexp(fM[idx_left] + ld2_j[j], fD2[idx_left] + log_e2);
        }
    }

    float logZ = logaddexp5(fM[SZ - 1], fI1[SZ - 1], fD1[SZ - 1], fI2[SZ - 1], fD2[SZ - 1]);

    std::vector<float> bM_nxt(W, NEG_INF), bI1_nxt(W, NEG_INF), bD1_nxt(W, NEG_INF), bI2_nxt(W, NEG_INF), bD2_nxt(W, NEG_INF);
    std::vector<float> bM_cur(W, NEG_INF), bI1_cur(W, NEG_INF), bD1_cur(W, NEG_INF), bI2_cur(W, NEG_INF), bD2_cur(W, NEG_INF);

    bM_nxt[L2] = bI1_nxt[L2] = bD1_nxt[L2] = bI2_nxt[L2] = bD2_nxt[L2] = 0.0f;
    for (int j = L2 - 1; j >= 0; --j) {
        float td1 = ld1_j[j + 1];
        float td2 = ld2_j[j + 1];
        bM_nxt[j]  = fast_logaddexp(td1 + bD1_nxt[j + 1], td2 + bD2_nxt[j + 1]);
        bD1_nxt[j] = log_e1 + bD1_nxt[j + 1];
        bD2_nxt[j] = log_e2 + bD2_nxt[j + 1];
    }

    std::vector<std::vector<std::pair<int, float>>> row_entries(L1);
    double sum_max_p = 0.0;
    double c_mm = 0, c_mg1 = 0, c_g1g1 = 0, c_g1m = 0, c_mg2 = 0, c_g2g2 = 0, c_g2m = 0;

    // Extract posteriors on row i = L1
    {
        int i = L1;
        int jlo = band_lo ? std::max(1, band_lo[i - 1] + 1) : 1;
        int jhi = band_hi ? std::min(L2, band_hi[i - 1] + 1) : L2;
        size_t r_cur = (size_t)i * W;
        float rmax = 0.0f;
        std::vector<std::pair<int, float>> tmp;
        for (int j = jlo; j <= jhi; ++j) {
            float lp = fM[r_cur + j] + bM_nxt[j] - logZ;
            if (lp > -14.0f) {
                float p = std::exp(lp);
                if (p > 1e-5f) {
                    tmp.push_back({j - 1, p});
                    if (p > rmax) rmax = p;
                }
            }
        }
        sum_max_p += rmax;
        row_entries[i - 1] = std::move(tmp);
    }

    for (int i = L1 - 1; i >= 1; --i) {
        std::fill(bM_cur.begin(), bM_cur.end(), NEG_INF);
        std::fill(bI1_cur.begin(), bI1_cur.end(), NEG_INF);
        std::fill(bD1_cur.begin(), bD1_cur.end(), NEG_INF);
        std::fill(bI2_cur.begin(), bI2_cur.end(), NEG_INF);
        std::fill(bD2_cur.begin(), bD2_cur.end(), NEG_INF);

        int jlo = band_lo ? std::max(1, band_lo[i - 1] + 1) : 1;
        int jhi = band_hi ? std::min(L2, band_hi[i - 1] + 1) : L2;
        const float* s_nxt = S + (size_t)i * L2;
        float li1_nxt = ld1_i[i + 1];
        float li2_nxt = ld2_i[i + 1];

        if (jhi == L2) {
            bM_cur[L2]  = fast_logaddexp(li1_nxt + bI1_nxt[L2], li2_nxt + bI2_nxt[L2]);
            bI1_cur[L2] = log_e1 + bI1_nxt[L2];
            bI2_cur[L2] = log_e2 + bI2_nxt[L2];
        }

        size_t r_cur = (size_t)i * W;
        for (int j = std::min(jhi, L2 - 1); j >= jlo; --j) {
            float m_diag = s_nxt[j] + bM_nxt[j + 1];
            float lm_nxt = log_mm(i + 1, j + 1);
            float td1 = ld1_j[j + 1];
            float td2 = ld2_j[j + 1];

            bM_cur[j]  = logaddexp5(lm_nxt + m_diag, li1_nxt + bI1_nxt[j], td1 + bD1_cur[j + 1], li2_nxt + bI2_nxt[j], td2 + bD2_cur[j + 1]);
            bI1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + bI1_nxt[j]);
            bD1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + bD1_cur[j + 1]);
            bI2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + bI2_nxt[j]);
            bD2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + bD2_cur[j + 1]);

            if (em_out) {
                size_t idx = r_cur + j;
                float fm = fM[idx];
                if (fm > NEG_INF * 0.5f) {
                    c_mm  += std::exp(std::min(0.0f, fm + lm_nxt + m_diag - logZ));
                    c_mg1 += std::exp(std::min(0.0f, fm + li1_nxt + bI1_nxt[j] - logZ))
                           + std::exp(std::min(0.0f, fm + td1 + bD1_cur[j + 1] - logZ));
                    c_mg2 += std::exp(std::min(0.0f, fm + li2_nxt + bI2_nxt[j] - logZ))
                           + std::exp(std::min(0.0f, fm + td2 + bD2_cur[j + 1] - logZ));
                }
                if (fI1[idx] > NEG_INF * 0.5f) {
                    c_g1g1 += std::exp(std::min(0.0f, fI1[idx] + log_e1 + bI1_nxt[j] - logZ));
                    c_g1m  += std::exp(std::min(0.0f, fI1[idx] + log_1me1 + m_diag - logZ));
                }
                if (fD1[idx] > NEG_INF * 0.5f) {
                    c_g1g1 += std::exp(std::min(0.0f, fD1[idx] + log_e1 + bD1_cur[j + 1] - logZ));
                    c_g1m  += std::exp(std::min(0.0f, fD1[idx] + log_1me1 + m_diag - logZ));
                }
                if (fI2[idx] > NEG_INF * 0.5f) {
                    c_g2g2 += std::exp(std::min(0.0f, fI2[idx] + log_e2 + bI2_nxt[j] - logZ));
                    c_g2m  += std::exp(std::min(0.0f, fI2[idx] + log_1me2 + m_diag - logZ));
                }
                if (fD2[idx] > NEG_INF * 0.5f) {
                    c_g2g2 += std::exp(std::min(0.0f, fD2[idx] + log_e2 + bD2_cur[j + 1] - logZ));
                    c_g2m  += std::exp(std::min(0.0f, fD2[idx] + log_1me2 + m_diag - logZ));
                }
            }
        }

        float rmax = 0.0f;
        std::vector<std::pair<int, float>> tmp;
        for (int j = jlo; j <= jhi; ++j) {
            float lp = fM[r_cur + j] + bM_cur[j] - logZ;
            if (lp > -14.0f) {
                float p = std::exp(lp);
                if (p > 1e-5f) {
                    tmp.push_back({j - 1, p});
                    if (p > rmax) rmax = p;
                }
            }
        }
        sum_max_p += rmax;
        row_entries[i - 1] = std::move(tmp);

        std::swap(bM_nxt, bM_cur);
        std::swap(bI1_nxt, bI1_cur);
        std::swap(bD1_nxt, bD1_cur);
        std::swap(bI2_nxt, bI2_cur);
        std::swap(bD2_nxt, bD2_cur);
    }

    if (em_out) {
        em_out->m_to_m  += c_mm;
        em_out->m_to_g1 += c_mg1;
        em_out->g1_to_g1 += c_g1g1;
        em_out->g1_to_m += c_g1m;
        em_out->m_to_g2 += c_mg2;
        em_out->g2_to_g2 += c_g2g2;
        em_out->g2_to_m += c_g2m;
    }

    sp.logZ = logZ;
    sp.mean_max_p = (float)(sum_max_p / L1);
    for (int i = 0; i < L1; ++i) {
        auto& vec = row_entries[i];
        if (!vec.empty()) {
            float tot = 0.0f;
            for (auto& kv : vec) tot += kv.second;
            if (vec.size() > 16) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float acc = 0.0f;
                size_t keep = 0;
                float target = tot * (1.0f - prune_eta);
                while (keep < vec.size() && (acc < target || keep < 4) && vec[keep].second >= 5e-4f) {
                    acc += vec[keep].second;
                    ++keep;
                }
                vec.resize(keep);
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            } else {
                vec.erase(std::remove_if(vec.begin(), vec.end(), [](const auto& kv){ return kv.second < 1e-3f; }), vec.end());
            }
            for (auto& kv : vec) {
                sp.col_idx.push_back(kv.first);
                sp.vals.push_back(kv.second);
            }
        }
        sp.row_ptr[i + 1] = (int)sp.col_idx.size();
    }
    return sp;
}

static SparsePost transpose_sparse(const SparsePost& A) {
    SparsePost T;
    T.L1 = A.L2;
    T.L2 = A.L1;
    T.logZ = A.logZ;
    T.mean_max_p = A.mean_max_p;
    T.row_ptr.assign(T.L1 + 1, 0);
    for (int c : A.col_idx) T.row_ptr[c + 1]++;
    for (int r = 0; r < T.L1; ++r) T.row_ptr[r + 1] += T.row_ptr[r];
    T.col_idx.resize(A.col_idx.size());
    T.vals.resize(A.vals.size());
    std::vector<int> cur = T.row_ptr;
    for (int r = 0; r < A.L1; ++r) {
        for (int p = A.row_ptr[r]; p < A.row_ptr[r + 1]; ++p) {
            int c = A.col_idx[p];
            int dst = cur[c]++;
            T.col_idx[dst] = r;
            T.vals[dst] = A.vals[p];
        }
    }
    return T;
}

static void pava_monotone_unit_step(
    const double* target, const double* weight, double* phi_out, int L
) {
    if (L <= 0) return;
    struct Block { double w_sum; double wy_sum; int start; int end; };
    std::vector<Block> stk;
    stk.reserve(L);
    for (int i = 0; i < L; ++i) {
        double w = std::max(weight[i], 1e-12);
        double y = target[i] - (double)i;
        stk.push_back({w, w * y, i, i});
        while (stk.size() >= 2) {
            auto& b2 = stk[stk.size() - 1];
            auto& b1 = stk[stk.size() - 2];
            if (b1.wy_sum / b1.w_sum > b2.wy_sum / b2.w_sum) {
                b1.w_sum  += b2.w_sum;
                b1.wy_sum += b2.wy_sum;
                b1.end     = b2.end;
                stk.pop_back();
            } else {
                break;
            }
        }
    }
    for (const auto& b : stk) {
        double val = b.wy_sum / b.w_sum;
        for (int i = b.start; i <= b.end; ++i) {
            phi_out[i] = val + (double)i;
        }
    }
}

struct SeriationResult {
    std::vector<std::vector<double>> phi;
    double mad_residual = 1.0;
    double rejected_weight_frac = 0.0;
};

static SeriationResult run_isotonic_seriation(
    int N,
    const std::vector<int>& lens,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<SparsePost>& posts,
    const std::vector<float>& edge_weights
) {
    SeriationResult res;
    res.phi.resize(N);
    for (int u = 0; u < N; ++u) {
        res.phi[u].resize(lens[u]);
        double mid = 0.5 * std::max(0, lens[u] - 1);
        for (int i = 0; i < lens[u]; ++i) res.phi[u][i] = (double)i - mid;
    }
    if (edges.empty()) return res;

    struct ResEdge { int other_seq; int other_pos; float base_w; };
    std::vector<std::vector<std::vector<ResEdge>>> adj(N);
    for (int u = 0; u < N; ++u) adj[u].resize(lens[u]);

    for (size_t e = 0; e < edges.size(); ++e) {
        int u = edges[e].first;
        int v = edges[e].second;
        float we = edge_weights[e];
        if (we <= 1e-4f || lens[u] <= 0 || lens[v] <= 0) continue;
        const auto& P = posts[e];
        for (int i = 0; i < P.L1; ++i) {
            for (int p = P.row_ptr[i]; p < P.row_ptr[i + 1]; ++p) {
                int j = P.col_idx[p];
                float w = we * P.vals[p];
                if (w > 1e-4f) {
                    adj[u][i].push_back({v, j, w});
                    adj[v][j].push_back({u, i, w});
                }
            }
        }
    }

    auto compute_mad = [&]() -> double {
        std::vector<double> rabs;
        rabs.reserve(4096);
        for (int u = 0; u < N; ++u) {
            if (lens[u] <= 0) continue;
            int step = std::max(1, lens[u] / 32);
            for (int i = 0; i < lens[u]; i += step) {
                double pu = res.phi[u][i];
                for (const auto& ed : adj[u][i]) {
                    if (ed.other_seq > u) rabs.push_back(std::fabs(pu - res.phi[ed.other_seq][ed.other_pos]));
                }
            }
        }
        if (rabs.empty()) return 1.0;
        std::nth_element(rabs.begin(), rabs.begin() + rabs.size()/2, rabs.end());
        return std::max(0.5, 1.4826 * rabs[rabs.size()/2]);
    };

    constexpr double EPS_TENSION = 1e-6;
    constexpr double HUBER_C = 1.345;
    constexpr double WELSCH_C = 2.9846;

    std::vector<std::vector<double>> phi_new(N);
    for (int u = 0; u < N; ++u) phi_new[u].resize(lens[u]);

    double sigma_mad = 4.0;
    for (int it = 0; it < 14; ++it) {
        if (it >= 2) sigma_mad = compute_mad();
        double delta_h = HUBER_C * sigma_mad;
        double max_diff = 0.0;

        #pragma omp parallel for schedule(dynamic) reduction(max:max_diff)
        for (int u = 0; u < N; ++u) {
            int L = lens[u];
            if (L <= 0) continue;
            std::vector<double> tgt(L, 0.0), wgt(L, 0.0);
            for (int i = 0; i < L; ++i) {
                double pu = res.phi[u][i];
                double sw = EPS_TENSION, sy = EPS_TENSION * pu;
                if (i > 0) { sw += EPS_TENSION; sy += EPS_TENSION * (res.phi[u][i - 1] + 1.0); }
                if (i + 1 < L) { sw += EPS_TENSION; sy += EPS_TENSION * (res.phi[u][i + 1] - 1.0); }
                for (const auto& ed : adj[u][i]) {
                    double pv = res.phi[ed.other_seq][ed.other_pos];
                    double r = std::fabs(pu - pv);
                    double hw = (it < 2 || r <= delta_h) ? 1.0 : (delta_h / r);
                    double w = (double)ed.base_w * hw;
                    sw += w;
                    sy += w * pv;
                }
                wgt[i] = sw;
                tgt[i] = sy / sw;
            }
            pava_monotone_unit_step(tgt.data(), wgt.data(), phi_new[u].data(), L);
            for (int i = 0; i < L; ++i) {
                double updated = 0.3 * res.phi[u][i] + 0.7 * phi_new[u][i];
                double d = std::fabs(updated - res.phi[u][i]);
                if (d > max_diff) max_diff = d;
                phi_new[u][i] = updated;
            }
        }
        double gsum = 0.0; size_t gcnt = 0;
        for (int u = 0; u < N; ++u) {
            for (int i = 1; i < lens[u]; ++i) {
                if (phi_new[u][i] < phi_new[u][i - 1] + 1.0) phi_new[u][i] = phi_new[u][i - 1] + 1.0;
            }
            for (double v : phi_new[u]) gsum += v;
            gcnt += lens[u];
        }
        double gmean = gsum / std::max<size_t>(1, gcnt);
        for (int u = 0; u < N; ++u) {
            for (int i = 0; i < lens[u]; ++i) res.phi[u][i] = phi_new[u][i] - gmean;
        }
        if (it >= 4 && max_diff < 0.05) break;
    }

    sigma_mad = compute_mad();
    double inv_2c2s2 = 1.0 / (2.0 * WELSCH_C * WELSCH_C * sigma_mad * sigma_mad);
    double tot_w = 0.0, rej_w = 0.0;
    for (int it = 0; it < 2; ++it) {
        tot_w = 0.0; rej_w = 0.0;
        #pragma omp parallel for schedule(dynamic) reduction(+:tot_w,rej_w)
        for (int u = 0; u < N; ++u) {
            int L = lens[u];
            if (L <= 0) continue;
            std::vector<double> tgt(L, 0.0), wgt(L, 0.0);
            for (int i = 0; i < L; ++i) {
                double pu = res.phi[u][i];
                double sw = EPS_TENSION, sy = EPS_TENSION * pu;
                for (const auto& ed : adj[u][i]) {
                    double pv = res.phi[ed.other_seq][ed.other_pos];
                    double r = pu - pv;
                    double mult = std::exp(-r * r * inv_2c2s2);
                    if (it == 1 && ed.other_seq > u) {
                        tot_w += ed.base_w;
                        if (mult < 0.05) rej_w += ed.base_w;
                    }
                    double w = (double)ed.base_w * mult;
                    sw += w;
                    sy += w * pv;
                }
                wgt[i] = sw;
                tgt[i] = sy / sw;
            }
            pava_monotone_unit_step(tgt.data(), wgt.data(), phi_new[u].data(), L);
        }
        res.phi = phi_new;
    }
    res.mad_residual = sigma_mad;
    res.rejected_weight_frac = (tot_w > 0.0) ? (rej_w / tot_w) : 0.0;
    return res;
}

static std::vector<SparsePost> run_sparse_consistency(
    int N,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<SparsePost>& posts,
    const std::vector<float>& edge_weights,
    float prune_eta = 1e-3f
) {
    int E = (int)edges.size();
    std::vector<SparsePost> posts_T(E);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < E; ++e) {
        posts_T[e] = transpose_sparse(posts[e]);
    }

    struct AdjEntry { int nbr; int edge_id; bool reversed; float w; };
    std::vector<std::vector<AdjEntry>> nbrs(N);
    for (int e = 0; e < E; ++e) {
        int u = edges[e].first, v = edges[e].second;
        float w = edge_weights[e];
        if (w <= 1e-4f || posts[e].L1 <= 0 || posts[e].L2 <= 0) continue;
        nbrs[u].push_back({v, e, false, w});
        nbrs[v].push_back({u, e, true,  w});
    }
    for (int u = 0; u < N; ++u) {
        std::sort(nbrs[u].begin(), nbrs[u].end(), [](const AdjEntry& a, const AdjEntry& b){ return a.nbr < b.nbr; });
    }

    std::vector<SparsePost> out(E);

    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < E; ++e) {
        int u = edges[e].first;
        int v = edges[e].second;
        const auto& Puv = posts[e];
        float w_direct = edge_weights[e];
        if (w_direct <= 1e-4f || Puv.L1 <= 0 || Puv.L2 <= 0) {
            out[e] = Puv;
            continue;
        }
        std::vector<std::tuple<int, const SparsePost*, const SparsePost*, float>> tris;
        const auto& Nu = nbrs[u];
        const auto& Nv = nbrs[v];
        size_t pu = 0, pv = 0;
        while (pu < Nu.size() && pv < Nv.size()) {
            if (Nu[pu].nbr == Nv[pv].nbr) {
                int x = Nu[pu].nbr;
                if (x != u && x != v) {
                    const SparsePost* Pux = Nu[pu].reversed ? &posts_T[Nu[pu].edge_id] : &posts[Nu[pu].edge_id];
                    const SparsePost* Pxv = Nv[pv].reversed ? &posts[Nv[pv].edge_id]   : &posts_T[Nv[pv].edge_id];
                    float w_tri = std::sqrt(Nu[pu].w * Nv[pv].w);
                    tris.push_back({x, Pux, Pxv, w_tri});
                }
                ++pu; ++pv;
            } else if (Nu[pu].nbr < Nv[pv].nbr) {
                ++pu;
            } else {
                ++pv;
            }
        }

        if (tris.empty()) {
            out[e] = Puv;
            continue;
        }

        float w_self = 2.0f * w_direct;
        float denom = w_self;
        for (const auto& t : tris) denom += std::get<3>(t);
        float inv_denom = 1.0f / denom;

        SparsePost res;
        res.L1 = Puv.L1;
        res.L2 = Puv.L2;
        res.logZ = Puv.logZ;
        res.row_ptr.resize(res.L1 + 1, 0);

        std::vector<float> acc(res.L2, 0.0f);
        std::vector<int> touched;
        touched.reserve(64);
        double sum_mx = 0.0;

        for (int i = 0; i < res.L1; ++i) {
            touched.clear();
            for (int p = Puv.row_ptr[i]; p < Puv.row_ptr[i + 1]; ++p) {
                int j = Puv.col_idx[p];
                if (acc[j] == 0.0f) touched.push_back(j);
                acc[j] += w_self * Puv.vals[p];
            }
            for (const auto& t : tris) {
                const SparsePost* Pux = std::get<1>(t);
                const SparsePost* Pxv = std::get<2>(t);
                float wt = std::get<3>(t);
                for (int p1 = Pux->row_ptr[i]; p1 < Pux->row_ptr[i + 1]; ++p1) {
                    int k = Pux->col_idx[p1];
                    float v1 = wt * Pux->vals[p1];
                    for (int p2 = Pxv->row_ptr[k]; p2 < Pxv->row_ptr[k + 1]; ++p2) {
                        int j = Pxv->col_idx[p2];
                        if (acc[j] == 0.0f) touched.push_back(j);
                        acc[j] += v1 * Pxv->vals[p2];
                    }
                }
            }
            std::vector<std::pair<int, float>> rowv;
            rowv.reserve(touched.size());
            float rtot = 0.0f, rmx = 0.0f;
            for (int j : touched) {
                float val = acc[j] * inv_denom;
                acc[j] = 0.0f;
                if (val >= 5e-4f) {
                    rowv.push_back({j, val});
                    rtot += val;
                    if (val > rmx) rmx = val;
                }
            }
            sum_mx += rmx;
            if (rowv.size() > 16) {
                std::sort(rowv.begin(), rowv.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float csum = 0.0f;
                size_t keep = 0;
                float tgt = rtot * (1.0f - prune_eta);
                while (keep < rowv.size() && (csum < tgt || keep < 4)) {
                    csum += rowv[keep].second;
                    ++keep;
                }
                rowv.resize(keep);
            }
            std::sort(rowv.begin(), rowv.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            for (const auto& kv : rowv) {
                res.col_idx.push_back(kv.first);
                res.vals.push_back(kv.second);
            }
            res.row_ptr[i + 1] = (int)res.col_idx.size();
        }
        res.mean_max_p = (res.L1 > 0) ? (float)(sum_mx / res.L1) : 0.0f;
        out[e] = std::move(res);
    }
    return out;
}

struct MEAAlignResult {
    std::vector<int> col_a;
    std::vector<int> col_b;
    double score = 0.0;
};

static MEAAlignResult mea_dp_align(
    const float* C, int M1, int M2,
    const int* band_lo = nullptr,
    const int* band_hi = nullptr,
    float tie_gap_open = -1e-4f
) {
    MEAAlignResult out;
    if (M1 == 0 && M2 == 0) return out;
    if (M1 == 0) {
        out.col_a.assign(M2, -1);
        out.col_b.resize(M2);
        std::iota(out.col_b.begin(), out.col_b.end(), 0);
        return out;
    }
    if (M2 == 0) {
        out.col_a.resize(M1);
        std::iota(out.col_a.begin(), out.col_a.end(), 0);
        out.col_b.assign(M1, -1);
        return out;
    }

    constexpr float NEG_INF = -1e30f;
    const int W = M2 + 1;
    std::vector<float> dp((size_t)(M1 + 1) * W, NEG_INF);
    std::vector<uint8_t> tb((size_t)(M1 + 1) * W, 0);

    dp[0] = 0.0f;
    for (int i = 1; i <= M1; ++i) { dp[(size_t)i * W] = tie_gap_open; tb[(size_t)i * W] = 2; }
    for (int j = 1; j <= M2; ++j) { dp[j] = tie_gap_open; tb[j] = 3; }

    for (int i = 1; i <= M1; ++i) {
        int jlo = band_lo ? std::max(1, band_lo[i - 1] + 1) : 1;
        int jhi = band_hi ? std::min(M2, band_hi[i - 1] + 1) : M2;
        size_t rc = (size_t)i * W;
        size_t rp = (size_t)(i - 1) * W;
        const float* crow = C + (size_t)(i - 1) * M2;
        for (int j = jlo; j <= jhi; ++j) {
            float v_diag = dp[rp + (j - 1)] + crow[j - 1];
            float v_up   = dp[rp + j] + (tb[rp + j] == 2 ? 0.0f : tie_gap_open);
            float v_left = dp[rc + (j - 1)] + (tb[rc + (j - 1)] == 3 ? 0.0f : tie_gap_open);

            float best = v_diag;
            uint8_t dir = 1;
            if (v_up > best) { best = v_up; dir = 2; }
            if (v_left > best) { best = v_left; dir = 3; }
            dp[rc + j] = best;
            tb[rc + j] = dir;
        }
    }

    out.score = (double)dp[(size_t)M1 * W + M2];
    int i = M1, j = M2;
    while (i > 0 || j > 0) {
        uint8_t d = tb[(size_t)i * W + j];
        if (d == 1 && i > 0 && j > 0) {
            out.col_a.push_back(i - 1);
            out.col_b.push_back(j - 1);
            --i; --j;
        } else if (d == 2 && i > 0) {
            out.col_a.push_back(i - 1);
            out.col_b.push_back(-1);
            --i;
        } else if (j > 0) {
            out.col_a.push_back(-1);
            out.col_b.push_back(j - 1);
            --j;
        } else {
            out.col_a.push_back(i - 1);
            out.col_b.push_back(-1);
            --i;
        }
    }
    std::reverse(out.col_a.begin(), out.col_a.end());
    std::reverse(out.col_b.begin(), out.col_b.end());
    return out;
}

} // namespace cladon
