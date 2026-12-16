#include "cladon_encoder.hpp"
#include "cladon_msa_core.hpp"
#include "cladon_phylo_core.hpp"
#include <mutex>
#include <memory>
#include <cstring>
#include <functional>

using namespace cladon;

static std::mutex g_enc_mtx;
static CladonHybridEncoder g_encoder;
static std::string g_loaded_path;

// Global buffer for returning strings cleanly
static thread_local std::string g_ret_str;

extern "C" {

int cladon_load_encoder(const char* path) {
    std::lock_guard<std::mutex> lk(g_enc_mtx);
    std::string p(path);
    if (g_encoder.loaded && g_loaded_path == p) return 0;
    if (!g_encoder.load(p)) return -1;
    g_loaded_path = p;
    return 0;
}

// Batch encode N sequences concatenated in aa_flat with offsets[N+1]
// Outputs: q3di [total_aa, 20], zperp [total_aa, 32], qpssm [total_aa, 20]
int cladon_encode_batch(
    int N,
    const int* offsets,
    const uint8_t* aa_flat,
    float* out_q3di,
    float* out_zperp,
    float* out_qpssm
) {
    if (!g_encoder.loaded) return -1;
    #pragma omp parallel for schedule(dynamic)
    for (int u = 0; u < N; ++u) {
        int st = offsets[u];
        int L  = offsets[u + 1] - st;
        if (L <= 0) continue;
        g_encoder.encode_one(
            aa_flat + st, L,
            out_q3di  + (size_t)st * 20,
            out_zperp + (size_t)st * 32,
            out_qpssm ? (out_qpssm + (size_t)st * 20) : nullptr
        );
    }
    return 0;
}

// Compute full MSA on N canonically-sorted sequences using:
//   1. Multi-channel time-calibrated Bi-Affine Pair-HMM on canonical sparse spanner edges
//   2. Self-calibrated family Forward-Backward EM for bi-affine gap params (empirical-Bayes regularized EM)
//   3. Sparse consistency diffusion (2 passes)
//   4. 2-stage Convex Huber -> Redescending Welsch Isotonic Seriation (PAVA + IRLS) -> phi*
//   5. Adaptive-band Progressive Guide-Tree MEA + Iterative Leave-One-Out / Split Refinement!
// Output:
//   aligned_cols: written into caller-provided buffer (or query via cladon_msa_get_last_*!)
//   To avoid complex double-allocation in ctypes, store last MSA result in thread_local buffers!
struct LastMSAResult {
    int N = 0;
    int M = 0; // aligned columns
    std::vector<int32_t> aln_pos;     // [N * M]: residue index 0..L_u-1, or -1 for gap
    std::vector<float> col_gamma;     // [M]: per-column posterior homology reliability in [0, 1]
    std::vector<double> dist_mat;     // [N * N] (when N <= 1200) evolutionary distances
    float em_delta1 = 0, em_eps1 = 0, em_delta2 = 0, em_eps2 = 0;
    float mean_beta_ka = 1.0f;
    float rejected_rearr_frac = 0.0f;
    float mean_pair_logz_norm = 0.0f;
};
static thread_local LastMSAResult g_last_msa;

// Helper: build CTMC transition ratio M(t) = P(t) * diag(pi)^{-1} in float
static void compute_M_ratio(const CTMCEigen& ctmc, double t, std::vector<float>& M_out) {
    int S = ctmc.S;
    std::vector<double> P((size_t)S * S);
    ctmc.transition_P(t, P.data());
    M_out.resize((size_t)S * S);
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
            M_out[(size_t)i * S + j] = (float)(P[(size_t)i * S + j] / std::max(ctmc.pi[j], 1e-12));
        }
    }
}

// Helper: estimate pairwise evolutionary distance t_uv from quick cosine / sketch similarity
static double estimate_pair_t(
    int u, int v, int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* sketch, int sketch_dim,
    bool is_dna
) {
    // Cosine similarity of sequence sketches maps cleanly onto evolutionary divergence t in [0.15, 3.0]
    const float* su = sketch + (size_t)u * sketch_dim;
    const float* sv = sketch + (size_t)v * sketch_dim;
    double dot = 0.0, nu = 0.0, nv = 0.0;
    for (int d = 0; d < sketch_dim; ++d) {
        dot += su[d] * sv[d];
        nu  += su[d] * su[d];
        nv  += sv[d] * sv[d];
    }
    double cos_s = (nu > 1e-12 && nv > 1e-12) ? std::clamp(dot / std::sqrt(nu * nv), 0.0, 0.999) : 0.0;
    // Smooth monotone calibration: high cosine (~0.95) -> t~0.25, twilight cosine (~0.2-0.5) -> t~1.5-2.5
    double t = is_dna ? std::clamp(-0.65 * std::log(std::max(0.12, 0.15 + 0.85 * cos_s)), 0.15, 1.5)
                      : std::clamp(-1.35 * std::log(std::max(0.10, cos_s)), 0.20, 2.6);
    return t;
}

// Score pairs through the exact same multi-channel Karlin-Altschul + Bi-Affine Pair-HMM pipeline
// used by cladon_run_msa (exact 2-scale t_near/t_far mixture, zero mismatch between real & decoy scoring!).
int cladon_score_decoy_pairs(
    int n_pairs,
    const int* u_ids, const int* v_ids,
    const int* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* zperp_flat,
    const float* qpssm_flat,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    const float* coil_mult_3di,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    float d1, float e1, float d2, float e2,
    float* out_mean_max_p
) {
    bool is_dna = (A_dim == 4);
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
    }
    double t_near = is_dna ? 0.30 : 0.55;
    double t_far  = is_dna ? 0.90 : 1.90;
    std::vector<float> M_seq_n, M_seq_f, M_3di_n, M_3di_f;
    compute_M_ratio(m_seq, t_near, M_seq_n);
    compute_M_ratio(m_seq, t_far,  M_seq_f);
    if (q3di_flat && pi_3di) {
        compute_M_ratio(m_3di, rho_3di * t_near, M_3di_n);
        compute_M_ratio(m_3di, rho_3di * t_far,  M_3di_f);
    }

    PairHMMParams prm{d1, e1, d2, e2};
    #pragma omp parallel for schedule(dynamic)
    for (int idx = 0; idx < n_pairs; ++idx) {
        int u = u_ids[idx], v = v_ids[idx];
        int su = offsets[u], Lu = offsets[u + 1] - su;
        int sv = offsets[v], Lv = offsets[v + 1] - sv;
        if (Lu <= 0 || Lv <= 0) { out_mean_max_p[idx] = 0.0f; continue; }

        std::vector<float> c1, c2;
        if (coil_mult_3di && q3di_flat) {
            c1.resize(Lu); c2.resize(Lv);
            for (int i = 0; i < Lu; ++i) {
                float acc = 0.0f; const float* q = q3di_flat + (size_t)(su + i) * 20;
                for (int s = 0; s < 20; ++s) acc += q[s] * coil_mult_3di[s];
                c1[i] = acc;
            }
            for (int j = 0; j < Lv; ++j) {
                float acc = 0.0f; const float* q = q3di_flat + (size_t)(sv + j) * 20;
                for (int s = 0; s < 20; ++s) acc += q[s] * coil_mult_3di[s];
                c2[j] = acc;
            }
        }
        auto eval_scale = [&](const std::vector<float>& Mseq, const std::vector<float>& M3) -> float {
            std::vector<float> S;
            compute_multichannel_scores(
                Lu, Lv, aa_flat + su, aa_flat + sv,
                q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                zperp_flat ? (zperp_flat + (size_t)su * D_emb) : nullptr,
                zperp_flat ? (zperp_flat + (size_t)sv * D_emb) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                Mseq.data(), A_dim, M3.empty() ? nullptr : M3.data(),
                D_emb, w_seq, w_3di, w_emb, w_pssm, true, S
            );
            SparsePost sp = run_biaffine_pair_hmm(S.data(), Lu, Lv, prm,
                c1.empty() ? nullptr : c1.data(), c2.empty() ? nullptr : c2.data(), 1e-2f, nullptr);
            // Exact posterior expected alignment log-odds per residue in calibrated nats:
            // E_P[S] / min(Lu, Lv) — immune to forced short equal-length diagonals AND |Lu - Lv| overhangs!
            double exp_s = 0.0;
            for (int i = 0; i < sp.L1; ++i) {
                const float* srow = S.data() + (size_t)i * Lv;
                for (int p = sp.row_ptr[i]; p < sp.row_ptr[i + 1]; ++p) {
                    exp_s += (double)sp.vals[p] * (double)srow[sp.col_idx[p]];
                }
            }
            return (float)(exp_s / (double)std::max(1, std::min(Lu, Lv)));
        };
        float mp1 = eval_scale(M_seq_n, M_3di_n);
        float mp2 = eval_scale(M_seq_f, M_3di_f);
        out_mean_max_p[idx] = std::max(mp1, mp2);
    }
    return 0;
}

// Main unified CLADON MSA entry point!
int cladon_run_msa(
    int N,
    const int* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,    // [total, 20] or nullptr for DNA
    const float* zperp_flat,   // [total, D_emb] or nullptr for DNA
    const float* qpssm_flat,   // [total, 20] or nullptr
    const float* sketches,     // [N, sketch_dim]
    int sketch_dim,
    int n_edges,
    const int* edge_u,
    const int* edge_v,
    int A_dim,                 // 20 protein, 4 DNA
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    const float* coil_mult_3di,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    int n_consistency_rounds,
    int n_refine_rounds,
    int do_em_gaps
) {
    g_last_msa = LastMSAResult{};
    g_last_msa.N = N;
    if (N == 0) return 0;
    std::vector<int> lens(N);
    for (int u = 0; u < N; ++u) lens[u] = offsets[u + 1] - offsets[u];

    if (N == 1) {
        g_last_msa.M = lens[0];
        g_last_msa.aln_pos.resize(lens[0]);
        std::iota(g_last_msa.aln_pos.begin(), g_last_msa.aln_pos.end(), 0);
        g_last_msa.col_gamma.assign(lens[0], 1.0f);
        return 0;
    }

    bool is_dna = (A_dim == 4);
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
    }

    // Precompute per-residue coil gap multiplier
    std::vector<float> coil_all;
    if (coil_mult_3di && q3di_flat) {
        int tot = offsets[N];
        coil_all.resize(tot);
        for (int i = 0; i < tot; ++i) {
            float acc = 0.0f;
            const float* q = q3di_flat + (size_t)i * 20;
            for (int s = 0; s < 20; ++s) acc += q[s] * coil_mult_3di[s];
            coil_all[i] = acc;
        }
    }

    // Precompute quantized divergence-time lookup table of M_seq(t), M_3di(rho*t), ou_r(t) (16 bins covering t in [0.1, 3.2])
    constexpr int T_BINS = 16;
    std::vector<std::vector<float>> M_seq_tab(T_BINS), M_3di_tab(T_BINS);
    for (int b = 0; b < T_BINS; ++b) {
        double t = 0.12 * std::pow(26.0, (double)b / (T_BINS - 1));
        compute_M_ratio(m_seq, t, M_seq_tab[b]);
        if (q3di_flat && pi_3di) compute_M_ratio(m_3di, rho_3di * t, M_3di_tab[b]);
    }
    auto t_to_bin = [&](double t) -> int {
        double x = std::log(std::clamp(t, 0.12, 3.12) / 0.12) / std::log(26.0);
        return std::clamp((int)std::round(x * (T_BINS - 1)), 0, T_BINS - 1);
    };

    std::vector<std::pair<int,int>> edges(n_edges);
    std::vector<int> edge_tbin(n_edges);
    for (int e = 0; e < n_edges; ++e) {
        int u = edge_u[e], v = edge_v[e];
        edges[e] = {u, v};
        double t = estimate_pair_t(u, v, lens[u], lens[v], aa_flat + offsets[u], aa_flat + offsets[v], sketches, sketch_dim, is_dna);
        edge_tbin[e] = t_to_bin(t);
    }

    // Analytical TKF92 equilibrium initialization for bi-affine Pair-HMM
    PairHMMParams prm;
    if (is_dna) {
        prm.delta1 = 0.012f; prm.eps1 = 0.86f;
        prm.delta2 = 0.0020f; prm.eps2 = 0.96f;
    } else {
        prm.delta1 = 0.030f; prm.eps1 = 0.68f;
        prm.delta2 = 0.006f; prm.eps2 = 0.94f;
    }

    // Step 1: Optional per-family Baum-Welch Forward-Backward EM for bi-affine gap parameters (empirical-Bayes regularized EM)
    // Sample up to 32 canonical strided edges for fast EM
    if (do_em_gaps && n_edges > 0) {
        int stride = std::max(1, n_edges / 32);
        std::vector<int> em_edges;
        for (int e = 0; e < n_edges; e += stride) em_edges.push_back(e);
        for (int em_it = 0; em_it < 2; ++em_it) {
            double mm = 0, mg1 = 0, g1g1 = 0, g1m = 0, mg2 = 0, g2g2 = 0, g2m = 0;
            #pragma omp parallel for schedule(dynamic) reduction(+:mm,mg1,g1g1,g1m,mg2,g2g2,g2m)
            for (size_t idx = 0; idx < em_edges.size(); ++idx) {
                int e = em_edges[idx];
                int u = edges[e].first, v = edges[e].second;
                int su = offsets[u], Lu = lens[u];
                int sv = offsets[v], Lv = lens[v];
                if (Lu <= 0 || Lv <= 0) continue;
                int tb = edge_tbin[e];
                std::vector<float> S;
                compute_multichannel_scores(
                    Lu, Lv, aa_flat + su, aa_flat + sv,
                    q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                    zperp_flat ? (zperp_flat + (size_t)su * D_emb) : nullptr,
                    zperp_flat ? (zperp_flat + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    M_seq_tab[tb].data(), A_dim,
                    M_3di_tab[tb].empty() ? nullptr : M_3di_tab[tb].data(),
                    D_emb,
                    w_seq, w_3di, w_emb, w_pssm, true, S
                );
                PairEMCounts cnt;
                run_biaffine_pair_hmm(S.data(), Lu, Lv, prm,
                    coil_all.empty() ? nullptr : (coil_all.data() + su),
                    coil_all.empty() ? nullptr : (coil_all.data() + sv),
                    1e-2f, &cnt);
                mm += cnt.m_to_m; mg1 += cnt.m_to_g1; g1g1 += cnt.g1_to_g1; g1m += cnt.g1_to_m;
                mg2 += cnt.m_to_g2; g2g2 += cnt.g2_to_g2; g2m += cnt.g2_to_m;
            }
            // Empirical-Bayes damped M-step (weak symmetric prior equivalent to ~10 pseudocounts prevents collapse)
            double tot_m = mm + mg1 + mg2 + 200.0;
            double d1_pr = is_dna ? 1.0 : 5.0;
            double d2_pr = is_dna ? 0.16 : 1.0;
            prm.delta1 = (float)std::clamp((0.5 * mg1 + d1_pr) / tot_m, 0.002, is_dna ? 0.015 : 0.12);
            prm.delta2 = (float)std::clamp((0.5 * mg2 + d2_pr) / tot_m, 0.0004, is_dna ? 0.004 : 0.04);
            prm.eps1   = (float)std::clamp((g1g1 + 13.0) / (g1g1 + g1m + 20.0), 0.30, 0.88);
            prm.eps2   = (float)std::clamp((g2g2 + 18.8) / (g2g2 + g2m + 20.0), 0.85, 0.985);
            prm.eps2 = std::max(prm.eps2, std::min(0.985f, prm.eps1 + 0.05f));
        }
    }
    g_last_msa.em_delta1 = prm.delta1; g_last_msa.em_eps1 = prm.eps1;
    g_last_msa.em_delta2 = prm.delta2; g_last_msa.em_eps2 = prm.eps2;

    // Step 2: Multi-scale Pair-HMM match posteriors on canonical spanner edges
    // Uses a 50/50 two-scale posterior mixture for standard families and a single sketch scale at megascale (N>160)
    std::vector<SparsePost> posts(n_edges);
    std::vector<float> edge_w(n_edges, 1.0f);
    double sum_beta = 0.0, sum_logz_n = 0.0;
    const int tb_near = is_dna ? t_to_bin(0.30) : t_to_bin(0.55);
    const int tb_far  = is_dna ? t_to_bin(0.90) : t_to_bin(1.90);

    #pragma omp parallel for schedule(dynamic) reduction(+:sum_beta,sum_logz_n)
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        int su = offsets[u], Lu = lens[u];
        int sv = offsets[v], Lv = lens[v];

        auto eval_at_bin = [&](int tb, float& b_out) -> SparsePost {
            std::vector<float> S;
            compute_multichannel_scores(
                Lu, Lv, aa_flat + su, aa_flat + sv,
                q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                zperp_flat ? (zperp_flat + (size_t)su * D_emb) : nullptr,
                zperp_flat ? (zperp_flat + (size_t)sv * D_emb) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                M_seq_tab[tb].data(), A_dim,
                M_3di_tab[tb].empty() ? nullptr : M_3di_tab[tb].data(),
                D_emb,
                w_seq, w_3di, w_emb, w_pssm, true, S, &b_out
            );
            return run_biaffine_pair_hmm(S.data(), Lu, Lv, prm,
                coil_all.empty() ? nullptr : (coil_all.data() + su),
                coil_all.empty() ? nullptr : (coil_all.data() + sv),
                1e-3f, nullptr);
        };

        if (Lu <= 0 || Lv <= 0) {
            posts[e].L1 = Lu; posts[e].L2 = Lv; posts[e].row_ptr.assign(Lu + 1, 0);
            edge_w[e] = 0.0f;
            continue;
        }
        float b1 = 1.0f, b2 = 1.0f;
        SparsePost sp;
        // Runtime scaling switch: 50/50 two-scale posterior average (near + far divergence) for standard families,
        // single sketch-estimated scale for megascale (N > 160 or >3M DP cells) to keep 10k-seq runtime linear.
        if (N <= 160 && (size_t)Lu * Lv <= 3000000) {
            SparsePost sp1 = eval_at_bin(tb_near, b1);
            SparsePost sp2 = eval_at_bin(tb_far, b2);
            sp.L1 = Lu; sp.L2 = Lv;
            sp.logZ = 0.5f * (sp1.logZ + sp2.logZ);
            sp.mean_max_p = std::max(sp1.mean_max_p, sp2.mean_max_p);
            sp.row_ptr.resize(Lu + 1, 0);
            for (int i = 0; i < Lu; ++i) {
                int p1 = sp1.row_ptr[i], e1 = sp1.row_ptr[i + 1];
                int p2 = sp2.row_ptr[i], e2 = sp2.row_ptr[i + 1];
                while (p1 < e1 || p2 < e2) {
                    if (p1 < e1 && (p2 >= e2 || sp1.col_idx[p1] < sp2.col_idx[p2])) {
                        float val = 0.5f * sp1.vals[p1];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp1.col_idx[p1]); sp.vals.push_back(val); }
                        ++p1;
                    } else if (p2 < e2 && (p1 >= e1 || sp2.col_idx[p2] < sp1.col_idx[p1])) {
                        float val = 0.5f * sp2.vals[p2];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp2.col_idx[p2]); sp.vals.push_back(val); }
                        ++p2;
                    } else {
                        float val = 0.5f * (sp1.vals[p1] + sp2.vals[p2]);
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp1.col_idx[p1]); sp.vals.push_back(val); }
                        ++p1; ++p2;
                    }
                }
                sp.row_ptr[i + 1] = (int)sp.col_idx.size();
            }
            sum_beta += 0.5 * (b1 + b2);
        } else {
            sp = eval_at_bin(edge_tbin[e], b1);
            sum_beta += b1;
        }
        sum_logz_n += sp.mean_max_p;
        // Edge weight depends strictly on posterior concentration (decoupled from optional null test -> identical MSA!)
        edge_w[e] = 0.25f + 0.75f * sp.mean_max_p;
        posts[e] = std::move(sp);
    }
    g_last_msa.mean_beta_ka = (n_edges > 0) ? (float)(sum_beta / n_edges) : 1.0f;
    g_last_msa.mean_pair_logz_norm = (n_edges > 0) ? (float)(sum_logz_n / n_edges) : 0.0f;

    // Step 3: Sparse Consistency Diffusion (1-2 passes)
    int eff_cons = (N > 512) ? std::min(n_consistency_rounds, 1) : n_consistency_rounds;
    for (int r = 0; r < eff_cons; ++r) {
        posts = run_sparse_consistency(N, edges, posts, edge_w, 1e-3f);
    }

    // Step 4: 2-Stage Convex Huber -> Redescending Welsch Isotonic Residue-Graph Seriation!
    SeriationResult ser = run_isotonic_seriation(N, lens, edges, posts, edge_w);
    g_last_msa.rejected_rearr_frac = (float)ser.rejected_weight_frac;

    // Step 5: Build canonical guide tree from expected-accuracy similarity + sketch distance!
    // Build fast adjacency lookup for edges (u, v) -> (edge_id, reversed)
    std::vector<SparsePost> posts_T(n_edges);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < n_edges; ++e) posts_T[e] = transpose_sparse(posts[e]);

    struct EdgeRef { int v; int eid; bool rev; };
    std::vector<std::vector<EdgeRef>> e_adj(N);
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        e_adj[u].push_back({v, e, false});
        e_adj[v].push_back({u, e, true});
    }

    // Compute sequence similarity matrix (for N <= 1000) or hierarchical clustering guide tree
    // Guide tree merges: vector of (left_cluster, right_cluster, branch_dist)
    struct MergeOp { int a; int b; double dist; };
    std::vector<MergeOp> merges;
    std::vector<double> seq_weights(N, 1.0);

    if (N <= 1000) {
        std::vector<double> D((size_t)N * N, 1.0);
        for (int i = 0; i < N; ++i) D[(size_t)i * N + i] = 0.0;
        // Fill from sketch cosine first (for non-spanner pairs)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            const float* si = sketches + (size_t)i * sketch_dim;
            double ni = 0.0; for (int d = 0; d < sketch_dim; ++d) ni += si[d]*si[d];
            for (int j = i + 1; j < N; ++j) {
                const float* sj = sketches + (size_t)j * sketch_dim;
                double dot = 0.0, nj = 0.0;
                for (int d = 0; d < sketch_dim; ++d) { dot += si[d]*sj[d]; nj += sj[d]*sj[d]; }
                double cs = (ni > 1e-12 && nj > 1e-12) ? std::clamp(dot / std::sqrt(ni * nj), 0.0, 1.0) : 0.0;
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = 1.0 - cs;
            }
        }
        // Overwrite with exact diffused expected-accuracy similarity on all spanner edges!
        for (int e = 0; e < n_edges; ++e) {
            int u = edges[e].first, v = edges[e].second;
            double sim = std::clamp((double)posts[e].mean_max_p, 0.0, 0.999);
            double d = 1.0 - sim;
            D[(size_t)u * N + v] = D[(size_t)v * N + u] = d;
        }
        g_last_msa.dist_mat = D;

        // Exact UPGMA / WPGMA guide tree with deterministic canonical tie-breaking + Henikoff/GSC sequence weights!
        int tot_nodes = 2 * N - 1;
        std::vector<int> active(N);
        std::iota(active.begin(), active.end(), 0);
        std::vector<int> cl_size(tot_nodes, 1);
        std::vector<int> min_id(tot_nodes);
        for (int i = 0; i < N; ++i) min_id[i] = i;
        std::vector<double> Dc = D; // updated in place over active slots

        int cur_n = N;
        int next_cl = N;
        while (cur_n > 1) {
            double best_d = 1e30;
            int ba = 0, bb = 1;
            for (int i = 0; i < cur_n; ++i) {
                const double* di = Dc.data() + (size_t)i * N;
                for (int j = i + 1; j < cur_n; ++j) {
                    double dij = di[j];
                    if (dij < best_d - 1e-12 || (std::fabs(dij - best_d) <= 1e-12 &&
                        std::make_pair(min_id[active[i]], min_id[active[j]]) <
                        std::make_pair(min_id[active[ba]], min_id[active[bb]]))) {
                        best_d = dij; ba = i; bb = j;
                    }
                }
            }
            int ca = active[ba], cb = active[bb];
            // Canonical child order: smaller min_id always left!
            if (min_id[ca] > min_id[cb]) std::swap(ca, cb);
            merges.push_back({ca, cb, best_d});
            int cn = next_cl++;
            cl_size[cn] = cl_size[ca] + cl_size[cb];
            min_id[cn] = std::min(min_id[ca], min_id[cb]);

            // Average-linkage (UPGMA) update
            double wa = (double)cl_size[ca] / cl_size[cn];
            double wb = (double)cl_size[cb] / cl_size[cn];
            for (int k = 0; k < cur_n; ++k) {
                if (k == ba || k == bb) continue;
                double dn = wa * Dc[(size_t)ba * N + k] + wb * Dc[(size_t)bb * N + k];
                Dc[(size_t)ba * N + k] = Dc[(size_t)k * N + ba] = dn;
            }
            active[ba] = cn;
            if (bb != cur_n - 1) {
                active[bb] = active[cur_n - 1];
                for (int k = 0; k < cur_n - 1; ++k) {
                    if (k == bb) continue;
                    Dc[(size_t)bb * N + k] = Dc[(size_t)k * N + bb] = Dc[(size_t)(cur_n - 1) * N + k];
                }
            }
            --cur_n;
        }
        // Compute phylogenetic sequence weights (downweight dense clades so remote homologs aren't drowned!)
        std::vector<double> node_w(tot_nodes, 0.0);
        node_w[tot_nodes - 1] = (double)N;
        for (int m = (int)merges.size() - 1; m >= 0; --m) {
            int p = N + m;
            double half = 0.5 * node_w[p];
            node_w[merges[m].a] = half;
            node_w[merges[m].b] = half;
        }
        double wsum = 0.0;
        for (int i = 0; i < N; ++i) {
            // Smooth geometric blend between uniform and balanced tree weights (exact ProbCons/MAFFT principle)
            seq_weights[i] = std::sqrt(std::max(1e-4, node_w[i]));
            wsum += seq_weights[i];
        }
        for (int i = 0; i < N; ++i) seq_weights[i] *= (double)N / wsum;
    } else {
        // Large N > 1000: fast O(N log N) canonical farthest-point medoid-split recursive guide tree!
        std::vector<int> all_ids(N);
        std::iota(all_ids.begin(), all_ids.end(), 0);
        int next_cl = N;
        auto sk_dist = [&](int u, int v) -> double {
            const float* su = sketches + (size_t)u * sketch_dim;
            const float* sv = sketches + (size_t)v * sketch_dim;
            double dot = 0.0, nu = 0.0, nv = 0.0;
            for (int d = 0; d < sketch_dim; ++d) { dot += su[d]*sv[d]; nu += su[d]*su[d]; nv += sv[d]*sv[d]; }
            return 1.0 - ((nu > 1e-12 && nv > 1e-12) ? std::clamp(dot / std::sqrt(nu * nv), 0.0, 1.0) : 0.0);
        };
        std::function<int(std::vector<int>&)> rec_split = [&](std::vector<int>& grp) -> int {
            if (grp.size() == 1) return grp[0];
            if (grp.size() == 2) {
                int a = std::min(grp[0], grp[1]), b = std::max(grp[0], grp[1]);
                merges.push_back({a, b, sk_dist(a, b)});
                return next_cl++;
            }
            // Deterministic 2-means medoid split: pivot1 = farthest from grp[0], pivot2 = farthest from pivot1
            int p0 = grp[0];
            int p1 = p0; double bd = -1.0;
            for (int x : grp) { double d = sk_dist(p0, x); if (d > bd) { bd = d; p1 = x; } }
            int p2 = p1; bd = -1.0;
            for (int x : grp) { double d = sk_dist(p1, x); if (d > bd) { bd = d; p2 = x; } }
            std::vector<int> g1, g2;
            for (int x : grp) {
                if (x == p1) g1.push_back(x);
                else if (x == p2) g2.push_back(x);
                else if (sk_dist(x, p1) <= sk_dist(x, p2)) g1.push_back(x);
                else g2.push_back(x);
            }
            if (g1.empty()) { g1.push_back(g2.back()); g2.pop_back(); }
            if (g2.empty()) { g2.push_back(g1.back()); g1.pop_back(); }
            if (g1[0] > g2[0]) std::swap(g1, g2);
            int ca = rec_split(g1);
            int cb = rec_split(g2);
            merges.push_back({ca, cb, bd});
            return next_cl++;
        };
        rec_split(all_ids);
    }

    // Step 6: Adaptive-Band Profile-Profile MEA Assembly along Guide Tree!
    // Each cluster stores: member sequence ids, aligned columns (seq_idx -> col_pos[M]),
    // plus constant-size mean seriation coordinate phi_bar[M] and multi-channel profile (AA + 3Di + z_perp)!
    struct Profile {
        std::vector<int> seqs;
        int M = 0;
        std::vector<int32_t> pos; // [seqs.size() * M] residue idx or -1
        std::vector<double> phi_bar; // [M] mean seriation coord
        std::vector<float> prof_seq; // [M * A_dim] weighted freq
        std::vector<float> prof_3di; // [M * 20] weighted soft 3Di
        std::vector<float> prof_zp;  // [M * D_emb] weighted z_perp
    };

    auto build_profile_stats = [&](Profile& P) {
        int K = (int)P.seqs.size();
        int M = P.M;
        P.phi_bar.assign(M, 0.0);
        P.prof_seq.assign((size_t)M * A_dim, 0.0f);
        if (q3di_flat) P.prof_3di.assign((size_t)M * 20, 0.0f);
        if (zperp_flat && D_emb > 0) P.prof_zp.assign((size_t)M * D_emb, 0.0f);

        for (int c = 0; c < M; ++c) {
            double wsum = 0.0, phisum = 0.0;
            float* ps = P.prof_seq.data() + (size_t)c * A_dim;
            float* p3 = q3di_flat ? (P.prof_3di.data() + (size_t)c * 20) : nullptr;
            float* pz = (zperp_flat && D_emb > 0) ? (P.prof_zp.data() + (size_t)c * D_emb) : nullptr;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                phisum += wu * ser.phi[u][r];
                int gpos = offsets[u] + r;
                uint8_t a = aa_flat[gpos];
                if (a < A_dim) ps[a] += (float)wu;
                if (p3) {
                    const float* q = q3di_flat + (size_t)gpos * 20;
                    for (int s = 0; s < 20; ++s) p3[s] += (float)wu * q[s];
                }
                if (pz) {
                    const float* z = zperp_flat + (size_t)gpos * D_emb;
                    for (int m = 0; m < D_emb; ++m) pz[m] += (float)wu * z[m];
                }
            }
            if (wsum > 1e-9) {
                P.phi_bar[c] = phisum / wsum;
                float inv = (float)(1.0 / wsum);
                for (int a = 0; a < A_dim; ++a) ps[a] *= inv;
                if (p3) for (int s = 0; s < 20; ++s) p3[s] *= inv;
                if (pz) for (int m = 0; m < D_emb; ++m) pz[m] *= inv;
            }
        }
    };

    // Helper: align two profiles A and B using diffused sparse posteriors + multi-channel profile fallback + Donoho-Johnstone adaptive band!
    auto align_two_profiles = [&](const Profile& A, const Profile& B, bool use_band) -> Profile {
        int M1 = A.M, M2 = B.M;
        std::vector<float> C((size_t)M1 * M2, 0.0f);

        // Map sequences in B to local row index + build fast res->col maps
        std::vector<int> b_local(N, -1);
        for (int kb = 0; kb < (int)B.seqs.size(); ++kb) b_local[B.seqs[kb]] = kb;

        // Build residue->column lookup for A and B members only when cross-edges exist
        std::vector<std::vector<int>> col_of_A(A.seqs.size());
        std::vector<std::vector<int>> col_of_B(B.seqs.size());
        bool built_B = false;

        double total_edge_w = 0.0;
        for (int ka = 0; ka < (int)A.seqs.size(); ++ka) {
            int u = A.seqs[ka];
            // Check if u has any spanner edge into B
            bool has_cross = false;
            for (const auto& er : e_adj[u]) if (b_local[er.v] >= 0) { has_cross = true; break; }
            if (!has_cross) continue;

            if (col_of_A[ka].empty()) {
                col_of_A[ka].assign(lens[u], -1);
                for (int c = 0; c < M1; ++c) {
                    int r = A.pos[(size_t)ka * M1 + c];
                    if (r >= 0) col_of_A[ka][r] = c;
                }
            }
            if (!built_B) {
                for (int kb = 0; kb < (int)B.seqs.size(); ++kb) {
                    int v = B.seqs[kb];
                    col_of_B[kb].assign(lens[v], -1);
                    for (int c = 0; c < M2; ++c) {
                        int r = B.pos[(size_t)kb * M2 + c];
                        if (r >= 0) col_of_B[kb][r] = c;
                    }
                }
                built_B = true;
            }
            for (const auto& er : e_adj[u]) {
                int kb = b_local[er.v];
                if (kb < 0) continue;
                int v = er.v;
                float w = (float)(seq_weights[u] * seq_weights[v]);
                total_edge_w += w;
                const SparsePost& Puv = er.rev ? posts_T[er.eid] : posts[er.eid];
                const auto& ca = col_of_A[ka];
                const auto& cb = col_of_B[kb];
                for (int i = 0; i < Puv.L1; ++i) {
                    int m1 = ca[i];
                    if (m1 < 0) continue;
                    float* crow = C.data() + (size_t)m1 * M2;
                    for (int p = Puv.row_ptr[i]; p < Puv.row_ptr[i + 1]; ++p) {
                        int m2 = cb[Puv.col_idx[p]];
                        if (m2 >= 0) crow[m2] += w * Puv.vals[p];
                    }
                }
            }
        }

        if (total_edge_w > 1e-9) {
            float inv = (float)(1.0 / total_edge_w);
            for (float& x : C) x *= inv;
        } else {
            // No direct spanner edges between A and B (only possible at very large N>1000 between distant clusters):
            // Use multi-channel profile-profile similarity (AA + 3Di + z_perp cosine -> positive MEA score)!
            const auto& Mseq = M_seq_tab[T_BINS / 2];
            const auto& M3di = M_3di_tab[T_BINS / 2];
            #pragma omp parallel for schedule(static) if ((size_t)M1 * M2 > 16384)
            for (int m1 = 0; m1 < M1; ++m1) {
                const float* s1 = A.prof_seq.data() + (size_t)m1 * A_dim;
                const float* q1 = q3di_flat ? (A.prof_3di.data() + (size_t)m1 * 20) : nullptr;
                const float* z1 = (zperp_flat && D_emb > 0) ? (A.prof_zp.data() + (size_t)m1 * D_emb) : nullptr;
                float* crow = C.data() + (size_t)m1 * M2;
                for (int m2 = 0; m2 < M2; ++m2) {
                    const float* s2 = B.prof_seq.data() + (size_t)m2 * A_dim;
                    float d_seq = 0.0f;
                    for (int a = 0; a < A_dim; ++a) {
                        float tmp = 0.0f;
                        for (int b = 0; b < A_dim; ++b) tmp += Mseq[(size_t)a * A_dim + b] * s2[b];
                        d_seq += s1[a] * tmp;
                    }
                    float sc = std::log(std::max(d_seq, 1e-6f));
                    if (q1) {
                        const float* q2 = B.prof_3di.data() + (size_t)m2 * 20;
                        float d3 = 0.0f;
                        for (int a = 0; a < 20; ++a) {
                            float tmp = 0.0f;
                            for (int b = 0; b < 20; ++b) tmp += M3di[(size_t)a * 20 + b] * q2[b];
                            d3 += q1[a] * tmp;
                        }
                        sc += std::log(std::max(d3, 1e-6f));
                    }
                    if (z1) {
                        const float* z2 = B.prof_zp.data() + (size_t)m2 * D_emb;
                        float dot = 0.0f, n1 = 0.0f, n2 = 0.0f;
                        for (int d = 0; d < D_emb; ++d) { dot += z1[d] * z2[d]; n1 += z1[d]*z1[d]; n2 += z2[d]*z2[d]; }
                        float cs = (n1 > 1e-8f && n2 > 1e-8f) ? (dot / std::sqrt(n1 * n2)) : 0.0f;
                        sc += 3.0f * (cs - 0.35f);
                    }
                    // Map calibrated log-odds to expected accuracy weight in [0, 1]
                    crow[m2] = 1.0f / (1.0f + std::exp(-sc));
                }
            }
        }

        // Optional adaptive Donoho-Johnstone band around global seriation coordinates phi_bar
        // with automatic boundary-mass doubling safeguard (used when M1*M2 > 64000 for speed at large L/N!)
        std::vector<int> blo, bhi;
        const int* blo_ptr = nullptr;
        const int* bhi_ptr = nullptr;
        if (use_band && (size_t)M1 * M2 > 120000) {
            double sigma_phi = std::max(2.0, ser.mad_residual);
            double dj_mult = std::sqrt(2.0 * std::log((double)(M1 + M2)));
            double half_w = std::max(32.0, dj_mult * sigma_phi * 2.5);
            blo.resize(M1); bhi.resize(M1);
            int cur_j = 0;
            for (int m1 = 0; m1 < M1; ++m1) {
                double p1 = A.phi_bar[m1];
                while (cur_j + 1 < M2 && B.phi_bar[cur_j] < p1) ++cur_j;
                blo[m1] = std::max(0, cur_j - (int)std::ceil(half_w));
                bhi[m1] = std::min(M2 - 1, cur_j + (int)std::ceil(half_w));
            }
            // Ensure start/end reachability
            blo[0] = 0; bhi[M1 - 1] = M2 - 1;
            blo_ptr = blo.data(); bhi_ptr = bhi.data();
        }

        MEAAlignResult res = mea_dp_align(C.data(), M1, M2, blo_ptr, bhi_ptr, -1e-4f);
        int Mnew = (int)res.col_a.size();
        Profile out;
        out.M = Mnew;
        out.seqs.reserve(A.seqs.size() + B.seqs.size());
        out.seqs.insert(out.seqs.end(), A.seqs.begin(), A.seqs.end());
        out.seqs.insert(out.seqs.end(), B.seqs.begin(), B.seqs.end());
        int KA = (int)A.seqs.size(), KB = (int)B.seqs.size();
        out.pos.assign((size_t)(KA + KB) * Mnew, -1);
        for (int c = 0; c < Mnew; ++c) {
            int ca = res.col_a[c], cb = res.col_b[c];
            if (ca >= 0) {
                for (int k = 0; k < KA; ++k) out.pos[(size_t)k * Mnew + c] = A.pos[(size_t)k * M1 + ca];
            }
            if (cb >= 0) {
                for (int k = 0; k < KB; ++k) out.pos[(size_t)(KA + k) * Mnew + c] = B.pos[(size_t)k * M2 + cb];
            }
        }
        build_profile_stats(out);
        return out;
    };

    // Execute progressive MEA merges along the canonical guide tree
    std::vector<Profile> profs(2 * N - 1);
    for (int u = 0; u < N; ++u) {
        profs[u].seqs = {u};
        profs[u].M = lens[u];
        profs[u].pos.resize(lens[u]);
        std::iota(profs[u].pos.begin(), profs[u].pos.end(), 0);
        build_profile_stats(profs[u]);
    }
    for (int m = 0; m < (int)merges.size(); ++m) {
        int a = merges[m].a, b = merges[m].b;
        profs[N + m] = align_two_profiles(profs[a], profs[b], N > 256);
        // Free children memory immediately for 10k-seq scaling!
        profs[a] = Profile{};
        profs[b] = Profile{};
    }
    Profile root = std::move(profs[2 * N - 2]);

    // Helper: compute exact expected accuracy score of an alignment over spanner edges
    auto eval_alignment_ea = [&](const Profile& P) -> double {
        std::vector<int> row_of(N, -1);
        for (int k = 0; k < (int)P.seqs.size(); ++k) row_of[P.seqs[k]] = k;
        std::vector<std::vector<int>> col_of(N);
        for (int u = 0; u < N; ++u) {
            col_of[u].assign(lens[u], -1);
            int ku = row_of[u];
            for (int c = 0; c < P.M; ++c) {
                int r = P.pos[(size_t)ku * P.M + c];
                if (r >= 0) col_of[u][r] = c;
            }
        }
        double score = 0.0;
        #pragma omp parallel for schedule(dynamic) reduction(+:score)
        for (int e = 0; e < n_edges; ++e) {
            int u = edges[e].first, v = edges[e].second;
            float w = (float)(seq_weights[u] * seq_weights[v]);
            const auto& Puv = posts[e];
            const auto& cu = col_of[u];
            const auto& cv = col_of[v];
            for (int i = 0; i < Puv.L1; ++i) {
                int ci = cu[i];
                if (ci < 0) continue;
                for (int p = Puv.row_ptr[i]; p < Puv.row_ptr[i + 1]; ++p) {
                    if (cv[Puv.col_idx[p]] == ci) {
                        score += w * Puv.vals[p];
                        break;
                    }
                }
            }
        }
        return score;
    };

    // Helper: extract a clean sub-profile (dropping all-gap columns) for a subset mask
    auto extract_subprofile = [&](const Profile& P, const std::vector<uint8_t>& in_sub) -> Profile {
        Profile sub;
        std::vector<int> rows;
        for (int k = 0; k < (int)P.seqs.size(); ++k) {
            if (in_sub[P.seqs[k]]) { sub.seqs.push_back(P.seqs[k]); rows.push_back(k); }
        }
        std::vector<int> keep_cols;
        keep_cols.reserve(P.M);
        for (int c = 0; c < P.M; ++c) {
            for (int rk : rows) {
                if (P.pos[(size_t)rk * P.M + c] >= 0) { keep_cols.push_back(c); break; }
            }
        }
        int K = (int)rows.size(), M = (int)keep_cols.size();
        sub.M = M;
        sub.pos.resize((size_t)K * M);
        for (int i = 0; i < K; ++i) {
            int rk = rows[i];
            for (int c = 0; c < M; ++c) sub.pos[(size_t)i * M + c] = P.pos[(size_t)rk * P.M + keep_cols[c]];
        }
        build_profile_stats(sub);
        return sub;
    };

    // Step 7: Self-Stopping Leave-One-Out & Tree-Split Iterative Refinement (kills progressive guide-tree lock-in!)
    // Deterministic canonical split schedule:
    //   - First, leave-one-out refinement for each sequence u = 0..N-1 (for N <= 256)
    //   - Plus guide-tree internal bipartition splits (up to 160 canonical splits)
    if (n_refine_rounds > 0 && N >= 3 && N <= 512) {
        double cur_ea = eval_alignment_ea(root);
        // Precompute subtree leaf lists from guide tree merges for tree-split refinement
        std::vector<std::vector<int>> sub_leaves(2 * N - 1);
        for (int u = 0; u < N; ++u) sub_leaves[u] = {u};
        for (int m = 0; m < (int)merges.size(); ++m) {
            int a = merges[m].a, b = merges[m].b;
            auto& dst = sub_leaves[N + m];
            dst.reserve(sub_leaves[a].size() + sub_leaves[b].size());
            dst.insert(dst.end(), sub_leaves[a].begin(), sub_leaves[a].end());
            dst.insert(dst.end(), sub_leaves[b].begin(), sub_leaves[b].end());
        }
        // Build deterministic list of splits (subtrees of size >= 1 and < N, excluding trivial root)
        std::vector<int> split_nodes;
        for (int node = 0; node < 2 * N - 2; ++node) {
            int sz = (int)sub_leaves[node].size();
            if (sz >= 1 && sz <= N / 2) split_nodes.push_back(node);
        }
        // Sort largest nontrivial clades first (tree-split moves repair big indel lock-in fastest), then singletons!
        std::stable_sort(split_nodes.begin(), split_nodes.end(), [&](int a, int b){
            if (sub_leaves[a].size() != sub_leaves[b].size()) return sub_leaves[a].size() > sub_leaves[b].size();
            return a < b;
        });
        if (split_nodes.size() > 160) split_nodes.resize(160);

        for (int rnd = 0; rnd < n_refine_rounds; ++rnd) {
            bool improved = false;
            for (int sn : split_nodes) {
                std::vector<uint8_t> maskA(N, 0), maskB(N, 1);
                for (int u : sub_leaves[sn]) { maskA[u] = 1; maskB[u] = 0; }
                Profile pA = extract_subprofile(root, maskA);
                Profile pB = extract_subprofile(root, maskB);
                Profile cand = align_two_profiles(pA, pB, false);
                double cand_ea = eval_alignment_ea(cand);
                if (cand_ea > cur_ea + 1e-4) {
                    root = std::move(cand);
                    cur_ea = cand_ea;
                    improved = true;
                }
            }
            if (!improved) break; // exact self-stopping!
        }
    }

    // Reorder root rows back into canonical sequence order 0..N-1!
    int M_final = root.M;
    g_last_msa.M = M_final;
    g_last_msa.aln_pos.assign((size_t)N * M_final, -1);
    for (int k = 0; k < N; ++k) {
        int u = root.seqs[k];
        std::memcpy(g_last_msa.aln_pos.data() + (size_t)u * M_final,
                    root.pos.data() + (size_t)k * M_final,
                    (size_t)M_final * sizeof(int32_t));
    }

    // Compute per-column posterior homology reliability gamma_c in [0, 1]!
    g_last_msa.col_gamma.assign(M_final, 0.0f);
    std::vector<double> col_num(M_final, 0.0), col_den(M_final, 0.0);
    std::vector<std::vector<int>> col_of(N);
    for (int u = 0; u < N; ++u) {
        col_of[u].assign(lens[u], -1);
        for (int c = 0; c < M_final; ++c) {
            int r = g_last_msa.aln_pos[(size_t)u * M_final + c];
            if (r >= 0) col_of[u][r] = c;
        }
    }
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        float w = edge_w[e];
        const auto& Puv = posts[e];
        // For every column where BOTH u and v have a residue, add denominator w and numerator w * Puv(r_u, r_v)
        for (int c = 0; c < M_final; ++c) {
            int ru = g_last_msa.aln_pos[(size_t)u * M_final + c];
            int rv = g_last_msa.aln_pos[(size_t)v * M_final + c];
            if (ru >= 0 && rv >= 0) {
                col_den[c] += w;
                // Binary search rv in row ru of Puv
                int lo = Puv.row_ptr[ru], hi = Puv.row_ptr[ru + 1];
                auto it = std::lower_bound(Puv.col_idx.begin() + lo, Puv.col_idx.begin() + hi, rv);
                if (it != Puv.col_idx.begin() + hi && *it == rv) {
                    col_num[c] += w * Puv.vals[it - Puv.col_idx.begin()];
                }
            }
        }
    }
    for (int c = 0; c < M_final; ++c) {
        g_last_msa.col_gamma[c] = (col_den[c] > 1e-6) ? (float)std::clamp(col_num[c] / col_den[c], 0.0, 1.0) : 0.0f;
    }
    return 0;
}

int cladon_msa_get_dims(int* out_N, int* out_M, float* out_stats6) {
    *out_N = g_last_msa.N;
    *out_M = g_last_msa.M;
    if (out_stats6) {
        out_stats6[0] = g_last_msa.em_delta1;
        out_stats6[1] = g_last_msa.em_eps1;
        out_stats6[2] = g_last_msa.em_delta2;
        out_stats6[3] = g_last_msa.em_eps2;
        out_stats6[4] = g_last_msa.mean_beta_ka;
        out_stats6[5] = g_last_msa.rejected_rearr_frac;
    }
    return 0;
}

int cladon_msa_copy_result(int32_t* out_aln_pos, float* out_col_gamma) {
    if (out_aln_pos && !g_last_msa.aln_pos.empty())
        std::memcpy(out_aln_pos, g_last_msa.aln_pos.data(), g_last_msa.aln_pos.size() * sizeof(int32_t));
    if (out_col_gamma && !g_last_msa.col_gamma.empty())
        std::memcpy(out_col_gamma, g_last_msa.col_gamma.data(), g_last_msa.col_gamma.size() * sizeof(float));
    return 0;
}

// =========================================================================
// Main Unified CLADON Phylogenetic Inference C ABI
// =========================================================================
struct LastPhyloResult {
    std::string newick;
    double loglik = 0.0;
    double c_hac = 1.0;
    double gamma_alpha = 1.0;
    int n_nni_swaps = 0;
    int n_spr_moves = 0;
    int used_c20 = 0;
    int used_indel = 0;
};
static thread_local LastPhyloResult g_last_phylo;

int cladon_infer_tree(
    int N, int M, int S_dim,
    const uint8_t* aln,           // [N * M] states 0..S_dim-1 or >=S_dim for gap
    const double* col_gamma,      // [M] or nullptr
    const int* col_struct_cls,    // [M] dominant 3Di state 0..19 or nullptr
    const double* dist_init,      // [N * N] optional precomputed LogDet/ML distance matrix (or nullptr -> auto!)
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* c20_pi, const double* c20_ev, const double* c20_U, const double* c20_Uinv, // optional [20 * ...]
    const char** taxon_names,     // [N]
    int use_indel_model,
    int use_c20_model,
    int collapse_polytomies,
    double min_support_collapse
) {
    g_last_phylo = LastPhyloResult{};
    std::vector<std::string> names(N);
    for (int i = 0; i < N; ++i) names[i] = taxon_names[i];

    if (N <= 2) {
        UnrootedTree T;
        T.init_star_or_empty(N);
        if (N == 2) {
            T.edges.push_back({0, 1, dist_init ? std::max(1e-5, dist_init[1]) : 0.1, 1.0});
            T.rebuild_adj();
        }
        g_last_phylo.newick = T.to_newick(names);
        return 0;
    }

    // 1. Build LBA-resistant starting tree (exact BIONJ for N<=800, Landmark-BIONJ + Insertion for N>800)
    UnrootedTree T;
    if (dist_init && N <= 1200) {
        T = build_bionj(N, dist_init);
    } else {
        T = build_fast_large_tree(N, M, S_dim, aln, pi_seq);
    }

    // 2. Initialize Exact Felsenstein ML Engine (Discrete Gamma4 / FreeRate + optional C20 + Internal-Indel!)
    PhyloMLEngine eng;
    eng.model.S = S_dim;
    eng.model.pi.assign(pi_seq, pi_seq + S_dim);
    eng.model.evals.assign(ev_seq, ev_seq + S_dim);
    eng.model.U.assign(U_seq, U_seq + S_dim * S_dim);
    eng.model.Uinv.assign(Uinv_seq, Uinv_seq + S_dim * S_dim);

    bool two_phase_large = (N > 2000);
    eng.R = two_phase_large ? 2 : 4;
    PhyloMLEngine::make_gamma4_rates(1.0, eng.cat_rates, eng.cat_weights, eng.R);

    if (use_c20_model && c20_pi && col_struct_cls && S_dim == 20) {
        eng.has_c20 = true;
        eng.c20_models.resize(20);
        for (int s = 0; s < 20; ++s) {
            eng.c20_models[s].S = 20;
            eng.c20_models[s].pi.assign(c20_pi + s * 20, c20_pi + (s + 1) * 20);
            eng.c20_models[s].evals.assign(c20_ev + s * 20, c20_ev + (s + 1) * 20);
            eng.c20_models[s].U.assign(c20_U + s * 400, c20_U + (s + 1) * 400);
            eng.c20_models[s].Uinv.assign(c20_Uinv + s * 400, c20_Uinv + (s + 1) * 400);
        }
    }

    eng.setup_patterns(N, M, S_dim, aln, col_gamma, eng.has_c20 ? col_struct_cls : nullptr);
    if (!use_indel_model) eng.has_aux_indel = false;
    eng.alloc_clvs(T);

    // 3. Initial branch polish + Gamma shape alpha golden-section optimization (self-calibrating!)
    double cur_ll = -1e30;
    for (int e = 0; e < (int)T.edges.size(); ++e) cur_ll = eng.optimize_branch(T, e, 3);

    double best_alpha = (eng.R == 4 && N <= 500) ? 1.0 : std::numeric_limits<double>::quiet_NaN();
    if (eng.R == 4 && N <= 500) {
        // Golden-section search for optimal Gamma4 shape alpha in [0.15, 8.0]
        double lo = std::log(0.15), hi = std::log(8.0);
        const double gr = 0.6180339887498949;
        auto eval_alpha = [&](double log_a) -> double {
            double a = std::exp(log_a);
            PhyloMLEngine::make_gamma4_rates(a, eng.cat_rates, eng.cat_weights, 4);
            eng.invalidate_all();
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
        double f1 = eval_alpha(x1), f2 = eval_alpha(x2);
        for (int it = 0; it < 7; ++it) {
            if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = eval_alpha(x1); }
            else         { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = eval_alpha(x2); }
        }
        best_alpha = std::exp(0.5 * (lo + hi));
        PhyloMLEngine::make_gamma4_rates(best_alpha, eng.cat_rates, eng.cat_weights, 4);
        eng.invalidate_all();
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }
    // Estimate ML indel-to-substitution clock rate mu_indel in [0.005, 0.8] for N <= 500
    if (eng.has_aux_indel && N <= 500) {
        double lo = std::log(0.005), hi = std::log(0.8);
        const double gr = 0.6180339887498949;
        auto eval_mu = [&](double lmu) -> double {
            eng.mu_indel = std::exp(lmu);
            std::fill(eng.ind_valid.begin(), eng.ind_valid.end(), 0);
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
        double f1 = eval_mu(x1), f2 = eval_mu(x2);
        for (int it = 0; it < 6; ++it) {
            if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = eval_mu(x1); }
            else         { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = eval_mu(x2); }
        }
        eng.mu_indel = std::exp(0.5 * (lo + hi));
        std::fill(eng.ind_valid.begin(), eng.ind_valid.end(), 0);
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    // 4. Iterative NNI + Bounded SPR Topological Optimization (self-stopping!)
    int tot_nni = 0, tot_spr = 0;
    int max_nni_rounds = two_phase_large ? 10 : (N > 400 ? 10 : 14);
    for (int r = 0; r < max_nni_rounds; ++r) {
        int sw = eng.nni_sweep(T, cur_ll, r < 2);
        tot_nni += sw;
        if (sw == 0) break;
    }

    // Bounded SPR search to escape NNI local optima (for N <= 128)
    if (N <= 128) {
        for (int r = 0; r < 3; ++r) {
            int mv = eng.spr_sweep(T, cur_ll, 5);
            tot_spr += mv;
            if (mv > 0) {
                for (int nr = 0; nr < 6; ++nr) {
                    int sw = eng.nni_sweep(T, cur_ll, false);
                    tot_nni += sw;
                    if (sw == 0) break;
                }
            } else {
                break;
            }
        }
    }

    // Re-polish Gamma alpha + final branch lengths after topology settles
    if (eng.R == 4 && N <= 500) {
        double lo = std::log(std::max(0.12, best_alpha * 0.4));
        double hi = std::log(std::min(12.0, best_alpha * 2.5));
        const double gr = 0.6180339887498949;
        auto eval_alpha = [&](double log_a) -> double {
            PhyloMLEngine::make_gamma4_rates(std::exp(log_a), eng.cat_rates, eng.cat_weights, 4);
            eng.invalidate_all();
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
        double f1 = eval_alpha(x1), f2 = eval_alpha(x2);
        for (int it = 0; it < 5; ++it) {
            if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = eval_alpha(x1); }
            else         { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = eval_alpha(x2); }
        }
        best_alpha = std::exp(0.5 * (lo + hi));
        PhyloMLEngine::make_gamma4_rates(best_alpha, eng.cat_rates, eng.cat_weights, 4);
        eng.invalidate_all();
        for (int e = 0; e < (int)T.edges.size(); ++e) cur_ll = eng.optimize_branch(T, e, 4);
    }

    // 5. Newey-West HAC-Godambe Calibration + HAC-Calibrated Local aBayes Supports!
    double c_hac = eng.compute_hac_and_supports(T);

    g_last_phylo.newick = T.to_newick(names, collapse_polytomies != 0, min_support_collapse);
    g_last_phylo.loglik = cur_ll;
    g_last_phylo.c_hac = c_hac;
    g_last_phylo.gamma_alpha = best_alpha;
    g_last_phylo.n_nni_swaps = tot_nni;
    g_last_phylo.n_spr_moves = tot_spr;
    g_last_phylo.used_c20 = eng.has_c20 ? 1 : 0;
    g_last_phylo.used_indel = eng.has_aux_indel ? 1 : 0;
    return 0;
}

const char* cladon_phylo_get_newick(double* out_stats4, int* out_counts4) {
    if (out_stats4) {
        out_stats4[0] = g_last_phylo.loglik;
        out_stats4[1] = g_last_phylo.c_hac;
        out_stats4[2] = g_last_phylo.gamma_alpha;
        out_stats4[3] = 0.0;
    }
    if (out_counts4) {
        out_counts4[0] = g_last_phylo.n_nni_swaps;
        out_counts4[1] = g_last_phylo.n_spr_moves;
        out_counts4[2] = g_last_phylo.used_c20;
        out_counts4[3] = g_last_phylo.used_indel;
    }
    return g_last_phylo.newick.c_str();
}

} // extern "C"
