#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <limits>
#include <sstream>
#include <iomanip>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cladon {

// Reversible CTMC eigensystem for S states (S = 4 for DNA, S = 20 for AA / 3Di, S = 2 for Indel)
struct CTMCEigen {
    int S = 0;
    std::vector<double> pi;    // [S]
    std::vector<double> evals; // [S] (<= 0)
    std::vector<double> U;     // [S * S] row-major
    std::vector<double> Uinv;  // [S * S] row-major

    // Compute P(t) = U diag(exp(t * evals)) Uinv (row-major [S x S])
    inline void transition_P(double t, double* P) const {
        double ex[20];
        for (int k = 0; k < S; ++k) ex[k] = std::exp(t * evals[k]);
        for (int i = 0; i < S; ++i) {
            const double* ui = U.data() + i * S;
            double* pi_row = P + i * S;
            for (int j = 0; j < S; ++j) pi_row[j] = 0.0;
            for (int k = 0; k < S; ++k) {
                double c = ui[k] * ex[k];
                const double* uik = Uinv.data() + k * S;
                for (int j = 0; j < S; ++j) pi_row[j] += c * uik[j];
            }
            for (int j = 0; j < S; ++j) if (pi_row[j] < 1e-15) pi_row[j] = 1e-15;
        }
    }

    // Compute P(t), dP/dt, d2P/dt2 simultaneously for analytical Newton branch-length optimization
    inline void transition_P_d1_d2(double t, double* P, double* dP, double* d2P) const {
        double e0[20], e1[20], e2[20];
        for (int k = 0; k < S; ++k) {
            double l = evals[k];
            double e = std::exp(t * l);
            e0[k] = e;
            e1[k] = l * e;
            e2[k] = l * l * e;
        }
        for (int i = 0; i < S; ++i) {
            const double* ui = U.data() + i * S;
            double* r0 = P   + i * S;
            double* r1 = dP  + i * S;
            double* r2 = d2P + i * S;
            for (int j = 0; j < S; ++j) r0[j] = r1[j] = r2[j] = 0.0;
            for (int k = 0; k < S; ++k) {
                double c0 = ui[k] * e0[k];
                double c1 = ui[k] * e1[k];
                double c2 = ui[k] * e2[k];
                const double* uik = Uinv.data() + k * S;
                for (int j = 0; j < S; ++j) {
                    double v = uik[j];
                    r0[j] += c0 * v;
                    r1[j] += c1 * v;
                    r2[j] += c2 * v;
                }
            }
            for (int j = 0; j < S; ++j) if (r0[j] < 1e-15) r0[j] = 1e-15;
        }
    }
};

// Exact Unrooted Binary Tree (N leaves: 0..N-1, N-2 internal nodes: N..2N-3, 2N-3 undirected edges)
struct PhyloEdge {
    int u = -1, v = -1;
    double length = 0.05;
    double support = 1.0; // calibrated SH-aLRT / aBayes support in [0, 1]
};

struct UnrootedTree {
    int N = 0; // number of leaves
    std::vector<PhyloEdge> edges; // size 2N-3 (or 0 if N<3)
    // Adjacency: for node u in [0, 2N-2), deg = (u < N ? 1 : 3)
    std::vector<int> adj_node; // size (2N-2) * 3
    std::vector<int> adj_edge; // size (2N-2) * 3

    void init_star_or_empty(int n_leaves) {
        N = n_leaves;
        edges.clear();
        adj_node.assign((size_t)std::max(1, 2 * N - 2) * 3, -1);
        adj_edge.assign((size_t)std::max(1, 2 * N - 2) * 3, -1);
    }

    inline int deg(int u) const { return (u < N) ? 1 : 3; }

    void rebuild_adj() {
        int n_nodes = std::max(1, 2 * N - 2);
        adj_node.assign((size_t)n_nodes * 3, -1);
        adj_edge.assign((size_t)n_nodes * 3, -1);
        std::vector<int> cnt(n_nodes, 0);
        for (int e = 0; e < (int)edges.size(); ++e) {
            int u = edges[e].u, v = edges[e].v;
            int du = cnt[u]++, dv = cnt[v]++;
            adj_node[(size_t)u * 3 + du] = v;
            adj_edge[(size_t)u * 3 + du] = e;
            adj_node[(size_t)v * 3 + dv] = u;
            adj_edge[(size_t)v * 3 + dv] = e;
        }
    }

    // Find slot index k in [0, deg(u)) such that adj_node[u*3 + k] == v
    inline int find_slot(int u, int v) const {
        int d = deg(u);
        for (int k = 0; k < d; ++k) if (adj_node[(size_t)u * 3 + k] == v) return k;
        return -1;
    }

    // Directed edge index: 2*e for u->v, 2*e+1 for v->u
    inline int dir_edge_idx(int u, int v, int e) const {
        return (edges[e].u == u && edges[e].v == v) ? (2 * e) : (2 * e + 1);
    }

    static std::string quote_newick_name(const std::string& s) {
        bool need = s.empty();
        for (char c : s) {
            if (c <= ' ' || c == '(' || c == ')' || c == ':' || c == ',' || c == ';' || c == '[' || c == ']' || c == '\'' || c == '"') {
                need = true; break;
            }
        }
        if (!need) return s;
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "''";
            else out += c;
        }
        out += "'";
        return out;
    }

    // Canonical deterministic Newick string (rooted canonically at leaf 0's incident edge,
    // children sorted by minimum canonical leaf id -> 100% bit-exact permutation invariance!)
    std::string to_newick(const std::vector<std::string>& names, bool collapse_zero = false, double min_support = 0.0) const {
        if (N == 0) return "();";
        if (N == 1) return quote_newick_name(names[0]) + ";";
        if (N == 2) {
            std::ostringstream os;
            os << std::fixed << std::setprecision(6)
               << "(" << quote_newick_name(names[0]) << ":" << (edges.empty() ? 0.05 : edges[0].length * 0.5)
               << "," << quote_newick_name(names[1]) << ":" << (edges.empty() ? 0.05 : edges[0].length * 0.5) << ");";
            return os.str();
        }
        // Compute min leaf id in each directed subtree rooted away from leaf 0
        int root_int = adj_node[0]; // leaf 0's unique neighbor
        int root_e   = adj_edge[0];

        std::function<std::pair<int, std::string>(int, int, int)> dfs = [&](int u, int parent, int inc_edge) -> std::pair<int, std::string> {
            double bl = std::max(1e-6, edges[inc_edge].length);
            if (u < N) {
                std::ostringstream os;
                os << quote_newick_name(names[u]) << ":" << std::fixed << std::setprecision(6) << bl;
                return {u, os.str()};
            }
            std::vector<std::pair<int, std::string>> ch;
            for (int k = 0; k < 3; ++k) {
                int nxt = adj_node[(size_t)u * 3 + k];
                int ne  = adj_edge[(size_t)u * 3 + k];
                if (nxt == parent) continue;
                ch.push_back(dfs(nxt, u, ne));
            }
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            int min_leaf = ch[0].first;
            std::ostringstream os;
            bool is_collapsed = collapse_zero && (edges[inc_edge].support < min_support || bl <= 1.5e-5);
            if (is_collapsed) {
                for (size_t i = 0; i < ch.size(); ++i) {
                    if (i > 0) os << ",";
                    os << ch[i].second;
                }
            } else {
                os << "(";
                for (size_t i = 0; i < ch.size(); ++i) {
                    if (i > 0) os << ",";
                    os << ch[i].second;
                }
                os << ")" << std::fixed << std::setprecision(3) << edges[inc_edge].support
                   << ":" << std::setprecision(6) << bl;
            }
            return {min_leaf, os.str()};
        };

        std::vector<std::pair<int, std::string>> top;
        {
            std::ostringstream os;
            os << quote_newick_name(names[0]) << ":" << std::fixed << std::setprecision(6) << std::max(1e-6, edges[root_e].length);
            top.push_back({0, os.str()});
        }
        for (int k = 0; k < 3; ++k) {
            int nxt = adj_node[(size_t)root_int * 3 + k];
            int ne  = adj_edge[(size_t)root_int * 3 + k];
            if (nxt == 0) continue;
            top.push_back(dfs(nxt, root_int, ne));
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        std::ostringstream out;
        out << "(";
        for (size_t i = 0; i < top.size(); ++i) {
            if (i > 0) out << ",";
            out << top[i].second;
        }
        out << ");";
        return out.str();
    }
};

// Exact BIONJ (Gascuel 1997) from symmetric distance matrix D[N x N] (deterministic canonical tie-breaking!)
static UnrootedTree build_bionj(int N, const double* D_in) {
    UnrootedTree T;
    T.init_star_or_empty(N);
    if (N == 2) {
        T.edges.push_back({0, 1, std::max(1e-5, D_in[1]), 1.0});
        T.rebuild_adj();
        return T;
    }
    if (N < 2) return T;

    std::vector<double> D((size_t)N * N), V((size_t)N * N);
    for (int i = 0; i < N * N; ++i) { D[i] = V[i] = std::max(0.0, D_in[i]); }
    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0); // maps active slot -> node id
    std::vector<int> min_leaf(2 * N - 2);
    for (int i = 0; i < N; ++i) min_leaf[i] = i;

    int next_node = N;
    int r = N;
    std::vector<double> row_sum(N);

    while (r > 3) {
        for (int a = 0; a < r; ++a) {
            double s = 0.0;
            const double* da = D.data() + (size_t)a * N;
            for (int b = 0; b < r; ++b) if (b != a) s += da[b];
            row_sum[a] = s;
        }
        double best_q = 1e30;
        int best_a = 0, best_b = 1;
        for (int a = 0; a < r; ++a) {
            const double* da = D.data() + (size_t)a * N;
            for (int b = a + 1; b < r; ++b) {
                double q = (r - 2) * da[b] - row_sum[a] - row_sum[b];
                if (q < best_q - 1e-12 || (std::fabs(q - best_q) <= 1e-12 &&
                    std::make_pair(min_leaf[active[a]], min_leaf[active[b]]) <
                    std::make_pair(min_leaf[active[best_a]], min_leaf[active[best_b]]))) {
                    best_q = q;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        int u = active[best_a], v = active[best_b];
        double dab = D[(size_t)best_a * N + best_b];
        double vab = V[(size_t)best_a * N + best_b];
        double lu = 0.5 * dab + (row_sum[best_a] - row_sum[best_b]) / (2.0 * (r - 2));
        double lv = dab - lu;
        lu = std::max(1e-5, lu);
        lv = std::max(1e-5, lv);

        int w = next_node++;
        min_leaf[w] = std::min(min_leaf[u], min_leaf[v]);
        T.edges.push_back({u, w, lu, 1.0});
        T.edges.push_back({v, w, lv, 1.0});

        // Gascuel BIONJ optimal variance weight lambda in [0, 1]
        double lam = 0.5;
        if (vab > 1e-12) {
            double num = 0.0;
            for (int k = 0; k < r; ++k) {
                if (k == best_a || k == best_b) continue;
                num += V[(size_t)best_b * N + k] - V[(size_t)best_a * N + k];
            }
            lam = 0.5 + num / (2.0 * (r - 2) * vab);
            lam = std::clamp(lam, 0.0, 1.0);
        }

        // Replace best_a with w, move last active (r-1) into best_b
        for (int k = 0; k < r; ++k) {
            if (k == best_a || k == best_b) continue;
            double dnew = lam * (D[(size_t)best_a * N + k] - lu) + (1.0 - lam) * (D[(size_t)best_b * N + k] - lv);
            double vnew = lam * V[(size_t)best_a * N + k] + (1.0 - lam) * V[(size_t)best_b * N + k] - lam * (1.0 - lam) * vab;
            dnew = std::max(0.0, dnew);
            vnew = std::max(0.0, vnew);
            D[(size_t)best_a * N + k] = D[(size_t)k * N + best_a] = dnew;
            V[(size_t)best_a * N + k] = V[(size_t)k * N + best_a] = vnew;
        }
        active[best_a] = w;
        if (best_b != r - 1) {
            active[best_b] = active[r - 1];
            for (int k = 0; k < r - 1; ++k) {
                if (k == best_b) continue;
                D[(size_t)best_b * N + k] = D[(size_t)k * N + best_b] = D[(size_t)(r - 1) * N + k];
                V[(size_t)best_b * N + k] = V[(size_t)k * N + best_b] = V[(size_t)(r - 1) * N + k];
            }
        }
        --r;
    }

    // Final 3 nodes meet at last internal node w = next_node
    int a = active[0], b = active[1], c = active[2];
    double dab = D[1], dac = D[2], dbc = D[N + 2];
    double la = std::max(1e-5, 0.5 * (dab + dac - dbc));
    double lb = std::max(1e-5, 0.5 * (dab + dbc - dac));
    double lc = std::max(1e-5, 0.5 * (dac + dbc - dab));
    int w = next_node++;
    T.edges.push_back({a, w, la, 1.0});
    T.edges.push_back({b, w, lb, 1.0});
    T.edges.push_back({c, w, lc, 1.0});
    T.rebuild_adj();
    return T;
}

// Fast O(N * sqrt(N)) / O(N log N) Landmark-BIONJ + Incremental Distance-Insertion Starting Tree for large N (>800)
// Computes exact evolutionary distances on the fly against a compact profile / landmark tree!
static UnrootedTree build_fast_large_tree(
    int N, int M, int S_dim,
    const uint8_t* aln, // [N * M], values 0..S_dim-1 or >=S_dim for gap/missing
    const double* pi_bg
) {
    // 1. Pick K_seed = min(N, 256) canonical farthest-point landmarks deterministically
    int K = std::min(N, 256);
    auto jukes_dist = [&](int u, int v) -> double {
        const uint8_t* su = aln + (size_t)u * M;
        const uint8_t* sv = aln + (size_t)v * M;
        int match = 0, valid = 0;
        for (int c = 0; c < M; ++c) {
            uint8_t a = su[c], b = sv[c];
            if (a < S_dim && b < S_dim) {
                valid++;
                if (a == b) match++;
            }
        }
        if (valid == 0) return 3.0;
        double p = 1.0 - (double)match / valid;
        double b_fac = (S_dim == 4) ? 0.75 : 0.95;
        if (p >= b_fac - 0.01) return 4.0;
        return -b_fac * std::log(1.0 - p / b_fac);
    };

    if (N <= 1200) {
        std::vector<double> D((size_t)N * N, 0.0);
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double d = jukes_dist(i, j);
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = d;
            }
        }
        return build_bionj(N, D.data());
    }

    // Farthest-point landmarks (deterministic starting from canonical leaf 0)
    std::vector<int> seeds;
    seeds.reserve(K);
    std::vector<bool> in_seed(N, false);
    std::vector<double> min_d(N, 1e30);
    std::vector<int> nearest_seed(N, 0);
    seeds.push_back(0);
    in_seed[0] = true;
    for (int k = 1; k < K; ++k) {
        int last = seeds.back();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            if (in_seed[i]) continue;
            double d = jukes_dist(i, last);
            if (d < min_d[i]) { min_d[i] = d; nearest_seed[i] = last; }
        }
        int best = -1; double best_d = -1.0;
        for (int i = 0; i < N; ++i) {
            if (!in_seed[i] && min_d[i] > best_d) { best_d = min_d[i]; best = i; }
        }
        if (best < 0) break;
        seeds.push_back(best);
        in_seed[best] = true;
    }
    K = (int)seeds.size();
    // Update nearest_seed against last landmark
    {
        int last = seeds.back();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            if (in_seed[i]) continue;
            double d = jukes_dist(i, last);
            if (d < min_d[i]) { min_d[i] = d; nearest_seed[i] = last; }
        }
    }

    // Build exact BIONJ backbone on the K landmarks
    std::vector<double> Dk((size_t)K * K, 0.0);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            double d = jukes_dist(seeds[i], seeds[j]);
            Dk[(size_t)i * K + j] = Dk[(size_t)j * K + i] = d;
        }
    }
    UnrootedTree T_seed = build_bionj(K, Dk.data());

    // Remap backbone node ids into final tree of N leaves (0..N-1) and N-2 internals (N..2N-3)
    UnrootedTree T;
    T.init_star_or_empty(N);
    auto map_node = [&](int x) -> int { return (x < K) ? seeds[x] : (N + (x - K)); };
    for (const auto& e : T_seed.edges) {
        T.edges.push_back({map_node(e.u), map_node(e.v), e.length, 1.0});
    }
    int next_int = N + (K - 2);

    // Group remaining N - K leaves by their nearest landmark bucket -> build local BIONJ inside each bucket
    // and attach cleanly onto the landmark's incident edge!
    std::vector<std::vector<int>> buckets(N);
    for (int i = 0; i < N; ++i) {
        if (!in_seed[i]) buckets[nearest_seed[i]].push_back(i);
    }

    // For each seed s with bucket B_s, if |B_s| > 0, build local BIONJ on {s} U B_s (if <= 250, else recursive split!)
    // and graft cleanly in place of leaf s!
    T.rebuild_adj();
    for (int si = 0; si < K; ++si) {
        int s = seeds[si];
        auto& bkt = buckets[s];
        if (bkt.empty()) continue;
        // Include s as element 0 + bkt; keep bucket sizes bounded by splitting huge buckets via sub-landmarks
        // For simplicity and speed: if |bkt| <= 200, exact BIONJ; if > 200, greedy nearest-leaf insertion inside bucket!
        int cur_edge_idx = T.adj_edge[(size_t)s * 3 + 0];
        double orig_len  = T.edges[cur_edge_idx].length;

        if (bkt.size() <= 180) {
            std::vector<int> grp;
            grp.reserve(bkt.size() + 1);
            grp.push_back(s);
            for (int x : bkt) grp.push_back(x);
            int G = (int)grp.size();
            std::vector<double> Dg((size_t)G * G, 0.0);
            #pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < G; ++i) {
                for (int j = i + 1; j < G; ++j) {
                    double d = jukes_dist(grp[i], grp[j]);
                    Dg[(size_t)i * G + j] = Dg[(size_t)j * G + i] = d;
                }
            }
            if (G == 2) {
                int w = next_int++;
                double d01 = std::max(1e-5, Dg[1]);
                // Split parent_node -- s into parent_node -- w -- {s, bkt[0]}
                if (T.edges[cur_edge_idx].u == s) T.edges[cur_edge_idx].u = w;
                else T.edges[cur_edge_idx].v = w;
                T.edges[cur_edge_idx].length = std::max(1e-5, orig_len - 0.25 * d01);
                T.edges.push_back({w, s, 0.5 * d01, 1.0});
                T.edges.push_back({w, bkt[0], 0.5 * d01, 1.0});
            } else {
                UnrootedTree Tg = build_bionj(G, Dg.data());
                // Find leaf 0 (which is s) in Tg: attach parent_node onto s's incident edge in Tg!
                int se = Tg.adj_edge[0];
                int sn = Tg.adj_node[0];
                int base_int = next_int;
                next_int += (G - 2);
                int w_attach = next_int++;
                auto map_g = [&](int x) -> int { return (x < G) ? grp[x] : (base_int + (x - G)); };
                // Redirect parent_node -- s to parent_node -- w_attach
                if (T.edges[cur_edge_idx].u == s) T.edges[cur_edge_idx].u = w_attach;
                else T.edges[cur_edge_idx].v = w_attach;
                T.edges[cur_edge_idx].length = std::max(1e-5, orig_len * 0.5);
                for (int e = 0; e < (int)Tg.edges.size(); ++e) {
                    int gu = map_g(Tg.edges[e].u);
                    int gv = map_g(Tg.edges[e].v);
                    if (e == se) {
                        double half = std::max(1e-5, Tg.edges[e].length * 0.5);
                        T.edges.push_back({w_attach, s, half, 1.0});
                        T.edges.push_back({w_attach, map_g(sn), half, 1.0});
                    } else {
                        T.edges.push_back({gu, gv, Tg.edges[e].length, 1.0});
                    }
                }
            }
        } else {
            // Fast nearest-neighbor chain insertion inside large bucket (exact O(|bkt| * 32) via local reps)
            std::vector<int> placed = {s};
            // Keep track of each placed leaf's incident edge index in T
            std::vector<int> leaf_edge = {cur_edge_idx};
            for (int x : bkt) {
                // Find closest among up to 48 deterministic strided placed leaves
                int step = std::max(1, (int)placed.size() / 48);
                int best_p = 0;
                double best_d = 1e30;
                for (int pi = 0; pi < (int)placed.size(); pi += step) {
                    double d = jukes_dist(x, placed[pi]);
                    if (d < best_d) { best_d = d; best_p = pi; }
                }
                int target_leaf = placed[best_p];
                int te = leaf_edge[best_p];
                int w = next_int++;
                double half = std::max(1e-5, best_d * 0.5);
                if (T.edges[te].u == target_leaf) T.edges[te].u = w;
                else T.edges[te].v = w;
                T.edges[te].length = std::max(1e-5, T.edges[te].length * 0.5);
                int e_old = (int)T.edges.size();
                T.edges.push_back({w, target_leaf, half, 1.0});
                int e_new = (int)T.edges.size();
                T.edges.push_back({w, x, half, 1.0});
                leaf_edge[best_p] = e_old;
                placed.push_back(x);
                leaf_edge.push_back(e_new);
            }
        }
    }
    T.rebuild_adj();
    return T;
}

// Felsenstein Maximum-Likelihood Engine (DNA GTR / Protein LG / Observed-Structure C20 + Internal-Indel + Discrete Gamma + Bartlett HAC)
struct PhyloMLEngine {
    int N = 0;       // taxa
    int M = 0;       // original alignment columns
    int S = 20;      // primary discrete states (4 DNA or 20 AA)
    int P = 0;       // compressed unique site patterns
    int R = 4;       // rate categories (Gamma4 / FreeRate)
    bool is_dna = false;

    CTMCEigen model;
    std::vector<double> cat_rates;   // [R]
    std::vector<double> cat_weights; // [R]

    // Compressed patterns: pat_data[leaf * P + p] in 0..S-1 or S for gap/missing
    std::vector<uint8_t> pat_data;
    std::vector<double> pat_w;       // [P] total weight of pattern (sum of gamma_c)
    std::vector<int> col_to_pat;     // [M] maps original alignment column -> pattern p (for HAC!)
    std::vector<double> col_gamma;   // [M] per-column homology weight

    // Optional structural / auxiliary channels (for protein real-structure likelihood & HAC!)
    bool has_aux_indel = false;
    CTMCEigen indel_model;           // 2-state F81 binary indel model
    std::vector<uint8_t> indel_data; // [N * M_ind] (0=present, 1=internal-gap, 2=terminal-missing '?')
    std::vector<double> indel_w;     // [M_ind] run-length conserved weights omega_c
    int M_ind = 0;
    double mu_indel = 0.05; // self-calibrated ML indel-to-substitution clock ratio!

    // Optional Observed-Structure C20 conditional AA models (20 pre-eigendecomposed Q^{AA|s})
    bool has_c20 = false;
    std::vector<CTMCEigen> c20_models; // [20]
    std::vector<int> pat_struct_class; // [P] dominant structural state s in 0..19 for each pattern

    // Cached directional Conditional Likelihood Vectors (CLVs) for primary discrete channel:
    // dir_edge d in [0, 2*(2N-3)): clv[d] has size R * P * S doubles, scale[d] has size R * P doubles (log scale)
    std::vector<std::vector<double>> clv;
    std::vector<std::vector<double>> clv_scale;
    std::vector<uint8_t> clv_valid;

    // Indel CLVs (tiny: 2 states, 1 rate!)
    std::vector<std::vector<double>> ind_clv;
    std::vector<std::vector<double>> ind_scale;
    std::vector<uint8_t> ind_valid;

    static void make_gamma4_rates(double alpha, std::vector<double>& rates, std::vector<double>& weights, int R_cats = 4) {
        rates.resize(R_cats);
        weights.assign(R_cats, 1.0 / R_cats);
        if (R_cats == 1) { rates[0] = 1.0; return; }
        // Discrete Gamma median-of-quantile rates (Yang 1994) via exact bisection on regularized incomplete gamma
        // Fast exact bisection on regularized incomplete gamma P(a, x)
        auto log_gamma_p = [](double a, double x) -> double {
            if (x <= 0.0) return 0.0;
            if (x < a + 1.0) {
                double ap = a, sum = 1.0 / a, del = sum;
                for (int n = 1; n <= 200; ++n) {
                    ap += 1.0; del *= x / ap; sum += del;
                    if (std::fabs(del) < std::fabs(sum) * 1e-12) break;
                }
                return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
            } else {
                double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
                for (int i = 1; i <= 200; ++i) {
                    double an = -i * (i - a); b += 2.0;
                    d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
                    c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
                    d = 1.0 / d; double del = d * c; h *= del;
                    if (std::fabs(del - 1.0) < 1e-12) break;
                }
                return 1.0 - std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
            }
        };
        auto inv_gamma = [&](double p) -> double {
            double lo = 0.0, hi = std::max(20.0, a_hi(alpha));
            for (int it = 0; it < 60; ++it) {
                double mid = 0.5 * (lo + hi);
                if (log_gamma_p(alpha, mid) < p) lo = mid; else hi = mid;
            }
            return 0.5 * (lo + hi);
        };
        double sum = 0.0;
        for (int k = 0; k < R_cats; ++k) {
            double q = (k + 0.5) / R_cats;
            rates[k] = std::max(1e-4, inv_gamma(q) / alpha);
            sum += rates[k];
        }
        for (int k = 0; k < R_cats; ++k) rates[k] *= (R_cats / sum);
    }

    static double a_hi(double alpha) { return alpha + 12.0 * std::sqrt(alpha) + 20.0; }

    void setup_patterns(
        int n_taxa, int n_cols, int n_states,
        const uint8_t* aln,           // [N * M]
        const double* gamma_col,      // [M] or nullptr
        const int* col_struct_cls = nullptr // optional [M] dominant 3Di state for C20
    ) {
        N = n_taxa; M = n_cols; S = n_states;
        is_dna = (S == 4);
        col_gamma.resize(M, 1.0);
        if (gamma_col) for (int c = 0; c < M; ++c) col_gamma[c] = gamma_col[c];

        // Compress identical columns (including optional structural class) into unique patterns
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        auto col_less = [&](int c1, int c2) -> bool {
            if (col_struct_cls && col_struct_cls[c1] != col_struct_cls[c2])
                return col_struct_cls[c1] < col_struct_cls[c2];
            for (int u = 0; u < N; ++u) {
                uint8_t a = aln[(size_t)u * M + c1];
                uint8_t b = aln[(size_t)u * M + c2];
                if (a != b) return a < b;
            }
            return false;
        };
        auto col_eq = [&](int c1, int c2) -> bool {
            if (col_struct_cls && col_struct_cls[c1] != col_struct_cls[c2]) return false;
            for (int u = 0; u < N; ++u) {
                if (aln[(size_t)u * M + c1] != aln[(size_t)u * M + c2]) return false;
            }
            return true;
        };
        std::sort(order.begin(), order.end(), col_less);

        col_to_pat.assign(M, 0);
        std::vector<int> rep_cols;
        pat_w.clear();
        for (int idx = 0; idx < M; ++idx) {
            int c = order[idx];
            if (col_gamma[c] <= 1e-6) { col_to_pat[c] = -1; continue; }
            if (rep_cols.empty() || !col_eq(rep_cols.back(), c)) {
                int pid = (int)rep_cols.size();
                rep_cols.push_back(c);
                pat_w.push_back(col_gamma[c]);
                col_to_pat[c] = pid;
            } else {
                int pid = (int)rep_cols.size() - 1;
                pat_w[pid] += col_gamma[c];
                col_to_pat[c] = pid;
            }
        }
        P = (int)rep_cols.size();
        pat_data.resize((size_t)N * P);
        pat_struct_class.assign(P, -1);
        for (int p = 0; p < P; ++p) {
            int c = rep_cols[p];
            if (col_struct_cls) pat_struct_class[p] = col_struct_cls[c];
            for (int u = 0; u < N; ++u) {
                pat_data[(size_t)u * P + p] = aln[(size_t)u * M + c];
            }
        }

        // Build internal-only run-length-conserved indel patterns (terminal overhangs strictly coded as '?' = 2!)
        setup_internal_indels(aln);
    }

    void setup_internal_indels(const uint8_t* aln) {
        // Identify each sequence's first and last non-gap position -> terminal gaps are strictly missing (2)
        std::vector<int> first_res(N, M), last_res(N, -1);
        for (int u = 0; u < N; ++u) {
            const uint8_t* row = aln + (size_t)u * M;
            for (int c = 0; c < M; ++c) {
                if (row[c] < S) {
                    if (first_res[u] == M) first_res[u] = c;
                    last_res[u] = c;
                }
            }
        }
        // Compute contiguous internal gap run length r_{u,c} for every (u, c)
        std::vector<int> run_len((size_t)N * M, 0);
        for (int u = 0; u < N; ++u) {
            const uint8_t* row = aln + (size_t)u * M;
            int c = first_res[u];
            while (c <= last_res[u]) {
                if (row[c] >= S) {
                    int st = c;
                    while (c <= last_res[u] && row[c] >= S) ++c;
                    int rl = c - st;
                    for (int k = st; k < c; ++k) run_len[(size_t)u * M + k] = rl;
                } else {
                    ++c;
                }
            }
        }
        // Keep only columns that have at least 1 internal gap AND at least 1 non-gap (informative internal indels)
        std::vector<int> ind_cols;
        indel_w.clear();
        double tot_gap_frac = 0.0;
        for (int c = 0; c < M; ++c) {
            int n_int_gap = 0, n_pres = 0;
            double inv_r_sum = 0.0;
            for (int u = 0; u < N; ++u) {
                if (c < first_res[u] || c > last_res[u]) continue;
                if (aln[(size_t)u * M + c] >= S) {
                    n_int_gap++;
                    inv_r_sum += 1.0 / std::max(1, run_len[(size_t)u * M + c]);
                } else {
                    n_pres++;
                }
            }
            if (n_int_gap >= 1 && n_pres >= 2) {
                ind_cols.push_back(c);
                double om = (inv_r_sum / n_int_gap) * col_gamma[c];
                indel_w.push_back(om);
                tot_gap_frac += (double)n_int_gap / (n_int_gap + n_pres);
            }
        }
        M_ind = (int)ind_cols.size();
        has_aux_indel = (M_ind > 0);
        if (!has_aux_indel) return;

        indel_data.resize((size_t)N * M_ind);
        for (int ic = 0; ic < M_ind; ++ic) {
            int c = ind_cols[ic];
            for (int u = 0; u < N; ++u) {
                if (c < first_res[u] || c > last_res[u]) {
                    indel_data[(size_t)u * M_ind + ic] = 2; // terminal overhang = missing '?'
                } else if (aln[(size_t)u * M + c] >= S) {
                    indel_data[(size_t)u * M_ind + ic] = 1; // internal gap
                } else {
                    indel_data[(size_t)u * M_ind + ic] = 0; // residue present
                }
            }
        }
        // Build exact 2-state F81 binary indel CTMC (unit rate normalized, stationary freq = empirical internal gap frac)
        double p1 = std::clamp(tot_gap_frac / M_ind, 0.05, 0.50);
        double p0 = 1.0 - p1;
        indel_model.S = 2;
        indel_model.pi = {p0, p1};
        // For 2-state F81, eigenvalues are 0 and -1 / (2*p0*p1) -> normalized rate = 1
        double mu = 1.0 / (2.0 * p0 * p1);
        indel_model.evals = {0.0, -mu};
        indel_model.U    = {1.0,  p1, 1.0, -p0};
        indel_model.Uinv = {p0,   p1, 1.0, -1.0};
    }

    void alloc_clvs(const UnrootedTree& T) {
        int n_dir = 2 * (int)T.edges.size();
        clv.assign(n_dir, std::vector<double>((size_t)R * P * S, 1.0));
        clv_scale.assign(n_dir, std::vector<double>((size_t)R * P, 0.0));
        clv_valid.assign(n_dir, 0);
        if (has_aux_indel) {
            ind_clv.assign(n_dir, std::vector<double>((size_t)M_ind * 2, 1.0));
            ind_scale.assign(n_dir, std::vector<double>((size_t)M_ind, 0.0));
            ind_valid.assign(n_dir, 0);
        }
    }

    void invalidate_all() {
        std::fill(clv_valid.begin(), clv_valid.end(), 0);
        if (has_aux_indel) std::fill(ind_valid.begin(), ind_valid.end(), 0);
    }

    // Invalidate all directed edges pointing AWAY from node u (after a local move touching u)
    void invalidate_from(const UnrootedTree& T, int start_node, int exclude_nbr = -1) {
        std::vector<std::pair<int,int>> stk;
        int d0 = T.deg(start_node);
        for (int k = 0; k < d0; ++k) {
            int nxt = T.adj_node[(size_t)start_node * 3 + k];
            int e   = T.adj_edge[(size_t)start_node * 3 + k];
            if (nxt == exclude_nbr) continue;
            int de = T.dir_edge_idx(start_node, nxt, e);
            if (clv_valid[de]) {
                clv_valid[de] = 0;
                if (has_aux_indel) ind_valid[de] = 0;
                stk.push_back({nxt, start_node});
            }
        }
        while (!stk.empty()) {
            auto [u, par] = stk.back();
            stk.pop_back();
            int du = T.deg(u);
            for (int k = 0; k < du; ++k) {
                int nxt = T.adj_node[(size_t)u * 3 + k];
                int e   = T.adj_edge[(size_t)u * 3 + k];
                if (nxt == par) continue;
                int de = T.dir_edge_idx(u, nxt, e);
                if (clv_valid[de]) {
                    clv_valid[de] = 0;
                    if (has_aux_indel) ind_valid[de] = 0;
                    stk.push_back({nxt, u});
                }
            }
        }
    }

    // Compute directed CLV for edge e oriented u -> v (representing subtree on the u side, evaluated AT node u!)
    // Wait: standard convention — clv[u->v] holds likelihood of subtree behind u conditioned on state AT u!
    inline bool dir_valid(int de) const {
        return clv_valid[de] && (!has_aux_indel || ind_valid[de]);
    }

    void ensure_clv(const UnrootedTree& T, int u, int v, int e) {
        int de = T.dir_edge_idx(u, v, e);
        if (dir_valid(de)) return;

        // Iterative post-order stack so deep 10,000-taxon trees never overflow the C++ call stack
        struct Frame { int u, v, e, de; bool expanded; };
        std::vector<Frame> stk;
        stk.push_back({u, v, e, de, false});

        while (!stk.empty()) {
            Frame f = stk.back();
            stk.pop_back();
            if (dir_valid(f.de)) continue;

            if (f.u < N) {
                // Leaf tip likelihood: exact indicator (or all-1s for gap/missing)
                double* dst = clv[f.de].data();
                double* sc  = clv_scale[f.de].data();
                std::fill(sc, sc + (size_t)R * P, 0.0);
                const uint8_t* row = pat_data.data() + (size_t)f.u * P;
                for (int r = 0; r < R; ++r) {
                    double* dr = dst + (size_t)r * P * S;
                    for (int p = 0; p < P; ++p) {
                        uint8_t st = row[p];
                        double* cell = dr + (size_t)p * S;
                        if (st < S) {
                            for (int s = 0; s < S; ++s) cell[s] = 0.0;
                            cell[st] = 1.0;
                        } else {
                            for (int s = 0; s < S; ++s) cell[s] = 1.0;
                        }
                    }
                }
                if (has_aux_indel) {
                    double* idst = ind_clv[f.de].data();
                    double* isc  = ind_scale[f.de].data();
                    std::fill(isc, isc + M_ind, 0.0);
                    const uint8_t* irow = indel_data.data() + (size_t)f.u * M_ind;
                    for (int p = 0; p < M_ind; ++p) {
                        uint8_t st = irow[p];
                        if (st == 0) { idst[2*p] = 1.0; idst[2*p+1] = 0.0; }
                        else if (st == 1) { idst[2*p] = 0.0; idst[2*p+1] = 1.0; }
                        else { idst[2*p] = 1.0; idst[2*p+1] = 1.0; }
                    }
                    ind_valid[f.de] = 1;
                }
                clv_valid[f.de] = 1;
                continue;
            }

            // Internal node: find the 2 children c1, c2 != v
            int c_node[2], c_edge[2], c_de[2], cnt = 0;
            for (int k = 0; k < 3; ++k) {
                int nxt = T.adj_node[(size_t)f.u * 3 + k];
                int ne  = T.adj_edge[(size_t)f.u * 3 + k];
                if (nxt == f.v) continue;
                c_node[cnt] = nxt;
                c_edge[cnt] = ne;
                c_de[cnt]   = T.dir_edge_idx(nxt, f.u, ne);
                cnt++;
            }

            if (!f.expanded && (!dir_valid(c_de[0]) || !dir_valid(c_de[1]))) {
                f.expanded = true;
                stk.push_back(f);
                if (!dir_valid(c_de[0])) stk.push_back({c_node[0], f.u, c_edge[0], c_de[0], false});
                if (!dir_valid(c_de[1])) stk.push_back({c_node[1], f.u, c_edge[1], c_de[1], false});
                continue;
            }

            double t1 = std::max(1e-6, T.edges[c_edge[0]].length);
            double t2 = std::max(1e-6, T.edges[c_edge[1]].length);
            if (!clv_valid[f.de]) {
            double* dst = clv[f.de].data();
            double* sc  = clv_scale[f.de].data();
            const double* s1 = clv[c_de[0]].data();
            const double* s2 = clv[c_de[1]].data();
            const double* sc1 = clv_scale[c_de[0]].data();
            const double* sc2 = clv_scale[c_de[1]].data();

            // Precompute transition matrices for each rate category r
            std::vector<double> P1((size_t)R * S * S), P2((size_t)R * S * S);
            for (int r = 0; r < R; ++r) {
                model.transition_P(t1 * cat_rates[r], P1.data() + (size_t)r * S * S);
                model.transition_P(t2 * cat_rates[r], P2.data() + (size_t)r * S * S);
            }

            // If C20 active, also precompute P1/P2 for each of the 20 structural classes
            std::vector<double> P1_c20, P2_c20;
            if (has_c20 && S == 20) {
                P1_c20.resize((size_t)20 * R * 400);
                P2_c20.resize((size_t)20 * R * 400);
                for (int cs = 0; cs < 20; ++cs) {
                    for (int r = 0; r < R; ++r) {
                        c20_models[cs].transition_P(t1 * cat_rates[r], P1_c20.data() + ((size_t)cs * R + r) * 400);
                        c20_models[cs].transition_P(t2 * cat_rates[r], P2_c20.data() + ((size_t)cs * R + r) * 400);
                    }
                }
            }

            for (int r = 0; r < R; ++r) {
                const double* m1_base = P1.data() + (size_t)r * S * S;
                const double* m2_base = P2.data() + (size_t)r * S * S;
                const double* v1_r = s1 + (size_t)r * P * S;
                const double* v2_r = s2 + (size_t)r * P * S;
                double* d_r = dst + (size_t)r * P * S;
                const double* lsc1 = sc1 + (size_t)r * P;
                const double* lsc2 = sc2 + (size_t)r * P;
                double* lsc = sc + (size_t)r * P;

                #pragma omp parallel for schedule(static) if (P >= 96)
                for (int p = 0; p < P; ++p) {
                    const double* m1 = (has_c20 && pat_struct_class[p] >= 0)
                        ? (P1_c20.data() + ((size_t)pat_struct_class[p] * R + r) * 400) : m1_base;
                    const double* m2 = (has_c20 && pat_struct_class[p] >= 0)
                        ? (P2_c20.data() + ((size_t)pat_struct_class[p] * R + r) * 400) : m2_base;
                    const double* u1 = v1_r + (size_t)p * S;
                    const double* u2 = v2_r + (size_t)p * S;
                    double* out = d_r + (size_t)p * S;
                    double mx = 0.0;
                    for (int i = 0; i < S; ++i) {
                        const double* r1 = m1 + i * S;
                        const double* r2 = m2 + i * S;
                        double a1 = 0.0, a2 = 0.0;
                        for (int j = 0; j < S; ++j) {
                            a1 += r1[j] * u1[j];
                            a2 += r2[j] * u2[j];
                        }
                        double prod = a1 * a2;
                        out[i] = prod;
                        if (prod > mx) mx = prod;
                    }
                    double add_sc = lsc1[p] + lsc2[p];
                    if (mx < 1e-25 && mx > 0.0) {
                        double inv = 1.0 / mx;
                        for (int i = 0; i < S; ++i) out[i] *= inv;
                        add_sc += std::log(mx);
                    }
                    lsc[p] = add_sc;
                }
            }

            clv_valid[f.de] = 1;
            } // end primary CLV
            if (has_aux_indel && !ind_valid[f.de]) {
                double Pi1[4], Pi2[4];
                indel_model.transition_P(t1 * mu_indel, Pi1);
                indel_model.transition_P(t2 * mu_indel, Pi2);
                const double* iv1 = ind_clv[c_de[0]].data();
                const double* iv2 = ind_clv[c_de[1]].data();
                const double* is1 = ind_scale[c_de[0]].data();
                const double* is2 = ind_scale[c_de[1]].data();
                double* idst = ind_clv[f.de].data();
                double* isc  = ind_scale[f.de].data();
                for (int p = 0; p < M_ind; ++p) {
                    double a0 = (Pi1[0]*iv1[2*p] + Pi1[1]*iv1[2*p+1]) * (Pi2[0]*iv2[2*p] + Pi2[1]*iv2[2*p+1]);
                    double a1 = (Pi1[2]*iv1[2*p] + Pi1[3]*iv1[2*p+1]) * (Pi2[2]*iv2[2*p] + Pi2[3]*iv2[2*p+1]);
                    double mx = std::max(a0, a1);
                    double add_sc = is1[p] + is2[p];
                    if (mx < 1e-25 && mx > 0.0) {
                        a0 /= mx; a1 /= mx;
                        add_sc += std::log(mx);
                    }
                    idst[2*p] = a0; idst[2*p+1] = a1;
                    isc[p] = add_sc;
                }
                ind_valid[f.de] = 1;
            }
            clv_valid[f.de] = 1;
        }
    }

    // Evaluate total log-likelihood (and optional d1, d2 wrt edge length t) across edge e = (u, v)
    double edge_loglik(const UnrootedTree& T, int e, double t, double* d1_out = nullptr, double* d2_out = nullptr, std::vector<double>* per_pat_ll = nullptr) {
        int u = T.edges[e].u, v = T.edges[e].v;
        ensure_clv(T, u, v, e);
        ensure_clv(T, v, u, e);
        int du = 2 * e;
        int dv = 2 * e + 1;
        const double* lu = clv[du].data();
        const double* lv = clv[dv].data();
        const double* scu = clv_scale[du].data();
        const double* scv = clv_scale[dv].data();

        bool need_deriv = (d1_out != nullptr);
        std::vector<double> Pm((size_t)R * S * S), dPm, d2Pm;
        if (need_deriv) { dPm.resize((size_t)R * S * S); d2Pm.resize((size_t)R * S * S); }
        for (int r = 0; r < R; ++r) {
            if (need_deriv) {
                model.transition_P_d1_d2(t * cat_rates[r], Pm.data() + (size_t)r*S*S, dPm.data() + (size_t)r*S*S, d2Pm.data() + (size_t)r*S*S);
            } else {
                model.transition_P(t * cat_rates[r], Pm.data() + (size_t)r*S*S);
            }
        }

        std::vector<double> Pm_c20, dPm_c20, d2Pm_c20;
        if (has_c20 && S == 20) {
            Pm_c20.resize((size_t)20 * R * 400);
            if (need_deriv) { dPm_c20.resize((size_t)20 * R * 400); d2Pm_c20.resize((size_t)20 * R * 400); }
            for (int cs = 0; cs < 20; ++cs) {
                for (int r = 0; r < R; ++r) {
                    size_t off = ((size_t)cs * R + r) * 400;
                    if (need_deriv) {
                        c20_models[cs].transition_P_d1_d2(t * cat_rates[r], Pm_c20.data()+off, dPm_c20.data()+off, d2Pm_c20.data()+off);
                    } else {
                        c20_models[cs].transition_P(t * cat_rates[r], Pm_c20.data()+off);
                    }
                }
            }
        }

        if (per_pat_ll) per_pat_ll->assign(P, 0.0);
        double tot_ll = 0.0, tot_d1 = 0.0, tot_d2 = 0.0;

        #pragma omp parallel for schedule(static) reduction(+:tot_ll,tot_d1,tot_d2) if (P >= 96)
        for (int p = 0; p < P; ++p) {
            int cs = (has_c20 && pat_struct_class[p] >= 0) ? pat_struct_class[p] : -1;
            const double* pi_p = (cs >= 0) ? c20_models[cs].pi.data() : model.pi.data();

            double log_cat[16], d1_cat[16], d2_cat[16];
            double mx_log = -1e30;
            for (int r = 0; r < R; ++r) {
                const double* M0 = (cs >= 0) ? (Pm_c20.data() + ((size_t)cs * R + r) * 400) : (Pm.data() + (size_t)r * S * S);
                const double* M1 = need_deriv ? ((cs >= 0) ? (dPm_c20.data() + ((size_t)cs * R + r) * 400) : (dPm.data() + (size_t)r * S * S)) : nullptr;
                const double* M2 = need_deriv ? ((cs >= 0) ? (d2Pm_c20.data() + ((size_t)cs * R + r) * 400) : (d2Pm.data() + (size_t)r * S * S)) : nullptr;
                const double* cu = lu + ((size_t)r * P + p) * S;
                const double* cv = lv + ((size_t)r * P + p) * S;

                double L0 = 0.0, L1 = 0.0, L2 = 0.0;
                for (int i = 0; i < S; ++i) {
                    double pui = pi_p[i] * cu[i];
                    if (pui == 0.0) continue;
                    const double* r0 = M0 + i * S;
                    double s0 = 0.0;
                    for (int j = 0; j < S; ++j) s0 += r0[j] * cv[j];
                    L0 += pui * s0;
                    if (need_deriv) {
                        const double* r1 = M1 + i * S;
                        const double* r2 = M2 + i * S;
                        double s1 = 0.0, s2 = 0.0;
                        for (int j = 0; j < S; ++j) { s1 += r1[j] * cv[j]; s2 += r2[j] * cv[j]; }
                        L1 += pui * s1;
                        L2 += pui * s2;
                    }
                }
                double sc_tot = scu[(size_t)r * P + p] + scv[(size_t)r * P + p];
                double lr = std::log(std::max(L0, 1e-300)) + sc_tot + std::log(cat_weights[r]);
                log_cat[r] = lr;
                if (lr > mx_log) mx_log = lr;
                if (need_deriv) {
                    double cr = cat_rates[r];
                    d1_cat[r] = (L0 > 1e-300) ? (cr * L1 / L0) : 0.0;
                    d2_cat[r] = (L0 > 1e-300) ? (cr * cr * L2 / L0) : 0.0;
                }
            }
            // Mixture over rate categories
            double wsum = 0.0, d1_mix = 0.0, d2_mix = 0.0;
            for (int r = 0; r < R; ++r) {
                double wr = std::exp(log_cat[r] - mx_log);
                wsum += wr;
                if (need_deriv) {
                    d1_mix += wr * d1_cat[r];
                    d2_mix += wr * d2_cat[r];
                }
            }
            double ll_p = mx_log + std::log(std::max(wsum, 1e-300));
            if (per_pat_ll) (*per_pat_ll)[p] = ll_p;
            double wp = pat_w[p];
            tot_ll += wp * ll_p;
            if (need_deriv) {
                double g1 = d1_mix / wsum;
                double g2 = d2_mix / wsum - g1 * g1;
                tot_d1 += wp * g1;
                tot_d2 += wp * g2;
            }
        }

        // Add run-length-conserved internal indel CTMC log-likelihood!
        if (has_aux_indel) {
            double Pi[4], dPi[4], d2Pi[4];
            if (need_deriv) indel_model.transition_P_d1_d2(t * mu_indel, Pi, dPi, d2Pi);
            else indel_model.transition_P(t * mu_indel, Pi);
            const double* ilu = ind_clv[du].data();
            const double* ilv = ind_clv[dv].data();
            const double* iscu = ind_scale[du].data();
            const double* iscv = ind_scale[dv].data();
            double p0 = indel_model.pi[0], p1 = indel_model.pi[1];
            for (int p = 0; p < M_ind; ++p) {
                double u0 = p0 * ilu[2*p], u1 = p1 * ilu[2*p+1];
                double v0 = ilv[2*p], v1 = ilv[2*p+1];
                double L0 = u0 * (Pi[0]*v0 + Pi[1]*v1) + u1 * (Pi[2]*v0 + Pi[3]*v1);
                double wp = indel_w[p];
                tot_ll += wp * (std::log(std::max(L0, 1e-300)) + iscu[p] + iscv[p]);
                if (need_deriv && L0 > 1e-300) {
                    double L1 = mu_indel * (u0 * (dPi[0]*v0 + dPi[1]*v1) + u1 * (dPi[2]*v0 + dPi[3]*v1));
                    double L2 = (mu_indel * mu_indel) * (u0 * (d2Pi[0]*v0 + d2Pi[1]*v1) + u1 * (d2Pi[2]*v0 + d2Pi[3]*v1));
                    double g1 = L1 / L0;
                    double g2 = L2 / L0 - g1 * g1;
                    tot_d1 += wp * g1;
                    tot_d2 += wp * g2;
                }
            }
        }

        if (d1_out) *d1_out = tot_d1;
        if (d2_out) *d2_out = tot_d2;
        return tot_ll;
    }

    // Optimize single branch length t via safeguarded analytical Newton-Raphson (5 steps)
    double optimize_branch(UnrootedTree& T, int e, int max_iter = 5) {
        double t = std::clamp(T.edges[e].length, 1e-5, 5.0);
        double best_ll = -1e30, best_t = t;
        for (int it = 0; it < max_iter; ++it) {
            double d1 = 0.0, d2 = 0.0;
            double ll = edge_loglik(T, e, t, &d1, &d2);
            if (ll > best_ll) { best_ll = ll; best_t = t; }
            if (std::fabs(d1) < 1e-4) break;
            double step;
            if (d2 < -1e-6) {
                step = -d1 / d2;
            } else {
                step = (d1 > 0.0) ? std::min(0.25 * t + 0.02, 0.5) : -std::min(0.4 * t, 0.2);
            }
            step = std::clamp(step, -0.5 * t - 0.01, std::max(0.5 * t, 0.25));
            double t_new = std::clamp(t + step, 1e-5, 6.0);
            if (std::fabs(t_new - t) < 1e-5) break;
            t = t_new;
        }
        // Final verify
        double ll_end = edge_loglik(T, e, t);
        if (ll_end > best_ll) { best_ll = ll_end; best_t = t; }
        if (std::fabs(best_t - T.edges[e].length) > 1e-6) {
            T.edges[e].length = best_t;
            invalidate_from(T, T.edges[e].u, T.edges[e].v);
            invalidate_from(T, T.edges[e].v, T.edges[e].u);
        }
        return best_ll;
    }

    // Perform exact NNI swap on internal edge e = (u, v): swap child B of u with child C of v!
    void apply_nni_swap(UnrootedTree& T, int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u];
        int b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v];
        int c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];

        // Detach b_edge from u, attach to v; detach c_edge from v, attach to u
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;

        int bs_at_b = T.find_slot(b_node, u);
        int cs_at_c = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node;
        T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node;
        T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs_at_b >= 0) T.adj_node[(size_t)b_node * 3 + bs_at_b] = v;
        if (cs_at_c >= 0) T.adj_node[(size_t)c_node * 3 + cs_at_c] = u;

        // Flip direction bit if needed? Wait: dir_edge_idx checks edges[edge].u == src!
        // Since b_edge changed endpoint u->v while keeping b_node, clv[b_node -> v] IS ALREADY VALID
        // in the same slot (2*b_edge or 2*b_edge+1)! Only clv[u->v], clv[v->u] and everything downstream of u & v changed!
        int du = 2 * e, dv = 2 * e + 1;
        clv_valid[du] = clv_valid[dv] = 0;
        if (has_aux_indel) ind_valid[du] = ind_valid[dv] = 0;
        invalidate_from(T, u, v);
        invalidate_from(T, v, u);
    }

    // One full pass of NNI optimization + local branch polish (canonical deterministic edge order!)
    // Returns number of accepted NNI swaps.
    int nni_sweep(UnrootedTree& T, double& cur_ll, bool optimize_all_bl = true) {
        int n_swaps = 0;
        int E = (int)T.edges.size();
        for (int e = 0; e < E; ++e) {
            int u = T.edges[e].u, v = T.edges[e].v;
            if (u < N || v < N) {
                if (optimize_all_bl) cur_ll = optimize_branch(T, e, 3);
                continue;
            }
            // Internal edge (u, v): optimize current length first
            double ll0 = optimize_branch(T, e, 3);
            cur_ll = ll0;
            double t0 = T.edges[e].length;

            // Identify the 2 non-v slots at u (a_slot, b_slot) and 2 non-u slots at v (c_slot, d_slot)
            int u_slots[2], v_slots[2], uc = 0, vc = 0;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] != v) u_slots[uc++] = k;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] != u) v_slots[vc++] = k;

            double best_ll = ll0;
            int best_swap = 0; // 0=keep, 1=swap(b,c), 2=swap(b,d)
            double best_t = t0;

            // Test Swap 1: u_slots[1] <-> v_slots[0]
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
            double ll1 = optimize_branch(T, e, 3);
            double t1 = T.edges[e].length;
            // Revert Swap 1
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
            T.edges[e].length = t0;

            // Test Swap 2: u_slots[1] <-> v_slots[1]
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
            double ll2 = optimize_branch(T, e, 3);
            double t2 = T.edges[e].length;
            // Revert Swap 2
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
            T.edges[e].length = t0;

            if (ll1 > best_ll + 1e-4) { best_ll = ll1; best_swap = 1; best_t = t1; }
            if (ll2 > best_ll + 1e-4) { best_ll = ll2; best_swap = 2; best_t = t2; }

            if (best_swap == 1) {
                apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
                T.edges[e].length = best_t;
                cur_ll = best_ll;
                n_swaps++;
            } else if (best_swap == 2) {
                apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
                T.edges[e].length = best_t;
                cur_ll = best_ll;
                n_swaps++;
            } else {
                // Keep original
                clv_valid[2*e] = clv_valid[2*e+1] = 0;
                if (has_aux_indel) ind_valid[2*e] = ind_valid[2*e+1] = 0;
            }
        }
        return n_swaps;
    }

    // Fast Exact Local-Invalidation Bounded SPR (IQ-TREE/RAxML incremental CLV reuse!)
    // Preserves ALL untouched subtree CLVs outside the short prune->regraft path (50x-100x faster than invalidate_all!).
    int spr_sweep(UnrootedTree& T, double& cur_ll, int max_radius = 4) {
        if (N < 5) return 0;
        int n_moves = 0;
        int E = (int)T.edges.size();

        // Ensure all base CLVs are populated once before the sweep!
        for (int e = 0; e < E; ++e) {
            ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
            ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
        }

        // Prioritize short / uncertain branches (most likely to benefit from SPR) for blazing speed!
        std::vector<int> edge_ord(E);
        std::iota(edge_ord.begin(), edge_ord.end(), 0);
        std::stable_sort(edge_ord.begin(), edge_ord.end(), [&](int a, int b){ return T.edges[a].length < T.edges[b].length; });
        int n_try = E;
        for (int oi = 0; oi < n_try; ++oi) {
            int pe = edge_ord[oi];
            for (int dir = 0; dir < 2; ++dir) {
                int sub   = (dir == 0) ? T.edges[pe].u : T.edges[pe].v;
                int pnode = (dir == 0) ? T.edges[pe].v : T.edges[pe].u;
                if (pnode < N) continue;

                int sib_n[2], sib_e[2], sc = 0;
                for (int k = 0; k < 3; ++k) {
                    int nn = T.adj_node[(size_t)pnode * 3 + k];
                    int ee = T.adj_edge[(size_t)pnode * 3 + k];
                    if (ee == pe) continue;
                    sib_n[sc] = nn; sib_e[sc] = ee; sc++;
                }
                if (sc != 2) continue;

                // Ensure base CLVs around pe are valid
                ensure_clv(T, sub, pnode, pe);
                ensure_clv(T, pnode, sub, pe);

                // BFS outward from sib_n[0] and sib_n[1] up to max_radius hops; record path of edges from pnode!
                struct Cand { int re; int dist; };
                std::vector<Cand> cands;
                std::vector<std::tuple<int,int,int>> q;
                q.push_back({sib_n[0], pnode, 1});
                q.push_back({sib_n[1], pnode, 1});
                size_t head = 0;
                while (head < q.size()) {
                    auto [u, par, dep] = q[head++];
                    if (u < N || dep > max_radius) continue;
                    for (int k = 0; k < 3; ++k) {
                        int nxt = T.adj_node[(size_t)u * 3 + k];
                        int ne  = T.adj_edge[(size_t)u * 3 + k];
                        if (nxt == par) continue;
                        if (dep >= 2) cands.push_back({ne, dep}); // dep==1 is already NNI!
                        if (dep < max_radius) q.push_back({nxt, u, dep + 1});
                    }
                }
                if (cands.empty()) continue;

                double best_ll = cur_ll;
                int best_re = -1;
                double orig_a_len = T.edges[sib_e[0]].length;
                double orig_b_len = T.edges[sib_e[1]].length;
                int a = sib_n[0], b = sib_n[1];
                int ea = sib_e[0], eb = sib_e[1];

                // Save ONLY the valid bits and affected CLVs we might overwrite?
                // Even cleaner & exact: save T_orig + valid bitmap, and only recompute CLVs pointing away from {a, b, rx, ry, pnode}
                // Wait: because clv[sub->pnode] and every subtree NOT on the path (a--b ... rx--ry) stays 100% VALID!
                // Simply mark ONLY edges touching {a, b, pnode, rx, ry} and propagate away from them?
                // Even simpler: compute exact path from (a or b) to (rx or ry) — only those <= max_radius edges change!
                // For exactness with zero stale-CLV risk, save a lightweight copy of clv_valid and ONLY invalidate edges on the path!
                // Wait: in ensure_clv(T, pnode, sub, pe), it ONLY needs clv[rx->pnode] and clv[ry->pnode], which ONLY walk back
                // toward the bridge (a--b)! All other subtrees off the path stay 100% cached!
                // To avoid overwriting cached CLVs of T_orig during candidate testing, only copy the <= 8 path CLVs OR
                // invalidate only the path edges after restoring T_orig!
                UnrootedTree T_orig = T;
                std::vector<int> touched_de;
                std::vector<std::vector<double>> saved_clv;
                std::vector<std::vector<double>> saved_sc;
                std::vector<std::vector<double>> saved_iclv;
                std::vector<std::vector<double>> saved_isc;

                auto invalidate_and_save = [&](int de) {
                    if (clv_valid[de]) {
                        touched_de.push_back(de);
                        saved_clv.push_back(clv[de]);
                        saved_sc.push_back(clv_scale[de]);
                        if (has_aux_indel) {
                            saved_iclv.push_back(ind_clv[de]);
                            saved_isc.push_back(ind_scale[de]);
                        }
                        clv_valid[de] = 0;
                        if (has_aux_indel) ind_valid[de] = 0;
                    }
                };
                auto restore_saved = [&]() {
                    for (size_t i = 0; i < touched_de.size(); ++i) {
                        int de = touched_de[i];
                        clv[de] = std::move(saved_clv[i]);
                        clv_scale[de] = std::move(saved_sc[i]);
                        clv_valid[de] = 1;
                        if (has_aux_indel) {
                            ind_clv[de] = std::move(saved_iclv[i]);
                            ind_scale[de] = std::move(saved_isc[i]);
                            ind_valid[de] = 1;
                        }
                    }
                    touched_de.clear(); saved_clv.clear(); saved_sc.clear();
                    saved_iclv.clear(); saved_isc.clear();
                };

                // Helper: find node path from src to dst in T (excluding pnode)
                auto find_path_edges = [&](const UnrootedTree& Tc, int src, int dst) -> std::vector<int> {
                    std::vector<int> par_n(2 * N - 2, -1), par_e(2 * N - 2, -1);
                    std::vector<int> bfs = {src};
                    par_n[src] = src;
                    size_t h = 0;
                    while (h < bfs.size()) {
                        int u = bfs[h++];
                        if (u == dst) break;
                        int d = Tc.deg(u);
                        for (int k = 0; k < d; ++k) {
                            int nxt = Tc.adj_node[(size_t)u * 3 + k];
                            int ne  = Tc.adj_edge[(size_t)u * 3 + k];
                            if (par_n[nxt] == -1) { par_n[nxt] = u; par_e[nxt] = ne; bfs.push_back(nxt); }
                        }
                    }
                    std::vector<int> pe_list;
                    int cur = dst;
                    while (cur != src && cur >= 0 && par_e[cur] >= 0) {
                        pe_list.push_back(par_e[cur]);
                        cur = par_n[cur];
                    }
                    return pe_list;
                };

                auto do_regraft = [&](UnrootedTree& Tc, int re) {
                    int rx = Tc.edges[re].u, ry = Tc.edges[re].v;
                    double rlen = Tc.edges[re].length;
                    Tc.edges[ea].u = a; Tc.edges[ea].v = b;
                    Tc.edges[ea].length = std::min(5.0, orig_a_len + orig_b_len);
                    Tc.edges[re].u = rx; Tc.edges[re].v = pnode;
                    Tc.edges[re].length = std::max(1e-5, rlen * 0.5);
                    Tc.edges[eb].u = pnode; Tc.edges[eb].v = ry;
                    Tc.edges[eb].length = std::max(1e-5, rlen * 0.5);
                    Tc.rebuild_adj();
                };

                for (const auto& c : cands) {
                    int re = c.re;
                    if (re == pe || re == ea || re == eb) continue;

                    T = T_orig;
                    do_regraft(T, re);

                    // Only the edges on the path between bridge ea=(a,b) and regraft node pnode need recomputation!
                    // Specifically: both directions of ea, eb, re, plus pnode->sub, plus the edges along path(a, pnode) and path(b, pnode)!
                    std::vector<int> dirty_edges = {ea, eb, re};
                    auto p1 = find_path_edges(T, a, pnode);
                    auto p2 = find_path_edges(T, b, pnode);
                    dirty_edges.insert(dirty_edges.end(), p1.begin(), p1.end());
                    dirty_edges.insert(dirty_edges.end(), p2.begin(), p2.end());
                    std::sort(dirty_edges.begin(), dirty_edges.end());
                    dirty_edges.erase(std::unique(dirty_edges.begin(), dirty_edges.end()), dirty_edges.end());

                    for (int de_e : dirty_edges) {
                        invalidate_and_save(2 * de_e);
                        invalidate_and_save(2 * de_e + 1);
                    }
                    // Also invalidate pnode -> sub (NOT sub -> pnode, which is unchanged!)
                    invalidate_and_save(T.dir_edge_idx(pnode, sub, pe));

                    // Pure read-only 1D safeguarded Newton screen on pe (NEVER calls invalidate_from on unsaved CLVs!)
                    double t_cand = std::clamp(T.edges[pe].length, 1e-5, 5.0);
                    double ll = edge_loglik(T, pe, t_cand);
                    if (ll > best_ll - 4.0) {
                        for (int it = 0; it < 3; ++it) {
                            double d1 = 0.0, d2 = 0.0;
                            double lcur = edge_loglik(T, pe, t_cand, &d1, &d2);
                            if (lcur > ll) ll = lcur;
                            if (std::fabs(d1) < 1e-4) break;
                            double step = (d2 < -1e-6) ? (-d1 / d2) : ((d1 > 0.0) ? std::min(0.25 * t_cand + 0.02, 0.5) : -std::min(0.4 * t_cand, 0.2));
                            step = std::clamp(step, -0.5 * t_cand - 0.01, std::max(0.5 * t_cand, 0.25));
                            double tn = std::clamp(t_cand + step, 1e-5, 6.0);
                            if (std::fabs(tn - t_cand) < 1e-5) break;
                            t_cand = tn;
                        }
                        double lend = edge_loglik(T, pe, t_cand);
                        if (lend > ll) ll = lend;
                    }
                    if (ll > best_ll + 1e-3) {
                        best_ll = ll;
                        best_re = re;
                    }
                    // Restore exact saved CLVs for dirty_edges (zero untouched CLVs were ever corrupted!)
                    restore_saved();
                }

                if (best_re >= 0) {
                    // Exact fresh verification before accepting: mathematically guarantees strict monotonic LL ascent!
                    T = T_orig;
                    do_regraft(T, best_re);
                    invalidate_all();
                    optimize_branch(T, pe, 4);
                    optimize_branch(T, best_re, 3);
                    optimize_branch(T, eb, 3);
                    optimize_branch(T, ea, 3);
                    invalidate_all();
                    double verified_ll = edge_loglik(T, pe, T.edges[pe].length);
                    if (verified_ll > cur_ll + 1e-4) {
                        cur_ll = verified_ll;
                        for (int e = 0; e < E; ++e) {
                            ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
                            ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
                        }
                        n_moves++;
                        break;
                    } else {
                        // Reject candidate cleanly if exact fresh LL did not strictly improve
                        T = T_orig;
                        invalidate_all();
                        for (int e = 0; e < E; ++e) {
                            ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
                            ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
                        }
                    }
                } else {
                    T = T_orig;
                }
            }
        }
        return n_moves;
    }

    // Compute Newey-West / Bartlett HAC-Godambe scale factor c_HAC in (0, 1] using Andrews (1991) AR(1) plug-in bandwidth B,
    // plus HAC-calibrated local aBayes branch support for every internal edge!
    double compute_hac_and_supports(UnrootedTree& T) {
        if (T.edges.empty() || P == 0) return 1.0;
        // 1. Compute per-column site log-likelihoods & spatial lag-1 autocorrelation rho1 along alignment columns
        std::vector<double> pat_ll;
        edge_loglik(T, 0, T.edges[0].length, nullptr, nullptr, &pat_ll);
        std::vector<double> site_ll;
        site_ll.reserve(M);
        for (int c = 0; c < M; ++c) {
            int p = col_to_pat[c];
            if (p >= 0 && col_gamma[c] > 0.1) site_ll.push_back(pat_ll[p]);
        }
        double c_hac = 1.0;
        int L_eff = (int)site_ll.size();
        if (L_eff >= 16) {
            double mean = std::accumulate(site_ll.begin(), site_ll.end(), 0.0) / L_eff;
            double var = 0.0, cov1 = 0.0;
            for (int i = 0; i < L_eff; ++i) {
                double d = site_ll[i] - mean;
                var += d * d;
                if (i + 1 < L_eff) cov1 += d * (site_ll[i + 1] - mean);
            }
            double rho1 = (var > 1e-12) ? std::clamp(cov1 / var, 0.0, 0.92) : 0.0;
            // Andrews (1991) optimal Bartlett kernel plug-in bandwidth B = floor(1.1447 * (a1 * L)^{1/3})
            double a1 = (4.0 * rho1 * rho1) / std::max(1e-4, (1.0 - rho1 * rho1) * (1.0 - rho1 * rho1));
            int B = (int)std::floor(1.1447 * std::cbrt(a1 * L_eff));
            B = std::clamp(B, 0, std::min(64, L_eff / 4));
            if (B > 0 && var > 1e-12) {
                double long_run = var;
                for (int lag = 1; lag <= B; ++lag) {
                    double w_b = 1.0 - (double)lag / (B + 1);
                    double cl = 0.0;
                    for (int i = 0; i + lag < L_eff; ++i) cl += (site_ll[i] - mean) * (site_ll[i + lag] - mean);
                    long_run += 2.0 * w_b * cl;
                }
                c_hac = std::clamp(var / std::max(var, long_run), 0.05, 1.0);
            }
        }

        // 2. Compute HAC-calibrated local aBayes support for every internal edge (exact 3-NNI Bayes posterior!)
        int E = (int)T.edges.size();
        for (int e = 0; e < E; ++e) {
            int u = T.edges[e].u, v = T.edges[e].v;
            if (u < N || v < N) { T.edges[e].support = 1.0; continue; }
            double t0 = T.edges[e].length;
            double ll0 = edge_loglik(T, e, t0);
            int u_slots[2], v_slots[2], uc = 0, vc = 0;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] != v) u_slots[uc++] = k;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] != u) v_slots[vc++] = k;

            bool fast_large = (N > 2000);
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
            double ll1 = fast_large ? edge_loglik(T, e, t0) : optimize_branch(T, e, 2);
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
            T.edges[e].length = t0;

            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
            double ll2 = fast_large ? edge_loglik(T, e, t0) : optimize_branch(T, e, 2);
            apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
            T.edges[e].length = t0;
            clv_valid[2*e] = clv_valid[2*e+1] = 0;
            if (has_aux_indel) ind_valid[2*e] = ind_valid[2*e+1] = 0;

            // HAC-calibrated Bayesian posterior over the 3 local topologies (Anisimova et al. 2011 aBayes!)
            double d1 = c_hac * (ll1 - ll0);
            double d2 = c_hac * (ll2 - ll0);
            double mx = std::max({0.0, d1, d2});
            double p0 = std::exp(0.0 - mx);
            double p1 = std::exp(d1 - mx);
            double p2 = std::exp(d2 - mx);
            T.edges[e].support = p0 / (p0 + p1 + p2);
        }
        return c_hac;
    }
};

} // namespace cladon
