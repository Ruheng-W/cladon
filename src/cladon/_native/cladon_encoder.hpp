#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cladon {

// Portable IEEE-754 binary16 -> float32 conversion
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

static inline float gelu_exact(float x) {
    // Exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * INV_SQRT2));
}

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

struct HybridBlockWeights {
    int dilation = 1;
    int kernel_size = 7;
    bool use_ssm = false;
    std::vector<float> dw_w;      // [C, K]
    std::vector<float> dw_b;      // [C]
    std::vector<float> ln_w;      // [C]
    std::vector<float> ln_b;      // [C]
    std::vector<float> ssm_in_w;  // [2C, C]
    std::vector<float> ssm_in_b;  // [2C]
    std::vector<float> ssm_out_w; // [C, C]
    std::vector<float> ssm_out_b; // [C]
    std::vector<float> pw1_w;     // [2C, C]
    std::vector<float> pw1_b;     // [2C]
    std::vector<float> pw2_w;     // [C, 2C]
    std::vector<float> pw2_b;     // [C]
};

struct CladonHybridEncoder {
    int C = 256;
    int n_layers = 8;
    bool loaded = false;

    std::vector<float> embed_w;    // [21, C]
    std::vector<HybridBlockWeights> blocks;
    std::vector<float> norm_out_w; // [C]
    std::vector<float> norm_out_b; // [C]
    std::vector<float> h3_w, h3_b; // [20, C], [20]
    std::vector<float> hz_w, hz_b; // [32, C], [32]
    std::vector<float> hp_w, hp_b; // [20, C], [20]

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        char magic[8] = {0};
        if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "CLDNENC1", 8) != 0) {
            std::fclose(f);
            return false;
        }
        uint32_t hdr[2];
        if (std::fread(hdr, sizeof(uint32_t), 2, f) != 2) { std::fclose(f); return false; }
        C = (int)hdr[0];
        n_layers = (int)hdr[1];

        auto read_fp16_vec = [&](std::vector<float>& dst, size_t n) -> bool {
            std::vector<uint16_t> tmp(n);
            if (std::fread(tmp.data(), sizeof(uint16_t), n, f) != n) return false;
            dst.resize(n);
            for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(tmp[i]);
            return true;
        };

        if (!read_fp16_vec(embed_w, (size_t)21 * C)) { std::fclose(f); return false; }
        blocks.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            uint32_t bh[3];
            if (std::fread(bh, sizeof(uint32_t), 3, f) != 3) { std::fclose(f); return false; }
            auto& b = blocks[l];
            b.dilation = (int)bh[0];
            b.kernel_size = (int)bh[1];
            b.use_ssm = (bh[2] != 0);
            if (!read_fp16_vec(b.dw_w, (size_t)C * b.kernel_size)) { std::fclose(f); return false; }
            if (!read_fp16_vec(b.dw_b, (size_t)C)) { std::fclose(f); return false; }
            if (!read_fp16_vec(b.ln_w, (size_t)C)) { std::fclose(f); return false; }
            if (!read_fp16_vec(b.ln_b, (size_t)C)) { std::fclose(f); return false; }
            if (b.use_ssm) {
                if (!read_fp16_vec(b.ssm_in_w, (size_t)2 * C * C)) { std::fclose(f); return false; }
                if (!read_fp16_vec(b.ssm_in_b, (size_t)2 * C)) { std::fclose(f); return false; }
                if (!read_fp16_vec(b.ssm_out_w, (size_t)C * C)) { std::fclose(f); return false; }
                if (!read_fp16_vec(b.ssm_out_b, (size_t)C)) { std::fclose(f); return false; }
            }
            if (!read_fp16_vec(b.pw1_w, (size_t)2 * C * C)) { std::fclose(f); return false; }
            if (!read_fp16_vec(b.pw1_b, (size_t)2 * C)) { std::fclose(f); return false; }
            if (!read_fp16_vec(b.pw2_w, (size_t)C * 2 * C)) { std::fclose(f); return false; }
            if (!read_fp16_vec(b.pw2_b, (size_t)C)) { std::fclose(f); return false; }
        }
        if (!read_fp16_vec(norm_out_w, (size_t)C)) { std::fclose(f); return false; }
        if (!read_fp16_vec(norm_out_b, (size_t)C)) { std::fclose(f); return false; }
        if (!read_fp16_vec(h3_w, (size_t)20 * C)) { std::fclose(f); return false; }
        if (!read_fp16_vec(h3_b, 20)) { std::fclose(f); return false; }
        if (!read_fp16_vec(hz_w, (size_t)32 * C)) { std::fclose(f); return false; }
        if (!read_fp16_vec(hz_b, 32)) { std::fclose(f); return false; }
        if (!read_fp16_vec(hp_w, (size_t)20 * C)) { std::fclose(f); return false; }
        if (!read_fp16_vec(hp_b, 20)) { std::fclose(f); return false; }
        std::fclose(f);
        loaded = true;
        return true;
    }

    static inline void linear_row(const float* x, const float* W, const float* b, float* y, int in_d, int out_d) {
        for (int o = 0; o < out_d; ++o) {
            const float* wr = W + (size_t)o * in_d;
            float acc = b[o];
            #pragma omp simd reduction(+:acc)
            for (int i = 0; i < in_d; ++i) {
                acc += wr[i] * x[i];
            }
            y[o] = acc;
        }
    }

    static inline void layernorm_row(float* x, const float* w, const float* b, int C) {
        float mean = 0.0f;
        for (int c = 0; c < C; ++c) mean += x[c];
        mean /= (float)C;
        float var = 0.0f;
        for (int c = 0; c < C; ++c) {
            float d = x[c] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var / (float)C + 1e-5f);
        for (int c = 0; c < C; ++c) {
            x[c] = (x[c] - mean) * inv_std * w[c] + b[c];
        }
    }

    static inline void softmax_inplace(float* x, int D) {
        float mx = x[0];
        for (int i = 1; i < D; ++i) if (x[i] > mx) mx = x[i];
        float s = 0.0f;
        for (int i = 0; i < D; ++i) { x[i] = std::exp(x[i] - mx); s += x[i]; }
        float inv = 1.0f / s;
        for (int i = 0; i < D; ++i) x[i] *= inv;
    }

    // Encode a single sequence of length L (aa in 0..20).
    // Outputs: q3di [L, 20] (probs), zperp [L, 32] (float), qpssm [L, 20] (probs)
    void encode_one(const uint8_t* aa, int L, float* out_q3di, float* out_zperp, float* out_qpssm) const {
        if (L <= 0) return;
        std::vector<float> x((size_t)L * C);
        std::vector<float> h((size_t)L * C);
        std::vector<float> ffn_buf((size_t)2 * C);
        std::vector<float> ssm_g, ssm_cat;

        for (int t = 0; t < L; ++t) {
            int tok = aa[t] < 21 ? aa[t] : 20;
            std::memcpy(x.data() + (size_t)t * C, embed_w.data() + (size_t)tok * C, (size_t)C * sizeof(float));
        }

        const int halfC = C / 2;
        for (int l = 0; l < n_layers; ++l) {
            const auto& blk = blocks[l];
            const int K = blk.kernel_size;
            const int dil = blk.dilation;
            const int pad = (K - 1) * dil / 2;

            // Depthwise conv1d + LayerNorm
            for (int t = 0; t < L; ++t) {
                float* ht = h.data() + (size_t)t * C;
                std::memcpy(ht, blk.dw_b.data(), (size_t)C * sizeof(float));
                for (int k = 0; k < K; ++k) {
                    int pos = t + k * dil - pad;
                    if (pos >= 0 && pos < L) {
                        const float* xp = x.data() + (size_t)pos * C;
                        // dw_w is [C, K] -> access strided; wait: store dw_w transposed [K, C] at load for SIMD!
                        for (int c = 0; c < C; ++c) {
                            ht[c] += xp[c] * blk.dw_w[(size_t)c * K + k];
                        }
                    }
                }
                layernorm_row(ht, blk.ln_w.data(), blk.ln_b.data(), C);
            }

            // Optional Bidirectional MinGRU (exact O(L * C) sequential scan!)
            if (blk.use_ssm) {
                ssm_g.resize((size_t)L * 2 * C);
                ssm_cat.resize((size_t)L * C);
                for (int t = 0; t < L; ++t) {
                    linear_row(h.data() + (size_t)t * C, blk.ssm_in_w.data(), blk.ssm_in_b.data(),
                               ssm_g.data() + (size_t)t * 2 * C, C, 2 * C);
                }
                // Forward scan (channels 0..halfC-1)
                std::vector<float> st_f(halfC, 0.0f);
                for (int t = 0; t < L; ++t) {
                    const float* gt = ssm_g.data() + (size_t)t * 2 * C;
                    const float* zf = gt;
                    const float* uf = gt + halfC;
                    float* dst = ssm_cat.data() + (size_t)t * C;
                    for (int c = 0; c < halfC; ++c) {
                        float sz = sigmoid_f(zf[c]);
                        st_f[c] = (1.0f - sz) * st_f[c] + sz * uf[c];
                        dst[c] = st_f[c];
                    }
                }
                // Backward scan (channels halfC..C-1)
                std::vector<float> st_b(halfC, 0.0f);
                for (int t = L - 1; t >= 0; --t) {
                    const float* gt = ssm_g.data() + (size_t)t * 2 * C;
                    const float* zb = gt + 2 * halfC;
                    const float* ub = gt + 3 * halfC;
                    float* dst = ssm_cat.data() + (size_t)t * C + halfC;
                    for (int c = 0; c < halfC; ++c) {
                        float sz = sigmoid_f(zb[c]);
                        st_b[c] = (1.0f - sz) * st_b[c] + sz * ub[c];
                        dst[c] = st_b[c];
                    }
                }
                std::vector<float> tmp_out(C);
                for (int t = 0; t < L; ++t) {
                    linear_row(ssm_cat.data() + (size_t)t * C, blk.ssm_out_w.data(), blk.ssm_out_b.data(),
                               tmp_out.data(), C, C);
                    float* ht = h.data() + (size_t)t * C;
                    for (int c = 0; c < C; ++c) ht[c] += tmp_out[c];
                }
            }

            // Pointwise FFN + residual
            std::vector<float> tmp_out(C);
            for (int t = 0; t < L; ++t) {
                linear_row(h.data() + (size_t)t * C, blk.pw1_w.data(), blk.pw1_b.data(), ffn_buf.data(), C, 2 * C);
                for (int i = 0; i < 2 * C; ++i) ffn_buf[i] = gelu_exact(ffn_buf[i]);
                linear_row(ffn_buf.data(), blk.pw2_w.data(), blk.pw2_b.data(), tmp_out.data(), 2 * C, C);
                float* xt = x.data() + (size_t)t * C;
                for (int c = 0; c < C; ++c) xt[c] += tmp_out[c];
            }
        }

        // Final LayerNorm + 3 heads
        for (int t = 0; t < L; ++t) {
            float* xt = x.data() + (size_t)t * C;
            layernorm_row(xt, norm_out_w.data(), norm_out_b.data(), C);
            float* q3 = out_q3di + (size_t)t * 20;
            linear_row(xt, h3_w.data(), h3_b.data(), q3, C, 20);
            softmax_inplace(q3, 20);
            linear_row(xt, hz_w.data(), hz_b.data(), out_zperp + (size_t)t * 32, C, 32);
            if (out_qpssm) {
                float* qp = out_qpssm + (size_t)t * 20;
                linear_row(xt, hp_w.data(), hp_b.data(), qp, C, 20);
                softmax_inplace(qp, 20);
            }
        }
    }
};

} // namespace cladon
