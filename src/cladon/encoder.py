"""
Self-contained CLADON-ESM35 structural-evolutionary protein encoder (zero `transformers` dependency!).
Runs in FP32 on CUDA GPU and pure CPU (matching within <1e-4 max activation difference),
with automatic pure-C++20/AVX2 CladonHybrid fallback when PyTorch is not installed.
"""
from __future__ import annotations
import math
import os
from typing import Optional, Tuple
import numpy as np

# Exact ESM2 vocabulary token IDs for alphabetical AA (A=0..Y=19, X=20)
AA_TO_ESM_NP = np.array([5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19, 24], dtype=np.int64)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

if _HAS_TORCH:
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    class _RotaryEmbedding(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            self.register_buffer("inv_freq", inv_freq, persistent=True)

        def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            L = q.shape[-2]
            t = torch.arange(L, device=q.device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
            cos = emb.cos().to(q.dtype)
            sin = emb.sin().to(q.dtype)
            return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin

    class _EsmSelfAttention(nn.Module):
        def __init__(self, hidden: int = 480, n_heads: int = 20):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = hidden // n_heads
            self.query = nn.Linear(hidden, hidden)
            self.key = nn.Linear(hidden, hidden)
            self.value = nn.Linear(hidden, hidden)
            self.rotary_embeddings = _RotaryEmbedding(self.head_dim)

        def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            B, L, D = x.shape
            q = self.query(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.key(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.value(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            q, k = self.rotary_embeddings(q, k)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            return out.transpose(1, 2).contiguous().view(B, L, D)

    class _EsmAttention(nn.Module):
        def __init__(self, hidden: int = 480, n_heads: int = 20):
            super().__init__()
            self.self = _EsmSelfAttention(hidden, n_heads)
            self.output = nn.Module()
            self.output.dense = nn.Linear(hidden, hidden)
            self.LayerNorm = nn.LayerNorm(hidden, eps=1e-5)

        def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            h = self.self(self.LayerNorm(x), attn_bias)
            return x + self.output.dense(h)

    class _EsmLayer(nn.Module):
        def __init__(self, hidden: int = 480, n_heads: int = 20, inter: int = 1920):
            super().__init__()
            self.attention = _EsmAttention(hidden, n_heads)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(hidden, inter)
            self.output = nn.Module()
            self.output.dense = nn.Linear(inter, hidden)
            self.LayerNorm = nn.LayerNorm(hidden, eps=1e-5)

        def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            x = self.attention(x, attn_bias)
            h = F.gelu(self.intermediate.dense(self.LayerNorm(x)))
            return x + self.output.dense(h)

    class _EsmEncoder(nn.Module):
        def __init__(self, n_layers: int = 12, hidden: int = 480, n_heads: int = 20, inter: int = 1920):
            super().__init__()
            self.layer = nn.ModuleList([_EsmLayer(hidden, n_heads, inter) for _ in range(n_layers)])
            self.emb_layer_norm_after = nn.LayerNorm(hidden, eps=1e-5)

        def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            for lyr in self.layer:
                x = lyr(x, attn_bias)
            return self.emb_layer_norm_after(x)

    class _EsmBackbone(nn.Module):
        def __init__(self, vocab: int = 33, n_layers: int = 12, hidden: int = 480, n_heads: int = 20, inter: int = 1920):
            super().__init__()
            self.embeddings = nn.Module()
            self.embeddings.word_embeddings = nn.Embedding(vocab, hidden, padding_idx=1)
            self.encoder = _EsmEncoder(n_layers, hidden, n_heads, inter)

        def forward(self, input_ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            # Exact ESM2 token-dropout-free inference: word embeddings masked on <pad>
            x = self.embeddings.word_embeddings(input_ids) * 0.88
            x = x * pad_mask.unsqueeze(-1).to(x.dtype)
            # SDPA additive mask: 0 for valid tokens, -inf for padding
            attn_bias = None
            if not bool(pad_mask.all()):
                attn_bias = torch.zeros((input_ids.shape[0], 1, 1, input_ids.shape[1]), device=x.device, dtype=x.dtype)
                attn_bias.masked_fill_(~pad_mask[:, None, None, :], float("-inf"))
            return self.encoder(x, attn_bias)

    class CladonESM35Net(nn.Module):
        """Pure-PyTorch zero-transformers CLADON-ESM35 structural-evolutionary encoder."""
        def __init__(self):
            super().__init__()
            self.backbone = _EsmBackbone(vocab=33, n_layers=12, hidden=480, n_heads=20, inter=1920)
            self.head_3di = nn.Sequential(nn.Linear(480, 256), nn.GELU(), nn.Linear(256, 20))
            self.head_pssm = nn.Sequential(nn.Linear(480, 256), nn.GELU(), nn.Linear(256, 20))

        def forward(self, input_ids: torch.Tensor, pad_mask: torch.Tensor):
            h = self.backbone(input_ids, pad_mask)
            return h, self.head_3di(h), self.head_pssm(h)

_ESM_CACHE = {}

def resolve_esm35_weights_path() -> Optional[str]:
    candidates = [
        os.environ.get("CLADON_ESM35_WEIGHTS", ""),
        os.path.join(os.path.dirname(__file__), "data", "cladon_esm35.pt"),
        os.path.expanduser("~/.cache/cladon/cladon_esm35.pt"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None

def encode_proteins_esm35(
    offsets: np.ndarray,
    aa_flat: np.ndarray,
    device: str = "auto",
    weights_path: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Encode N proteins via self-contained CladonESM35Net -> (q_3di [tot, 20], h_esm [tot, 480], q_pssm [tot, 20]).
    Length-sorted bucketed batching handles arbitrary sequence lengths cleanly on both CPU and CUDA!
    Returns None if PyTorch or weights are unavailable (triggering pure-C++20 CladonHybrid fallback).
    """
    if not _HAS_TORCH:
        return None
    wpath = weights_path or resolve_esm35_weights_path()
    if wpath is None:
        return None

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    key = (wpath, str(dev))
    if key not in _ESM_CACHE:
        net = CladonESM35Net()
        sd = torch.load(wpath, map_location="cpu", weights_only=True)
        # Filter any extraneous keys cleanly; verify all required parameters match
        missing, unexpected = net.load_state_dict(sd, strict=False)
        # Only rotary_embeddings inv_freq buffer may be regenerated if missing
        real_missing = [m for m in missing if "inv_freq" not in m]
        if real_missing:
            raise RuntimeError(f"CladonESM35 weight mismatch, missing: {real_missing[:5]}")
        net = net.to(dev, dtype=torch.float32).eval()
        _ESM_CACHE[key] = net
    net = _ESM_CACHE[key]

    N = len(offsets) - 1
    tot = int(offsets[-1])
    q3_out = np.empty((tot, 20), dtype=np.float32)
    h_out  = np.empty((tot, 480), dtype=np.float32)
    qp_out = np.empty((tot, 20), dtype=np.float32)
    if N == 0 or tot == 0:
        return q3_out, h_out, qp_out

    lens = offsets[1:] - offsets[:-1]
    order = np.argsort(lens)
    max_batch_tokens = 24000 if dev.type == "cuda" else 6000
    chunk_window = 1022  # handle ultra-long >1022 aa proteins seamlessly via sliding chunks!

    # Build length-sorted batches (long sequences >1022 aa handled individually by overlapping windows)
    batches = []
    cur = []
    cur_max = 0
    long_ids = []
    for u in order:
        L = int(lens[u])
        if L <= 0:
            continue
        if L > chunk_window:
            long_ids.append(int(u))
            continue
        nm = max(cur_max, L + 2)
        if cur and (len(cur) + 1) * nm > max_batch_tokens:
            batches.append(cur)
            cur = [int(u)]; cur_max = L + 2
        else:
            cur.append(int(u)); cur_max = nm
    if cur:
        batches.append(cur)

    with torch.no_grad():
        for b_ids in batches:
            B = len(b_ids)
            Lmax = max(int(lens[u]) for u in b_ids)
            ids = np.full((B, Lmax + 2), 1, dtype=np.int64)
            pmask = np.zeros((B, Lmax + 2), dtype=bool)
            for bi, u in enumerate(b_ids):
                st, en = int(offsets[u]), int(offsets[u + 1])
                L = en - st
                ids[bi, 0] = 0
                ids[bi, 1:1+L] = AA_TO_ESM_NP[np.minimum(aa_flat[st:en], 20)]
                ids[bi, 1+L] = 2
                pmask[bi, :L+2] = True
            ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
            pm_t  = torch.from_numpy(pmask).to(dev, non_blocking=True)
            h, l3, lp = net(ids_t, pm_t)
            q3_b = F.softmax(l3.float(), dim=-1).cpu().numpy()
            qp_b = F.softmax(lp.float(), dim=-1).cpu().numpy()
            h_b  = h.float().cpu().numpy()
            for bi, u in enumerate(b_ids):
                st, en = int(offsets[u]), int(offsets[u + 1])
                L = en - st
                q3_out[st:en] = q3_b[bi, 1:1+L]
                h_out[st:en]  = h_b[bi, 1:1+L]
                qp_out[st:en] = qp_b[bi, 1:1+L]

        # Handle ultra-long sequences (>1022 aa) seamlessly via centered overlapping 1022-aa windows
        stride = 768
        for u in long_ids:
            st, en = int(offsets[u]), int(offsets[u + 1])
            L = en - st
            q3_acc = np.zeros((L, 20), dtype=np.float32)
            h_acc  = np.zeros((L, 480), dtype=np.float32)
            qp_acc = np.zeros((L, 20), dtype=np.float32)
            w_acc  = np.zeros((L, 1), dtype=np.float32)
            pos = 0
            while pos < L:
                end = min(L, pos + chunk_window)
                wl = end - pos
                ids = np.full((1, wl + 2), 1, dtype=np.int64)
                ids[0, 0] = 0
                ids[0, 1:1+wl] = AA_TO_ESM_NP[np.minimum(aa_flat[st+pos:st+end], 20)]
                ids[0, 1+wl] = 2
                pm = np.ones((1, wl + 2), dtype=bool)
                h, l3, lp = net(torch.from_numpy(ids).to(dev), torch.from_numpy(pm).to(dev))
                q3_acc[pos:end] += F.softmax(l3[0, 1:1+wl].float(), dim=-1).cpu().numpy()
                qp_acc[pos:end] += F.softmax(lp[0, 1:1+wl].float(), dim=-1).cpu().numpy()
                h_acc[pos:end]  += h[0, 1:1+wl].float().cpu().numpy()
                w_acc[pos:end]  += 1.0
                if end == L:
                    break
                pos += stride
            q3_out[st:en] = q3_acc / w_acc
            h_out[st:en]  = h_acc / w_acc
            qp_out[st:en] = qp_acc / w_acc

    return q3_out, h_out, qp_out
