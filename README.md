# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)


https://github.com/user-attachments/assets/2bd02964-117f-47a2-b043-2f38fe0b4f7a

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

CLADON unifies protein, DNA, RNA (`U`-preserving), and codon multiple sequence alignment (MSA) with reversible continuous-time Markov chain (CTMC) maximum-likelihood phylogenetics in a single C++20/OpenMP native engine with optional CUDA acceleration. For proteins, CLADON combines amino-acid evolutionary transitions (LG) with distilled 3Di structural state posteriors, residue-level evolutionary profiles (PSSMs), and hyperspherical protein-language-model embeddings (`CladonESM35`, 33.5M parameters, zero `transformers` runtime dependency) inside a bi-affine Pair-HMM, sparse consistency diffusion, Huber-to-Welsch isotonic coordinate seriation, and tree-guided maximum-expected-accuracy (MEA) refinement.

---

## Key Capabilities & Honest Highlights

- **Strong remote-homology & structural protein MSA:** On full-length `BAliBASE 3` (`n = 218`, zero subsampling), CLADON reaches **0.9055 SP / 0.6376 TC** (vs MUSCLE 5.3 `0.8703 / 0.5783` and MAFFT L-INS-i `0.8671 / 0.5863`), led by **0.8037 SP / 0.5807 TC** in the `<20%`-identity twilight zone (`RV11`, `n = 38`: **+11.8 pp SP / +14.6 pp TC** over MUSCLE 5.3). On held-out `SABRE` (`n = 423`, scored once pre-audit and re-scored once post-audit after fixing SPR, Karlin-Altschul monotonicity, and removing HOMSTRAD calibration), CLADON achieves **0.7469 SP / 0.5734 TC** (**+14.7 pp SP / +17.6 pp TC** over MUSCLE 5.3), holding at **+16.0 pp SP / +18.4 pp TC** on the 230 strictly sequence-disjoint families.
- **Unified MSA + phylogenetic tree inference:** Native C++20/OpenMP BIONJ/landmark tree initialization, discrete-Gamma ML NNI + bounded SPR search, reversible LG / observed-structure C20 / empirical GTR models, run-length-conserved internal-indel CTMC, and Bartlett HAC-scaled local aBayes branch supports. Matches IQ-TREE 3.1.4 and FastTree 2.2.0 within replicate noise in **8 of 9** simulated 32-taxon regimes (`n = 140` trees; on held-out `blind_deep_qpfam`, CLADON has `+1.4` pp higher `nRF` than IQ-TREE 3.1.4, paired 95% CI `[+0.1, +2.7]`), running 15–40× faster than single-threaded IQ-TREE 3.1.4 on protein trees and 7.4–9.6× faster on DNA trees (while single-threaded FastTree 2.2.0 remains 2.2–4.9× faster than CLADON on 32-taxon trees).
- **Dual internal-decoy homology test (scoped honestly):** Tests every alignment against deterministic SHA-256-salted di-residue Eulerian shuffles and forward-vs-reversed cross-pairs via a Student-*t* test on posterior expected log-odds (`alpha = 0.01`). Calibrated against shuffled/i.i.d. sequences (**0/20** protein and **0/10** DNA false positives; **3/320 = 0.94%** across `N = 2..5` i.i.d. null sets) while recalling **38/38** `RV11` twilight families and **218/218** `BAliBASE 3` families. **Important scope caveat:** because unrelated natural proteins share fold/secondary-structure patterns above shuffled decoys for the language model, false homology calls rise on unrelated natural protein folds (**7/100 = 7.0%** on real-vs-reversed pairs; **15/100 = 15.0%** on unrelated pairs and **7/40 = 17.5%** on 16-member unrelated sets); in nucleotide mode only **88/141 (62.4%)** real coding-DNA families pass the threshold (the remaining 53 receive zeroed column reliability and a collapsed star tree unless `run_null_calibration=False` or `alphabet="codon"` is used), and recall drops for very short peptides (`<25–40` residues).
- **Bit-exact sequence-order permutation invariance:** Canonical SHA-256 sequence deduplication and deterministic tie-breaking guarantee identical aligned columns and byte-identical Newick trees regardless of input FASTA ordering.
- **Pure-CPU installable (zero hard GPU dependency):** Runs in FP32 on both CPU and CUDA (weights bundled in package data), with a 5 MB pure-C++20 fallback encoder (`device="cpp_lite"`) requiring zero PyTorch installation.

---

## Benchmarks (Zero Subsampling, Default API)

All CLADON numbers below were measured with the exact default `Cladon().align()` / `Cladon().infer_tree()` API (`run_null_calibration=True`, zero benchmark-derived calibration constants). Comparator tools (`MAFFT 7.525`, `MUSCLE 5.3`, `Clustal Omega 1.2.4`, `IQ-TREE 3.1.4`, `FastTree 2.2.0`) are sequence-only baselines; CLADON's protein mode uses a pretrained 33.5M-parameter protein language model (`facebook/esm2_t12_35M_UR50D`) with distilled 3Di structural and PSSM heads. The held-out suites (`SABRE`, `OXBench`, and `phylo_blind`) were sealed during design and scored twice total: once pre-audit and once post-audit after bug fixes and leakage removal.

### 1. Structural Protein MSA (Public & Held-Out Suites)

![CLADON Structural MSA Benchmarks](figures/fig1_structural_msa_benchmarks.png)

| Benchmark Suite (Zero Subsampling) | Clustal Omega 1.2.4 (SP / TC) | MAFFT L-INS-i (SP / TC) | MUSCLE 5.3 (SP / TC) | **CLADON v1.0.0 (SP / TC)** | Homology Recall |
|---|---:|---:|---:|---:|---:|
| **BAliBASE 3 `RV11`** (`<20%` ID, `n = 38`) | 0.5901 / 0.3622 | 0.6492 / 0.4143 | 0.6854 / 0.4343 | **0.8037 / 0.5807** | 38 / 38 (100%) |
| **BAliBASE 3 Full** (`BB11–BB50`, `n = 218`) | 0.8416 / 0.5586 | 0.8671 / 0.5863 | 0.8703 / 0.5783 | **0.9055 / 0.6376** | 218 / 218 (100%) |
| **HOMSTRAD** (`>=3` seqs, `n = 402`) | 0.8085 / 0.6936 | 0.8059 / 0.6856 | 0.8197 / 0.7000 | **0.8573 / 0.7466** | 400 / 402 (99.5%) |
| **Held-Out `SABRE`** (`n = 423`, re-scored post-audit) | 0.5502 / 0.3547 | 0.5754 / 0.3749 | 0.6004 / 0.3978 | **0.7469 / 0.5734** | 391 / 423 (92.4%) |
| *Sequence-disjoint `SABRE`* (`n = 230`, 0% overlap w/ dev) | — | — | 0.5409 / 0.3423 | **0.7013 / 0.5258** | — |
| **Held-Out `OXBench`** (`n = 395`, re-scored post-audit) | 0.8891 / 0.7999 | 0.8858 / 0.7928 | 0.8978 / 0.8110 | **0.9324 / 0.8628** | 392 / 395 (99.2%) |
| *Sequence-disjoint `OXBench`* (`n = 211`, 0% overlap w/ dev) | — | — | 0.8927 / 0.8135 | **0.9296 / 0.8687** | — |
| *Lightweight pure-C++ fallback (`device="cpp_lite"`) on `RV11`* | — | — | 0.6854 / 0.4343 | 0.6261 / 0.3441 | 25 / 38 (65.8%) |

### 2. Phylogenetic Tree Inference & Nucleotide/Codon Alignment

![CLADON Phylogeny and Nucleotide/Codon Benchmarks](figures/fig2_phylo_accuracy_speed.png)

| Regime (32 taxa unless noted) | FastTree 2.2.0 (`nRF` / `Q` / s) | IQ-TREE 3.1.4 (`nRF` / `Q` / s) | **CLADON v1.0.0 (`nRF` / `Q` / s)** |
|---|---:|---:|---:|
| Dev `short_aa` (`n = 20`) | 0.1017 / 0.9608 (0.31s) | 0.0966 / 0.9651 (22.73s) | **0.0931** / 0.9646 (1.50s) |
| Dev `deep_aa` (`n = 20`) | 0.0552 / 0.9735 (0.51s) | 0.0569 / 0.9778 (48.03s) | **0.0500** / 0.9737 (1.80s) |
| Dev `heterotachy_aa` (`n = 20`) | **0.0328** / 0.9843 (0.56s) | 0.0345 / 0.9841 (48.54s) | 0.0414 / **0.9879** (1.59s) |
| Dev `gapped_aa` (`n = 20`) | 0.0466 / 0.9732 (0.94s) | 0.0448 / 0.9719 (82.48s) | **0.0397 / 0.9734** (2.07s) |
| Dev `dna_gtr` (`n = 20`) | 0.0603 / 0.9775 (0.38s) | **0.0517** / 0.9818 (7.93s) | 0.0638 / 0.9800 (0.83s) |
| Held-out `blind_deep_qpfam` (`n = 10`) | 0.0621 / 0.9752 (0.50s) | **0.0414** / 0.9818 (46.92s) | 0.0552 / 0.9756 (1.85s) *(+1.4 pp vs IQ-TREE, CI [+0.1, +2.7])* |
| Held-out `blind_hetero_jtt` (`n = 10`) | **0.0172** / 0.9985 (0.53s) | **0.0172** / 0.9985 (46.45s) | 0.0207 / 0.9984 (1.67s) |
| Held-out `blind_gapped_wag` (`n = 10`) | 0.0345 / 0.9902 (0.76s) | **0.0276** / 0.9905 (77.99s) | **0.0276** / 0.9904 (2.24s) |
| Held-out `blind_dna_hky` (`n = 10`) | **0.0448** / 0.9900 (0.37s) | 0.0483 / 0.9897 (7.73s) | 0.0517 / 0.9896 (1.04s) |
| End-to-End Unaligned `gapped_aa` (`n = 20`) | MAFFT+FT2: 0.0603 / 0.9582 (2.4s) | L-INS-i+IQ3: **0.0500** / 0.9619 (77.0s) | 0.0690 / **0.9671** (3.88s) |
| **BAliBASE-DNA** (`n = 141`, SP / TC) | ClustalO: 0.7105 / 0.4796 | MAFFT L-INS-i: 0.7631 / 0.5581; MUSCLE5: 0.7838 / 0.5719 | Pure-DNA: 0.7578 / 0.5390 (88/141 hom) · Codon: **0.9375 / 0.8276** (141/141 hom) |

### 3. Homology-Test Controls, Encoder Ablation & 10,000-Sequence Scaling

![CLADON Homology Test Controls, Encoder Ablation, and Scaling](figures/fig3_nulls_ablation_scale.png)

- **Shuffled & i.i.d. Null Calibration:** `0/20` AA nulls (`max t = 1.07`) and `0/10` DNA nulls (`max t = 0.92`) at `alpha = 0.01`; across 320 small-*N* (`N = 2..5`) i.i.d. random protein and DNA sets, empirical FP rate is `3/320 = 0.94%` (`1/40` protein & `2/40` DNA at `N = 2`, `0/40` for all `N = 3, 4, 5`).
- **Unrelated Natural Protein Controls (anti-conservative):** On single representatives from 234 distinct HOMSTRAD families (`100–350` aa), false homology calls at `alpha = 0.01` are **7/100 (7.0%)** for real-vs-reversed pairs (`N = 2`), **15/100 (15.0%)** for unrelated natural pairs (`N = 2`), **3/60 (5.0%)** at `N = 4`, **1/40 (2.5%)** at `N = 8`, and **7/40 (17.5%)** at `N = 16`.
- **10,000-Sequence Protein MSA:** `46.57s` end-to-end (45,553 spanner edges, `t = 69.3`; wall-clock timing only, no reference accuracy score) vs `MAFFT --auto` `12.08s`, `MUSCLE 5.3 -super5` `69.93s`, and `Clustal Omega` `162.06s` (16-thread incumbents vs CLADON on multi-core CPU + H100).
- **1,000- and 10,000-Taxon Trees:** `1,000` taxa: `nRF = 0.0893, Quartet = 0.9920` in `24.3s` (vs FastTree 2.2.0 `0.0843 / 0.9925` in `13.5s`); `10,000` taxa: `nRF = 0.2037, Quartet = 0.9380` in `104.2s` (vs FastTree 2.2.0 `0.0851 / 0.9765` in `154.0s`).

---

## Honest Limitations & Scope Disclosures

1. **Pretrained pLM vs sequence-only comparators:** CLADON's protein gains come from combining a pretrained 33.5M-parameter protein language model (`CladonESM35`, distilled with 3Di and PSSM heads on 29,772 UniRef/AlphaFold proteins sharing `0` exact sequences with HOMSTRAD, SABRE, and OXBench, and `15` of `3,904` sequences with BAliBASE) with consistency-guided MSA. The pure-C++ lightweight fallback (`device="cpp_lite"`, 2.5M params) scores `0.6261 / 0.3441` on `RV11`, below MUSCLE 5.3 and MAFFT L-INS-i.
2. **Timing context:** Individual 32-taxon phylogenetic incumbent runs (`IQ-TREE 3.1.4`, `FastTree 2.2.0`) were executed single-threaded in parallel pools, whereas CLADON uses OpenMP multi-threading on CPU and CUDA (when available) for protein encoding.
3. **Where incumbents currently win & known edge limits:**
   - **10,000-taxon tree topology:** FastTree 2.2.0 achieves substantially lower `nRF` (`0.0851` vs `0.2037`) at 10,000 taxa due to its minimum-evolution SPR passes before ML NNI.
   - **Held-out `blind_deep_qpfam` trees:** IQ-TREE 3.1.4 achieves `0.0414` `nRF` vs CLADON's `0.0552` (paired difference `+1.4` pp, 95% CI `[+0.1, +2.7]`). In the other 8 of 9 simulated 32-taxon regimes, paired differences vs IQ-TREE 3.1.4 and FastTree 2.2.0 include zero (pooled over all 140 trees, CLADON minus IQ-TREE is `+0.2` pp, 95% CI `[-0.2, +0.6]`).
   - **End-to-end unaligned `gapped_aa` `nRF`:** `MAFFT L-INS-i + IQ-TREE 3.1.4` achieves `0.0500` `nRF` (in `77s`) vs CLADON's `0.0690` `nRF` (in `3.9s`, though CLADON achieves the highest Quartet score `0.9671`).
   - **Pure-nucleotide `BAliBASE-DNA`:** Pure nucleotide mode (`0.7578 / 0.5390`) trails MUSCLE 5.3 (`0.7838 / 0.5719`) and MAFFT (`0.7631 / 0.5581`) on coding DNA when reading frame is unused, and rejects `53/141` divergent coding-DNA families in its default homology test (while `alphabet="codon"` reaches `0.9375 / 0.8276` with `141/141` recall).
   - **Homology test on unrelated real proteins & short peptides:** As reported above, unrelated natural protein folds trigger ~7–17.5% false positives against shuffled decoys, and very short sequences (`<25–40` aa peptides or `<30` nt RNAs/DNAs) have reduced homology recall.
4. **Native library:** Universal Python-ABI platform wheels (`py3-none-manylinux_2_28` x86_64/aarch64 and `py3-none-macosx_15_0` arm64/x86_64) bundle a precompiled C++20 native library (OpenMP multi-core on Linux and arm64 macOS; Intel macOS may build single-threaded if `libomp` is unavailable) so `pip install cladon` runs compiler-free; source installs compile automatically via `setup.py` (or rebuild locally with `cladon build-native`).

---

## Installation & Quickstart

```bash
pip install "cladon[plm]"   # full CladonESM35 structural-pLM encoder (CPU or CUDA)
# or: pip install cladon    # minimal pure-CPU install (numpy only, uses cpp_lite fallback)
# Optional: rebuild with -march=native for this CPU (wheels already ship a precompiled multi-core library)
# cladon build-native
```

### Python API

```python
from cladon import align, infer_tree, align_and_tree

# Joint structure-aware MSA + ML phylogenetic tree (protein, DNA, or codon)
msa, tree = align_and_tree("family.fasta")
print(f"Homologous: {msa.homologous} (t={msa.homology_z:.2f}, p={msa.homology_p:.2e})")
msa.to_fasta("aligned.fasta")
with open("tree.nwk", "w") as f:
    f.write(tree.newick + "\n")

# Codon-aware alignment of coding DNA sequences
codon_msa = align("coding_cds.fasta", alphabet="codon")

# Tree inference from an existing alignment
tree = infer_tree("aligned.fasta")
```

### Command-Line Interface

```bash
cladon align family.fasta -o aligned.fasta
cladon tree aligned.fasta -o tree.nwk
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

---

## Architecture, Runtime Scaling Paths & Audited Constants

### Explicit Runtime / Memory Scaling Paths (Logged in `result.stats`)

| Component | Standard Path | Large-Scale Path | Reason |
|---|---|---|---|
| Homology spanner | `complete` (`N <= 36`), `sparse_exact` (`N <= 2500`) | `megascale_voronoi` (`N > 2500`) | Avoids `O(N^2)` memory at `N = 10,000+` |
| Pair-HMM divergence scales | 50/50 2-scale average (`N <= 160` & `L1*L2 <= 3e6`) | Single sketch-estimated scale | Keeps `10,000`-seq pair scoring linear |
| Consistency & split refinement | 2 consistency rounds + up to 160 bipartition splits (`N <= 512`) | 1 consistency round, no split refinement (`N > 512`) | Linear scaling beyond 500 sequences |
| Guide tree & sequence weights | UPGMA + Henikoff-style tree weights (`N <= 1000`) | Recursive medoid split + uniform weights (`N > 1000`) | Avoids `O(N^2)` distance matrix |
| Profile-profile MEA banding | Full exact DP (`N <= 256` or `M1*M2 <= 120,000`) | Isotonic-seriation adaptive band (`N > 256` & `M1*M2 > 120,000`) | Bounds DP cost on wide profiles |
| Tree init & ML search | ML pairwise distances (`N <= 512`) + exact BIONJ (`N <= 1200`), Gamma4 (`N <= 2000`), Gamma/indel rate opt (`N <= 500`), 14 NNI + radius-5 SPR (`N <= 128`) | Landmark-BIONJ (`N > 1200`), 10 NNI rounds (`N > 400`), Gamma2 + fixed-branch aBayes supports (`N > 2000`) | Scales cleanly to 10,000+ taxa |

### Audited Fixed Constants

| Module | Constants & Ranges | Role |
|---|---|---|
| **Scoring & Calibration** | `w_seq=1.0`, `w_3di=1.0`, `w_emb=2.0`, `w_pssm=1.0`; `rho_3di=1.0`; `coil_mult=ones(20)`; EBA shift `-0.5`; Karlin-Altschul off-diag band `0.08` & bisection bracket `[0.15, 4.50]`; divergence grid `(0.55, 1.90)` protein / `(0.30, 0.90)` DNA | Multi-channel log-odds & EBA spherical cosine balance; zero-trim continuous Karlin-Altschul scaling |
| **Bi-Affine Pair-HMM & EM** | Initial `(d1, e1, d2, e2)` = `(0.030, 0.68, 0.006, 0.94)` protein / `(0.012, 0.86, 0.002, 0.96)` DNA; regularized 2-pass EM pseudo-counts (`tot_m+200`, `d1_pr=5/1`, `d2_pr=1/0.16`, `e1` `13/20`, `e2` `18.8/20`); hard ranges `d1 in [0.002, 0.015]` DNA / `[0.002, 0.12]` protein, `e1 in [0.30, 0.88]`, `d2 in [0.0004, 0.004]` DNA / `[0.0004, 0.04]` protein, `e2 in [max(0.85, e1+0.05), 0.985]`, stay-in-match floor `0.1`; posterior prune `eta=1e-3` | Empirical-Bayes regularized bi-affine gap adaptation & sparse CSR posterior pruning |
| **Spanner, Seriation & MEA** | Sketch weights `1.5` (3Di & leading 32 pLM dims); edge weight `0.25 + 0.75 * mean_max_p`; Huber `1.345 * MAD` (14 damped IRLS passes, `0.7` step, `eps=1e-6`), Welsch `2.9846 * MAD` (2 passes); adaptive band half-width `max(32, 2.5 * MAD * sqrt(2 log(M1+M2)))`; `160` max refinement splits; `3.0*(cos - 0.35)` unlinked profile fallback | Sparse consistency, robust isotonic coordinates, adaptive banding, and MEA profile alignment |
| **Dual-Decoy Homology Test** | Sample up to `8` sequences, `>=12` salted Eulerian shuffle pairs, up to `28` checked real spanner edges, `n_eff = min(n_nonempty_unique/2, len(cu))` (and exact self-pair vs 12 salted shuffles + reversal for identical-sequence sets), variance floors `0.015` & `0.010`, one-sided Student-*t* `alpha = 0.01` | Calibrated against shuffled/i.i.d. decoys; documented anti-conservative offset on unrelated natural folds |
| **Encoder & Phylogeny** | `CladonESM35` window `1022` aa, stride `768` aa; column weight floor `0.1`; Gamma `alpha in [0.15, 8.0]` (7 golden-section steps), indel clock `mu_indel in [0.005, 0.8]` (6 steps); SPR radius `5`; ML start-distance grid `[0.01, 4.0]`; HAC scale `c_hac in [0.05, 1.0]` (AR(1) cap `0.92`, lag cap `64`), default `min_support_collapse=0.50` | Long-sequence windowing, rate optimization, local SPR search, and Bartlett HAC branch support |

---

## Citation & License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `LICENSE` and `CITATION.cff`.
