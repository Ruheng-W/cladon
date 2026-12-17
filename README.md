# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/2bd02964-117f-47a2-b043-2f38fe0b4f7a

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

*Current release: v1.0.1 (benchmark tables below were measured on v1.0.0).*

CLADON aligns protein, DNA, RNA and codon sequences and infers maximum-likelihood trees in one C++20/OpenMP engine, with optional CUDA.

For proteins it combines amino-acid substitutions (LG), predicted 3Di structural states, evolutionary profiles and protein-language-model embeddings from a bundled 33.5M-parameter encoder (`CladonESM35`). A Pair-HMM, consistency diffusion and tree-guided refinement turn these signals into one alignment.

- **Twilight-zone alignment:** 0.8037 SP / 0.5807 TC on BAliBASE 3 RV11 (< 20% identity), +11.8 pp SP and +14.6 pp TC over MUSCLE 5.3.
- **Held-out SABRE:** +14.7 pp SP and +17.6 pp TC over MUSCLE 5.3, and +16.0 / +18.4 pp on the 230 sequence-disjoint families.
- **Fast trees:** matches IQ-TREE 3.1.4 and FastTree 2.2.0 within replicate noise in 8 of 9 simulated regimes, 15–40× faster than single-threaded IQ-TREE on protein trees.
- **Built-in homology test:** every alignment is checked against shuffled and reversed decoys.
- **Order-invariant:** byte-identical alignments and Newick trees whatever the input FASTA order.

## Install and quick start

```bash
pip install "cladon[plm]"   # full CladonESM35 structural-pLM encoder (CPU or CUDA)
# or: pip install cladon    # minimal pure-CPU install (numpy only, uses cpp_lite fallback)
# Optional: rebuild with -march=native for this CPU (wheels already ship a precompiled multi-core library)
# cladon build-native
```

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

```bash
cladon align family.fasta -o aligned.fasta
cladon tree aligned.fasta -o tree.nwk
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

CPU only is fine: weights ship in the package, and a 5 MB pure-C++ fallback encoder (`device="cpp_lite"`) needs no PyTorch.

## What's new in v1.0.1

- **Compiler-free install:** wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64) bundle the precompiled multi-core C++20 library.
- **Identical-sequence inputs** now get a valid homology test instead of NaN.
- **RNA alphabet:** `U` is preserved end to end, with matching DNA and RNA results.
- **Unchanged accuracy:** BAliBASE RV11 stays bit-identical at 0.8037 SP / 0.5807 TC.

Full release notes: [CHANGELOG.md](CHANGELOG.md).

## Benchmarks

Every CLADON number uses the default `Cladon().align()` / `Cladon().infer_tree()` call, with no benchmark-derived calibration and no subsampling. Comparators are sequence-only; CLADON's protein mode uses a pretrained language model (`facebook/esm2_t12_35M_UR50D`) with distilled 3Di and profile heads.

The held-out suites (SABRE, OXBench and the blind tree sets) were sealed during design and scored twice in total: once before and once after bug fixes and leakage removal.

### Structural protein MSA

![CLADON structural MSA benchmarks](figures/fig1_structural_msa_benchmarks.png)

| Suite | Clustal Omega 1.2.4 | MAFFT L-INS-i | MUSCLE 5.3 | **CLADON v1.0.0** | Homology recall |
|---|---:|---:|---:|---:|---:|
| BAliBASE 3 RV11 (< 20% identity, n = 38) | 0.5901 / 0.3622 | 0.6492 / 0.4143 | 0.6854 / 0.4343 | **0.8037 / 0.5807** | 38 / 38 (100%) |
| BAliBASE 3 full (BB11–BB50, n = 218) | 0.8416 / 0.5586 | 0.8671 / 0.5863 | 0.8703 / 0.5783 | **0.9055 / 0.6376** | 218 / 218 (100%) |
| HOMSTRAD (≥ 3 sequences, n = 402) | 0.8085 / 0.6936 | 0.8059 / 0.6856 | 0.8197 / 0.7000 | **0.8573 / 0.7466** | 400 / 402 (99.5%) |
| Held-out SABRE (n = 423) | 0.5502 / 0.3547 | 0.5754 / 0.3749 | 0.6004 / 0.3978 | **0.7469 / 0.5734** | 391 / 423 (92.4%) |
| *SABRE, sequence-disjoint (n = 230)* | — | — | 0.5409 / 0.3423 | **0.7013 / 0.5258** | — |
| Held-out OXBench (n = 395) | 0.8891 / 0.7999 | 0.8858 / 0.7928 | 0.8978 / 0.8110 | **0.9324 / 0.8628** | 392 / 395 (99.2%) |
| *OXBench, sequence-disjoint (n = 211)* | — | — | 0.8927 / 0.8135 | **0.9296 / 0.8687** | — |
| *Pure-C++ fallback (`cpp_lite`) on RV11* | — | — | 0.6854 / 0.4343 | 0.6261 / 0.3441 | 25 / 38 (65.8%) |

Scores are SP / TC. Sequence-disjoint rows share 0% sequence overlap with the development data.

### Phylogenetic trees and nucleotide/codon alignment

![CLADON phylogeny and nucleotide/codon benchmarks](figures/fig2_phylo_accuracy_speed.png)

| Regime (32 taxa unless noted) | FastTree 2.2.0 (nRF / Q / time) | IQ-TREE 3.1.4 (nRF / Q / time) | **CLADON v1.0.0 (nRF / Q / time)** |
|---|---:|---:|---:|
| Dev `short_aa` (n = 20) | 0.1017 / 0.9608 (0.31s) | 0.0966 / 0.9651 (22.73s) | **0.0931** / 0.9646 (1.50s) |
| Dev `deep_aa` (n = 20) | 0.0552 / 0.9735 (0.51s) | 0.0569 / 0.9778 (48.03s) | **0.0500** / 0.9737 (1.80s) |
| Dev `heterotachy_aa` (n = 20) | **0.0328** / 0.9843 (0.56s) | 0.0345 / 0.9841 (48.54s) | 0.0414 / **0.9879** (1.59s) |
| Dev `gapped_aa` (n = 20) | 0.0466 / 0.9732 (0.94s) | 0.0448 / 0.9719 (82.48s) | **0.0397 / 0.9734** (2.07s) |
| Dev `dna_gtr` (n = 20) | 0.0603 / 0.9775 (0.38s) | **0.0517** / 0.9818 (7.93s) | 0.0638 / 0.9800 (0.83s) |
| Held-out `blind_deep_qpfam` (n = 10) | 0.0621 / 0.9752 (0.50s) | **0.0414** / 0.9818 (46.92s) | 0.0552 / 0.9756 (1.85s) |
| Held-out `blind_hetero_jtt` (n = 10) | **0.0172** / 0.9985 (0.53s) | **0.0172** / 0.9985 (46.45s) | 0.0207 / 0.9984 (1.67s) |
| Held-out `blind_gapped_wag` (n = 10) | 0.0345 / 0.9902 (0.76s) | **0.0276** / 0.9905 (77.99s) | **0.0276** / 0.9904 (2.24s) |
| Held-out `blind_dna_hky` (n = 10) | **0.0448** / 0.9900 (0.37s) | 0.0483 / 0.9897 (7.73s) | 0.0517 / 0.9896 (1.04s) |
| Unaligned `gapped_aa`, end to end (n = 20) | MAFFT + FastTree: 0.0603 / 0.9582 (2.4s) | L-INS-i + IQ-TREE: **0.0500** / 0.9619 (77.0s) | 0.0690 / **0.9671** (3.88s) |
| BAliBASE-DNA (n = 141, SP / TC) | ClustalO: 0.7105 / 0.4796 | MAFFT L-INS-i: 0.7631 / 0.5581; MUSCLE 5: 0.7838 / 0.5719 | DNA: 0.7578 / 0.5390 (88/141 hom.) · Codon: **0.9375 / 0.8276** (141/141 hom.) |

On protein trees CLADON runs 15–40× faster than single-threaded IQ-TREE 3.1.4, and 7.4–9.6× faster on DNA trees. Single-threaded FastTree 2.2.0 is still 2.2–4.9× faster than CLADON at 32 taxa.

### Homology-test controls and scaling

![CLADON homology controls, encoder ablation and scaling](figures/fig3_nulls_ablation_scale.png)

- **Shuffled and random nulls:** 0/20 protein and 0/10 DNA false positives at alpha = 0.01; across 320 small random sets (N = 2 to 5), 3/320 = 0.94%.
- **Unrelated natural proteins:** false homology calls are 7/100 (7.0%) for real-vs-reversed pairs, 15/100 (15.0%) for unrelated pairs, 3/60 (5.0%) at N = 4, 1/40 (2.5%) at N = 8 and 7/40 (17.5%) at N = 16.
- **10,000-sequence protein MSA:** 46.57s end to end (timing only), vs MAFFT `--auto` 12.08s, MUSCLE 5.3 `-super5` 69.93s and Clustal Omega 162.06s.
- **Large trees:** at 1,000 taxa, nRF 0.0893 / quartet 0.9920 in 24.3s (FastTree 0.0843 / 0.9925 in 13.5s); at 10,000 taxa, 0.2037 / 0.9380 in 104.2s (FastTree 0.0851 / 0.9765 in 154.0s).

## Limitations

- **Protein gains rely on a pretrained language model;** the pure-C++ fallback (0.6261 / 0.3441 on RV11) scores below MUSCLE 5.3 and MAFFT.
- **The homology test is anti-conservative on unrelated natural folds** (7–17.5% false calls) and loses recall on very short sequences.
- **Pure-nucleotide mode trails** MUSCLE 5.3 and MAFFT on coding DNA and rejects 53/141 families; use `alphabet="codon"` (141/141).
- **Very large trees:** FastTree 2.2.0 reaches much lower nRF at 10,000 taxa (0.0851 vs 0.2037).
- **Timing context:** comparator tree runs were single-threaded; CLADON uses multi-threaded CPU and, when available, CUDA.

<details><summary>Full limitations and scope notes</summary>

- **Encoder training data:** `CladonESM35` was distilled with 3Di and profile heads on 29,772 UniRef/AlphaFold proteins sharing 0 exact sequences with HOMSTRAD, SABRE and OXBench, and 15 of 3,904 sequences with BAliBASE. The fallback encoder (`device="cpp_lite"`) has 2.5M parameters.
- **Blind deep trees:** on `blind_deep_qpfam`, IQ-TREE 3.1.4 reaches nRF 0.0414 vs CLADON's 0.0552 (paired difference +1.4 pp, 95% CI [+0.1, +2.7]). In the other 8 of 9 regimes, paired differences include zero; pooled over all 140 trees, CLADON minus IQ-TREE is +0.2 pp (95% CI [-0.2, +0.6]).
- **End-to-end unaligned trees:** MAFFT L-INS-i + IQ-TREE 3.1.4 reaches nRF 0.0500 in 77s vs CLADON's 0.0690 in 3.9s, though CLADON has the best quartet score (0.9671).
- **10,000-taxon trees:** FastTree's minimum-evolution SPR passes before ML NNI give it the lower nRF.
- **Nucleotide homology test:** in pure nucleotide mode only 88/141 (62.4%) coding-DNA families pass; the other 53 get zeroed column reliability and a collapsed star tree unless `run_null_calibration=False` or `alphabet="codon"` is used.
- **Short inputs:** homology recall drops for peptides under 25–40 aa and RNAs/DNAs under 30 nt.
- **Native library:** wheels (`py3-none-manylinux_2_28` x86_64/aarch64, `py3-none-macosx_15_0` arm64/x86_64) bundle the C++20 library, multi-core via OpenMP on Linux and arm64 macOS; Intel macOS may build single-threaded without `libomp`. Source installs compile through `setup.py` or `cladon build-native`.

</details>

<details><summary>Runtime scaling paths (logged in <code>result.stats</code>)</summary>

| Component | Standard path | Large-scale path | Reason |
|---|---|---|---|
| Homology spanner | `complete` (N ≤ 36), `sparse_exact` (N ≤ 2500) | `megascale_voronoi` (N > 2500) | Avoids O(N²) memory at N = 10,000+ |
| Pair-HMM divergence scales | Two-scale average (N ≤ 160 and L1·L2 ≤ 3e6) | One sketch-estimated scale | Keeps 10,000-sequence pair scoring linear |
| Consistency and split refinement | 2 rounds + up to 160 splits (N ≤ 512) | 1 round, no split refinement (N > 512) | Linear scaling beyond 500 sequences |
| Guide tree and weights | UPGMA + Henikoff-style weights (N ≤ 1000) | Recursive medoid split + uniform weights (N > 1000) | Avoids an O(N²) distance matrix |
| Profile-profile MEA banding | Full DP (N ≤ 256 or M1·M2 ≤ 120,000) | Adaptive band (N > 256 and M1·M2 > 120,000) | Bounds DP cost on wide profiles |
| Tree init and ML search | ML distances (N ≤ 512) + exact BIONJ (N ≤ 1200), Gamma4 (N ≤ 2000), rate optimization (N ≤ 500), 14 NNI + radius-5 SPR (N ≤ 128) | Landmark BIONJ (N > 1200), 10 NNI rounds (N > 400), Gamma2 + fixed-branch aBayes (N > 2000) | Scales to 10,000+ taxa |

</details>

<details><summary>Fixed internal constants</summary>

| Module | Constants and ranges | Role |
|---|---|---|
| Scoring and calibration | `w_seq=1.0`, `w_3di=1.0`, `w_emb=2.0`, `w_pssm=1.0`; `rho_3di=1.0`; `coil_mult=ones(20)`; EBA shift -0.5; Karlin-Altschul off-diagonal band 0.08 and bisection bracket [0.15, 4.50]; divergence grid (0.55, 1.90) protein / (0.30, 0.90) DNA | Multi-channel log-odds and continuous Karlin-Altschul scaling |
| Pair-HMM and EM | Initial (d1, e1, d2, e2) = (0.030, 0.68, 0.006, 0.94) protein / (0.012, 0.86, 0.002, 0.96) DNA; EM pseudo-counts (tot_m+200, d1 5/1, d2 1/0.16, e1 13/20, e2 18.8/20); ranges d1 in [0.002, 0.015] DNA / [0.002, 0.12] protein, e1 in [0.30, 0.88], d2 in [0.0004, 0.004] DNA / [0.0004, 0.04] protein, e2 in [max(0.85, e1+0.05), 0.985]; stay-in-match floor 0.1; posterior prune 1e-3 | Regularized gap adaptation and sparse posterior pruning |
| Spanner, seriation and MEA | Sketch weights 1.5; edge weight 0.25 + 0.75 · mean_max_p; Huber 1.345 · MAD (14 damped passes, step 0.7, eps 1e-6), Welsch 2.9846 · MAD (2 passes); band half-width max(32, 2.5 · MAD · sqrt(2 log(M1+M2))); 160 max splits; unlinked fallback 3.0 · (cos - 0.35) | Sparse consistency, robust coordinates, banding and profile alignment |
| Homology test | Up to 8 sampled sequences, ≥ 12 salted shuffle pairs, up to 28 real spanner edges, n_eff = min(n_nonempty_unique/2, len(cu)), variance floors 0.015 and 0.010, one-sided Student-t at alpha = 0.01 | Calibrated on shuffled and random decoys |
| Encoder and phylogeny | Window 1022 aa, stride 768 aa; column weight floor 0.1; Gamma alpha in [0.15, 8.0] (7 golden-section steps); indel rate in [0.005, 0.8] (6 steps); SPR radius 5; start-distance grid [0.01, 4.0]; HAC scale in [0.05, 1.0] (AR(1) cap 0.92, lag cap 64); `min_support_collapse=0.50` | Long-sequence windowing, rate optimization, SPR search and branch support |

</details>

## Citation

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.0.1},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
