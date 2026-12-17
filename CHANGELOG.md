# Changelog

All notable changes to CLADON. Benchmarks are in the [README](README.md).

## v1.0.1 — 2026-12-15

- **Precompiled wheels.** Universal `py3-none` platform wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64) bundle the multi-core C++20 library, so `pip install cladon` needs no compiler.
- **Identical-sequence inputs.** Sets of identical sequences no longer produce a NaN homology result; they go through the same dual internal-decoy Student-t test (self-pair vs 12 salted shuffles plus reversal).
- **RNA alphabet.** `U` is preserved in RNA input and output, with results matching the equivalent DNA input.
- **Accuracy unchanged.** BAliBASE 3 RV11 stays bit-identical at 0.8037 SP / 0.5807 TC.

## v1.0.0

First release: structure-aware multiple sequence alignment and maximum-likelihood tree inference in one C++20/OpenMP engine with the `CladonESM35` encoder.

- +11.8 pp SP / +14.6 pp TC over MUSCLE 5.3 on BAliBASE 3 RV11, and +14.7 / +17.6 pp on held-out SABRE (+16.0 / +18.4 pp on its sequence-disjoint families).
- Trees 15–40× faster than single-threaded IQ-TREE 3.1.4 on protein data.
- 10,000-sequence protein MSA in 46.57s.
- Byte-identical output under any input sequence order.
