"""Comprehensive mathematical, structural, null-calibration, and CLI tests for CLADON."""
from __future__ import annotations
import os
import random
import tempfile
import numpy as np
import pytest

from cladon import Cladon, align, infer_tree, align_and_tree, parse_fasta, write_fasta
from cladon.cli import main as cli_main
from cladon.evo import load_ctmc_tables, build_reversible_dna_gtr
from cladon.io import diresidue_euler_shuffle

# Real homologous twilight-zone protein mini-family (4 divergent globin-like sequences)
PROT_FAMILY = [
    ("seqA", "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"),
    ("seqB", "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"),
    ("seqC", "GLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG"),
    ("seqD", "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"),
]

# Synthetic coding DNA family (in-frame homologous)
DNA_FAMILY = [
    ("d1", "ATGGCCCTGCTGAAGTTCGGCGACACCTTCGTGGCCGACTTCCTGAAGATGAACGGCACCTTCGAGCTGCTGAAGGACGTGAAGTTCACCGTGGACGGCAAGACCTTCCTG"),
    ("d2", "ATGGCTCTGCTGAAGTTCGGAGATACCTTTGTAGCCGATTTCCTGAAGATGAACGGGACCTTCGAGCTACTGAAGGACGTCAAGTTCACCGTCGACGGGAAAACCTTCCTG"),
    ("d3", "ATGGCACTGCTCAAATTCGGCGACACGTTCGTGGCGGACTTTCTCAAGATGAACGGCTCCTTCGAGCTGCTGAAGGACGTGAAATTCACGGTGGACGGCAAAACGTTTCTG"),
    ("d4", "ATGGCCCTGCTGAAATTTGGTGATACCTTCGTCGCAGACTTCCTGAAAATGAACGGCACCTTCGAACTGCTGAAAGACGTGAAGTTCACTGTGGATGGCAAGACCTTTCTG"),
]

def test_ctmc_reversible_invariants():
    t = load_ctmc_tables()
    for name in ["lg", "3di"]:
        Q, pi, ev, U, Uinv = t[f"Q_{name}"], t[f"pi_{name}"], t[f"ev_{name}"], t[f"U_{name}"], t[f"Uinv_{name}"]
        assert abs(pi.sum() - 1.0) < 1e-12
        assert np.max(np.abs(Q.sum(axis=1))) < 1e-11
        assert np.max(np.abs(pi[:, None] * Q - (pi[:, None] * Q).T)) < 1e-11
        assert abs(-np.sum(pi * np.diag(Q)) - 1.0) < 1e-11
        # Chapman-Kolmogorov P(0.7) reconstruction via spectral decomposition
        P = (U * np.exp(0.7 * ev)[None, :]) @ Uinv
        assert np.max(np.abs(P.sum(axis=1) - 1.0)) < 1e-11
        assert np.min(P) >= -1e-12
    # All 20 observed-structure C20 matrices
    for s in range(20):
        Qs, pis = t["c20_Q"][s], t["c20_pi"][s]
        assert np.max(np.abs(Qs.sum(axis=1))) < 1e-11
        assert np.max(np.abs(pis[:, None] * Qs - (pis[:, None] * Qs).T)) < 1e-11
    # Empirical DNA GTR
    pi_d, ev_d, U_d, Uinv_d = build_reversible_dna_gtr()
    assert abs(pi_d.sum() - 1.0) < 1e-12
    P_d = (U_d * np.exp(0.5 * ev_d)[None, :]) @ Uinv_d
    assert np.max(np.abs(P_d.sum(axis=1) - 1.0)) < 1e-11

def test_diresidue_euler_shuffle_preserves_exact_composition():
    seq = PROT_FAMILY[0][1]
    shuf = diresidue_euler_shuffle(seq, b"\x01\x02\x03\x04\x05\x06\x07\x08" * 4)
    assert len(shuf) == len(seq)
    assert shuf != seq
    assert sorted(shuf) == sorted(seq)
    # Exact 2-mer composition preservation!
    d1 = sorted(seq[i:i+2] for i in range(len(seq) - 1))
    d2 = sorted(shuf[i:i+2] for i in range(len(shuf) - 1))
    assert d1 == d2

def test_exact_permutation_invariance_protein_and_dna():
    cl = Cladon()
    for fam, alpha in [(PROT_FAMILY, "protein"), (DNA_FAMILY, "dna"), (DNA_FAMILY, "codon")]:
        m1, t1 = cl.align_and_tree(fam, alphabet=alpha)
        fam_shuf = list(fam)
        random.Random(12345).shuffle(fam_shuf)
        m2, t2 = cl.align_and_tree(fam_shuf, alphabet=alpha)
        d1 = dict(zip(m1.names, m1.aligned_seqs))
        d2 = dict(zip(m2.names, m2.aligned_seqs))
        assert d1 == d2, f"MSA not permutation-invariant for {alpha}"
        assert t1.newick == t2.newick, f"Tree not byte-identical under permutation for {alpha}"
        assert m1.homologous is True

def test_duplicate_sequence_deduplication_and_reattachment():
    cl = Cladon()
    recs = PROT_FAMILY + [("seqA_copy", PROT_FAMILY[0][1])]
    msa = cl.align(recs, alphabet="protein", run_null_calibration=False)
    assert len(msa.aligned_seqs) == len(recs)
    d = dict(zip(msa.names, msa.aligned_seqs))
    assert d["seqA"] == d["seqA_copy"]
    assert d["seqA"].replace("-", "") == PROT_FAMILY[0][1]

def test_nonhomologous_null_rejection_and_star_polytomy():
    cl = Cladon()
    rng = np.random.default_rng(2026)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    null_prot = [(f"N{i}", "".join(rng.choice(aa, size=180))) for i in range(12)]
    msa, tree = cl.align_and_tree(null_prot, alphabet="protein")
    assert msa.homologous is False, f"False positive homology on random proteins (Z={msa.homology_z:.2f})"
    assert tree.homologous is False
    assert tree.newick.count("(") == 1, f"Expected collapsed star polytomy, got: {tree.newick}"

    null_dna = [(f"D{i}", "".join(rng.choice(list("ACGT"), size=300))) for i in range(12)]
    msa_d, tree_d = cl.align_and_tree(null_dna, alphabet="dna")
    assert msa_d.homologous is False, f"False positive homology on random DNA (Z={msa_d.homology_z:.2f})"
    assert tree_d.newick.count("(") == 1

def test_pure_cpp_lite_cpu_backend_works_without_gpu():
    cl = Cladon(device="cpp_lite")
    msa, tree = cl.align_and_tree(PROT_FAMILY, alphabet="protein")
    assert msa.homologous is True
    assert len(msa.aligned_seqs) == len(PROT_FAMILY)
    assert len({len(s) for s in msa.aligned_seqs}) == 1
    assert tree.newick.endswith(";")

def test_cpu_vs_cuda_parity_when_available():
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")
    m_cpu = Cladon(device="cpu").align(PROT_FAMILY, run_null_calibration=False)
    m_gpu = Cladon(device="cuda").align(PROT_FAMILY, run_null_calibration=False)
    assert m_cpu.aligned_seqs == m_gpu.aligned_seqs

def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.fa")
        aln_out = os.path.join(td, "aln.fa")
        tr_out = os.path.join(td, "tree.nwk")
        write_fasta(inp, PROT_FAMILY)
        assert cli_main(["run", inp, "--aln-out", aln_out, "--tree-out", tr_out]) == 0
        out_recs = parse_fasta(aln_out)
        assert len(out_recs) == len(PROT_FAMILY)
        assert len({len(s) for _, s in out_recs}) == 1
        assert open(tr_out).read().strip().endswith(";")


def test_empty_and_gap_only_sequences_no_crash():
    cl = Cladon(device="cpp_lite")
    r1 = cl.align([("a", ""), ("b", "ACDEFGHIKLMNVA")], alphabet="protein", run_null_calibration=False)
    assert len(r1.aligned_seqs) == 2
    assert r1.aligned_seqs[0] == "-" * len(r1.aligned_seqs[1])
    assert r1.aligned_seqs[1].replace("-", "") == "ACDEFGHIKLMNVA"
    r2 = cl.align([("a", "---"), ("b", "ACDEFGHIKLMNVA")], alphabet="protein", run_null_calibration=False)
    assert len(r2.aligned_seqs) == 2

def test_top_level_align_forwards_all_kwargs_and_rejects_unknown():
    r_cod = align(DNA_FAMILY, alphabet="codon", run_null_calibration=False)
    assert r_cod.stats.get("mode") == "codon"
    assert r_cod.homologous is None
    assert np.isnan(r_cod.homology_z) and np.isnan(r_cod.homology_p)
    with pytest.raises(TypeError):
        align(DNA_FAMILY, nonexistent_flag=True)

def test_infer_tree_rejects_unaligned_ragged_input():
    cl = Cladon()
    with pytest.raises(ValueError, match="equal length"):
        cl.infer_tree([("s1", "ACDEFGHIKLMNPQRSTVWY"), ("s2", "ACDE"), ("s3", "ACDEFGHIKLMN")])

def test_null_calibration_decoupled_from_alignment_columns():
    cl = Cladon()
    r_on  = cl.align(PROT_FAMILY, run_null_calibration=True)
    r_off = cl.align(PROT_FAMILY, run_null_calibration=False)
    assert r_on.aligned_seqs == r_off.aligned_seqs
    assert r_on.homologous is True
    assert r_off.homologous is None
    assert np.isnan(r_off.homology_z) and np.isnan(r_off.homology_p)

def test_small_n2_random_pair_rejected():
    cl = Cladon()
    rng = np.random.default_rng(777)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    pair = [("r1", "".join(rng.choice(aa, size=180))), ("r2", "".join(rng.choice(aa, size=180)))]
    r = cl.align(pair, alphabet="protein", run_null_calibration=True)
    assert r.homologous is False, f"False positive on N=2 random pair (Z={r.homology_z:.2f}, p={r.homology_p:.4f})"

def test_c20_model_with_ambiguity_letters_and_newick_special_chars():
    cl = Cladon()
    aln = [
        ("sp 1:a(b)", "ACDXFGHIK-LMNPQR"),
        ("sp 2:c,d",  "ACDEFGHIK-LMNPQR"),
        ("sp_3",      "ACDEFGHIKXLMNPQR"),
        ("sp_4",      "ACDEFGHIK-LMNPKR"),
    ]
    tr = cl.infer_tree(aln, alphabet="protein", use_c20_model=True)
    assert tr.stats["used_c20"] == 1
    assert "'sp 1:a(b)'" in tr.newick
    assert "'sp 2:c,d'" in tr.newick
