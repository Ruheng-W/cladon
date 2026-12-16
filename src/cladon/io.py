"""Canonical sequence I/O, SHA-256 deduplication, and deterministic di-residue Eulerian decoy generation."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {c: i for i, c in enumerate(AA_ALPHABET)}
DNA_ALPHABET = "ACGT"
DNA_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}

def parse_fasta(path: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    cur_name = None
    buf: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(buf)))
                cur_name = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line)
        if cur_name is not None:
            records.append((cur_name, "".join(buf)))
    return records

def write_fasta(path: str, records: Sequence[Tuple[str, str]], wrap: int = 80) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            if wrap > 0:
                for i in range(0, len(seq), wrap):
                    f.write(seq[i : i + wrap] + "\n")
            else:
                f.write(seq + "\n")

def detect_alphabet(seqs: Sequence[str]) -> str:
    """Auto-detect 'rna', 'dna', or 'protein' strictly from ungapped sequence composition."""
    tot = 0
    nuc = 0
    n_u = 0
    n_t = 0
    for s in seqs:
        for ch in s.upper():
            if ch in "-. *?":
                continue
            tot += 1
            if ch in "ACGTUN":
                nuc += 1
                if ch == "U":
                    n_u += 1
                elif ch == "T":
                    n_t += 1
    if tot == 0:
        return "protein"
    if (nuc / tot) >= 0.90:
        return "rna" if n_u > n_t else "dna"
    return "protein"

@dataclass
class CanonicalDataset:
    alphabet: str                     # 'protein', 'dna', or 'rna'
    orig_names: List[str]
    orig_seqs: List[str]              # ungapped uppercase
    unique_seqs: List[str]            # canonically sorted unique ungapped sequences
    unique_names: List[str]           # canonical representative name per unique seq
    unique_hashes: List[bytes]        # SHA-256 digest per unique seq
    orig_to_unique: List[int]         # maps original index -> unique index
    unique_to_origs: List[List[int]]  # maps unique index -> list of original indices (sorted by name)

def canonicalize_sequences(records: Sequence[Tuple[str, str]], alphabet: str = "auto") -> CanonicalDataset:
    orig_names = [r[0] for r in records]
    orig_seqs = [r[1].replace("-", "").replace(".", "").upper() for r in records]
    if alphabet == "auto":
        alphabet = detect_alphabet(orig_seqs)
    if alphabet in ("dna", "rna"):
        # Canonicalize internal nucleotide representation to T for hashing/sorting/decoy seeding so
        # identical molecules written as RNA (U) vs DNA (T) produce bit-identical alignments & statistics;
        # RNA U is restored strictly when formatting output sequences.
        orig_seqs = [s.replace("U", "T") for s in orig_seqs]

    # Group exact identical sequences and sort canonically by (SHA-256(seq), len(seq), seq)
    groups: Dict[str, List[int]] = {}
    for idx, s in enumerate(orig_seqs):
        groups.setdefault(s, []).append(idx)

    items = []
    for s, idxs in groups.items():
        h = hashlib.sha256(s.encode("ascii", errors="replace")).digest()
        # Sort original indices inside duplicate group by name for deterministic canonical representative
        idxs_sorted = sorted(idxs, key=lambda i: (orig_names[i], i))
        items.append((h, len(s), s, idxs_sorted))
    items.sort(key=lambda x: (x[0], x[1], x[2]))

    unique_seqs = [x[2] for x in items]
    unique_hashes = [x[0] for x in items]
    unique_to_origs = [x[3] for x in items]
    unique_names = [orig_names[idxs[0]] for idxs in unique_to_origs]

    orig_to_unique = [0] * len(orig_seqs)
    for uid, idxs in enumerate(unique_to_origs):
        for oi in idxs:
            orig_to_unique[oi] = uid

    return CanonicalDataset(
        alphabet=alphabet,
        orig_names=orig_names,
        orig_seqs=orig_seqs,
        unique_seqs=unique_seqs,
        unique_names=unique_names,
        unique_hashes=unique_hashes,
        orig_to_unique=orig_to_unique,
        unique_to_origs=unique_to_origs,
    )

def encode_flat_uint8(seqs: Sequence[str], alphabet: str) -> Tuple[np.ndarray, np.ndarray]:
    """Encode ungapped sequences into contiguous uint8 array (0..19/20 for protein, 0..3/4 for dna/rna)."""
    is_nuc = alphabet in ("dna", "rna")
    amap = DNA_TO_IDX if is_nuc else AA_TO_IDX
    unk = 4 if is_nuc else 20
    offsets = np.zeros(len(seqs) + 1, dtype=np.int32)
    chunks = []
    for i, s in enumerate(seqs):
        arr = np.fromiter((amap.get(c, unk) for c in s), dtype=np.uint8, count=len(s))
        chunks.append(arr)
        offsets[i + 1] = offsets[i] + len(arr)
    flat = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    return offsets, flat

def diresidue_euler_shuffle(seq: str, seed_bytes: bytes) -> str:
    """
    Deterministic Altschul-Erickson (1985) exact di-residue / dinucleotide-preserving Eulerian shuffle,
    seeded strictly by SHA-256(seq). Preserves exact 1-mer and 2-mer frequencies while breaking
    secondary-structure periodicity (alpha-helix 3.6-aa / beta-strand 2-aa) and homology.
    """
    n = len(seq)
    if n <= 3:
        return seq[::-1]
    seed = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed)

    # Build directed multigraph of transitions seq[i] -> seq[i+1]
    adj: Dict[str, List[str]] = {}
    for i in range(n - 1):
        adj.setdefault(seq[i], []).append(seq[i + 1])

    # Build a random last-edge spanning arborescence rooted at seq[-1] (Altschul-Erickson theorem!)
    # Simple reliable Hierholzer with randomized outgoing edge order preserves exact dinucleotide counts!
    # Keep last edge out of each vertex pointing toward seq[-1] via BFS on reverse graph to guarantee single Euler trail.
    last_char = seq[-1]
    rev_adj: Dict[str, set] = {}
    for u, nbrs in adj.items():
        for v in nbrs:
            rev_adj.setdefault(v, set()).add(u)

    # Randomized BFS backward from last_char to pick last-edge tree
    tree_edge: Dict[str, str] = {}
    visited = {last_char}
    queue = [last_char]
    while queue:
        v = queue.pop(0)
        preds = sorted(rev_adj.get(v, ()))
        rng.shuffle(preds)
        for u in preds:
            if u not in visited:
                visited.add(u)
                tree_edge[u] = v
                queue.append(u)

    # Order each vertex's outgoing edges with tree_edge[u] placed LAST (so traversed last -> Eulerian!)
    ordered: Dict[str, List[str]] = {}
    for u, nbrs in adj.items():
        rem = list(nbrs)
        te = tree_edge.get(u)
        if te is not None and te in rem:
            rem.remove(te)
            rng.shuffle(rem)
            rem.append(te)
        else:
            rng.shuffle(rem)
        ordered[u] = rem

    # Walk Eulerian trail from seq[0]
    out = [seq[0]]
    cur = seq[0]
    pos = {u: 0 for u in ordered}
    while cur in ordered and pos[cur] < len(ordered[cur]):
        nxt = ordered[cur][pos[cur]]
        pos[cur] += 1
        out.append(nxt)
        cur = nxt
    if len(out) == n:
        return "".join(out)
    # Fallback: exact Hierholzer splicing if any disconnected cycle remained
    # (guaranteed to use every edge and preserve exact 1-mer + 2-mer composition!)
    rem_edges = {u: list(v) for u, v in adj.items()}
    for u in rem_edges:
        rng.shuffle(rem_edges[u])
    stk = [seq[0]]
    path: List[str] = []
    while stk:
        u = stk[-1]
        if rem_edges.get(u):
            stk.append(rem_edges[u].pop())
        else:
            path.append(stk.pop())
    path.reverse()
    return "".join(path)
