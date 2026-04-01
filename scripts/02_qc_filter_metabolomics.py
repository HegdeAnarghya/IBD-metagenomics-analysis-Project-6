#!/usr/bin/env python3
"""
Script 02: QC, metadata linkage, and prevalence filtering of metabolomics data.

Loads the fast binary files from Script 01, links to HMP2 metadata,
reports diagnosis breakdown, and applies prevalence filter to reduce
81k metabolites to a reliable analysis set.

Outputs:
  data/metabolomics_filtered.npz   — prevalence-filtered sparse matrix
  data/metabolomics_metadata.csv   — sample metadata aligned to matrix columns
  data/metabolite_ids_filtered.txt — filtered metabolite IDs
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csc_matrix

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FILE    = 'data/metabolomics_sparse.npz'
MET_IDS     = 'data/metabolite_ids.txt'
SMP_IDS     = 'data/sample_ids.txt'

METADATA_CANDIDATES = [
    'data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-5/data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-4/data/hmp2_metadata.csv',
]

PREVALENCE_THRESHOLD = 0.10   # keep metabolites detected in ≥10% of samples
DETECTION_THRESHOLD  = 0.0    # value > 0 counts as detected


def load_sparse(npz_path):
    d = np.load(npz_path)
    shape = tuple(d['shape'])
    mat = coo_matrix((d['data'], (d['row'], d['col'])), shape=shape)
    return mat.tocsc()   # column-sparse: fast per-sample and per-metabolite ops


def main():
    # ── Load binary files ─────────────────────────────────────────────────
    for f in [NPZ_FILE, MET_IDS, SMP_IDS]:
        if not os.path.exists(f):
            sys.exit(f"ERROR: {f} not found. Run Script 01 first.")

    print("Loading sparse matrix...", flush=True)
    mat = load_sparse(NPZ_FILE)
    n_met, n_samp = mat.shape

    with open(MET_IDS) as f:
        metabolite_ids = [l.strip() for l in f if l.strip()]
    with open(SMP_IDS) as f:
        sample_ids = [l.strip() for l in f if l.strip()]

    print(f"Matrix: {n_met:,} metabolites × {n_samp:,} samples")

    # ── Load metadata ─────────────────────────────────────────────────────
    meta_path = next((p for p in METADATA_CANDIDATES if os.path.exists(p)), None)
    if meta_path is None:
        sys.exit("ERROR: hmp2_metadata.csv not found in any candidate path.")

    print(f"Loading metadata: {meta_path}", flush=True)
    meta = pd.read_csv(meta_path, low_memory=False)

    # Find sample ID column
    samp_id_set = set(sample_ids)
    sample_col = None
    for c in meta.columns:
        if meta[c].astype(str).isin(samp_id_set).sum() > 10:
            sample_col = c
            break

    if sample_col is None:
        sys.exit(f"Cannot match sample IDs. Example ID: {sample_ids[0]}\n"
                 f"Metadata columns: {list(meta.columns[:10])}")

    print(f"Sample ID column: '{sample_col}'")

    # ── Find diagnosis column (exact) ─────────────────────────────────────
    diag_col = None
    for c in meta.columns:
        vals = meta[c].dropna().unique()
        if set(vals) <= {'CD', 'UC', 'nonIBD', 'IBD'} and len(set(vals)) >= 2:
            diag_col = c
            break

    if diag_col is None:
        # fallback: column named exactly 'diagnosis'
        diag_col = 'diagnosis' if 'diagnosis' in meta.columns else None

    if diag_col:
        print(f"Diagnosis column : '{diag_col}'")
    else:
        print("WARNING: No diagnosis column found — proceeding without it.")

    # ── Align metadata to matrix sample order ────────────────────────────
    meta_indexed = meta.set_index(sample_col)
    # One row per sample (take first occurrence for repeated samples)
    meta_indexed = meta_indexed[~meta_indexed.index.duplicated(keep='first')]

    aligned_meta = meta_indexed.reindex(sample_ids)
    n_matched = aligned_meta.index.isin(meta_indexed.index).sum()
    print(f"Matched {n_matched} / {n_samp} metabolomics samples to metadata")

    # ── Diagnosis breakdown ───────────────────────────────────────────────
    if diag_col:
        print(f"\n=== Sample Counts by Diagnosis ===")
        counts = aligned_meta[diag_col].value_counts(dropna=False)
        print(counts.to_string())

        # Unique subjects per diagnosis
        subj_col = next((c for c in meta.columns
                         if c.lower() in ('participant_id', 'subject',
                                          'subjectid', 'subject_id')), None)
        if subj_col:
            for diag in ['CD', 'UC', 'nonIBD']:
                mask = aligned_meta[diag_col] == diag
                n_subj = aligned_meta.loc[mask, subj_col].nunique()
                print(f"  {diag}: {mask.sum()} samples, {n_subj} subjects")

    # ── Per-sample QC ─────────────────────────────────────────────────────
    print(f"\n=== Per-Sample QC ===")
    # Number of detected metabolites per sample
    detected_per_sample = np.diff(mat.indptr)   # CSC: nnz per column
    print(f"Detected metabolites per sample:")
    print(f"  median : {np.median(detected_per_sample):,.0f}")
    print(f"  min    : {np.min(detected_per_sample):,}")
    print(f"  max    : {np.max(detected_per_sample):,}")

    low_qc = np.sum(detected_per_sample < 100)
    if low_qc > 0:
        print(f"  WARNING: {low_qc} samples with <100 detected metabolites")

    # ── Prevalence filter ─────────────────────────────────────────────────
    print(f"\n=== Prevalence Filter (≥{PREVALENCE_THRESHOLD*100:.0f}% samples) ===")
    mat_csr = mat.T.tocsr()   # switch to CSR for row (metabolite) operations

    # Count non-zero samples per metabolite
    n_detected = np.diff(mat_csr.T.tocsc().indptr)   # reuse CSC indptr on transposed
    # Simpler: use the original CSC mat
    mat_csc = mat
    detected_per_met = np.array((mat_csc > DETECTION_THRESHOLD).sum(axis=1)).flatten()

    prevalence = detected_per_met / n_samp
    keep_mask  = prevalence >= PREVALENCE_THRESHOLD
    n_keep     = keep_mask.sum()

    print(f"Metabolites before filter : {n_met:,}")
    print(f"Metabolites after  filter : {n_keep:,}")
    print(f"Removed                   : {n_met - n_keep:,} ({(n_met-n_keep)/n_met*100:.1f}%)")

    # Prevalence distribution
    for thresh in [0.01, 0.05, 0.10, 0.20, 0.50]:
        n = (prevalence >= thresh).sum()
        print(f"  ≥{thresh*100:.0f}%: {n:,} metabolites")

    # ── Apply filter and save ─────────────────────────────────────────────
    print("\nApplying filter...", flush=True)
    mat_filtered = mat_csc[keep_mask, :]   # rows = metabolites (CSC slicing)
    metabolite_ids_filtered = [m for m, k in zip(metabolite_ids, keep_mask) if k]

    mat_coo = mat_filtered.tocoo()
    out_npz = 'data/metabolomics_filtered.npz'
    np.savez_compressed(
        out_npz,
        data  = mat_coo.data,
        row   = mat_coo.row,
        col   = mat_coo.col,
        shape = np.array([n_keep, n_samp], dtype=np.int32)
    )

    with open('data/metabolite_ids_filtered.txt', 'w') as f:
        f.write('\n'.join(metabolite_ids_filtered))

    aligned_meta.to_csv('data/metabolomics_metadata.csv')

    filt_size = os.path.getsize(out_npz) / 1e6
    print(f"\nSaved:")
    print(f"  data/metabolomics_filtered.npz          ({filt_size:.1f} MB)")
    print(f"  data/metabolite_ids_filtered.txt        ({n_keep:,} metabolites)")
    print(f"  data/metabolomics_metadata.csv          ({n_samp} samples)")

    print("\nScript 02 complete.")


if __name__ == '__main__':
    main()
