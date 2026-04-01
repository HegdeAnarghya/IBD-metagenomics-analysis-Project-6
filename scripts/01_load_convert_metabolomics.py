#!/usr/bin/env python3
"""
Script 01: Load and convert HMP2 metabolomics BIOM to efficient binary format.

Streams the large JSON BIOM file without loading it fully into RAM,
then saves as compressed scipy sparse matrix for fast loading in all
subsequent scripts.

Run once. Output files (~20-50MB) replace the 515MB JSON for all analysis.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
import ijson

# ── Paths ──────────────────────────────────────────────────────────────────
BIOM_FILE   = 'data/HMP2_metabolomics.biom'
OUT_DIR     = 'data'

# Look for metadata in this project or previous projects
METADATA_CANDIDATES = [
    'data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-5/data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-4/data/hmp2_metadata.csv',
]


def stream_biom(filepath):
    """
    Single-pass streaming parser for JSON BIOM format.
    Extracts metabolite IDs, sample IDs, and sparse data entries
    without loading the full file into memory.
    """
    rows_ids   = []
    col_ids    = []
    row_indices = []
    col_indices = []
    values      = []
    current_entry = []

    print("Streaming BIOM file (this will take a few minutes on E: drive)...",
          flush=True)

    with open(filepath, 'rb') as f:
        for prefix, event, value in ijson.parse(f):

            if prefix == 'rows.item.id':
                rows_ids.append(value)

            elif prefix == 'columns.item.id':
                col_ids.append(value)

            elif prefix == 'data.item.item':
                current_entry.append(value)
                if len(current_entry) == 3:
                    row_indices.append(int(current_entry[0]))
                    col_indices.append(int(current_entry[1]))
                    values.append(float(current_entry[2]))
                    current_entry = []
                    if len(values) % 500_000 == 0:
                        print(f"  {len(values):,} entries parsed...", flush=True)

    return rows_ids, col_ids, row_indices, col_indices, values


def main():
    if not os.path.exists(BIOM_FILE):
        sys.exit(f"ERROR: {BIOM_FILE} not found. Run from project root directory.")

    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Stream BIOM ──────────────────────────────────────────────────────
    rows_ids, col_ids, row_idx, col_idx, vals = stream_biom(BIOM_FILE)

    n_metabolites = len(rows_ids)
    n_samples     = len(col_ids)
    n_entries     = len(vals)
    sparsity      = 1 - n_entries / (n_metabolites * n_samples)

    print(f"\n=== BIOM Summary ===")
    print(f"Metabolites : {n_metabolites:,}")
    print(f"Samples     : {n_samples:,}")
    print(f"Non-zero    : {n_entries:,}")
    print(f"Sparsity    : {sparsity:.1%}")

    # ── Build sparse matrix ───────────────────────────────────────────────
    print("\nBuilding sparse matrix...", flush=True)
    mat = coo_matrix(
        (np.array(vals,    dtype=np.float32),
         (np.array(row_idx, dtype=np.int32),
          np.array(col_idx, dtype=np.int32))),
        shape=(n_metabolites, n_samples)
    )

    # ── Save outputs ──────────────────────────────────────────────────────
    print("Saving binary files...", flush=True)

    npz_path = os.path.join(OUT_DIR, 'metabolomics_sparse.npz')
    np.savez_compressed(
        npz_path,
        data  = mat.data,
        row   = mat.row,
        col   = mat.col,
        shape = np.array([n_metabolites, n_samples], dtype=np.int32)
    )

    met_id_path = os.path.join(OUT_DIR, 'metabolite_ids.txt')
    smp_id_path = os.path.join(OUT_DIR, 'sample_ids.txt')

    with open(met_id_path, 'w') as f:
        f.write('\n'.join(rows_ids))
    with open(smp_id_path, 'w') as f:
        f.write('\n'.join(col_ids))

    npz_size = os.path.getsize(npz_path) / 1e6
    print(f"\nSaved:")
    print(f"  {npz_path}  ({npz_size:.1f} MB)")
    print(f"  {met_id_path}")
    print(f"  {smp_id_path}")
    print(f"\nAll future scripts load from metabolomics_sparse.npz — no more slow BIOM reads.")

    # ── Metadata QC ───────────────────────────────────────────────────────
    meta_path = next((p for p in METADATA_CANDIDATES if os.path.exists(p)), None)
    if meta_path is None:
        print(f"\nNo metadata found. Sample ID example: {col_ids[0]}")
        print("Copy hmp2_metadata.csv to data/ for diagnosis breakdown.")
        return

    print(f"\nLoading metadata from: {meta_path}")
    meta = pd.read_csv(meta_path)

    # Find which column contains the sample IDs
    col_id_set = set(col_ids)
    sample_col = None
    for c in meta.columns:
        n_match = meta[c].astype(str).isin(col_id_set).sum()
        if n_match > 10:
            sample_col = c
            break

    if sample_col is None:
        print(f"Could not match sample IDs to metadata.")
        print(f"  Metabolomics sample example : {col_ids[0]}")
        print(f"  Metadata columns            : {list(meta.columns[:8])}")
        return

    matched = meta[meta[sample_col].astype(str).isin(col_id_set)].copy()
    print(f"Matched {len(matched)} / {n_samples} samples to metadata")

    diag_col = next((c for c in meta.columns if 'diagnosis' in c.lower()), None)
    if diag_col:
        print(f"\nSamples per diagnosis ({diag_col}):")
        print(matched[diag_col].value_counts().to_string())

    # Subjects
    subj_col = next((c for c in meta.columns
                     if c.lower() in ('participant_id', 'subject', 'subjectid')), None)
    if subj_col:
        print(f"\nUnique subjects: {matched[subj_col].nunique()}")

    print("\nScript 01 complete.")


if __name__ == '__main__':
    main()
