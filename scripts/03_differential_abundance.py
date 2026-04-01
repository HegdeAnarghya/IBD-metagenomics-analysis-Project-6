#!/usr/bin/env python3
"""
Script 03: Differential abundance analysis of HMP2 metabolomics.

Comparisons:
  - CD vs nonIBD
  - UC vs nonIBD
  - CD vs UC

Method:
  1. CLR (centered log-ratio) normalization on the filtered matrix
  2. Wilcoxon rank-sum test per metabolite
  3. BH FDR correction
  4. Effect size: rank-biserial correlation (r)

Outputs:
  results/diff_abundance_CD_vs_nonIBD.csv
  results/diff_abundance_UC_vs_nonIBD.csv
  results/diff_abundance_CD_vs_UC.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.stats import ranksums
from statsmodels.stats.multitest import multipletests

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FILE    = 'data/metabolomics_filtered.npz'
MET_IDS     = 'data/metabolite_ids_filtered.txt'
META_FILE   = 'data/metabolomics_metadata.csv'
OUT_DIR     = 'results'

FDR_THRESH  = 0.05
TOP_N_PRINT = 15


def load_sparse(npz_path):
    d = np.load(npz_path)
    shape = tuple(d['shape'])
    mat = coo_matrix((d['data'], (d['row'], d['col'])), shape=shape)
    return mat.toarray().astype(np.float64)   # (n_met, n_samp)


def clr_normalize(mat):
    """
    Centered log-ratio normalization.
    Replace zeros with a small pseudocount before log.
    mat shape: (n_met, n_samp)
    """
    pseudo = 1e-6
    mat_ps = mat + pseudo
    log_mat = np.log(mat_ps)                          # (n_met, n_samp)
    geometric_mean = log_mat.mean(axis=0, keepdims=True)  # (1, n_samp)
    return log_mat - geometric_mean                    # (n_met, n_samp)


def rank_biserial(x, y):
    """Effect size for Wilcoxon rank-sum: r = (U/n1n2)*2 - 1, range [-1,1]."""
    nx, ny = len(x), len(y)
    # U statistic
    ranks = pd.Series(np.concatenate([x, y])).rank()
    u = ranks[:nx].sum() - nx * (nx + 1) / 2
    r = (2 * u / (nx * ny)) - 1
    return float(r)


def run_comparison(clr_mat, meta, grp_a, grp_b, metabolite_ids):
    """Wilcoxon rank-sum + BH FDR for grp_a vs grp_b."""
    diag = meta['diagnosis']
    idx_a = np.where(diag == grp_a)[0]
    idx_b = np.where(diag == grp_b)[0]

    print(f"  {grp_a} (n={len(idx_a)}) vs {grp_b} (n={len(idx_b)})", flush=True)

    n_met = clr_mat.shape[0]
    pvals  = np.empty(n_met)
    effect = np.empty(n_met)

    mat_a = clr_mat[:, idx_a]   # (n_met, n_a)
    mat_b = clr_mat[:, idx_b]   # (n_met, n_b)

    for i in range(n_met):
        if i % 10_000 == 0 and i > 0:
            print(f"    {i:,}/{n_met:,} done...", flush=True)
        x = mat_a[i]
        y = mat_b[i]
        stat, p = ranksums(x, y)
        pvals[i]  = p
        effect[i] = rank_biserial(x, y)

    reject, qvals, _, _ = multipletests(pvals, method='fdr_bh')

    # Mean CLR per group
    mean_a = mat_a.mean(axis=1)
    mean_b = mat_b.mean(axis=1)

    results = pd.DataFrame({
        'metabolite_id' : metabolite_ids,
        f'mean_clr_{grp_a}' : mean_a,
        f'mean_clr_{grp_b}' : mean_b,
        'clr_diff'      : mean_a - mean_b,
        'effect_r'      : effect,
        'pval'          : pvals,
        'qval'          : qvals,
        'significant'   : reject,
    }).sort_values('qval')

    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────
    for f in [NPZ_FILE, MET_IDS, META_FILE]:
        if not os.path.exists(f):
            sys.exit(f"ERROR: {f} not found. Run Scripts 01-02 first.")

    print("Loading filtered matrix into RAM...", flush=True)
    mat = load_sparse(NPZ_FILE)          # (n_met, n_samp)  float64
    print(f"Matrix loaded: {mat.shape[0]:,} × {mat.shape[1]:,}", flush=True)

    with open(MET_IDS) as f:
        metabolite_ids = [l.strip() for l in f if l.strip()]

    meta = pd.read_csv(META_FILE, index_col=0)
    # Ensure meta rows align with matrix columns
    assert len(meta) == mat.shape[1], "Metadata row count != matrix column count"

    # ── CLR normalization ─────────────────────────────────────────────────
    print("CLR normalizing...", flush=True)
    clr_mat = clr_normalize(mat)
    del mat   # free RAM

    # ── Run comparisons ───────────────────────────────────────────────────
    comparisons = [
        ('CD',  'nonIBD'),
        ('UC',  'nonIBD'),
        ('CD',  'UC'),
    ]

    for grp_a, grp_b in comparisons:
        label = f"{grp_a}_vs_{grp_b}"
        print(f"\nRunning {label}...", flush=True)

        results = run_comparison(clr_mat, meta, grp_a, grp_b, metabolite_ids)

        out_path = os.path.join(OUT_DIR, f'diff_abundance_{label}.csv')
        results.to_csv(out_path, index=False)

        n_sig = results['significant'].sum()
        print(f"  Significant (FDR<{FDR_THRESH}): {n_sig:,} / {len(results):,} metabolites")

        if n_sig > 0:
            top = results[results['significant']].head(TOP_N_PRINT)
            print(f"\n  Top {min(TOP_N_PRINT, n_sig)} metabolites (by q-value):")
            print(f"  {'metabolite_id':<30} {'clr_diff':>9} {'effect_r':>9} {'qval':>12}")
            print(f"  {'-'*30} {'-'*9} {'-'*9} {'-'*12}")
            for _, row in top.iterrows():
                met = str(row['metabolite_id'])[:30]
                print(f"  {met:<30} {row['clr_diff']:>9.3f} {row['effect_r']:>9.3f} {row['qval']:>12.2e}")

        print(f"  Saved: {out_path}")

    print("\nScript 03 complete.")


if __name__ == '__main__':
    main()
