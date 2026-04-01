#!/usr/bin/env python3
"""
Script 05: Microbiome-metabolome correlation analysis.

Links HMP2 metabolomics (this project) with MetaPhlAn species profiles
(from previous projects) on overlapping samples.

Method:
  - Spearman correlation between CLR-normalized metabolites and
    arcsin-sqrt-transformed species abundances
  - Focus on top differential metabolites (CD+UC vs nonIBD significant)
  - BH FDR correction across all species-metabolite pairs
  - Heatmap of top correlated pairs

Outputs:
  results/microbiome_metabolome_correlations.csv
  figures/microbiome_metabolome_heatmap.png
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FILE    = 'data/metabolomics_filtered.npz'
MET_IDS     = 'data/metabolite_ids_filtered.txt'
META_FILE   = 'data/metabolomics_metadata.csv'

METAPHLAN_CANDIDATES = [
    'data/hmp2_metaphlan_merged.tsv',
    '../IBD-metagenomics-Project-5/data/hmp2_metaphlan_merged.tsv',
    '../IBD-metagenomics-Project-4/data/hmp2_metaphlan_merged.tsv',
    '../IBD-metagenomics-Project-3/data/hmp2_metaphlan_merged.tsv',
]

METADATA_CANDIDATES = [
    'data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-5/data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-4/data/hmp2_metadata.csv',
]

DIFF_CD  = 'results/diff_abundance_CD_vs_nonIBD.csv'
DIFF_UC  = 'results/diff_abundance_UC_vs_nonIBD.csv'

RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'

# Keep top N most significant metabolites for correlation (manageable compute)
TOP_METABOLITES = 300
FDR_THRESH      = 0.05
MIN_OVERLAP     = 50   # minimum overlapping samples required


def load_sparse(npz_path):
    d = np.load(npz_path)
    shape = tuple(d['shape'])
    mat = coo_matrix((d['data'], (d['row'], d['col'])), shape=shape)
    return mat.toarray().astype(np.float64)


def clr_normalize(mat):
    pseudo = 1e-6
    log_mat = np.log(mat + pseudo)
    return log_mat - log_mat.mean(axis=0, keepdims=True)


def arcsin_sqrt(arr):
    """Variance-stabilizing transform for relative abundance data."""
    return np.arcsin(np.sqrt(np.clip(arr, 0, 1)))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── Load metabolomics ─────────────────────────────────────────────────
    for f in [NPZ_FILE, MET_IDS, META_FILE]:
        if not os.path.exists(f):
            sys.exit(f"ERROR: {f} not found. Run Scripts 01-02 first.")

    print("Loading metabolomics matrix...", flush=True)
    met_mat = load_sparse(NPZ_FILE)   # (n_met, n_samp)
    met_clr = clr_normalize(met_mat)
    del met_mat

    with open(MET_IDS) as f:
        metabolite_ids = [l.strip() for l in f if l.strip()]

    meta = pd.read_csv(META_FILE, index_col=0)
    met_sample_ids = list(meta.index)

    print(f"Metabolomics: {met_clr.shape[0]:,} metabolites × {met_clr.shape[1]} samples")

    # ── Select top differential metabolites ───────────────────────────────
    for f in [DIFF_CD, DIFF_UC]:
        if not os.path.exists(f):
            sys.exit(f"ERROR: {f} not found. Run Script 03 first.")

    diff_cd = pd.read_csv(DIFF_CD)
    diff_uc = pd.read_csv(DIFF_UC)

    # Union of significant metabolites from both comparisons, ranked by q-value
    sig_cd = diff_cd[diff_cd['significant']]['metabolite_id'].tolist()
    sig_uc = diff_uc[diff_uc['significant']]['metabolite_id'].tolist()
    sig_union = list(dict.fromkeys(sig_cd + sig_uc))   # preserves order, deduplicates

    # Get indices in filtered metabolite list
    met_id_to_idx = {m: i for i, m in enumerate(metabolite_ids)}
    top_met_ids = [m for m in sig_union if m in met_id_to_idx][:TOP_METABOLITES]
    top_met_idx = [met_id_to_idx[m] for m in top_met_ids]

    print(f"Selected top {len(top_met_ids)} differential metabolites for correlation")

    met_sub = met_clr[top_met_idx, :]   # (TOP_METABOLITES, n_samp_met)

    # ── Load MetaPhlAn ────────────────────────────────────────────────────
    mph_path = next((p for p in METAPHLAN_CANDIDATES if os.path.exists(p)), None)
    if mph_path is None:
        sys.exit("ERROR: hmp2_metaphlan_merged.tsv not found. "
                 "Expected in previous project data/ folders.")

    print(f"Loading MetaPhlAn: {mph_path}", flush=True)
    mph = pd.read_csv(mph_path, sep='\t', index_col=0, low_memory=False)

    # Filter to species level only
    species_mask = mph.index.str.contains(r'\|s__', regex=True) & \
                   ~mph.index.str.contains(r'\|t__', regex=True)
    mph = mph[species_mask]

    # Clean species names: keep only s__ part
    extracted = mph.index.str.extract(r'\|s__(.+)$', expand=False)
    mph.index = pd.Index([new if pd.notna(new) else old
                          for new, old in zip(extracted, mph.index)])
    mph = mph.astype(float) / 100.0   # convert % to proportion

    print(f"MetaPhlAn: {mph.shape[0]} species × {mph.shape[1]} samples")

    # Strip _P_profile / _profile suffix from MetaPhlAn column names → MGX External IDs
    mph.columns = mph.columns.str.replace(r'_P_profile$|_C_profile$|_profile$', '',
                                           regex=True)
    mph = mph.loc[:, ~mph.columns.duplicated(keep='first')]

    # ── Link MGX ↔ MBX samples via metadata (participant + week_num) ──────
    meta_path = next((p for p in METADATA_CANDIDATES if os.path.exists(p)), None)
    if meta_path is None:
        sys.exit("ERROR: hmp2_metadata.csv not found.")

    print(f"Loading metadata for sample linkage: {meta_path}", flush=True)
    hmp2_meta = pd.read_csv(meta_path, low_memory=False)

    # Identify key columns
    ext_col  = 'External ID'
    subj_col = next((c for c in hmp2_meta.columns
                     if c.lower().replace(' ', '_') in
                     ('participant_id', 'subject', 'subjectid', 'subject_id')), None)
    week_col = next((c for c in hmp2_meta.columns
                     if c.lower().replace(' ', '_') in ('week_num', 'week', 'visit_num')
                     or c.lower() == 'week_num'), None)

    if subj_col is None or week_col is None:
        sys.exit(f"Cannot find subject/week columns. Columns: {list(hmp2_meta.columns[:15])}")

    print(f"  Subject col: '{subj_col}', Week col: '{week_col}'")

    # Build lookup: External ID → (participant, week)
    meta_idx = hmp2_meta.set_index(ext_col)[[subj_col, week_col]].drop_duplicates()

    # For each metabolomics sample → (participant, week)
    met_key = meta_idx[meta_idx.index.isin(met_sample_ids)].copy()
    met_key['mbx_id'] = met_key.index

    # For each MetaPhlAn MGX sample → (participant, week)
    mgx_ids = list(mph.columns)
    mgx_key = meta_idx[meta_idx.index.isin(set(mgx_ids))].copy()
    mgx_key['mgx_id'] = mgx_key.index

    # Match on (participant, week)
    merged = met_key.reset_index(drop=True).merge(
        mgx_key.reset_index(drop=True),
        on=[subj_col, week_col],
        suffixes=('_mbx', '_mgx')
    )
    print(f"Matched pairs via metadata: {len(merged)}")

    if len(merged) < MIN_OVERLAP:
        sys.exit(f"Only {len(merged)} matched sample pairs — too few for correlation.")

    # Align matrices to matched samples
    mbx_ids_ordered = merged['mbx_id'].tolist()
    mgx_ids_ordered = merged['mgx_id'].tolist()

    met_ovlp_idx = [met_sample_ids.index(s) for s in mbx_ids_ordered]
    met_aligned  = met_sub[:, met_ovlp_idx]
    mph_aligned  = mph[mgx_ids_ordered].values
    mph_trans    = arcsin_sqrt(mph_aligned)

    species_names = list(mph.index)
    n_species  = len(species_names)
    n_met_sel  = len(top_met_ids)
    n_overlap  = len(merged)
    print(f"\nCorrelation matrix: {n_species} species × {n_met_sel} metabolites "
          f"on {n_overlap} samples")

    # ── Compute Spearman correlations ─────────────────────────────────────
    print("Computing Spearman correlations...", flush=True)
    rho_mat  = np.zeros((n_species, n_met_sel))
    pval_mat = np.zeros((n_species, n_met_sel))

    import warnings
    for i in range(n_species):
        if i % 50 == 0 and i > 0:
            print(f"  {i}/{n_species} species done...", flush=True)
        for j in range(n_met_sel):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, p = spearmanr(mph_trans[i], met_aligned[j])
            rho_mat[i, j]  = 0.0 if np.isnan(r) else r
            pval_mat[i, j] = 1.0 if np.isnan(p) else p

    # BH FDR on all pairs
    pvals_flat = pval_mat.flatten()
    _, qvals_flat, _, _ = multipletests(pvals_flat, method='fdr_bh')
    qval_mat = qvals_flat.reshape(pval_mat.shape)

    n_sig = (qval_mat < FDR_THRESH).sum()
    print(f"\nSignificant pairs (FDR<{FDR_THRESH}): {n_sig:,} / "
          f"{n_species * n_met_sel:,} total")

    # ── Save full results ─────────────────────────────────────────────────
    print("Saving results...", flush=True)
    rows = []
    for i, sp in enumerate(species_names):
        for j, met in enumerate(top_met_ids):
            if qval_mat[i, j] < FDR_THRESH:
                rows.append({
                    'species'    : sp,
                    'metabolite_id': met,
                    'spearman_r' : rho_mat[i, j],
                    'pval'       : pval_mat[i, j],
                    'qval'       : qval_mat[i, j],
                })

    corr_df = pd.DataFrame(rows)
    if corr_df.empty:
        print("No significant pairs found.")
        print("\nScript 05 complete.")
        return
    corr_df = corr_df.sort_values('qval')
    corr_path = os.path.join(RESULTS_DIR, 'microbiome_metabolome_correlations.csv')
    corr_df.to_csv(corr_path, index=False)
    print(f"Saved: {corr_path}  ({len(corr_df):,} significant pairs)")

    if len(corr_df) > 0:
        print(f"\nTop 10 correlations:")
        print(corr_df.head(10)[['species', 'metabolite_id',
                                 'spearman_r', 'qval']].to_string(index=False))

    # ── Heatmap of top pairs ──────────────────────────────────────────────
    # Select top species (most significant pairs) and top metabolites
    top_species = (corr_df.groupby('species')['qval']
                          .min().nsmallest(25).index.tolist())
    top_mets_hm = (corr_df.groupby('metabolite_id')['qval']
                           .min().nsmallest(40).index.tolist())

    sp_idx  = [species_names.index(s) for s in top_species if s in species_names]
    met_idx = [top_met_ids.index(m)   for m in top_mets_hm  if m in top_met_ids]

    if len(sp_idx) < 2 or len(met_idx) < 2:
        print("Not enough significant pairs for heatmap — skipping.")
        print("\nScript 05 complete.")
        return

    hm_data = pd.DataFrame(
        rho_mat[np.ix_(sp_idx, met_idx)],
        index=[species_names[i] for i in sp_idx],
        columns=[top_met_ids[i] for i in met_idx]
    )

    print("Generating heatmap...", flush=True)
    fig_h = max(8, len(sp_idx) * 0.35)
    fig_w = max(12, len(met_idx) * 0.25)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        hm_data, ax=ax,
        cmap='RdBu_r', center=0, vmin=-0.6, vmax=0.6,
        xticklabels=True, yticklabels=True,
        linewidths=0, cbar_kws={'label': 'Spearman ρ', 'shrink': 0.6}
    )
    ax.set_title('Microbiome–Metabolome Correlations\n'
                 f'(Top {len(sp_idx)} species × top {len(met_idx)} metabolites, '
                 f'FDR<{FDR_THRESH})',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Metabolite ID', fontsize=9)
    ax.set_ylabel('Species', fontsize=9)
    ax.tick_params(axis='x', labelsize=6, rotation=90)
    ax.tick_params(axis='y', labelsize=7)

    plt.tight_layout()
    hm_path = os.path.join(FIGURES_DIR, 'microbiome_metabolome_heatmap.png')
    plt.savefig(hm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {hm_path}")

    print("\nScript 05 complete.")


if __name__ == '__main__':
    main()
