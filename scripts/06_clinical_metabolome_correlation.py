#!/usr/bin/env python3
"""
Script 06: Clinical score – metabolome correlation analysis.

Correlates CLR-normalized metabolite abundances with:
  - HBI  (Harvey-Bradshaw Index)      — CD disease activity
  - SCCAI (Simple Clinical Colitis Activity Index) — UC disease activity
  - fecalcal (fecal calprotectin)     — both
  - CRP (mg/L)                        — both

Method:
  - Spearman correlation + BH FDR per clinical score
  - Scatter plots for top hits per score
  - Boxplots: top metabolites by disease activity category (remission / active)
  - Summary bar chart of significant metabolite counts

Outputs:
  results/clinical_metabolome_correlations.csv
  figures/clinical_metabolome_scatter.png
  figures/clinical_metabolome_boxplot.png
  figures/clinical_metabolome_summary.png
"""

import os
import sys
import warnings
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
NPZ_FILE  = 'data/metabolomics_filtered.npz'
MET_IDS   = 'data/metabolite_ids_filtered.txt'
META_FILE = 'data/metabolomics_metadata.csv'   # 546 MBX samples + diagnosis

DIFF_CD = 'results/diff_abundance_CD_vs_nonIBD.csv'
DIFF_UC = 'results/diff_abundance_UC_vs_nonIBD.csv'

METADATA_CANDIDATES = [
    'data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-5/data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-4/data/hmp2_metadata.csv',
]

RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'

TOP_METABOLITES = 300
FDR_THRESH      = 0.05

# Clinical scores to test
SCORE_COLS = {
    'hbi'          : 'HBI (CD activity)',
    'sccai'        : 'SCCAI (UC activity)',
    'fecalcal'     : 'Fecal calprotectin',
    'CRP (mg/L)'   : 'CRP (mg/L)',
}

# Activity thresholds for boxplot categorisation
ACTIVITY_THRESHOLDS = {
    'hbi'      : (4,  'CD: remission (<4) vs active (≥4)'),
    'sccai'    : (3,  'UC: remission (<3) vs active (≥3)'),
    'fecalcal' : (250,'Calprotectin: low (<250) vs high (≥250) µg/g'),
    'CRP (mg/L)': (5, 'CRP: normal (<5) vs elevated (≥5) mg/L'),
}


def load_sparse(npz_path):
    d = np.load(npz_path)
    shape = tuple(d['shape'])
    mat = coo_matrix((d['data'], (d['row'], d['col'])), shape=shape)
    return mat.toarray().astype(np.float64)


def clr_normalize(mat):
    pseudo = 1e-6
    log_mat = np.log(mat + pseudo)
    return log_mat - log_mat.mean(axis=0, keepdims=True)


def spearman_safe(x, y):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r, p = spearmanr(x, y)
    if np.isnan(r):
        return 0.0, 1.0
    return r, p


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── Load metabolomics ─────────────────────────────────────────────────
    for f in [NPZ_FILE, MET_IDS, META_FILE]:
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} not found. Run Scripts 01-02 first.')

    print('Loading metabolomics matrix...', flush=True)
    met_mat = load_sparse(NPZ_FILE)   # (n_met, n_samp)
    met_clr = clr_normalize(met_mat)
    del met_mat

    with open(MET_IDS) as f:
        metabolite_ids = [l.strip() for l in f if l.strip()]

    mbx_meta = pd.read_csv(META_FILE, index_col=0)
    met_sample_ids = list(mbx_meta.index)

    print(f'Metabolomics: {met_clr.shape[0]:,} metabolites × {met_clr.shape[1]} samples')

    # ── Select top differential metabolites ───────────────────────────────
    for f in [DIFF_CD, DIFF_UC]:
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} not found. Run Script 03 first.')

    diff_cd = pd.read_csv(DIFF_CD)
    diff_uc = pd.read_csv(DIFF_UC)
    sig_union = list(dict.fromkeys(
        diff_cd[diff_cd['significant']]['metabolite_id'].tolist() +
        diff_uc[diff_uc['significant']]['metabolite_id'].tolist()
    ))
    met_id_to_idx = {m: i for i, m in enumerate(metabolite_ids)}
    top_met_ids = [m for m in sig_union if m in met_id_to_idx][:TOP_METABOLITES]
    top_met_idx = [met_id_to_idx[m] for m in top_met_ids]
    met_sub = met_clr[top_met_idx, :]   # (TOP_METABOLITES, n_samp)
    print(f'Selected top {len(top_met_ids)} differential metabolites')

    # ── Load HMP2 metadata with clinical scores ───────────────────────────
    meta_path = next((p for p in METADATA_CANDIDATES if os.path.exists(p)), None)
    if meta_path is None:
        sys.exit('ERROR: hmp2_metadata.csv not found.')

    print(f'Loading clinical metadata: {meta_path}', flush=True)
    hmp2_meta = pd.read_csv(meta_path, low_memory=False)

    # Keep only metabolomics rows (MBX External IDs match met_sample_ids)
    mbx_rows = hmp2_meta[hmp2_meta['External ID'].isin(set(met_sample_ids))].copy()
    mbx_rows = mbx_rows.drop_duplicates(subset='External ID', keep='first')
    mbx_rows = mbx_rows.set_index('External ID')

    # Align to metabolomics sample order
    clinical = mbx_rows.reindex(met_sample_ids)
    print(f'Samples with clinical data: {clinical.shape[0]}')

    # Report availability of each score
    for col in SCORE_COLS:
        n = clinical[col].notna().sum() if col in clinical.columns else 0
        print(f'  {col}: {n} non-NA values')

    # ── Spearman correlations per clinical score ──────────────────────────
    all_results = []

    for score_col, score_label in SCORE_COLS.items():
        if score_col not in clinical.columns:
            print(f'  Skipping {score_col} (column not found)')
            continue

        y_full = pd.to_numeric(clinical[score_col], errors='coerce').values
        valid  = ~np.isnan(y_full)
        n_valid = valid.sum()

        if n_valid < 30:
            print(f'  Skipping {score_col} — only {n_valid} valid samples')
            continue

        print(f'\nCorrelating {n_valid} samples vs {score_label}...', flush=True)
        y = y_full[valid]
        X = met_sub[:, valid]   # (n_met, n_valid)

        rho_arr  = np.zeros(len(top_met_ids))
        pval_arr = np.zeros(len(top_met_ids))

        for j in range(len(top_met_ids)):
            rho_arr[j], pval_arr[j] = spearman_safe(X[j], y)

        _, qvals, _, _ = multipletests(pval_arr, method='fdr_bh')

        n_sig = (qvals < FDR_THRESH).sum()
        print(f'  Significant metabolites (FDR<{FDR_THRESH}): {n_sig}/{len(top_met_ids)}')

        for j, met_id in enumerate(top_met_ids):
            all_results.append({
                'clinical_score' : score_col,
                'score_label'    : score_label,
                'metabolite_id'  : met_id,
                'spearman_r'     : rho_arr[j],
                'pval'           : pval_arr[j],
                'qval'           : qvals[j],
                'significant'    : qvals[j] < FDR_THRESH,
                'n_samples'      : n_valid,
            })

    if not all_results:
        sys.exit('No results computed — check clinical data availability.')

    results_df = pd.DataFrame(all_results)
    out_path = os.path.join(RESULTS_DIR, 'clinical_metabolome_correlations.csv')
    results_df.to_csv(out_path, index=False)
    print(f'\nSaved: {out_path}  ({len(results_df):,} rows)')

    sig_df = results_df[results_df['significant']].copy()
    if sig_df.empty:
        print('No significant correlations found.')
        print('\nScript 06 complete.')
        return

    print(f'\nTop correlations per score:')
    for sc in sig_df['clinical_score'].unique():
        sub = sig_df[sig_df['clinical_score'] == sc].sort_values('qval')
        print(f'  {sc}: {len(sub)} significant  |  top: {sub.iloc[0]["metabolite_id"]} '
              f'(r={sub.iloc[0]["spearman_r"]:.3f}, q={sub.iloc[0]["qval"]:.2e})')

    # ── Plot 1: Scatter plots for top hit per clinical score ──────────────
    scores_with_sig = [sc for sc in SCORE_COLS if
                       sc in sig_df['clinical_score'].values]
    n_plots = len(scores_with_sig)

    if n_plots > 0:
        fig, axes = plt.subplots(1, n_plots,
                                 figsize=(5 * n_plots, 4.5),
                                 squeeze=False)
        for ax, score_col in zip(axes[0], scores_with_sig):
            sub = sig_df[sig_df['clinical_score'] == score_col].sort_values('qval')
            top_met = sub.iloc[0]['metabolite_id']
            j = top_met_ids.index(top_met)

            y_full = pd.to_numeric(clinical[score_col], errors='coerce').values
            valid  = ~np.isnan(y_full)
            x_vals = met_sub[j, valid]
            y_vals = y_full[valid]

            diag_label = mbx_meta.reindex(met_sample_ids).iloc[valid]['diagnosis'] \
                if 'diagnosis' in mbx_meta.columns else None

            palette = {'CD': '#E74C3C', 'UC': '#3498DB', 'nonIBD': '#2ECC71'}
            if diag_label is not None:
                for dx, color in palette.items():
                    mask = diag_label.values == dx
                    ax.scatter(x_vals[mask], y_vals[mask],
                               alpha=0.5, s=20, color=color, label=dx)
                ax.legend(fontsize=7, markerscale=1.2)
            else:
                ax.scatter(x_vals, y_vals, alpha=0.5, s=20, color='steelblue')

            # Trend line
            m, b = np.polyfit(x_vals, y_vals, 1)
            xs = np.linspace(x_vals.min(), x_vals.max(), 100)
            ax.plot(xs, m * xs + b, 'k--', lw=1.2)

            r_val = sub.iloc[0]['spearman_r']
            q_val = sub.iloc[0]['qval']
            ax.set_title(f'{SCORE_COLS[score_col]}\n{top_met}\n'
                         f'ρ={r_val:.3f}, q={q_val:.1e}',
                         fontsize=8, fontweight='bold')
            ax.set_xlabel('CLR-normalised abundance', fontsize=8)
            ax.set_ylabel(score_col, fontsize=8)
            ax.tick_params(labelsize=7)

        plt.suptitle('Top Metabolite–Clinical Score Correlations', fontsize=10,
                     fontweight='bold', y=1.02)
        plt.tight_layout()
        scatter_path = os.path.join(FIGURES_DIR, 'clinical_metabolome_scatter.png')
        plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {scatter_path}')

    # ── Plot 2: Boxplots — top metabolites by activity category ──────────
    box_scores = [sc for sc in scores_with_sig if sc in ACTIVITY_THRESHOLDS]
    if box_scores:
        # For each score pick top 5 significant metabolites
        n_top_box = 5
        fig_rows = len(box_scores)
        fig, axes = plt.subplots(fig_rows, n_top_box,
                                 figsize=(n_top_box * 2.8, fig_rows * 3.2),
                                 squeeze=False)

        for row_i, score_col in enumerate(box_scores):
            thresh, thresh_label = ACTIVITY_THRESHOLDS[score_col]
            sub = sig_df[sig_df['clinical_score'] == score_col].sort_values(
                'qval').head(n_top_box)

            y_full = pd.to_numeric(clinical[score_col], errors='coerce').values
            valid  = ~np.isnan(y_full)
            y_vals = y_full[valid]
            category = np.where(y_vals < thresh, 'Low/Remission', 'High/Active')

            for col_i, (_, row) in enumerate(sub.iterrows()):
                ax   = axes[row_i][col_i]
                met  = row['metabolite_id']
                j    = top_met_ids.index(met)
                vals = met_sub[j, valid]

                plot_df = pd.DataFrame({'value': vals, 'group': category})
                order   = ['Low/Remission', 'High/Active']
                colors  = ['#5DADE2', '#E74C3C']

                sns.boxplot(data=plot_df, x='group', y='value', hue='group',
                            order=order, palette=dict(zip(order, colors)),
                            legend=False, ax=ax, width=0.5,
                            flierprops={'marker': 'o', 'markersize': 2,
                                        'alpha': 0.4})
                ax.set_title(f'{met}\nρ={row["spearman_r"]:.2f}',
                             fontsize=7, fontweight='bold')
                ax.set_xlabel('')
                ax.set_ylabel('CLR abundance' if col_i == 0 else '', fontsize=7)
                ax.tick_params(axis='x', labelsize=6, rotation=20)
                ax.tick_params(axis='y', labelsize=6)

            # Row label
            axes[row_i][0].set_ylabel(
                f'{SCORE_COLS[score_col]}\nCLR abundance', fontsize=7)

        plt.suptitle('Top Metabolites by Clinical Activity Category',
                     fontsize=10, fontweight='bold', y=1.01)
        plt.tight_layout()
        box_path = os.path.join(FIGURES_DIR, 'clinical_metabolome_boxplot.png')
        plt.savefig(box_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {box_path}')

    # ── Plot 3: Summary bar chart — n significant per score ───────────────
    summary = (results_df[results_df['significant']]
               .groupby('clinical_score')['metabolite_id']
               .count()
               .reset_index()
               .rename(columns={'metabolite_id': 'n_significant'}))
    summary['label'] = summary['clinical_score'].map(SCORE_COLS).fillna(
        summary['clinical_score'])
    summary = summary.sort_values('n_significant', ascending=True)

    fig, ax = plt.subplots(figsize=(6, max(2.5, len(summary) * 0.8)))
    bars = ax.barh(summary['label'], summary['n_significant'],
                   color=['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6'][:len(summary)])
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.set_xlabel(f'Number of significant metabolites (FDR<{FDR_THRESH})', fontsize=9)
    ax.set_title('Clinical Score – Metabolome Correlations\n'
                 f'(top {TOP_METABOLITES} differential metabolites)', fontsize=10,
                 fontweight='bold')
    ax.tick_params(labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    summ_path = os.path.join(FIGURES_DIR, 'clinical_metabolome_summary.png')
    plt.savefig(summ_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {summ_path}')

    print('\nScript 06 complete.')


if __name__ == '__main__':
    main()
