#!/usr/bin/env python3
"""
Script 08: Longitudinal metabolite trajectory analysis.

Tracks the top triple-hit metabolites (from Script 07) over study week_num
for each diagnosis group (CD, UC, nonIBD).

Method:
  - CLR-normalize metabolomics matrix
  - Map each MBX sample to week_num + diagnosis via HMP2 metadata
  - Bin weeks into quarters, compute mean ± SE per group
  - LOWESS-smoothed trajectory line per group
  - Grid of subplots for top metabolites
  - Heatmap showing mean abundance per (diagnosis × week_bin)

Outputs:
  figures/longitudinal_trajectories.png
  figures/longitudinal_heatmap.png
  results/longitudinal_summary.csv
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.stats import sem
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────
NPZ_FILE    = 'data/metabolomics_filtered.npz'
MET_IDS     = 'data/metabolite_ids_filtered.txt'
META_FILE   = 'data/metabolomics_metadata.csv'
INTEG_FILE  = 'results/multiomics_integration.csv'

METADATA_CANDIDATES = [
    'data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-5/data/hmp2_metadata.csv',
    '../IBD-metagenomics-Project-4/data/hmp2_metadata.csv',
]

RESULTS_DIR = 'figures'   # all outputs go to figures/
RESULTS_CSV = 'results/longitudinal_summary.csv'
FIGURES_DIR = 'figures'

TOP_N         = 9     # number of metabolites to plot trajectories for
WEEK_BIN_SIZE = 4     # aggregate into ~4-week bins
MIN_SAMPLES   = 3     # min samples per (group, week_bin) to plot

PALETTE = {'CD': '#E74C3C', 'UC': '#3498DB', 'nonIBD': '#2ECC71'}
DX_ORDER = ['CD', 'UC', 'nonIBD']


def load_sparse(npz_path):
    d = np.load(npz_path)
    shape = tuple(d['shape'])
    mat = coo_matrix((d['data'], (d['row'], d['col'])), shape=shape)
    return mat.toarray().astype(np.float64)


def clr_normalize(mat):
    pseudo = 1e-6
    log_mat = np.log(mat + pseudo)
    return log_mat - log_mat.mean(axis=0, keepdims=True)


def plot_trajectory(ax, traj_df, met_id, week_col='week_bin'):
    """Plot LOWESS-smoothed trajectories with SE ribbon for one metabolite."""
    has_data = False
    for dx in DX_ORDER:
        sub = traj_df[traj_df['diagnosis'] == dx].sort_values(week_col)
        if len(sub) < 2:
            continue
        color = PALETTE[dx]
        ax.fill_between(sub[week_col],
                        sub['mean'] - sub['se'],
                        sub['mean'] + sub['se'],
                        alpha=0.18, color=color)
        ax.plot(sub[week_col], sub['mean'], 'o', color=color,
                markersize=3, alpha=0.7)
        # LOWESS smooth
        if len(sub) >= 4:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sm = lowess(sub['mean'].values, sub[week_col].values,
                            frac=0.5, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1], '-', color=color, lw=1.8, label=dx)
        else:
            ax.plot(sub[week_col], sub['mean'], '-', color=color, lw=1.8, label=dx)
        has_data = True

    ax.set_title(met_id, fontsize=7, fontweight='bold')
    ax.set_xlabel('Study week (bin midpoint)', fontsize=6)
    ax.set_ylabel('Mean CLR abundance', fontsize=6)
    ax.tick_params(labelsize=6)
    ax.spines[['top', 'right']].set_visible(False)
    return has_data


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────
    for f in [NPZ_FILE, MET_IDS, META_FILE, INTEG_FILE]:
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} not found.')

    print('Loading metabolomics matrix...', flush=True)
    met_mat = load_sparse(NPZ_FILE)
    met_clr = clr_normalize(met_mat)
    del met_mat

    with open(MET_IDS) as f:
        metabolite_ids = [l.strip() for l in f if l.strip()]

    mbx_meta = pd.read_csv(META_FILE, index_col=0)
    met_sample_ids = list(mbx_meta.index)
    print(f'Metabolomics: {met_clr.shape[0]:,} metabolites × {met_clr.shape[1]} samples')

    # ── Select top triple-hit metabolites ─────────────────────────────────
    integ = pd.read_csv(INTEG_FILE)
    top_mets = integ.head(TOP_N)['metabolite_id'].tolist()
    met_id_to_idx = {m: i for i, m in enumerate(metabolite_ids)}
    top_mets = [m for m in top_mets if m in met_id_to_idx]
    print(f'Tracking {len(top_mets)} top triple-hit metabolites over time')

    # ── Load HMP2 metadata for week_num + diagnosis ────────────────────────
    meta_path = next((p for p in METADATA_CANDIDATES if os.path.exists(p)), None)
    if meta_path is None:
        sys.exit('ERROR: hmp2_metadata.csv not found.')

    print(f'Loading metadata: {meta_path}', flush=True)
    hmp2_meta = pd.read_csv(meta_path, low_memory=False)

    # Filter to MBX data type entries matching our samples
    mbx_rows = hmp2_meta[hmp2_meta['External ID'].isin(set(met_sample_ids))].copy()
    mbx_rows = mbx_rows.drop_duplicates(subset='External ID', keep='first')
    mbx_rows = mbx_rows.set_index('External ID')

    # Align to metabolomics sample order
    sample_info = mbx_rows.reindex(met_sample_ids)[['diagnosis', 'week_num']].copy()
    sample_info['week_num'] = pd.to_numeric(sample_info['week_num'], errors='coerce')

    n_with_week = sample_info['week_num'].notna().sum()
    print(f'Samples with week_num: {n_with_week}/{len(met_sample_ids)}')

    week_max = sample_info['week_num'].max()
    print(f'Week range: 0 – {week_max:.0f}')

    # ── Build per-sample data frame ────────────────────────────────────────
    records = []
    for i_samp, samp_id in enumerate(met_sample_ids):
        dx   = sample_info.loc[samp_id, 'diagnosis'] if samp_id in sample_info.index else np.nan
        wk   = sample_info.loc[samp_id, 'week_num']  if samp_id in sample_info.index else np.nan
        if pd.isna(dx) or pd.isna(wk):
            continue
        row = {'sample_id': samp_id, 'diagnosis': dx, 'week_num': float(wk)}
        for met in top_mets:
            j = met_id_to_idx[met]
            row[met] = met_clr[j, i_samp]
        records.append(row)

    df = pd.DataFrame(records)
    print(f'Samples with both week_num and diagnosis: {len(df)}')

    if len(df) < 10:
        sys.exit('Too few samples with longitudinal data — cannot plot trajectories.')

    # Bin weeks
    df['week_bin'] = (df['week_num'] // WEEK_BIN_SIZE) * WEEK_BIN_SIZE + WEEK_BIN_SIZE / 2

    # ── Compute mean ± SE per (diagnosis, week_bin, metabolite) ───────────
    summary_rows = []
    traj_by_met = {}

    for met in top_mets:
        traj_rows = []
        for dx in DX_ORDER:
            sub = df[df['diagnosis'] == dx].groupby('week_bin')[met]
            for wb, grp in sub:
                if len(grp) >= MIN_SAMPLES:
                    traj_rows.append({
                        'diagnosis' : dx,
                        'week_bin'  : wb,
                        'mean'      : grp.mean(),
                        'se'        : sem(grp) if len(grp) > 1 else 0.0,
                        'n'         : len(grp),
                        'metabolite_id': met,
                    })
        traj_df = pd.DataFrame(traj_rows)
        traj_by_met[met] = traj_df
        summary_rows.append(traj_df)

    summary_all = pd.concat(summary_rows, ignore_index=True)
    summary_all.to_csv(RESULTS_CSV, index=False)
    print(f'Saved: {RESULTS_CSV}')

    # ── Figure 1: Grid of trajectory plots ────────────────────────────────
    n_cols = 3
    n_rows = int(np.ceil(len(top_mets) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 4.5, n_rows * 3.2),
                              squeeze=False)

    for idx, met in enumerate(top_mets):
        ax = axes[idx // n_cols][idx % n_cols]
        plot_trajectory(ax, traj_by_met[met], met)

    # Hide unused subplots
    for idx in range(len(top_mets), n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].set_visible(False)

    # Shared legend
    handles = [plt.Line2D([0], [0], color=PALETTE[dx], lw=2, label=dx)
               for dx in DX_ORDER]
    fig.legend(handles=handles, loc='lower center', ncol=3,
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle('Longitudinal Metabolite Trajectories\n'
                 f'(top {len(top_mets)} triple-hit metabolites, '
                 f'{WEEK_BIN_SIZE}-week bins ± SE)',
                 fontsize=11, fontweight='bold', y=1.01)
    plt.tight_layout()
    traj_path = os.path.join(FIGURES_DIR, 'longitudinal_trajectories.png')
    plt.savefig(traj_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {traj_path}')

    # ── Figure 2: Heatmap — mean abundance by (diagnosis, week_bin) ───────
    # Use top 15 metabolites for readability
    hm_mets = top_mets[:min(15, len(top_mets))]

    # Build pivot: index = metabolite, columns = (diagnosis, week_bin)
    hm_rows = summary_all[summary_all['metabolite_id'].isin(hm_mets)].copy()

    # Create composite column label
    hm_rows['group_week'] = (hm_rows['diagnosis'] + '\nWk' +
                              hm_rows['week_bin'].astype(int).astype(str))

    hm_pivot = hm_rows.pivot_table(index='metabolite_id', columns='group_week',
                                    values='mean', aggfunc='mean')

    # Sort columns by diagnosis then week
    def col_sort_key(col):
        dx_order = {'CD': 0, 'UC': 1, 'nonIBD': 2}
        parts = col.split('\n')
        dx = parts[0]
        wk = int(parts[1].replace('Wk', '')) if len(parts) > 1 else 0
        return (dx_order.get(dx, 9), wk)

    sorted_cols = sorted(hm_pivot.columns, key=col_sort_key)
    hm_pivot = hm_pivot[sorted_cols]

    # Reorder rows by priority score
    met_order = [m for m in integ['metabolite_id'].tolist() if m in hm_pivot.index]
    hm_pivot = hm_pivot.reindex(met_order)
    hm_pivot = hm_pivot.fillna(0)

    fig_w = max(12, len(hm_pivot.columns) * 0.55)
    fig_h = max(5, len(hm_pivot) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Add diagnosis color bar via column colors
    dx_colors = {'CD': '#E74C3C', 'UC': '#3498DB', 'nonIBD': '#2ECC71'}
    col_colors = [dx_colors.get(c.split('\n')[0], 'grey') for c in hm_pivot.columns]

    sns.heatmap(hm_pivot, ax=ax,
                cmap='RdBu_r', center=0,
                xticklabels=True, yticklabels=True,
                linewidths=0.2, linecolor='#ddd',
                cbar_kws={'label': 'Mean CLR abundance', 'shrink': 0.6})

    # Colour the x-tick labels by diagnosis
    for tick, color in zip(ax.get_xticklabels(), col_colors):
        tick.set_color(color)
        tick.set_fontsize(6)

    ax.tick_params(axis='y', labelsize=7)
    ax.set_xlabel('Diagnosis group + week bin', fontsize=8)
    ax.set_ylabel('Metabolite', fontsize=8)
    ax.set_title('Mean CLR Abundance Over Time\nby Diagnosis Group',
                 fontsize=10, fontweight='bold')

    # Manual legend for diagnosis colours
    legend_patches = [plt.Line2D([0], [0], marker='s', color='w',
                                  markerfacecolor=c, markersize=9, label=dx)
                      for dx, c in dx_colors.items()]
    ax.legend(handles=legend_patches, title='Diagnosis', fontsize=8,
              title_fontsize=8, loc='upper left', bbox_to_anchor=(1.12, 1))

    plt.tight_layout()
    hm_path = os.path.join(FIGURES_DIR, 'longitudinal_heatmap.png')
    plt.savefig(hm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {hm_path}')

    print('\nScript 08 complete.')


if __name__ == '__main__':
    main()
