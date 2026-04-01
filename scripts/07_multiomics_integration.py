#!/usr/bin/env python3
"""
Script 07: Multi-omics integration.

Integrates results from Scripts 03, 05, and 06 to identify metabolites that are:
  (A) Differentially abundant (CD or UC vs nonIBD)
  (B) Correlated with gut microbiome species
  (C) Associated with clinical disease activity scores

"Triple-hit" metabolites appearing in all three layers are the prime candidates
for disease biomarkers or functional metabolites.

Outputs:
  results/multiomics_integration.csv     — full ranked integration table
  figures/multiomics_venn.png            — Venn diagram of overlapping sets
  figures/multiomics_heatmap.png         — triple-hit metabolite heatmap
  figures/multiomics_ranked.png          — ranked bar chart of triple-hits
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────
DIFF_CD    = 'results/diff_abundance_CD_vs_nonIBD.csv'
DIFF_UC    = 'results/diff_abundance_UC_vs_nonIBD.csv'
MICRO_CORR = 'results/microbiome_metabolome_correlations.csv'
CLIN_CORR  = 'results/clinical_metabolome_correlations.csv'

RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'

FDR_THRESH = 0.05


def venn3_ax(ax, sets, labels, colors, title):
    """Draw a 3-circle Venn diagram with overlap counts using matplotlib patches."""
    # Circle centres (scaled so they overlap nicely)
    cx = [0.38, 0.62, 0.50]
    cy = [0.55, 0.55, 0.35]
    r  = 0.28

    A, B, C = sets
    AB  = A & B
    AC  = A & C
    BC  = B & C
    ABC = A & B & C

    only_A  = len(A)  - len(AB) - len(AC) + len(ABC)
    only_B  = len(B)  - len(AB) - len(BC) + len(ABC)
    only_C  = len(C)  - len(AC) - len(BC) + len(ABC)
    only_AB = len(AB) - len(ABC)
    only_AC = len(AC) - len(ABC)
    only_BC = len(BC) - len(ABC)
    only_ABC = len(ABC)

    for (x, y), color in zip(zip(cx, cy), colors):
        circle = Circle((x, y), r, alpha=0.25, facecolor=color, linewidth=1.5,
                        edgecolor=color)
        ax.add_patch(circle)

    # Label positions (roughly outside each circle)
    ax.text(0.24, 0.65, labels[0], ha='center', va='center', fontsize=9,
            fontweight='bold', color=colors[0])
    ax.text(0.76, 0.65, labels[1], ha='center', va='center', fontsize=9,
            fontweight='bold', color=colors[1])
    ax.text(0.50, 0.18, labels[2], ha='center', va='center', fontsize=9,
            fontweight='bold', color=colors[2])

    # Count positions (inside each region)
    ax.text(0.28, 0.58, str(only_A),   ha='center', va='center', fontsize=9)
    ax.text(0.72, 0.58, str(only_B),   ha='center', va='center', fontsize=9)
    ax.text(0.50, 0.27, str(only_C),   ha='center', va='center', fontsize=9)
    ax.text(0.50, 0.62, str(only_AB),  ha='center', va='center', fontsize=9,
            fontweight='bold')
    ax.text(0.37, 0.40, str(only_AC),  ha='center', va='center', fontsize=9,
            fontweight='bold')
    ax.text(0.63, 0.40, str(only_BC),  ha='center', va='center', fontsize=9,
            fontweight='bold')
    ax.text(0.50, 0.48, str(only_ABC), ha='center', va='center', fontsize=11,
            fontweight='bold', color='#2C3E50')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=8)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── Load all result tables ────────────────────────────────────────────
    for f in [DIFF_CD, DIFF_UC, MICRO_CORR, CLIN_CORR]:
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} not found. Run Scripts 03, 05, 06 first.')

    diff_cd  = pd.read_csv(DIFF_CD)
    diff_uc  = pd.read_csv(DIFF_UC)
    micro    = pd.read_csv(MICRO_CORR)
    clinical = pd.read_csv(CLIN_CORR)

    print(f'Loaded:')
    print(f'  Diff CD vs nonIBD: {len(diff_cd):,} metabolites')
    print(f'  Diff UC vs nonIBD: {len(diff_uc):,} metabolites')
    print(f'  Microbiome correlations: {len(micro):,} significant pairs')
    print(f'  Clinical correlations:   {len(clinical):,} rows')

    # ── Define the three sets ─────────────────────────────────────────────
    # (A) Differentially abundant in CD or UC
    sig_cd  = set(diff_cd[diff_cd['significant']]['metabolite_id'])
    sig_uc  = set(diff_uc[diff_uc['significant']]['metabolite_id'])
    set_diff = sig_cd | sig_uc
    print(f'\nSet A — differential (CD|UC): {len(set_diff):,}')

    # (B) Microbiome-correlated (any species, FDR<0.05 already filtered)
    set_micro = set(micro['metabolite_id'])
    print(f'Set B — microbiome-correlated: {len(set_micro):,}')

    # (C) Clinically associated (any score, FDR<0.05)
    sig_clin  = clinical[clinical['significant']]
    set_clin  = set(sig_clin['metabolite_id'])
    print(f'Set C — clinically associated: {len(set_clin):,}')

    # Overlaps
    triple    = set_diff & set_micro & set_clin
    diff_micro = set_diff & set_micro
    diff_clin  = set_diff & set_clin
    micro_clin = set_micro & set_clin

    print(f'\nOverlaps:')
    print(f'  Diff ∩ Microbiome:           {len(diff_micro):,}')
    print(f'  Diff ∩ Clinical:             {len(diff_clin):,}')
    print(f'  Microbiome ∩ Clinical:       {len(micro_clin):,}')
    print(f'  TRIPLE (all three):          {len(triple):,}')

    # ── Build integration table for triple-hit metabolites ────────────────
    if not triple:
        print('\nNo triple-hit metabolites found.')
        print('\nScript 07 complete.')
        return

    # For each triple-hit metabolite, gather summary stats
    rows = []
    for met in triple:
        # Diff CD stats
        cd_row = diff_cd[diff_cd['metabolite_id'] == met]
        cd_effect = cd_row['effect_r'].values[0] if len(cd_row) else np.nan
        cd_q      = cd_row['qval'].values[0]     if len(cd_row) else np.nan

        # Diff UC stats
        uc_row = diff_uc[diff_uc['metabolite_id'] == met]
        uc_effect = uc_row['effect_r'].values[0] if len(uc_row) else np.nan
        uc_q      = uc_row['qval'].values[0]     if len(uc_row) else np.nan

        # Strongest microbiome correlation (by |rho|)
        m_sub = micro[micro['metabolite_id'] == met]
        if len(m_sub):
            best_m = m_sub.loc[m_sub['spearman_r'].abs().idxmax()]
            micro_r       = best_m['spearman_r']
            micro_species = best_m['species']
            micro_q       = best_m['qval']
        else:
            micro_r = micro_species = micro_q = np.nan

        # Strongest clinical correlation (by |rho|)
        c_sub = sig_clin[sig_clin['metabolite_id'] == met]
        if len(c_sub):
            best_c = c_sub.loc[c_sub['spearman_r'].abs().idxmax()]
            clin_r     = best_c['spearman_r']
            clin_score = best_c['clinical_score']
            clin_q     = best_c['qval']
        else:
            clin_r = clin_score = clin_q = np.nan

        # Combined priority score: mean of |effect sizes| across layers
        scores = [abs(v) for v in [cd_effect, uc_effect, micro_r, clin_r]
                  if not np.isnan(v)]
        priority = np.mean(scores) if scores else 0.0

        rows.append({
            'metabolite_id'   : met,
            'cd_effect_r'     : cd_effect,
            'cd_qval'         : cd_q,
            'uc_effect_r'     : uc_effect,
            'uc_qval'         : uc_q,
            'micro_r'         : micro_r,
            'micro_species'   : micro_species,
            'micro_qval'      : micro_q,
            'clin_r'          : clin_r,
            'clin_score'      : clin_score,
            'clin_qval'       : clin_q,
            'priority_score'  : priority,
        })

    integ_df = pd.DataFrame(rows).sort_values('priority_score', ascending=False)
    integ_path = os.path.join(RESULTS_DIR, 'multiomics_integration.csv')
    integ_df.to_csv(integ_path, index=False)
    print(f'\nSaved: {integ_path}  ({len(integ_df)} triple-hit metabolites)')

    print(f'\nTop 10 triple-hit metabolites (by priority score):')
    print(integ_df.head(10)[['metabolite_id', 'cd_effect_r', 'uc_effect_r',
                              'micro_r', 'clin_r', 'priority_score']].to_string(index=False))

    # ── Figure 1: Venn diagram ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    venn3_ax(
        ax,
        sets   = [set_diff, set_micro, set_clin],
        labels = [f'Differential\n({len(set_diff):,})',
                  f'Microbiome\ncorrelated\n({len(set_micro):,})',
                  f'Clinically\nassociated\n({len(set_clin):,})'],
        colors = ['#E74C3C', '#3498DB', '#2ECC71'],
        title  = f'Multi-omics Overlap\n({len(triple)} triple-hit metabolites)'
    )
    plt.tight_layout()
    venn_path = os.path.join(FIGURES_DIR, 'multiomics_venn.png')
    plt.savefig(venn_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {venn_path}')

    # ── Figure 2: Heatmap of top triple-hit metabolites ───────────────────
    top_n = min(40, len(integ_df))
    hm_df = integ_df.head(top_n).set_index('metabolite_id')

    # Build value matrix: CD effect | UC effect | microbiome r | clinical r
    hm_vals = hm_df[['cd_effect_r', 'uc_effect_r', 'micro_r', 'clin_r']].copy()
    hm_vals.columns = ['CD effect', 'UC effect', 'Microbiome ρ', 'Clinical ρ']
    hm_vals = hm_vals.fillna(0)

    fig_h = max(8, top_n * 0.3)
    fig, ax = plt.subplots(figsize=(6, fig_h))
    sns.heatmap(
        hm_vals, ax=ax,
        cmap='RdBu_r', center=0, vmin=-0.7, vmax=0.7,
        xticklabels=True, yticklabels=True,
        linewidths=0.3, linecolor='#eee',
        cbar_kws={'label': 'Effect size / Spearman ρ', 'shrink': 0.5}
    )
    ax.set_title(f'Top {top_n} Triple-Hit Metabolites\n'
                 f'(differential × microbiome × clinical)',
                 fontsize=10, fontweight='bold')
    ax.tick_params(axis='x', labelsize=9)
    ax.tick_params(axis='y', labelsize=7)
    plt.tight_layout()
    hm_path = os.path.join(FIGURES_DIR, 'multiomics_heatmap.png')
    plt.savefig(hm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {hm_path}')

    # ── Figure 3: Ranked bar chart — priority scores ───────────────────────
    top_bar = min(25, len(integ_df))
    bar_df  = integ_df.head(top_bar).iloc[::-1]   # reverse for horizontal bar

    # Colour bars by dominant differential comparison
    bar_colors = []
    for _, r in bar_df.iterrows():
        in_cd = r['metabolite_id'] in sig_cd
        in_uc = r['metabolite_id'] in sig_uc
        if in_cd and in_uc:
            bar_colors.append('#9B59B6')   # purple = both
        elif in_cd:
            bar_colors.append('#E74C3C')   # red = CD
        else:
            bar_colors.append('#3498DB')   # blue = UC

    fig, ax = plt.subplots(figsize=(7, max(5, top_bar * 0.35)))
    bars = ax.barh(bar_df['metabolite_id'], bar_df['priority_score'],
                   color=bar_colors, edgecolor='none', height=0.7)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=7)
    ax.set_xlabel('Priority score (mean |effect| across omics layers)', fontsize=9)
    ax.set_title(f'Top {top_bar} Triple-Hit Biomarker Candidates\n'
                 f'(FDR<{FDR_THRESH} in all 3 omics layers)',
                 fontsize=10, fontweight='bold')
    ax.tick_params(axis='y', labelsize=7)
    ax.tick_params(axis='x', labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)

    legend_handles = [
        mpatches.Patch(color='#E74C3C', label='CD-specific'),
        mpatches.Patch(color='#3498DB', label='UC-specific'),
        mpatches.Patch(color='#9B59B6', label='CD + UC'),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc='lower right')
    plt.tight_layout()
    ranked_path = os.path.join(FIGURES_DIR, 'multiomics_ranked.png')
    plt.savefig(ranked_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {ranked_path}')

    print('\nScript 07 complete.')


if __name__ == '__main__':
    main()
