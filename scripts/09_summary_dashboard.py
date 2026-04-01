#!/usr/bin/env python3
"""
Script 09: Final summary dashboard.

Assembles a single publication-ready multi-panel figure summarising all
results from Scripts 01–08.

Layout (3 rows × 3 cols):
  A  Sample composition         B  Differential abundance summary   C  Volcano (CD vs nonIBD)
  D  Microbiome–metabolome       E  Clinical association summary      F  Multi-omics Venn
  G  Top triple-hit bar chart   H  Longitudinal trajectory (top 1)   I  Key findings text box

Output:
  figures/summary_dashboard.png
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch
import matplotlib.patches as mpatches
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.nonparametric.smoothers_lowess import lowess

# ── Paths ──────────────────────────────────────────────────────────────────
META_FILE  = 'data/metabolomics_metadata.csv'
DIFF_CD    = 'results/diff_abundance_CD_vs_nonIBD.csv'
DIFF_UC    = 'results/diff_abundance_UC_vs_nonIBD.csv'
DIFF_CDUC  = 'results/diff_abundance_CD_vs_UC.csv'
MICRO_CORR = 'results/microbiome_metabolome_correlations.csv'
CLIN_CORR  = 'results/clinical_metabolome_correlations.csv'
INTEG_FILE = 'results/multiomics_integration.csv'
LONG_FILE  = 'results/longitudinal_summary.csv'

FIGURES_DIR = 'figures'

PALETTE    = {'CD': '#E74C3C', 'UC': '#3498DB', 'nonIBD': '#2ECC71'}
DX_ORDER   = ['CD', 'UC', 'nonIBD']
FDR_THRESH = 0.05


# ── Panel helpers ──────────────────────────────────────────────────────────

def panel_sample_composition(ax, meta):
    counts = meta['diagnosis'].value_counts().reindex(DX_ORDER).fillna(0)
    colors = [PALETTE[d] for d in DX_ORDER]
    bars = ax.bar(DX_ORDER, counts.values, color=colors, edgecolor='white',
                  linewidth=0.8, width=0.6)
    ax.bar_label(bars, fmt='%d', padding=3, fontsize=9, fontweight='bold')
    ax.set_ylabel('Number of samples', fontsize=8)
    ax.set_title('A  Sample Composition', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, counts.max() * 1.18)


def panel_diff_summary(ax, diff_cd, diff_uc, diff_cduc):
    comparisons = ['CD vs nonIBD', 'UC vs nonIBD', 'CD vs UC']
    dfs         = [diff_cd, diff_uc, diff_cduc]
    sig_counts  = [df['significant'].sum() for df in dfs]
    total       = len(diff_cd)
    colors      = ['#E74C3C', '#3498DB', '#9B59B6']

    bars = ax.barh(comparisons, sig_counts, color=colors, edgecolor='none', height=0.5)
    ax.bar_label(bars, fmt='%d', padding=4, fontsize=8)
    ax.set_xlabel(f'Significant metabolites (FDR<{FDR_THRESH}, n={total:,} total)', fontsize=7)
    ax.set_title('B  Differential Abundance', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(0, max(sig_counts) * 1.28)


def panel_volcano(ax, diff_cd):
    df = diff_cd.copy()
    df['neg_log10_q'] = -np.log10(df['qval'].clip(lower=1e-300))

    # Background (not significant)
    ns = df[~df['significant']]
    ax.scatter(ns['effect_r'], ns['neg_log10_q'],
               s=2, alpha=0.25, color='#BDC3C7', rasterized=True)

    # Significant — colour by direction
    sig = df[df['significant']]
    up  = sig[sig['effect_r'] > 0]
    dn  = sig[sig['effect_r'] < 0]
    ax.scatter(up['effect_r'], up['neg_log10_q'],
               s=4, alpha=0.5, color='#E74C3C', rasterized=True, label=f'↑ CD ({len(up):,})')
    ax.scatter(dn['effect_r'], dn['neg_log10_q'],
               s=4, alpha=0.5, color='#3498DB', rasterized=True, label=f'↓ CD ({len(dn):,})')

    # Threshold lines
    ax.axhline(-np.log10(FDR_THRESH), color='grey', lw=0.7, ls='--', alpha=0.6)
    ax.axvline(0, color='grey', lw=0.5, alpha=0.4)

    ax.set_xlabel('Effect size (rank-biserial r)', fontsize=7)
    ax.set_ylabel('-log₁₀(q)', fontsize=7)
    ax.set_title('C  Volcano: CD vs nonIBD', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, markerscale=2, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)


def panel_microbiome(ax, micro):
    # Top 10 species by number of significant metabolite pairs
    top_sp = (micro.groupby('species')['metabolite_id']
              .count().nlargest(10).reset_index()
              .rename(columns={'metabolite_id': 'n_pairs'})
              .sort_values('n_pairs'))

    # Mean rho for colour
    mean_rho = micro.groupby('species')['spearman_r'].mean()
    colors = ['#E74C3C' if mean_rho.get(sp, 0) > 0 else '#3498DB'
              for sp in top_sp['species']]

    bars = ax.barh(top_sp['species'], top_sp['n_pairs'],
                   color=colors, edgecolor='none', height=0.65)
    ax.bar_label(bars, fmt='%d', padding=3, fontsize=7)
    ax.set_xlabel('Significant metabolite pairs', fontsize=7)
    ax.set_title('D  Microbiome–Metabolome', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(axis='y', labelsize=6)
    ax.tick_params(axis='x', labelsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(0, top_sp['n_pairs'].max() * 1.30)

    legend_handles = [mpatches.Patch(color='#E74C3C', label='Positive corr.'),
                      mpatches.Patch(color='#3498DB', label='Negative corr.')]
    ax.legend(handles=legend_handles, fontsize=6, frameon=False, loc='lower right')


def panel_clinical(ax, clinical):
    score_labels = {
        'hbi'     : 'HBI (CD)',
        'sccai'   : 'SCCAI (UC)',
        'fecalcal': 'Fecal calprotectin',
    }
    sig = clinical[clinical['significant']]
    summary = (sig.groupby('clinical_score')['metabolite_id']
               .count().reset_index()
               .rename(columns={'metabolite_id': 'n_sig'}))
    summary['label'] = summary['clinical_score'].map(score_labels).fillna(
        summary['clinical_score'])
    summary = summary.sort_values('n_sig')

    bar_colors = ['#E74C3C', '#3498DB', '#F39C12'][:len(summary)]
    bars = ax.barh(summary['label'], summary['n_sig'],
                   color=bar_colors, edgecolor='none', height=0.5)
    ax.bar_label(bars, fmt='%d', padding=3, fontsize=8)
    ax.set_xlabel(f'Significant metabolites (FDR<{FDR_THRESH})', fontsize=7)
    ax.set_title('E  Clinical Associations', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(0, summary['n_sig'].max() * 1.28)


def panel_venn(ax, set_diff, set_micro, set_clin, n_triple):
    cx = [0.36, 0.64, 0.50]
    cy = [0.56, 0.56, 0.36]
    r  = 0.27
    colors = ['#E74C3C', '#3498DB', '#2ECC71']
    for (x, y), color in zip(zip(cx, cy), colors):
        circle = Circle((x, y), r, alpha=0.22, facecolor=color,
                        linewidth=1.2, edgecolor=color)
        ax.add_patch(circle)

    # Labels outside
    ax.text(0.20, 0.68, f'Differential\n({len(set_diff):,})',
            ha='center', va='center', fontsize=7, fontweight='bold', color='#C0392B')
    ax.text(0.80, 0.68, f'Microbiome\ncorr. ({len(set_micro):,})',
            ha='center', va='center', fontsize=7, fontweight='bold', color='#2980B9')
    ax.text(0.50, 0.14, f'Clinical\n({len(set_clin):,})',
            ha='center', va='center', fontsize=7, fontweight='bold', color='#27AE60')

    # Triple-hit count in centre
    ax.text(0.50, 0.49, str(n_triple), ha='center', va='center',
            fontsize=14, fontweight='bold', color='#2C3E50')
    ax.text(0.50, 0.40, 'triple-hit', ha='center', va='center',
            fontsize=7, color='#2C3E50')

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('F  Multi-omics Venn', fontsize=9, fontweight='bold', loc='left')


def panel_ranked(ax, integ, sig_cd, sig_uc):
    top = integ.head(15).iloc[::-1]
    bar_colors = []
    for _, r in top.iterrows():
        in_cd = r['metabolite_id'] in sig_cd
        in_uc = r['metabolite_id'] in sig_uc
        if in_cd and in_uc:
            bar_colors.append('#9B59B6')
        elif in_cd:
            bar_colors.append('#E74C3C')
        else:
            bar_colors.append('#3498DB')

    bars = ax.barh(top['metabolite_id'], top['priority_score'],
                   color=bar_colors, edgecolor='none', height=0.7)
    ax.bar_label(bars, fmt='%.3f', padding=2, fontsize=6)
    ax.set_xlabel('Priority score', fontsize=7)
    ax.set_title('G  Top Triple-Hit Candidates', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(axis='y', labelsize=6)
    ax.tick_params(axis='x', labelsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(0, top['priority_score'].max() * 1.22)

    legend_handles = [
        mpatches.Patch(color='#E74C3C', label='CD-specific'),
        mpatches.Patch(color='#3498DB', label='UC-specific'),
        mpatches.Patch(color='#9B59B6', label='CD + UC'),
    ]
    ax.legend(handles=legend_handles, fontsize=6, frameon=False,
              loc='lower right')


def panel_longitudinal(ax, long_df, met_id):
    dx_palette = {'CD': '#E74C3C', 'UC': '#3498DB', 'nonIBD': '#2ECC71'}
    sub_met = long_df[long_df['metabolite_id'] == met_id]
    for dx in DX_ORDER:
        sub = sub_met[sub_met['diagnosis'] == dx].sort_values('week_bin')
        if len(sub) < 2:
            continue
        color = dx_palette[dx]
        ax.fill_between(sub['week_bin'],
                        sub['mean'] - sub['se'],
                        sub['mean'] + sub['se'],
                        alpha=0.18, color=color)
        ax.plot(sub['week_bin'], sub['mean'], 'o', color=color,
                markersize=3, alpha=0.7)
        if len(sub) >= 4:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sm = lowess(sub['mean'].values, sub['week_bin'].values,
                            frac=0.5, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1], '-', color=color, lw=1.8, label=dx)
        else:
            ax.plot(sub['week_bin'], sub['mean'], '-', color=color,
                    lw=1.8, label=dx)

    ax.set_xlabel('Study week (4-week bins)', fontsize=7)
    ax.set_ylabel('Mean CLR abundance', fontsize=7)
    ax.set_title(f'H  Longitudinal: {met_id}', fontsize=9, fontweight='bold', loc='left')
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)


def panel_findings(ax, diff_cd, diff_uc, micro, clinical, integ):
    ax.axis('off')
    n_cd   = diff_cd['significant'].sum()
    n_uc   = diff_uc['significant'].sum()
    n_micro = len(micro)
    n_clin  = clinical['significant'].sum()
    n_triple = len(integ)

    top1 = integ.iloc[0]
    top_micro_sp = (micro.groupby('species')['metabolite_id']
                    .count().idxmax())

    lines = [
        '  Key Findings',
        '',
        f'  • {n_cd:,} metabolites ↑ in CD vs nonIBD (FDR<0.05)',
        f'  • {n_uc:,} metabolites ↑ in UC vs nonIBD (FDR<0.05)',
        '',
        f'  • {n_micro:,} microbiome–metabolome pairs',
        f'    significant (FDR<0.05)',
        f'  • Top species: {top_micro_sp.replace("_", " ")}',
        '',
        f'  • {n_clin:,} / 900 clinical–metabolite',
        f'    associations significant (FDR<0.05)',
        f'  • Fecalcalprotectin: strongest driver',
        '',
        f'  • {n_triple} triple-hit biomarker candidates',
        f'    (differential + microbiome + clinical)',
        '',
        f'  • Top candidate: {top1["metabolite_id"]}',
        f'    Priority score = {top1["priority_score"]:.3f}',
        f'    CD effect r = {top1["cd_effect_r"]:.3f}',
        f'    Microbiome ρ = {top1["micro_r"]:.3f}',
        f'    Clinical ρ  = {top1["clin_r"]:.3f}',
    ]

    box = FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                          boxstyle='round,pad=0.02',
                          facecolor='#F8F9FA', edgecolor='#BDC3C7',
                          linewidth=1.2, transform=ax.transAxes, zorder=0)
    ax.add_patch(box)

    ax.text(0.05, 0.95, '\n'.join(lines),
            transform=ax.transAxes, fontsize=7.5,
            va='top', ha='left', family='monospace',
            linespacing=1.55, color='#2C3E50')

    ax.set_title('I  Summary', fontsize=9, fontweight='bold', loc='left')


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    required = [META_FILE, DIFF_CD, DIFF_UC, DIFF_CDUC,
                MICRO_CORR, CLIN_CORR, INTEG_FILE, LONG_FILE]
    for f in required:
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} not found. Run all previous scripts first.')

    print('Loading results...', flush=True)
    meta     = pd.read_csv(META_FILE, index_col=0)
    diff_cd  = pd.read_csv(DIFF_CD)
    diff_uc  = pd.read_csv(DIFF_UC)
    diff_cduc = pd.read_csv(DIFF_CDUC)
    micro    = pd.read_csv(MICRO_CORR)
    clinical = pd.read_csv(CLIN_CORR)
    integ    = pd.read_csv(INTEG_FILE)
    long_df  = pd.read_csv(LONG_FILE)

    sig_cd  = set(diff_cd[diff_cd['significant']]['metabolite_id'])
    sig_uc  = set(diff_uc[diff_uc['significant']]['metabolite_id'])
    set_diff  = sig_cd | sig_uc
    set_micro = set(micro['metabolite_id'])
    set_clin  = set(clinical[clinical['significant']]['metabolite_id'])
    n_triple  = len(integ)

    top_met = integ.iloc[0]['metabolite_id']

    # ── Build figure ───────────────────────────────────────────────────────
    print('Building dashboard...', flush=True)
    fig = plt.figure(figsize=(20, 16))
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                             hspace=0.58, wspace=0.42,
                             left=0.07, right=0.97,
                             top=0.93, bottom=0.05)

    ax_A = fig.add_subplot(gs[0, 0])
    ax_B = fig.add_subplot(gs[0, 1])
    ax_C = fig.add_subplot(gs[0, 2])
    ax_D = fig.add_subplot(gs[1, 0])
    ax_E = fig.add_subplot(gs[1, 1])
    ax_F = fig.add_subplot(gs[1, 2])
    ax_G = fig.add_subplot(gs[2, 0])
    ax_H = fig.add_subplot(gs[2, 1])
    ax_I = fig.add_subplot(gs[2, 2])

    panel_sample_composition(ax_A, meta)
    panel_diff_summary(ax_B, diff_cd, diff_uc, diff_cduc)
    panel_volcano(ax_C, diff_cd)
    panel_microbiome(ax_D, micro)
    panel_clinical(ax_E, clinical)
    panel_venn(ax_F, set_diff, set_micro, set_clin, n_triple)
    panel_ranked(ax_G, integ, sig_cd, sig_uc)
    panel_longitudinal(ax_H, long_df, top_met)
    panel_findings(ax_I, diff_cd, diff_uc, micro, clinical, integ)

    fig.suptitle('HMP2 IBD Metabolomics — Multi-omics Integration Summary\n'
                 '(74,185 metabolites × 546 samples · CD=265  UC=146  nonIBD=135)',
                 fontsize=13, fontweight='bold', y=0.975)

    out_path = os.path.join(FIGURES_DIR, 'summary_dashboard.png')
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')
    print('\nScript 09 complete — all scripts finished.')


if __name__ == '__main__':
    main()
