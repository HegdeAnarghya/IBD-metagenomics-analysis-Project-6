#!/usr/bin/env python3
"""
Script 04: Annotate differential metabolites and generate volcano plots.

- Loads C18n_Metabolites_ID.xlsx to map metabolite IDs → chemical names
- Annotates all 3 differential abundance result tables
- Generates volcano plots for CD vs nonIBD, UC vs nonIBD, CD vs UC
- Summarizes significant hits by LC-MS method class

Outputs:
  results/diff_abundance_CD_vs_nonIBD_annotated.csv
  results/diff_abundance_UC_vs_nonIBD_annotated.csv
  results/diff_abundance_CD_vs_UC_annotated.csv
  results/volcano_plots.png
  results/summary_by_method_class.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── Paths ──────────────────────────────────────────────────────────────────
ANNOT_FILE  = 'data/C18n_Metabolites_ID.xlsx'
RESULTS_DIR = 'results'
COMPARISONS = [
    ('CD_vs_nonIBD',  'CD',  'nonIBD'),
    ('UC_vs_nonIBD',  'UC',  'nonIBD'),
    ('CD_vs_UC',      'CD',  'UC'),
]
FDR_THRESH  = 0.05
EFFECT_THRESH = 0.3   # |rank-biserial r| threshold for labelling


def load_annotation(xlsx_path):
    """
    Load metabolite annotation table. Tries common column name patterns.
    Returns a dict: metabolite_id -> chemical_name
    """
    print(f"Loading annotation: {xlsx_path}", flush=True)
    try:
        ann = pd.read_excel(xlsx_path)
    except Exception as e:
        print(f"  WARNING: Could not read xlsx: {e}")
        return {}

    print(f"  Annotation columns: {list(ann.columns)}")
    print(f"  Rows: {len(ann)}")

    # Find ID column and name column heuristically
    id_col   = None
    name_col = None

    for c in ann.columns:
        cl = c.lower()
        if any(k in cl for k in ('query_id', 'feature', 'metabolite_id', 'id', 'qi')):
            id_col = c
        if any(k in cl for k in ('compound', 'name', 'metabolite_name', 'hmdb',
                                  'kegg', 'annotation', 'identity')):
            name_col = c

    # If not found, show first few rows and use positional guess
    if id_col is None or name_col is None:
        print(f"  Could not auto-detect columns. First 3 rows:")
        print(ann.head(3).to_string())
        # Best-effort: col 0 = ID, col 1 = name
        cols = list(ann.columns)
        id_col   = id_col   or cols[0]
        name_col = name_col or (cols[1] if len(cols) > 1 else cols[0])

    print(f"  Using ID col='{id_col}', name col='{name_col}'")

    ann_dict = dict(zip(ann[id_col].astype(str), ann[name_col].astype(str)))
    # Remove nan/None entries
    ann_dict = {k: v for k, v in ann_dict.items()
                if v not in ('nan', 'None', '', 'NaN')}
    print(f"  Usable annotations: {len(ann_dict):,}")
    return ann_dict


def method_class(met_id):
    """Extract LC-MS method class prefix from metabolite ID."""
    met_id = str(met_id)
    for prefix in ('HILp', 'HILn', 'C18n', 'C18p', 'C8p', 'C8n'):
        if met_id.startswith(prefix):
            return prefix
    return 'other'


def make_volcano(ax, df, title, grp_a, grp_b, ann_dict):
    """Draw a single volcano plot on axis ax."""
    x = df['effect_r']
    y = -np.log10(df['qval'].clip(lower=1e-40))

    sig   = df['significant']
    up    = sig & (df['clr_diff'] > 0)   # higher in grp_a
    down  = sig & (df['clr_diff'] < 0)   # lower in grp_a (higher in grp_b)
    ns    = ~sig

    ax.scatter(x[ns],   y[ns],   s=2,  alpha=0.3, color='#bbbbbb', rasterized=True)
    ax.scatter(x[up],   y[up],   s=3,  alpha=0.5, color='#e84545', rasterized=True)
    ax.scatter(x[down], y[down], s=3,  alpha=0.5, color='#3a86ff', rasterized=True)

    # Threshold lines
    fdr_line = -np.log10(FDR_THRESH)
    ax.axhline(fdr_line, color='black', lw=0.8, ls='--', alpha=0.5)
    ax.axvline(0, color='black', lw=0.6, alpha=0.4)

    # Label top hits that are annotated
    sig_df = df[sig & (df['effect_r'].abs() >= EFFECT_THRESH)].copy()
    sig_df['name'] = sig_df['metabolite_id'].astype(str).map(ann_dict)
    sig_df = sig_df[sig_df['name'].notna()].nsmallest(12, 'qval')

    for _, row in sig_df.iterrows():
        ax.annotate(
            row['name'], xy=(row['effect_r'], -np.log10(max(row['qval'], 1e-40))),
            fontsize=5.5, ha='center', va='bottom',
            arrowprops=dict(arrowstyle='-', lw=0.4, color='#444444'),
            xytext=(row['effect_r'], -np.log10(max(row['qval'], 1e-40)) + 0.8)
        )

    n_up   = up.sum()
    n_down = down.sum()
    ax.set_title(f"{title}\n↑{grp_a}: {n_up:,}  ↑{grp_b}: {n_down:,}", fontsize=9)
    ax.set_xlabel('Effect size (rank-biserial r)', fontsize=8)
    ax.set_ylabel('-log₁₀(q-value)', fontsize=8)
    ax.tick_params(labelsize=7)

    legend_els = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e84545',
               markersize=5, label=f'↑{grp_a} (FDR<{FDR_THRESH})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3a86ff',
               markersize=5, label=f'↑{grp_b} (FDR<{FDR_THRESH})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#bbbbbb',
               markersize=5, label='NS'),
    ]
    ax.legend(handles=legend_els, fontsize=6, loc='upper left')


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Load annotation ───────────────────────────────────────────────────
    ann_dict = {}
    if os.path.exists(ANNOT_FILE):
        ann_dict = load_annotation(ANNOT_FILE)
    else:
        print(f"WARNING: {ANNOT_FILE} not found — proceeding without annotations.")

    # ── Process each comparison ───────────────────────────────────────────
    all_results = {}
    for label, grp_a, grp_b in COMPARISONS:
        in_path = os.path.join(RESULTS_DIR, f'diff_abundance_{label}.csv')
        if not os.path.exists(in_path):
            sys.exit(f"ERROR: {in_path} not found. Run Script 03 first.")

        df = pd.read_csv(in_path)

        # Annotate
        df['chemical_name'] = df['metabolite_id'].astype(str).map(ann_dict)
        df['method_class']  = df['metabolite_id'].apply(method_class)

        out_path = os.path.join(RESULTS_DIR, f'diff_abundance_{label}_annotated.csv')
        df.to_csv(out_path, index=False)
        all_results[label] = (df, grp_a, grp_b)

        n_sig   = df['significant'].sum()
        n_named = df[df['significant'] & df['chemical_name'].notna()]['chemical_name'].nunique()
        print(f"\n{label}: {n_sig:,} significant, {n_named:,} with chemical name")

        # Top named significant hits
        named_sig = (df[df['significant'] & df['chemical_name'].notna()]
                     .nsmallest(10, 'qval')[['metabolite_id', 'chemical_name',
                                              'clr_diff', 'effect_r', 'qval']])
        if len(named_sig) > 0:
            print(f"  Top named hits:")
            print(named_sig.to_string(index=False))

    # ── Summary by method class ───────────────────────────────────────────
    print("\n=== Significant Metabolites by Method Class ===")
    summary_rows = []
    for label, (df, grp_a, grp_b) in all_results.items():
        sig = df[df['significant']]
        by_class = (sig.groupby('method_class')
                       .agg(n_sig=('metabolite_id', 'count'),
                            n_up=('clr_diff', lambda x: (x > 0).sum()),
                            n_down=('clr_diff', lambda x: (x < 0).sum()))
                       .reset_index())
        by_class['comparison'] = label
        summary_rows.append(by_class)
        print(f"\n{label}:")
        print(by_class.to_string(index=False))

    summary = pd.concat(summary_rows, ignore_index=True)
    summary_path = os.path.join(RESULTS_DIR, 'summary_by_method_class.csv')
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved: {summary_path}")

    # ── Volcano plots ─────────────────────────────────────────────────────
    print("\nGenerating volcano plots...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('HMP2 Metabolomics — Differential Abundance (CLR + Wilcoxon)',
                 fontsize=11, fontweight='bold')

    for ax, (label, grp_a, grp_b) in zip(axes, COMPARISONS):
        df, ga, gb = all_results[label]
        make_volcano(ax, df, label.replace('_', ' '), ga, gb, ann_dict)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'volcano_plots.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot_path}")

    print("\nScript 04 complete.")


if __name__ == '__main__':
    main()
