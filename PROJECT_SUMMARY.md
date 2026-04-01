# Project 6 — IBD Metabolomics: Multi-omics Integration Summary

**Date:** April 2026
**Dataset:** HMP2/IBDMDB fecal metabolomics (Broad Institute LC-MS)
**Cohort:** 546 samples — CD (n=265), UC (n=146), nonIBD (n=135)
**Study period:** Weeks 0–57 (longitudinal)

---

## Objective

Identify metabolite biomarkers of IBD by integrating untargeted fecal
metabolomics with gut microbiome species profiles and clinical disease
activity scores in the HMP2 longitudinal cohort.

---

## Methods Summary

| Step | Method | N |
|---|---|---|
| Data loading | ijson streaming parser (JSON BIOM) | 81,867 metabolites |
| QC filter | Prevalence ≥10% across samples | → 74,185 metabolites |
| Normalization | Centred log-ratio (CLR), pseudocount=1e-6 | — |
| Differential abundance | Wilcoxon rank-sum + rank-biserial r + BH FDR | 3 comparisons |
| Microbiome correlation | Spearman ρ vs arcsin√ MetaPhlAn species | 578 species × 300 metabolites |
| Clinical correlation | Spearman ρ vs HBI, SCCAI, fecalcal | 300 metabolites × 3 scores |
| Multi-omics integration | Set intersection + priority score | — |
| Longitudinal analysis | LOWESS smoothing, 4-week bins ± SE | weeks 0–57 |

---

## Results Summary

### Differential Abundance
- **CD vs nonIBD:** 34,522 significant (FDR<0.05); top hit `C8p_QI9180` (r=0.690)
- **UC vs nonIBD:** 40,312 significant; top hit `HILp_QI3060` (r=0.862)
- **CD vs UC:** 15,092 significant (negative r = higher in UC)
- LC-MS method breakdown: C18n, C8p, HILn, HILp all represented

### Microbiome–Metabolome Correlations (Script 05)
- **440 matched sample pairs** (MGX↔MBX via participant ID + week)
- **30,196 significant species–metabolite pairs** (FDR<0.05)
- Top species by pair count: *Ruminococcus bromii*, *Butyrivibrio crossotus*,
  *Monoglobus pectinilyticus*, *Lachnospiraceae bacterium_CAG_130*
- Predominantly **negative correlations** — metabolites rise as commensal
  bacteria decline (consistent with IBD dysbiosis)
- *Bifidobacterium adolescentis* shows strong negative correlation with
  C18n metabolites elevated in IBD

### Clinical Score Correlations (Script 06)
| Score | n samples | Significant metabolites |
|---|---|---|
| Fecal calprotectin | 349 | **298 / 300** (top ρ=0.682) |
| HBI (CD activity) | 242 | 99 / 300 (top ρ=0.268) |
| SCCAI (UC activity) | 148 | 96 / 300 (top ρ=0.488) |
| CRP | 0 | — (not available) |

Fecalcalprotectin is the dominant clinical driver — near-universal metabolite
association confirming intestinal inflammation as the primary metabolomics signal.

### Multi-omics Integration (Script 07)
- **298 triple-hit biomarker candidates** — significant in all three layers:
  differential abundance, microbiome correlation, and clinical association
- All 300 top differential metabolites passed ≥2 of 3 layers
- All triple-hit candidates are **CD+UC (purple)** — spanning both IBD subtypes

**Top 5 candidates by priority score:**

| Rank | Metabolite | CD r | UC r | Microbiome ρ | Clinical ρ | Score |
|---|---|---|---|---|---|---|
| 1 | C8p_QI10300 | 0.685 | 0.696 | −0.395 | 0.645 | 0.605 |
| 2 | C8p_QI7970 | 0.670 | 0.660 | −0.413 | 0.646 | 0.597 |
| 3 | C8p_QI8796 | 0.633 | 0.639 | −0.401 | 0.642 | 0.579 |
| 4 | C8p_QI9180 | 0.690 | 0.552 | −0.390 | 0.682 | 0.578 |
| 5 | C8p_QI7811 | 0.647 | 0.600 | −0.420 | 0.643 | 0.577 |

Note: C8p = reverse-phase C8 positive mode LC-MS; metabolites are unnamed
(require HMDB/KEGG annotation via `openpyxl` + C18n_Metabolites_ID.xlsx).

### Longitudinal Trajectories (Script 08)
- All 9 top metabolites show **consistently elevated abundance in CD and UC
  vs nonIBD** throughout the 57-week study period
- No clear convergence at later weeks — suggests sustained metabolomic
  dysregulation rather than acute response
- UC and CD trajectories largely parallel, consistent with shared
  inflammatory mechanism

---

## Limitations

1. **No chemical annotation** — metabolite IDs (e.g. `C8p_QI10300`) are
   instrument-level features; `openpyxl` was unavailable for HMDB/KEGG mapping
2. **Microbiome subset** — only 440/546 samples could be matched to MGX data
3. **CRP unavailable** — column present in metadata but all NaN for MBX rows
4. **Cross-sectional correlation** — microbiome–metabolome and clinical
   correlations are cross-sectional (same visit), not causal

---

## Outputs

| File | Description |
|---|---|
| `results/diff_abundance_*.csv` | Full differential abundance tables (74,185 × 3 comparisons) |
| `results/microbiome_metabolome_correlations.csv` | 30,196 significant species–metabolite pairs |
| `results/clinical_metabolome_correlations.csv` | Clinical score correlations (900 rows) |
| `results/multiomics_integration.csv` | 298 triple-hit candidates ranked by priority |
| `results/longitudinal_summary.csv` | Mean ± SE per (diagnosis, week_bin, metabolite) |
| `figures/summary_dashboard.png` | 9-panel publication-ready summary (20×16", 180 dpi) |
| `figures/volcano_plots.png` | Volcano plots for 3 comparisons |
| `figures/microbiome_metabolome_heatmap.png` | Top 25 species × 40 metabolite heatmap |
| `figures/clinical_metabolome_scatter.png` | Top hit scatter per clinical score |
| `figures/multiomics_venn.png` | Three-set Venn diagram |
| `figures/longitudinal_trajectories.png` | 3×3 LOWESS trajectory grid |
