# IBD Metabolomics — Multi-omics Integration (Project 6)

End-to-end analysis of the HMP2/IBDMDB fecal metabolomics dataset, integrating
untargeted LC-MS metabolomics with gut microbiome profiles and clinical disease
activity scores to identify IBD biomarker candidates.

---

## Dataset

| Source | File | Description |
|---|---|---|
| [IBDMDB](https://ibdmdb.org) | `HMP2_metabolomics.biom` | 81,867 metabolites × 546 samples (JSON BIOM) |
| [IBDMDB](https://ibdmdb.org) | `hmp2_metadata.csv` | Full HMP2 participant metadata |
| Project 5 | `hmp2_metaphlan_merged.tsv` | MetaPhlAn3 species profiles (1,638 samples) |
| [IBDMDB](https://ibdmdb.org) | `C18n_Metabolites_ID.xlsx` | Metabolite chemical annotations |

- **546 samples**: CD=265, UC=146, nonIBD=135
- **4 LC-MS methods**: C18n, C8p, HILn, HILp
- **Study duration**: weeks 0–57 (longitudinal)

See [data_download.md](data_download.md) for download instructions.

---

## Pipeline

| Script | Purpose | Key Output |
|---|---|---|
| `01_load_convert_metabolomics.py` | Stream-parse 515 MB JSON BIOM → sparse NPZ | `data/metabolomics_sparse.npz` |
| `02_qc_filter_metabolomics.py` | Prevalence filter (≥10%), metadata matching | `data/metabolomics_filtered.npz` (74,185 metabolites) |
| `03_differential_abundance.py` | CLR + Wilcoxon rank-sum + BH FDR (3 comparisons) | `results/diff_abundance_*.csv` |
| `04_annotate_volcano.py` | Chemical annotation + volcano plots | `figures/volcano_plots.png` |
| `05_microbiome_metabolome_correlation.py` | Spearman correlation vs MetaPhlAn species | `results/microbiome_metabolome_correlations.csv` |
| `06_clinical_metabolome_correlation.py` | Correlation vs HBI / SCCAI / fecalcal | `results/clinical_metabolome_correlations.csv` |
| `07_multiomics_integration.py` | Triple-hit biomarker identification | `results/multiomics_integration.csv` |
| `08_longitudinal_trajectories.py` | LOWESS trajectory plots over study weeks | `figures/longitudinal_trajectories.png` |
| `09_summary_dashboard.py` | 9-panel publication-ready dashboard | `figures/summary_dashboard.png` |

---

## Quickstart

```bash
# 1. Create and activate environment
conda env create -f environment.yml
conda activate metagenomics

# 2. Download data (see data_download.md)

# 3. Run pipeline (from project root)
cd /mnt/e/IBD-metagenomics-analysis-Project-6

python scripts/01_load_convert_metabolomics.py
python scripts/02_qc_filter_metabolomics.py
python scripts/03_differential_abundance.py
python scripts/04_annotate_volcano.py
python scripts/05_microbiome_metabolome_correlation.py
python scripts/06_clinical_metabolome_correlation.py
python scripts/07_multiomics_integration.py
python scripts/08_longitudinal_trajectories.py
python scripts/09_summary_dashboard.py
```

> **Note:** Script 01 only needs to run once — it converts the 515 MB JSON BIOM
> to an efficient sparse NPZ. All subsequent scripts load from NPZ.

---

## Key Results

| Analysis | Finding |
|---|---|
| Differential abundance (CD vs nonIBD) | 34,522 / 74,185 metabolites significant (FDR<0.05) |
| Differential abundance (UC vs nonIBD) | 40,312 / 74,185 significant |
| Differential abundance (CD vs UC) | 15,092 / 74,185 significant |
| Microbiome–metabolome correlation | 30,196 significant species–metabolite pairs |
| Clinical correlation (fecalcal) | 298/300 top metabolites significant (ρ_top=0.682) |
| Clinical correlation (HBI/SCCAI) | 99 / 96 significant respectively |
| Triple-hit biomarker candidates | **298 metabolites** (differential + microbiome + clinical) |
| Top candidate | `C8p_QI10300` (priority score 0.605) |

**Top microbiome species:** *Ruminococcus bromii* (300 metabolite pairs) — negative
correlations suggest metabolites rise as commensal abundance drops (dysbiosis signature).

**Strongest clinical driver:** Fecal calprotectin (298/300 top metabolites significant),
confirming intestinal inflammation as the primary metabolomics signal.

---

## Repository Structure

```
IBD-metagenomics-analysis-Project-6/
├── data/
│   ├── HMP2_metabolomics.biom         # raw source (not tracked — see .gitignore)
│   ├── metabolomics_filtered.npz      # not tracked (>100 MB)
│   ├── metabolite_ids_filtered.txt
│   ├── sample_ids.txt
│   └── metabolomics_metadata.csv
├── scripts/
│   ├── 01_load_convert_metabolomics.py
│   ├── 02_qc_filter_metabolomics.py
│   ├── 03_differential_abundance.py
│   ├── 04_annotate_volcano.py
│   ├── 05_microbiome_metabolome_correlation.py
│   ├── 06_clinical_metabolome_correlation.py
│   ├── 07_multiomics_integration.py
│   ├── 08_longitudinal_trajectories.py
│   └── 09_summary_dashboard.py
├── results/
│   ├── diff_abundance_CD_vs_nonIBD.csv
│   ├── diff_abundance_UC_vs_nonIBD.csv
│   ├── diff_abundance_CD_vs_UC.csv
│   ├── microbiome_metabolome_correlations.csv
│   ├── clinical_metabolome_correlations.csv
│   ├── multiomics_integration.csv
│   └── longitudinal_summary.csv
├── figures/
│   ├── summary_dashboard.png
│   ├── volcano_plots.png
│   ├── microbiome_metabolome_heatmap.png
│   ├── clinical_metabolome_scatter.png
│   ├── clinical_metabolome_boxplot.png
│   ├── multiomics_venn.png
│   ├── multiomics_heatmap.png
│   ├── multiomics_ranked.png
│   ├── longitudinal_trajectories.png
│   └── longitudinal_heatmap.png
├── environment.yml
├── .gitignore
├── LICENSE
└── README.md
```

---

## Methods Notes

- **Normalization:** Centred log-ratio (CLR) with 1×10⁻⁶ pseudocount
- **Differential testing:** Wilcoxon rank-sum with rank-biserial correlation effect size
- **Multiple testing:** Benjamini–Hochberg FDR correction (α=0.05)
- **Microbiome transform:** arcsin√ for species relative abundances
- **Correlation:** Spearman ρ throughout (robust to outliers)
- **Sample linkage (MGX↔MBX):** Matched via `(Participant ID, week_num)` in HMP2 metadata

---

## Requirements

See `environment.yml`. Core dependencies: Python 3.9, NumPy, pandas, SciPy,
statsmodels, matplotlib, seaborn, ijson, openpyxl.
