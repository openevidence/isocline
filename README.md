# Isocline

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

https://github.com/user-attachments/assets/42aa9c49-63d6-4386-b755-67e4f73e2cb3

**Donor-replicated differential expression for single-cell and bulk RNA-seq with nothing to tune.**

Isocline treats each donor as the unit of biological replication while modeling how expression changes across cellular states. It controls false discoveries under donor heterogeneity, unequal sequencing depth, and compositional shifts without manual clustering or dataset-specific tuning.

![Isocline accuracy, false-positive control, scaling, and workflow](figures/isocline_overview.png)

## Install

```bash
pip install isocline
```

Requires Python 3.10 or later with NumPy, SciPy, pandas, patsy, and statsmodels (`anndata` is optional and needed only for `AnnData` inputs). Prebuilt C++ extensions run in parallel on Linux (with automatic AVX2 and AVX-512 dispatch), macOS (native C++ threads, no OpenMP setup needed), and Windows.

## Quick Start

### Single-cell RNA-seq (`AnnData`, backed `.h5ad`, or `.pbx`)

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("cohort.h5ad")
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + sex",
    contrast="condition[T.disease]",
)
print(res.table[["gene", "log2fc", "padj", "padj_disp"]].head())
```

Pass `strata_key="cell_type"` to use existing cell-type labels, `block="patient_id"` for paired or repeated-measures designs, `basis="X_pca"` for continuous gradients, `layer="raw"` to align `adata.raw.X`, `n_threads=` to bound CPU workers, or `temp_dir=` for custom spill paths (automatically falling back to zero-spill HDF5 streaming when temporary disk space is limited). Export tidy per-stratum tables with `res.to_long_df()` or attach HDF5-serializable results with `res.to_anndata(adata)`. Both `isocline.de` and `isocline.bulk` read `.pbx` files directly without extra packages.

```python
res = isocline.de(
    ["study_a.pbx", "study_b.pbx"],
    donor_key="donor",
    formula="~ condition",
    contrast="condition[T.case]",
)
```

### Bulk RNA-seq and cross-study meta-analysis

```python
# Bulk count matrix (samples x genes) with sample metadata DataFrame
bulk_res = isocline.bulk(counts, metadata, formula="~ condition + batch", contrast="condition[T.treated]")

# Signed directional meta-analysis across cohorts with partial or non-overlapping gene panels
meta_res = isocline.meta_de([res_study_1, res_study_2])
```

## Why Use Isocline

- **Calibrated when per-cell tests fail:** Models each donor as an independent replicate with empirical-Bayes variance calibration, staying near the nominal error rate across real donor shuffles, library-size shifts, and skewed covariates (zero false calls across seven of nine null suites in the figure above, including human gut donor shuffles, age-stratified mouse-muscle shuffles and 60 heavy-tailed small-sample runs; pancreas donor shuffles average 0.21 calls and human gut shuffles with missing stromal cells average 0.9 calls; one of 15 six-sample runs with a skewed covariate had a false call).
- **Strong ranking across single-cell and bulk data:** Reaches 0.567 mean top-500 agreement with pseudobulk `edgeR-QLF` across five real multi-donor single-cell cohorts (0.594 on the cell-state average), 0.947 AUPRC (0.0% FDP) on simulated multi-donor cells, and ranks slightly above `limma-voom` on average in bulk cohorts (0.587 vs 0.583 AUPRC, ahead in 18 of 24 draws; 0.680 vs 0.675, ahead in 81 of 148 draws).
- **Changes in one cell state or in all:** Every gene is asked two questions: do its cell states share a change, and does any state change beyond the noise its donors carry from state to state? The second question finds changes that opposite states would cancel in an average.
- **Mean and variance shifts in one pass:** Alongside standard differential expression (`padj`), single-cell contrasts with four or more donors report biological variance shifts (`padj_disp`) that catch bimodal or split-state genes whose average expression stays flat.
- **Handles real-world inputs cleanly:** Automatically recovers raw molecule counts from library-normalized or `log1p`-transformed matrices without mutating caller arrays, handles binary `0/1` matrices, and supports arbitrary design formulas, splines, multi-row contrasts, and nullable pandas columns.
- **Scales to million-cell atlases on CPU:** Uses every cell without subsampling. A real lupus cohort of 1.26 million blood cells from 261 donors takes 90 seconds and 21.0 GiB of memory once loaded, and a real human gut cohort 10.2 seconds (8 threads). Isocline fits 500,000 simulated cells (500 donors, 50 states) in 54.9 seconds (two-arm) or 165.2 seconds and 3.3 GiB (6 covariates), and 2 million (6 covariates) in 161.4 seconds (2.7 minutes) and 3.7 GiB. All on a cloud machine with 16 CPU threads. Processors without AVX-512 give the same results and take 4 to 19% longer on the real cohorts we timed.
- **Files larger than memory:** A file opened with `backed="r"` is read into memory once if at least three times the size of its matrix is free, and is streamed from disk otherwise. The lupus cohort takes 122 seconds and 16.1 GiB from its compressed file. 100,000 cells take 3.0 seconds and 1.5 GiB when read whole, or 6.8 seconds and 0.6 GiB when streamed.

## How It Works

Isocline first builds an arm-blind cellular state partition from expression alone, keeping the test contrast hidden so clustering cannot create false discoveries. Within each state and across the cell-state average, it fits a donor-replicated log-normal-Poisson model that separates sequencing shot noise from between-donor biological variance. It then calibrates each gene against its own finite-sample null using robust leverage-adjusted variance estimates, and combines per-state and global evidence without dataset-specific tuning.

## Reproduce

Run the self-contained negative-control, invariance, and simulated recovery suite in seconds with no external downloads, or reproduce the full open-dataset benchmarks into a local cache:

```bash
python3 benchmarks/reproduce.py --quick
python3 benchmarks/reproduce.py --all --data-dir ./data
```

## Scope and Notes

- **Single-replicate arms:** Because leverage-adjusted calibration protects against a single donor driving a contrast, comparing one treated donor against many controls is intentionally conservative; replicated designs (two or more donors per arm) keep full power.
- **Most genes should not change:** The common zero follows the unchanged majority. When a large share of all genes shifts in one direction, the zero can follow them, mostly with few samples: in simulations with 40% of genes up 2.7-fold, 3.5% of calls were false with six samples per group, but 11% with three. Check that the median `log2fc` is plausible.
- **Dispersion testing:** `pval_disp` and `padj_disp` are computed for single-cell single-degree-of-freedom contrasts with at least four donors and return `NaN` for bulk data or smaller cohorts.
- **Full history and detailed tradeoffs:** See [CHANGELOG.md](CHANGELOG.md) for every past release, historical benchmark tables, and detailed tradeoff notes.

## Citation and License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [CITATION.cff](CITATION.cff) for citation metadata.

```bibtex
@software{tarashansky2026isocline,
  author = {Tarashansky, Alexander and {OpenEvidence}},
  title = {Isocline: donor-replicated differential expression for single-cell and bulk RNA-seq},
  year = {2026},
  url = {https://github.com/openevidence/isocline},
  note = {Corresponding author: OpenEvidence}
}
```
