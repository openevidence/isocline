# Changelog

## [1.6.2] — 2027-01-01

### Fixed
- **Two to four times faster on processors without AVX-512,** such as AMD EPYC before the fourth generation and most Intel laptops and desktops. The kernels work on eight numbers at a time, and compilers make poor code of that where registers hold four. Linux wheels now bring a second library for these processors, chosen when Isocline loads. Every result is the same to the last bit. Seconds on four physical cores (8 threads) of an AMD EPYC 9B14 with AVX-512 switched off:

| Cells in memory | 1.6.1 | 1.6.2 | 1.6.2 with AVX-512 |
|---|---:|---:|---:|
| Lupus blood, 1.26 million | 689 | 177 | 157 |
| Three copies of it, 3.8 million | 4,546 | 1,063 | 944 |
| Human lung, 585,000 | 778 | 231 | 208 |
| Two copies of it, 1.17 million | 3,518 | 1,016 | 854 |
| Mouse pancreas, 302,000 | 455 | 130 | 114 |
| Human gut, 47,000 | 43.5 | 19.8 | 18.6 |
| COVID-19 blood, 45,000 | 44.8 | 16.0 | 15.1 |
| Interferon-treated blood, 24,000 | 11.3 | 5.6 | 5.4 |

- **Results no longer depend on the processor.** Two sums in the search for cell states were added up in an order that followed the size of the registers, and a last bit can tip a cut that is close to even. In one of these eight cohorts (two copies of human lung), 1.6.1 found 56 states and 4,192 genes with AVX-512, and 55 states and 4,023 genes without. The order is now fixed to the one used with AVX-512, so results there do not change; elsewhere (macOS, Windows, processors without AVX-512) such cuts may.

### Changed
- With AVX-512, results are unchanged and speed is the same within 4%.
- Linux wheels shrink from 6.1 to 2.2 MB: they no longer carry symbols for debuggers.
- macOS and Windows wheels have no second library.

## [1.6.1] — 2027-01-01

Compared with 1.6.0 on identical Google Cloud machines (16 vCPUs), one workload per machine.

### Fixed
- **Analyses with given cell types could run without end.** To get a gene's p-value across cell types, 1.6.0 draws random directions until the error is small, with no limit. Where a gene changes in several cell types but not in all, it rarely looked in the right places. On 2.5 million cells of 522 donors with 22 cell types (two copies of a lupus cohort), 1.6.0 was stopped after 6,800 s; 1.6.1 takes 45 s. Draws now follow the gene's own evidence and the noise its cell types share, and end after 131,072 directions at the latest. 1.5.1 does not have this fault.

### Speed and memory
- **Matrices on disk are decoded once.** Before, log-normalized values, chosen columns and files without room for temporary pages were decoded again in each of about 160 passes. A matrix opened with `backed="r"` is now read into memory if at least three times its size is free. Otherwise it is streamed from temporary pages, made once for every kind of input. Lupus cohort, 1.26 million cells:

| File | 1.6.0 | 1.6.1 |
|---|---:|---:|
| Counts, compressed | 505 s, 9.9 GiB | 122 s, 16.1 GiB |
| log1p | 2,830 s, 9.3 GiB | 117 s, 15.7 GiB |

- **Reading whole takes more memory where there is room for it:**

| Simulated cells on disk | 1.6.0 | 1.6.1 |
|---|---:|---:|
| 50,000, stored by gene | 4.1 s, 0.4 GiB | 3.0 s, 0.8 GiB |
| 100,000 | 7.6 s, 0.6 GiB | 3.0 s, 1.5 GiB |
| 100,000 in 500 states | 60.2 s, 3.0 GiB | 42.1 s, 2.5 GiB |
| 350,000 | 7.9 s, 1.2 GiB | 7.3 s, 2.5 GiB |
| 1.1 million | 16.5 s, 2.9 GiB | 15.0 s, 6.9 GiB |

  In containers with little memory left (1.5, 4 and 9 GiB), 100,000, 350,000 and 1.1 million cells are streamed as before, in 0.6, 0.4 and 0.5 GiB. The compressed lupus file with 12 GiB left takes 506 s and 9.9 GiB (1.6.0: 518 s and 9.9 GiB).
- **Cell states cut from many axes:** covariances and rotations of cells now use the processor's cache. With 1,600 axes, a covariance of 65,536 cells takes 2 s instead of 65 s on 8 threads. Real atlases we tried have 54 to 229 axes and gain little.
- Data in memory otherwise take the same time within 3% (lupus cohort 91 to 93 s).

### Results
- p-values across cell states are new random estimates of the same quantity, so they move a little. Real cohorts change by at most a few genes: human gut 292 to 291, COVID-19 blood 863 to 862, mouse muscle 870 to 866, mouse gut 215 to 214. The largest change is 280 to 265 genes in a two-coefficient test over three mouse ages.
- Mean top-500 agreement with pseudobulk `edgeR-QLF` is 0.567 in both. Shuffled mouse ages give a mean of 18.6 to 19.6 calls when age is ignored. Of 674 splits of real donors without a difference, 19 have a call in both.

## [1.6.0] — 2026-12-31

Compared with 1.5.1 on identical Google Cloud machines (16 vCPUs), one workload per machine.

### Fixed
- **Thousands of false calls in a small, unbalanced cell state.** The search for the common zero (the level at which a gene counts as unchanged) could take a step downhill and run away where most genes have few molecules. In a human gut cohort split into two groups of two healthy donors and two patients each, where two of the eight donors have 170 of the 185 cells of one state, 1.5.1 called 2,756 genes; 1.6.0 calls none. The search now only climbs. 1.4.0 and 1.5.0 have the same fault.
- **One-way changes move the zero less.** In simulated bulk data (10,000 genes, all changed genes up 2.7-fold), at a false-discovery target of 5%:

| Genes up | Samples per group | False share, 1.5.1 | 1.6.0 | True genes found, 1.5.1 | 1.6.0 |
|---:|---:|---:|---:|---:|---:|
| 10% | 6 | 3.4% | 3.4% | 3,701 | 3,701 |
| 25% | 3 | 3.4% | 2.8% | 5,250 | 5,697 |
| 25% | 6 | 3.3% | 3.3% | 9,810 | 9,810 |
| 40% | 6 | 5.2% | 3.5% | 15,227 | 15,729 |
| 40% | 12 | 3.3% | 3.1% | 19,113 | 19,135 |

- **p-values over many cell states are accurate.** They were averages over 64 random directions, which was too few: with 24 states, 56% were more than 1.25-fold off, now 2% (6 million simulated draws per gene). Directions now follow each gene's own data, and more are added until the standard error is a tenth of the p-value.
- **0/1 data:** thousands of genes can tie at a median, and rounding decided which of them counted. p-values could move by up to 0.01 when only the last digit of the input changed.

### Changed
- **Two questions per gene across cell states:** do the states share a change, and does any state change beyond the noise that donors carry from state to state? Simulated multi-donor cells (muscat): recall 56% to 67% at 0% false discoveries, AUPRC 0.930 to 0.947. Changes of opposite sign in different states: recall 41% to 76%. Changes in the largest state alone: 22% to 44%.
- **Small designs:** moderated statistics are weighted by how many samples carry the contrast, instead of switching at four residual degrees of freedom.

### Speed and memory
- **Real blood atlas:** 1.26 million cells of 261 donors (lupus) take 847 to 100 s at 21.0 GiB of memory (1.5.1: 21.0 GiB), loading not counted. The axes that cell states are cut from now come from one solver that keeps all it has learned instead of restarting. All cells are used.
- **0/1 data:** 500,000 cells take 1,610 to 194 s, and 8.8 to 4.2 GiB.
- **NumPy's own threads no longer compete with ours:** a human gut cohort with 16 threads takes 31.9 to 14.2 s. With 8 threads on the same machine it takes 10.1 to 9.8 s.
- Other in-memory workloads are 1 to 9% faster. Three disk-backed ones are slower: 100,000 cells in 500 states 56.1 to 60.2 s, 100,000 cells in 4 states 6.5 to 6.9 s, and 1.1 million cells 15.3 to 16.0 s. Peak memory rises by 1 to 4% in several workloads, at most from 876 to 914 MiB.

### Trade-offs
- **Most real cohorts give fewer genes:** human gut 388 to 292, COVID-19 blood 885 to 863, aging mouse muscle 974 to 870, mouse gut 255 to 215, interferon-treated blood 3,883 to 3,848. With given cell-type labels, human gut gives more (1,110 to 1,664) and mouse muscle fewer (920 to 790).
- **Fewer of them replicate in unseen donors,** counting genes found in one half of the donors that also change in the other half, beyond chance: 23 to 19 in human gut, 53 to 48 in COVID-19 blood, 32 to 22 in mouse muscle and 1,660 to 1,644 in interferon-treated blood.
- **The same small change in every state is found less often:** recall 3.0% to 2.0% in simulations. Recall of a 4-fold change in a 1% niche goes from 95.6% to 94.4%.
- **Agreement with pseudobulk `edgeR-QLF` on the top 500 genes** is about the same on average (0.568 to 0.567) but falls in COVID-19 blood (0.395 to 0.376); mouse muscle (0.671 to 0.682) and interferon-treated blood (0.825 to 0.832) rise.
- **False calls in comparisons without change:** shuffled donors give a mean of 3.5 to 0.0 calls in human gut and 64.0 to 18.6 in mouse muscle when age is ignored. Of 674 splits of real donors into groups with the same mix of conditions, 18 had at least one call in 1.5.1 and 19 in 1.6.0; the largest had 2,756 and 69 calls.

## [1.5.1] — 2026-12-31

Compared with 1.5.0 on identical Google Cloud machines (16 vCPUs), one workload per machine.

### Fixed
- **Many genes changing in the same direction no longer move the common zero as they did in 1.5.0.** 1.5.0 added a rule that gave all genes a similar say in where "no change" lies. It mistook unequal precision between genes for real scatter, and then let a large one-way shift pull the zero along. The rule is removed, and the zero is found as in 1.4.0. In simulated bulk data (10,000 genes, median count 25, all changed genes up 2.7-fold, six datasets per row), at a false-discovery target of 5%:

| Genes up | Samples per group | False share, 1.4.0 | 1.5.0 | 1.5.1 |
|---:|---:|---:|---:|---:|
| 10% | 6 | 3.4% | 3.7% | 3.4% |
| 25% | 3 | 3.4% | 7.0% | 3.4% |
| 25% | 6 | 3.3% | 7.7% | 3.3% |
| 40% | 6 | 5.2% | 31.8% | 5.2% |
| 40% | 12 | 3.3% | 7.1% | 3.3% |

  The 1.5.0 release notes said that 1.4.0 had the same limit. That was wrong: 1.5.0 was much worse.

### What this gives back
- Gains that 1.5.0 reported from the removed rule return to about their 1.4.0 values: Schurch yeast AUROC 0.935 to 0.924 (1.4.0: 0.924), paired Airway discoveries 4,227 to 4,147 (1.4.0: 4,148), draws ranked above `limma-voom` 107 to 81 of 148 (1.4.0: 81), and mean top-500 agreement with `edgeR-QLF` 0.5718 to 0.5677 (1.4.0: 0.5677).
- Schurch recall is 0.781, slightly below 1.4.0 (0.785), at a false-discovery proportion of 2.8% (1.4.0: 2.9%). Mouse-muscle discoveries are 974 (1.4.0: 1,018).

### Kept from 1.5.0
- The uncertainty of the zero in single-contrast p-values: on SEQC genes with TaqMan truth, AUROC is 0.941 with a false-discovery proportion of 5.2% (1.5.0: 0.948 and 4.8%; 1.4.0: 0.919 and 10.3%).
- `lfc_threshold` that starts where the plain test is, replication across three or more studies in `meta_de`, and the speed and memory of 1.5.0 (500,000 cells and six covariates in 156.3 s, 1.5.0: 156.9 s).

## [1.5.0] — 2026-12-30

Compared with 1.4.0 on identical Google Cloud c3d-highmem-16 machines (16 vCPUs), one workload per machine. Absolute times are longer than those listed under 1.4.0, which were taken on a larger machine; only the paired numbers here are comparable.

### Accuracy
- **The common zero follows most genes:** where "no change" lies is now asked of all genes alike once their errors are smaller than what unchanged genes differ by, so a few genes with most of the molecules no longer set it. Schurch yeast AUROC rises from 0.924 to 0.935 (recall 0.785 to 0.796, false-discovery proportion 2.9% to 2.3%), and paired Airway discoveries from 4,148 to 4,227.
- **The uncertainty of that zero enters the p-value of every single contrast:** genes that move together leave the zero itself uncertain, and this variance is now estimated from the residuals of quiet genes. On the 613 SEQC genes with TaqMan truth, AUROC rises from 0.919 to 0.948 and the false-discovery proportion falls from 10.3% to 4.8%.
- **`lfc_threshold` starts where the plain test is:** the uncertainty of the zero and the moderated test now hold at every threshold. In 1.4.0 any threshold above zero, however small, switched moderation off.
- **Bulk ranking:** mean AUPRC goes from 0.6802 to 0.6808 over 148 draws (`limma-voom` 0.6752), and Isocline ranks above `limma-voom` in 107 draws, up from 81. Almost all of that gain is one experiment: the Schurch yeast draws go from 4 to 30 of 36, while the other five studies together stay at 77 of 112.
- **Single cells:** mean top-500 agreement with pseudobulk `edgeR-QLF` over five cohorts goes from 0.5677 to 0.5718 (0.5930 to 0.5966 on the cell-state average).
- **`meta_de` replication:** `pval_two_studies` now combines all studies but the strongest (Fisher's method, Benjamini and Heller 2008) instead of using the second-smallest p-value alone. With two studies the result is unchanged; with three or more, signals shared by several studies are found more often, and a single strong study or a pair with opposite signs still does not pass.

### Speed and memory
- **Two cell states are fitted at once** when counts are in memory, each with its own share of the threads you ask for, and the inner loops are faster: 500,000 cells take 71.3 to 54.4 s with two arms (1.31x) and 182.4 to 156.3 s with six covariates (1.17x); two million cells take 175.0 to 153.5 s (1.14x).
- **Memory is given back earlier:** peak memory falls from 3,347 to 3,058 MiB when 100,000 cells in 500 states are read from disk, and from 3,389 to 3,336 MiB for 500,000 cells with six covariates.

### Trade-offs
- Medium in-memory cohorts use more memory, because two states are fitted at once: 1,814 to 2,010 MiB for 200,000 cells, 6,459 to 6,758 MiB for one million, and 3,756 to 4,021 MiB for 300,000 cells of 250 donors.
- Agreement with `edgeR-QLF` falls slightly in three of five single-cell cohorts (Kong 0.3713 to 0.3684, Wilk 0.3950 to 0.3939, Haber 0.5756 to 0.5718).
- With one yeast sample against six, true discoveries fall from 82.6 to 79.7 on average; rare-state recall at a 2.8-fold change goes from 0.6722 to 0.6667.
- In mouse-muscle donor shuffles that ignore age and sex, mean false calls rise from 66.4 to 73.6; shuffles within age and sex stay at zero.

## [1.4.0] — 2026-12-30

### Statistical & Modeling Improvements
- **Bell-convolved two-sided Smyth log-linear dispersion pooling (`law_smyth_poe_c`):** Combines per-gene dispersion likelihoods with a monotonic posterior-precision-excess PAV trend and smooth right-tail protection inside an 8-wide SIMD OpenMP/PersistentPool C++ kernel (`0.0` determinism across `1t/4t/16t`).
- **Bonferroni-tail moderated-$F$ continuation & $C^0$-continuous donor-share EB-safe `p_own` (`beyond` baseline subtraction):** Lifts 148-draw all-studies bulk AUPRC from `0.6775` to `0.6802` (`55 -> 81` of `148` draws above `limma-voom` `0.6752`) and AUCC@500 from `0.4530` to `0.4577`, lifts 24-draw pure bulk AUPRC from `0.5842` to `0.5870` (`13 -> 18` of `24` wins) and AUCC@500 from `0.4790` to `0.4829` (`17 -> 19` of `24` wins), lifts 5-cohort scRNA mean AUCC@500 from `0.5658` to `0.5677` (and cell-state-averaged `pval_global` from `0.5846` to `0.5930`), improves `Muscat` raw AUPRC from `0.9286` to `0.9300` while cutting empirical FDP from `0.56%` to `0.0%`, increases `Airway` paired discoveries from `4065` to `4148`, lifts `Squair-5` AUCC@500 from `0.2575` to `0.2624`, lowers `Schurch WT5` max false calls from `9` to `8`, and lowers deterministic 400-split healthy bulk FWER from `4.25%` (`17/400`) to `4.00%` (`16/400`).

### Performance, Memory & Platform Engineering
- **16th-order `M=8` Golub–Welsch compact donor quadrature with exact Lambert-W `polish_indiv`:** Speeds up `500k × 25k × 500d (p=2)` by `1.20×` (`61.4 -> 51.2 s` on 16 vCPU) while reducing peak RSS by `38.1 MiB` (`3474.2 -> 3436.1 MiB`).
- **`0`-ULP Rank-1 factored per-cell variance, L1-tiled `TILE_D=32` Newton, and explicit OpenMP `num_threads` enforcement:** Cuts peak RSS by `-145.8 MiB` on `300k_p10` (`1648.1 -> 1502.3 MiB`), `-80.2 MiB` on `500k_p8` (`3453.9 -> 3373.7 MiB`), and `-28.1 MiB` on `100k × 4-state` high-count disk streaming (`621.3 -> 593.2 MiB`), while enforcing strict `n_threads` compliance across OpenMP regions launched from worker pthreads.

## [1.3.0] - 2026-12-29

### Added
- **Signed directional meta-analysis & direct `IsoclineResult` combination (`isocline.meta_de`):** `isocline.meta_de([res1, res2])` and `isocline.meta_de({"a": res1, "b": res2})` now combine already-fitted `IsoclineResult` objects directly (in addition to `dict[str, AnnData]`), automatically match identical gene symbols when `links=None` (keeping explicit `links={}` private and explicit cross-species `links=` intact), and report signed Stouffer combined `stat`/`pval`/`padj`, inverse-variance fixed effects (`log2fc`, `se`), DerSimonian-Laird random effects (`log2fc_re`, `se_re`, `pval_re`, `padj_re`), Cochran's `Q`, `I2`, `tau2`, directional `concordant`, `n_studies`, and signed directional 2-study partial conjunction (`pval_two_studies`), preventing opposite-sign studies from passing replication.
- **Practitioner output columns & downstream ecosystem helpers (`IsoclineResult`):** Adds unclamped signed normal/chi-square `stat` directly from exact log-tail / evidence / Wald continuation (eliminating `+/-37.0658` tie saturation for `p < 1e-300` in preranked GSEA), DESeq2/limma-compatible abundance summaries (`baseMean`, `AveExpr`, `pct_expressed`, `n_donors_detected`), per-stratum `stratum_padj` and `stratum_se`, `.to_long_df()` for `decoupler`/`fgsea`/`muscat`, and HDF5-safe `.to_anndata(adata, key_added="isocline")` (`write_h5ad` round-trip verified).
- **Scoped thread control, Linux CPU-quota detection & persistent `std::thread` pool:** Adds optional `n_threads=` on `isocline.de()`, `isocline.bulk()`, and `isocline.meta_de()` with scoped restore; respects Linux `sched_getaffinity` and cgroup v1/v2 CPU quotas automatically; and replaces per-call `std::thread` creation on non-OpenMP builds (macOS / clang) with a lightweight C++17 persistent worker pool.
- **Zero-spill backed HDF5 fallback & input ergonomics:** Adds `temp_dir=` to `isocline.de()` with automatic zero-spill direct chunked HDF5 streaming when `$TMPDIR`/`temp_dir` is read-only or lacks `2x` disk headroom (`0` bytes spilled, exact parity); supports `layer="raw"` (`adata.raw.X` aligned to `var_names`) in `de()` and `layer=` in `meta_de()` with actionable hints on negative scaled matrices and transposed bulk `genes x samples` inputs; and parses Patsy design formulas via Python `ast` instead of raw regex so reference-level string literals never collide with unrelated `obs` columns.
- **RFC-1951 `.pbx` streaming & `read_pbx` alias:** Adds `read_pbx` alias in `isocline._pbx` alongside strict bounded RFC-1951 deflate decoding and a 50k-cell `.pbx` decode speed and parity regression guard (`SRR37077292.pbx` loads in `0.81 s`).

### Fixed
- **Zero caller `AnnData` mutation (`src/isocline/_scale.py`):** `_csr_counts()` no longer sets `indices.flags.writeable = False` on caller-owned `adata.X.indices`, keeping caller matrices writable (`sort_indices()` and `sum_duplicates()` succeed after `isocline.de()`).
- **Exact `law_locate` period-2 limit-cycle cure & non-Zeno bracket update:** Amplitude-aware step-cap halving in `law::locate` / `_FitsNumpy._locate` breaks `+2.5/-2.5` sign-flipping limit cycles without damping converging overshoots, and one-step secant bracket clamping in `law::corrected` cuts redundant `law_table_c` range retries by `2.09x` on 2M-cell cohorts (`Pancreas 28` mean false positives drop `0.214 -> 0.143`; `24-draw Bulk Bank` improves to `0.5842 AUPRC / 0.4790 AUCC@500` (`17/24` AUCC@500 and `13/24` AUPRC wins vs `limma-voom`)).

### Performance & Memory
- **Algorithmic Newton & `law_table_c` speedups (`M1b + M2 + M4 + R1` + `K1..K4` SIMD):** Reuses `law_look_c(every=1)` pilot locations in `law_table_c`, applies Eisenstat-Walker forcing in intermediate donor-offset steps (final step exact `tol=1e-6`), removes `eta` buffer writes and register spills in `Lanes::newton`, and vectorizes `law_final_cr2_c` exponentials (`1.77x-1.90x` faster on `law_final_cr2_c`, cutting 16-vCPU `500k x 25k x 500d (p=8)` by `-37.5 s` (`149.3 -> 111.8 s`) and `2.0M x 25k x 500d (p=8)` by `-19.6 s` (`125.2 -> 105.5 s`) at flat/lower peak RSS).

## [1.2.0] - 2026-12-29

### Added
- **Zero-dependency `.pbx` (PBX v1) ingestion** (`src/isocline/_pbx.py`, `isocline.de()`, `isocline.bulk()`): reads local `.pbx` files, `file://` URLs, `http(s)://` URLs (Range requests with cleaned temp-file fallback), multi-`.pbx` lists/tuples (direct CSR stacking or deterministic `gene/name` intersection in first-file order), and `pbx-manifest/v1` JSON/JSON.gz manifests with `cell_mask` support. Works with zero new mandatory dependencies (`isocline.bulk("x.pbx", ...)` requires no `anndata`), strips legacy trajectory metadata cleanly, preserves fractional EM counts and proteomics `NaN`s, enforces strict int32/CSR/bounded-deflate bounds, and achieves `0.0` bit-exact parity across `25.9M` real nonzeros.
- **Exact unit-weight Cauchy combination of state-level omnibus and standardized global-mean evidence (`_either`):** lifts 5-cohort multi-donor single-cell `AUCC@500` vs `edgeR-QLF` from `0.5079` to **`0.5663` (`+5.84 pp`)**, improving all 5 real cohorts (Kong IBD `0.2686 -> 0.3843`, Wilk COVID `0.3684 -> 0.4051`, TMS Muscle `0.6139 -> 0.6729`, Kang 2018 `0.7696 -> 0.7955`, Haber 2017 `0.5188 -> 0.5736`) with zero tuning knobs.
- **Fused C++ Frisch-Waugh-Lovell directional partial-leverage variance scaling:** measures Kish/Simpson effective cluster replication `(1 - 1/C_n) / (1 - sum_c s_{c,g}^2) >= 1.0` using positive within-cluster Fisher-information aggregation (exact `1.000000` on balanced independent and longitudinal block designs), slashing singleton boundary-donor cubic B-spline false positives from `104.0` to **`0.0`** (`5/5` seeds) at `100%` planted spline recall, cutting Pancreas unseen-21 worst FP `69 -> 0`, Pancreas 28 `0.71/8 -> 0.21/4`, and all heavy-tailed `t_3` 1v6 and `D=12` log-dose/outlier FWER stress tests to `0`.
- **Cross-platform macOS `std::thread` & Windows MSVC native parallelism:** native `std::thread` pool (`law_mt`) on `!defined(_OPENMP)` builds (Apple Clang) with `0.0` exact parity vs OpenMP, clean MSVC scalar compilation, `std::ldexp` shift-width safety for `q >= 32` matrix contrasts, and NumPy 2.6.0 `np.require(..., requirements=['C', 'A'])` compatibility.

### Performance & Memory
- **Streaming state-profile bounds (`_StatePlanes`) & zero-scratch per-donor scan (`law_per_donor_scan_c`):** on dedicated uncontended 16-vCPU hardware under identical default environments, `2.0M × 25k × 500d (K=50, p=8)` speeds up **`367.93 -> 218.13 s` (`1.69x`)** while dropping peak RSS **`4,592.7 -> 4,141.5 MiB` (`-451 MiB`)**; `500k × 25k × 500d (K=50, p=8)` speeds up **`376.25 -> 249.60 s` (`1.51x`)** at **`3,964.7 -> 3,714.5 MiB` (`-250 MiB`)**; `300k × 25k × 120d (K=35, p=10)` speeds up **`84.85 -> 70.76 s` (`1.20x`)**; and backed `hi500` drops peak RSS **`7.14x`** (`4,009.3 -> 561.4 MiB`, `2.08x` faster).

## [1.1.0] - 2026-12-28

### Added
- **Cross-study disjoint-panel meta-analysis (`isocline.meta_de`, `MetaResult`):** Combines studies with zero raw gene-name intersection (e.g., Ensembl, GENCODE, RefSeq) via explicit genomic locus maps (`links=`) without double-counting molecules (`12/12` replicated TPs and `0` FPs on balanced label-swap and cyclic 3-panel nulls).
- **Exact per-donor amplification & affine-exposure dispersion testing (`evidence.py`, `_core_cpp.cpp`):** Replaces cross-arm dispersion pooling in `copies_per_molecule()` with a zero-sort $O(\mathrm{nnz})$ leave-one-cell-out integrated PGF quadratic, smooth degree-2 variance weighting $1/(S^2 + n_d)$, and continuous sandwich Bayes-factor shrinkage (`inverse-burst disp AUROC 0.1440 -> 0.9996`, `Case C global 100% DD TPR 91.4% -> 100.0% and Probe 5 uniform-mean global 100% DD TPR 0.17% -> 100.0%`, `0` untouched dispersion FPs on `SUB_MEGA`, `40v280`, and `108`-gene shift guardrails), paired with free-slope/free-intercept affine exposure (`law_pairs_line_c`).
- **Bell-McCaffrey CR2 + Satterthwaite empirical-Bayes calibration (`law_cr2_c`, `law_pair_cr2_c`):** Deterministic OpenMP C++ cluster-robust sandwich variance and Satterthwaite effective degrees of freedom with Smyth empirical-Bayes moderation, cutting heteroscedastic-arm and skewed-covariate null FPs across 9 stress regimes from `42.1%` to `<= 0.1%` and longitudinal covariate pseudoreplication (`~ cond + rin, block='patient'`) from `46.0%` to `0.2%`.
- **Megascale pure-CPU & backed streaming acceleration:** Adds bit-exact sparse-pair spread (`_PairTable` + `law_pair_cr2_c`), `15.4x` donor-centered `strays()` (`law_destinations_c`), zero-spill tiled `XX+M` inverse-leverage Newton, compact `iso_csr_pgf_summary_indexed_c` / `iso_pages_pgf_integral_c`, `OrderedCells`, and headroom-gated backed streaming (`2.0M x 25k x 500d x K=50 x p=8`: `297.41 -> 177.96 s` [`1.67x`] and `-1.84 GiB` RAM; `300k x 25k x 120d x p=10`: `71.14 -> 50.82 s` [`1.40x`] & `-245 MiB` RAM; `300k x 250d`: `1.07x–1.09x` faster & `-200` to `-342 MiB` RAM; `1.1M x 20k` backed gzip CSR: `31.88 -> 11.94 s` [`2.67x`]).

### Fixed
- **Backed `strays()` live-strata tracking, Gaussian-copula multi-state omnibus calibration, bimodal/ZIP raw UMI dispersion, replicate-based block clustering, and upper-half chi-square subset-heteroscedasticity EB:** `_PrecomputedSquares` now tracks live `strata` updates after `strays()` (`0.0` parity); finite-`cr2_df` multi-state evidence is calibrated onto the exact Gaussian quantile scale (`(z_eq/z_raw)^2`, cutting `K=10` `16v4` omnibus null FP `456 -> 2` while preserving full mixed-`df` DE power); `copies_per_molecule` takes the exact per-donor `min(f_pgf, max(f_begin, 1.0))` bound (`bimodal 60% DD AUROC 0.9243 -> 0.9677`, `ZIP 60% DD AUROC 0.9611 -> 0.9947`, `w4b` `0` FP); longitudinal block clustering uses covariate-independent scale-invariant replicate clustering (`n_b > 1 + dims`, covering discrete & continuous longitudinal covariates); upper-half chi-square Smyth EB cuts `20%` subset-heteroscedastic null FP `57.6 -> 0.0`; `law_cr2_c` uses fixed 64-block reduction (`0.0` diff across `1t/4t/16t`); macOS `.dylib` & `sysctlbyname('hw.memsize')` fallbacks and Windows `tmp_path` test compatibility added; continuous log-log Student-t tail continuation past `ZMAX=37` (eliminating small-`df` p-value floors on extreme biomarkers), OpenMP `law_per_donor_begin_c` + Pass-2 hoisted `law_cr2_c`, strict `backend='numpy'` zero-C++ isolation across `find_states`/`strays`/`csr_*_cpp`, Windows CI guard on `iso_chunk_slice`, and dead `law_sum_c`/`_sum_tail` removed.
- **Majority-null zero-point identifiability (`_zero`, `law_zero_c`):** Replaces Venter's narrow $n^{2/3}$ window with Rousseeuw-Leroy 50%-mass shortest-half ($k = \lfloor n/2 \rfloor + 1$), majority-null mixing constraint $\pi_0 \ge 0.5$, and exact dual-start (`[0.0, shortest_half]`) log-likelihood selection (tight minority DE min AUROC `0.0207 -> 1.0000`, max FDP `91% -> 3.9%`; `asym_40pct` `3.73% -> 3.50%`, `asym_45pct` `5.57% -> 4.97%`).
- **Unpooled per-gene & per-stratum null calibration (`law_sum_own_c`):** Evaluates every single-node test and `stratum_pval` against each gene's own exact marginal null `p_own` and calibrates multi-state `pval` against each gene's own exact correlated multi-state null (high-expression null `p < 0.05`: `78.0% -> 5.0%`; `K=20` `stratum_pval` BH FDP: `55.2% -> 4.5%`; `5-cohort mean AUCC@500` rises `0.4467 -> 0.5079` [`+6.12 pp`]).
- **Expression-level variance borrowing in `standard_average`:** Preserves each gene's expression rate `level` when fitting `pval_global`, lifting 5-cohort `pval_global AUCC@500` across all 5 cohorts (`0.4845 -> 0.5845`, `+10.00 pp`).
- **Donor-centered `strays()` & information-weighted `law_apart_c`:** Eliminates global donor-factor leakage during state stray reassignment (cutting `Pancreas 28` worst FP `191 -> 8` and `Pancreas 4v4` `30.67/114 -> 0.0/0`) and weights design projection in `law_apart_c` by donor Fisher information so a single wild high-count donor cannot bias remaining donors.
- **Paired crossover interactions, Patsy tuple contrasts & constant-sum log detection:** Selects `within` blocks whenever the full design `[X0, X1]` varies within-block (`~ cond * sex, block='patient'` TPR `0.0% -> 97.6%`), evaluates pairwise 3-tuple contrasts via `patsy.build_design_matrices` across all coding schemes (`~ cond`, `~ 0 + cond`, `Treatment('B')`, `Sum`), and rejects constant-sum log matrices (`x @ x == 0`) in `_scale._normalised()`.

## [1.0.0] - 2026-12-26

### Added
- **Unified one-model convex log-normal-Poisson core (`evidence.py`, `_design.py`, `_scale.py`, `_core_cpp.cpp`):** Replaces the multi-stage heuristic pipeline (`9/11` legacy constant cliffs retired) with a single exact empirical-Bayes convex log-normal-Poisson marginal likelihood, exact likelihood-ratio distance in the sparse-arm zero-point finder initialized by Venter's shortest-interval mode (`test_v100_venter_asym45_mode_initializer`, cutting 45% one-sided DE asymmetry FDP from `50.2%` to `5.57%` with zero regression across 83/84 other benchmark metrics), and exact multi-group reference-level invariance (`0.000000` on both `auto` and `strata_key`).
- **8-lane SIMD C++/OpenMP acceleration (`_core_cpp.cpp`):** Multi-versioned AVX-512 / AVX2 / scalar 8-lane SIMD kernels plus adaptive posterior-support quadrature delivering `1.35x–7.42x` speedups over `v0.11.0` (`1.0M auto` `56.5s -> 20.5s` at `-280 MiB` RAM, `300k K=35 strata_key` `213.0s -> 62.7s` at `-309 MiB` RAM, `Airway paired` `5.61s -> 0.76s` [`7.42x`], backed `1.1M CSR` `35.0s -> 26.0s` [`1.35x`] at `-153 MiB` RAM; `mixed_6w` runs `3.74s -> 4.94s` at `-108 MB` lower RAM).
- **Variance-calibrated within-donor spread & amplification estimation (`copies_per_molecule`, `_pairs`):** LAD Fano-intercept per-donor copy-number amplification estimation, free-intercept donor-gene depth regression, and non-subtracted positive background-offset pair likelihood (`test_v100_planted_level_de_does_not_inflate_pval_disp`, `test_v100_w4b_asymmetric_pcr_and_spread_twins`, `test_v100_unequal_cell_counts_zero_disp_false_calls`), cutting asymmetric PCR spread false calls `1,182 / 1,066 -> 0 / 2` and achieving `0 / 24,940` untouched dispersion false calls on 1.0M-cell planted-DE cohorts and `0` on 120-donor unequal-cell nulls.
- **Hardening, C++ ABI/UB sanitization & migration ergonomics:** Eliminates AVX-512 `target_clones` ABI mismatches in `Pairs::along` (`LAW_MEMBER take_pt`) and `law_ratios` (split OpenMP host from leaf `LAW_SIMD law_ratios_vec`), switches SIMD `vexp`/`vlog` shifts to unsigned 64-bit vectors (`U`), fixes `law_apart_c` gene-index alignment when `C > 0 & wt == 0` (`test_v100_law_apart_zero_weight_nonzero_count_parity`), hardens `law_table_c` & `Pairs::along` loop bounds (`test_v100_law_table_endpoint_peak_bounds`), enforces `c_contiguous` C ABI arrays (`test_v100_binary_multistate_standard_average_cpp_numpy_parity`), adds identical-copy duplicated-arm null check (`test_v100_duplicated_arm_identical_copy_zero_fp`), adds thread-local `force_numpy_backend` isolation covering `bulk()`, `de(strata_key=)`, `de(basis='auto')`, and `cell_isoclines()` (`test_v100_backend_numpy_zero_cpp_calls`), preserves deprecated no-op `compute_stratum_shrink=None` on `isocline.de()` (`test_v100_compute_stratum_shrink_deprecated_noop`), compiles with `0` warnings under `clang++ -Wall -Wextra` and `g++ -Wall` and `0` unguarded OpenMP > 2.0 pragmas, and passes genuinely active `LD_PRELOAD=libasan.so:libubsan.so` (`assert _load_cpp_lib() is not None`) and `g++ -O0` suites.

### Removed
- Retired legacy multi-stage helpers (`src/isocline/_estimability.py`, `src/isocline/_tournament.py`) and obsolete internal-helper tests (`tests/test_binary_aggregation.py`, `tests/test_compressed_ownership.py`, `tests/test_kurtosis_leverage_one.py`, `tests/test_memory_contract.py`, `tests/test_mixed_tiles.py`).

## [0.11.0] - 2026-12-26

### Added
- **Multi-core C++/OpenMP in-memory acceleration engine (`_core_cpp.cpp`, `_backends.py`, `math_core.py`):** Added 13 portable OpenMP 2.0-compatible C++ kernels covering empirical-Bayes moderation (`smyth_phipson_eb`, `5.2x–12.2x` faster), Stage-B mode refinement and jackknife (`5.9x–13.3x` faster), residual kurtosis and effective gene count (`signal_free_kurtosis_and_geff`, `4.9x–6.2x` faster), companion dispersion testing (`2.3x–9.2x` faster), zero-copy `Da > 32` star gauge sums (`pairwise_shifts_star_c`), and hoisted row-major joint stratum CR2 inference (`1.73x–2.23x` faster), delivering `1.27x–1.96x` end-to-end in-memory speedups with numerical equivalence and `0` changed calls across all 11 tested real scRNA and bulk cohorts (`<= 1.71e-10` on Kang `strata_key` + `block`, `<= 3.48e-4` on ill-conditioned Pancreas 4-age `strata_key` where ref-level drift improved `0.000483 -> 0.000446`, `8/17` bit-exact digests on 1.1M backed CSR), while strictly honoring `backend="numpy"` across every helper.
- **Regression coverage (`tests/test_isocline.py`, `tests/test_compressed_ownership.py`):** Added `test_v0110_openmp_kernels_parity_and_multigroup`, `test_hdf5_owns_each_direct_read`, `test_v0110_backend_numpy_never_calls_new_cpp_kernels`, and `test_v0110_f_sf_and_logsf_positive_infinity` (`320/320` passing on Python 3.12 and Python 3.10, `0` Clang `-Wall -Wextra` warnings, `0` ASan/UBSan errors, strict MSVC OpenMP 2.0).

### Fixed
- **HDF5 library lock around direct chunk reads (`_windows.py`):** Acquires `h5py._objects.phil` (with `contextlib.nullcontext()` fallback) around `read_direct_chunk` in `_Inflate.plan`, preventing unsynchronized concurrent HDF5 library access under `h5py` 3.13 with zero runtime overhead.
- **Positive-infinity F tail handling (`_core_cpp.cpp`):** Returns `0.0` from `f_sf_vec_c` and `-inf` from `iso_f_logsf_scalar` when `F = +inf` with positive finite degrees of freedom, matching SciPy.

## [0.10.0] - 2026-12-25

### Added
- **Backed HDF5 sparse row-window streaming (`RowWindows`):** Streams backed `AnnData` gzip CSR and CSC matrices once through compact typed row pages (`uint16` columns for `G <= 65,536`, `uint8`/`uint16` UMI counts) with direct chunk-level deflate decompression, 1-pass banded CSC transpose, zero-copy empty-row views (`_RowWindowView`) that preserve exact arithmetic reduction order, 64-bit `uint64_t` Pass-2 moment accumulators, explicit `try/finally` `.close()` lifecycle cleanup, unallocated HDF5 chunk fallback, and up-front free-disk headroom checking (`17.1x` wall speedup and `6.7x` lower peak RAM on 1.1M x 20k gzip CSR; `193.7x` wall speedup on 50k x 10k gzip CSC; 100% bit-exact output parity).
- **Exact lazy branch-and-bound QDA tournament (`_tournament.py` / `isocline_stars`):** Certifies the exact bit-identical nearest-leaf winner for `K >= 3` within a bounded 256 MiB scratch budget, chunk-slicing integer CSR inputs without full-matrix copies.
- **3-pass 32-bit bucketed radix sort & `smyth_phipson_eb` unique-`df` lookup:** Cuts Ward sort scratch memory 3x (OpenMP 4.5 `taskloop` safely guarded with `_OPENMP >= 201511` for MSVC OpenMP 2.0 compatibility) and deduplicates homogeneous degrees of freedom before `chi2.ppf`/`f.ppf`.
- **Behavioral regression suite:** Added 10 new behavioral regression tests across `tests/test_isocline.py`, `tests/test_windows.py`, and `tests/test_hollow.py` (`316/316` passing on Python 3.12 and Python 3.10, ASan/UBSan, GCC `-O3 -march=native` FMA, and Clang `-Wall -Wextra`).

### Fixed
- **Reference-level-invariant effective-donor support (`s_arm_inv`):** Projects the contrast orthogonal to the nuisance subspace at the observation level and aggregates positive/negative leverage sides per block on `block=` random-intercept designs, eliminating 3+ group reference-level drift (`Pancreas` 4-age `auto` `0.3044 -> 0.0000`; `strata_key` `0.9546 -> 0.000612`, aligning discovery counts across all four reference levels from `8, 13, 21, 21` to `8`, with the residual `0.0006` confined to a single non-converged gene in the joint global fit; 3/4-group bulk `0.32 -> 0.0000`) while preserving full power on partially paired repeated-measures designs.
- **Cross-platform determinism & Windows accumulation safety:** Added `-ffp-contract=off` (`/fp:precise` on MSVC) to prevent FMA contraction drift on `-march=native` and ARM64 hosts, and enforced `dtype=np.float64` on `C.sum()` reductions (a pre-release development fix on Windows NumPy 1.x that never affected any released version).

## [0.9.1] - 2026-12-25

### Changed
- **Unweighted Simes across all supported states for `basis="auto"` (`api.py`):** Replaces Bonferroni `n_sup * min(p_k)` in `basis="auto"` (reporting `reference_measure_mode = "simes_supported_states"`) with unweighted Simes across all `K` supported states (valid under PRDS, untested strata held at `p = 1.0`), improving default-mode multi-state power (`Kong IBD 0.2402/191 -> 0.2407/208`, `Wilk COVID 0.3882/868 -> 0.3900/882`, `TMS aging muscle 378 -> 408` with `253/408 = 62.0%` exact single-BH per-cell-type PyDESeq2 support vs `236/378 = 62.4%`, `TMS 3-age 133 -> 137`, `Kang 3,258 -> 3,292`, `Haber 697 -> 712` [Control vs Salmonella, all 15,215 genes, `batch` as donor], `Muscat binary 0.8930/0.4967 -> 0.8941/0.5033 @ 0 FDP`, `Muscat raw AUPRC 0.9383 -> 0.9359` at identical `0.6167` TPR / `0` FDP, `Rare 1% niche 0.8667 / 0.6000` exact) while preserving `strata_key=`'s existing unweighted Simes combination of donor-clustered `pval_global` and per-type p-values.
- **Smooth small-`df` Stage-B VIF factor (`math_core.py`):** Replaces the `nu / max(nu - 2, 1)` variance pole (which tripled `var_vif` at `nu = 3`) with smooth `(nu + 2) / max(nu, 1)` (tracked openly as an input-sensitive empirical constant, bringing open constants to `11`), recovering `+469` paired `Airway` discoveries (`2,741 -> 3,210` for `block="cell"`, `2,845 -> 3,319` for `~ cell + dex`) and slight gains on labelled cohorts (`TMS strata_key 1,793 -> 1,795`, `Wilk strata_key 937 -> 939`, `Kang strata_key 3,681 -> 3,682`, `Kang block= strata_key 4,452 -> 4,459`, `Kong strata_key 270 == 270`, `Muscat strata_key 0.5633 @ 0 FDP`) while holding `High-ICC 30/30 = 0`, `WT5 = [0]*5`, `Schurch 0.7301 @ 0.0188 FDP`, `TMS frozen 5-perm = 3.00`, `Unseen 21 Pancreas = worst 37`, and `Blocked Pancreas seed-3 strata_key = 140 / 80` intact (on simulated 4-pair nulls with a strong shared factor, runs with a false call rise from `2` to `5` of `150`).
- **Cancellation-free Firth `delta_D`, Kahan block-QR & tighter Stage-B EM tolerances (`_core_cpp.cpp`, `_backends.py`, `math_core.py`):** Computes small-perturbation `Dstar_null - Dstar_full` via exact `expm1`/`log1p` and bit-continuous Mercator `logdet(I + F_null^{-1} dF)` (`m_frob2 < 1e-4`, `< 1.3e-16` continuity error), adds Kahan re-orthogonalization in `_orthonormalize_design`, and tightens `_run_sym_cmr_em` stopping tolerances 1,000-fold (`1e-8/1e-6 -> 1e-11/1e-9`; zero call changes across tested cohorts), cutting linear-nuisance-shift p-value drift near `p -> 1` by `2x` to `21x` across tested designs.
- **Serial worker expected-deviance lookup (`_core_cpp.cpp`, `_backends.py`, `math_core.py`):** Adds `expected_deviance_moments_serial_c` and pre-warms `NbMomentsTable` on the main thread before `_pql_tiles` spawns workers, preventing nested OpenMP thread teams inside Windows mixed-model workers.
- **Documentation sync:** Syncs v0.9.0 systems prose to exact release table figures, notes `50d x 60cov` rejection as 1 run per version, and reports unified single-BH per-cell-type PyDESeq2 support across v0.7.0 (`53.1%`), v0.8.1/v0.9.0 (`62.4%`), and v0.9.1 (`62.0%`).

## [0.9.0] - 2026-12-24

### Added & Accelerated (100% Bitwise-Exact Native Systems, Memory & Portability Release)
- **Zero statistical changes vs v0.8.1:** All accuracy and applicable null classes (deterministic, so seed invariance is N/A) match v0.8.1 identically on the same inputs, including multi-group (`q >= 2`) contrasts (10 open empirical constants unchanged).
- **Native C++ UMI count-recovery kernel (`umi_rows_c`):** Batched all-row UMI certificate and fused CSR inversion with read-only canonical index sharing (`1M x 20k` 30-nnz/cell `log1p` kernel drops `55.40 -> 0.97 s`, `57.2x`; `normalize_total` drops `57.48 -> 0.76 s`, `75.6x`; `-24 to -36 MB` lower peak RSS).
- **Streaming state-memory architecture:** Streams stratum influence sums and bounds joint and dispersion workspaces (`200 donors x 20 cell types x 10k genes` `strata_key=` peak RSS drops `3,009.7 -> 916.9 MB`, `3.28x` less RAM, and wall time `64.19 -> 59.01 s`).
- **Native multi-core mixed-model (`block=`) tile scheduler (`pql_*_c`):** Fused conditional mixed scores and memory-bounded (`<= 128 MiB` scratch cap) disjoint gene-tile scheduling (`15k`-gene `120 x 30` cohort drops `41.51 -> 8.60 s` `4.83x` on 6 workers under `OPENBLAS_NUM_THREADS=1` with `threadpoolctl`, and `49.47 -> 24.77 s` `2.00x` with `795.1 -> 534.6 MB` peak RSS on single-worker Linux runs; macOS and non-OpenMP wheels run serial without OpenMP), plus portable thread-safe `lgamma_r` (`#define _REENTRANT 1` on POSIX/macOS, `std::lgamma` on Windows).
- **Zero-copy million-cell binary streaming:** Projects binary `0/1` donor and depth-bin occupancy counts directly in input order (`1M x 20k` 30-nnz/cell binary peak RSS drops `796.7 -> 601.2 MB`, `-195.5 MB`, with a `1.05 -> 1.48 s` wall tradeoff).
- **Fast unblocked high-`p` stratum rejection (`_estimability.py`):** Early exit when strictly independent nuisance columns exhaust residual degrees of freedom (`50 donors x 60 covariates` without `block=` drops `32,844.2 -> 1.77 ms`, `18,514x` faster vs `v0.8.1`).

## [0.8.1] - 2026-12-24

### Fixed
- **Cross-BLAS exact nuisance-column pruning in `resolve_stratum_design` (`_estimability.py`):** Prune pure nuisance columns (`A[:, j] == 0`) that are exact rational linear combinations of earlier nuisance columns in original column order (such as a stratum-constant batch covariate equal to the intercept) before QR/SVD reparameterization, eliminating `~1.4e-8` OpenBLAS sign/basis drift on Python 3.10 (`cp310-manylinux`) and reducing `~ batch + arm` vs `~ arm` max p-value drift to `< 1e-13` (`2.54e-14` on Python 3.10, `3.47e-16` on Python 3.12).

## [0.8.0] - 2026-12-23

### Added
- **Stage-B weighted signed VIF & O(D*G) 1-step Newton LOO jackknife** in compositional mode refinement: replaces unsigned cross-gene correlation inflation with an exact signed variance-inflation factor paired with a leave-one-donor/block-out Tukey jackknife and maximum-likelihood multi-start symmetric-slab EM, lifting Squair-5 AUCC@500 (`0.2519 -> 0.2654`) and Spearman correlation (`0.4758 -> 0.4918`), Schurch 12v12 recall (`0.4396 -> 0.7301` at `0.0188` FDP), Muscat recall (`0.5900 -> 0.6167` at `0.0000` FDP), and TMS aging-muscle discoveries (`147 -> 378`) while keeping WT yeast nulls at `[0, 0, 0, 0, 0]`.
- **Exact BLAS-dgemv + KKT-gap SQUAREM acceleration** inside `asymmetric_ash_shrink`, speeding up Airway bulk DE `3.31x` (`28.53 s -> 8.61 s`), SEQC bulk DE `2.95x` (`17.99 s -> 6.10 s`), Schurch bulk DE `1.98x` (`7.82 s -> 3.95 s`), and `1M x 300` sparse raw `basis="auto"` faster than v0.7.0 (`18.07 s -> 16.18 s` at identical `3,587 MB` peak RSS) preserving `< 1e-5` posterior parity on balanced SEs (and up to `6.3e-3` posterior mean / `1.7e-3` `lfsr` difference under extreme SE spread).
- **All-row-validated scale-free UMI recovery** for `normalize_total(S) + log1p`, `log1p(raw_counts)`, and unlogged `normalize_total(S)` across in-memory AND `backed="r"` `.h5ad` inputs, cutting Kong 5x depth-shift false calls from `360` (`11,638` dispersion) to `0 / 0` on `log1p` and from `35` (`9,037` dispersion) to `0 / 0` on unlogged `normalize_total(1e4)`.
- **Arm-blind pooled PAVA binary 0/1 handling** across `basis="auto"`, `strata_key=`, `basis=None`, and `backed="r"` inputs with summed-stratum donor-level global summaries, cutting Kong 5x binary false calls from `1,318` to `18` (`pval_global`: `112 -> 65`; `strata_key=`: `1,805 -> 675`) while lifting Muscat binary recall (`0.4533 -> 0.4967` at `0.0000` FDP).
- **Universal non-raw companion dispersion guard**: returns `NaN` for `pval_disp` / `padj_disp` on binary `0/1` and any unrecovered non-integer continuous inputs (`TPM`, `log2(x+1)`, subsetted normalized matrices), eliminating all non-raw dispersion false positives.
- **Exact block-level random-intercept GLS degrees of freedom & global variance scaling**: cuts high-ICC (`r ~ 0.999`) repeated-measures false positives from `15/30` runs to `0/30` while keeping small-patient zero-ICC designs (`B = 6..12`) calibrated and eliminating chunk-boundary gene-order dependence above `1,024` genes.
- **Continuous bounded effective-donor variance scaling** (`max(1, 2/D_eff)^2`) with exact `C^0` continuity as a donor fades to zero (shift- and scale-invariant across arbitrary arm codings, counting independent patient blocks under `block=`), paired with an orthonormal-invariant unpenalized random-intercept PQL deviance cap (`min(dd_wald, D_re(null) - D_re(full))`, with a unit-z LRT SE floor (`max(se_wald, |lfc| / sqrt(max(F_lrt, 1)))`) applied to `se`, `lfsr`, and `log2fc_shrunk` (and `lfc_threshold` p-values) without modifying `Finv`, donor influences, or `pval_global`) and unclipped smooth expected-deviance denominator `_ed_re = 1 - (1 - th_b)^2 * (1 - e_d)` under `block=`, improving Pancreas 28 (2v6) from `4.75` (worst `78`) to `2.68` (worst `39`) and cutting `de(..., block=)` unbalanced sparse-state `padj` and `lfsr` false calls across both `~ g` and covariate designs while preserving contrast-coding invariance.
- **Child-leaf local eigen-subspace partitioning & consistent cell-weighted marginal shrinkage**: cuts 20-seed Stromal drop-out mean false calls (`53.45 -> 43.15`, `15/20` seeds zero) and guarantees zero sign contradictions between `log2fc` and `log2fc_shrunk`.
- Duplicate `donor_key` validation moved ahead of `.isna()` check in `de()`; fixed `KeyError: 0` on 3-row binary matrices.

## [0.7.0] - 2026-12-23

### Key Upgrades
- **Self-consistent post-EB kurtosis posterior (`math_core.py`):** Estimate the cross-gene empirical Bayes prior `(d0_vec, s2_prior)` with undeflated chi-square sample degrees of freedom `df_count`, then apply donor kurtosis deflation self-consistently to both `s2_post` and `df_total = df_eff + d0_vec` inside per-state fits (`fit_isocline_atom`). Eliminates the heavy-tail feedback bug that clamped `d0_global` to `100.0`, slashing unconstrained aging-muscle null tails `5.9x` (`7.940 -> 1.335`), cutting TMS pancreas 10x 2 vs 6 splits `2.3x` (`0/28` above 100 FPs), cutting `Smart-seq2` 5-split nulls `2.4x`, achieving `220/220` zero-FP runs across extreme `t_3`/`t_4`/`t_2.5`/`ZINB` heavy-tail nulls, and raising `PyDESeq2` precision on Haber (`+6.1 pp`) and Kong IBD (`+0.9 pp`).
- **Depth-invariant companion dispersion test at all scales (`pval_disp`, `padj_disp`):** Adds a linear estimating-equation test for within-stratum biological CV^2 differences (`R_norm = (A_d - psi_0 * B_d) / ((1 + psi_0) * B_bar)`), fused into native C++ Pass-2 (`K * D * G <= 16M`) with memory-bounded stratum tiling (`K * D * G > 16M`, `<= 256 MB` buffer — no cell-count or stratum-count disablement; exact parity across `uint16`/`int16`/`int32`/`float32`/`float64` CSR on both C++ and NumPy backends; note that on equal-CV2 12v12 simulations with strong 4x mean shifts, mean-variance coupling triggers ~2.5 false dispersion calls in 15/20 runs, 0–1/20 at 6v6), exact leave-one-independent-unit deletion-rank certification, within-block patient centering, and affine/`GL(q)` scale invariance. Combined with mean DE (`padj` or `padj_disp`), lifts equal-mean differential-bimodality recall on `muscat` `2.08x` (`21.7% -> 45.0%` per gene-by-cell-type, `20.7% -> 43.1%` per gene at `0` false calls in `191` gene calls), with `4/349` real null comparisons (`0/240` aging muscle, `0/40` muscle 5x depth, `0/17` blood and gut, `1/24` across two stromal thinning draws, `3/28` max 3 on unbalanced 2v6 pancreas; plus `1/6` on the explicit-basis 32,000-cell uniform disc).
- **Native OpenMP Bartlett QDA leaf refinement & zero-copy CSR sums (`_core_cpp.cpp`, `state_geometry.py`):** Single-pass orthogonal Bartlett EB-QDA leaf assignment (`pair1d_eb_qda_vote_c`) and weighted per-leaf CSR gene sums (`csr_weighted_leaf_sum_*_c`) fused into deterministic C++ OpenMP kernels with exact pure-Python CSR fallback and portable MSVC/GCC/Clang `ISOCLINE_RESTRICT` / `ISOCLINE_API` exports. Runs `1.32x` faster on the 2-run 1M-cell (`K=63`) benchmark and `1.28x`–`1.59x` faster on single paired 500k/1M atlas runs with companion dispersion active at flat peak memory, improves TMS pancreas state recovery (`ARI = 0.845`), and cuts diffuse-vs-tight overlapping cloud nulls `4.2x`.
- **Donor-clustered Wald global test for `strata_key=` (`fit_joint_stratum_global`):** Replaces unclustered `(K x D)` deviance ratios with exact `GL(q)`-invariant donor-clustered Wald statistics, controlling patient-level pseudoreplication (`0/9` Kong `strata_key=` permutations, `0/6` `padj` calls on 6 fresh gut shuffles with `25` `pval_global` calls in `1/6`, `3x` fewer Wilk `pval_global` false calls, `11/12`–`12/12` zero stromal `pval_global` calls across thinning draws).
- **Scale-equivariant self-stopping ASH (`asymmetric_ash_shrink`):** Normalizes `(beta, se)` internally by `scale = median(se)` (exact dyadic `lfsr` invariance and `< 1e-7` parity across arbitrary predictor units such as `0/1` days vs `0/86,400` s vs `0/31,536,000` yr) and raises the self-stopping SQUAREM safety cap from `250` to `2,000` cycles so heterogeneous-SE `df = 12` shifted nulls converge to `< 1e-7`.
- **Canonical explicit-`basis` splitting & pandas nullable dtypes:** Replaces all 4 legacy `Ashman's D >= 6.0` gates in `manifold.py` with donor-replicated LODO 2-GMM Schwarz BIC, achieves `0/30` false calls on high-ICC (`r ~ 0.999`) `~ group` repeated-measures nulls (while `~ group + covariate` remains open across ICC 0.78–0.999; explicit-`basis` 2-GMM BIC also subdivides heavy-tailed/non-Gaussian single clouds at zero null DE calls), preserves full paired-design power under `float64`/`Float64` `groupby('sample').mean()` and small-sample running-sum patient-covariate rounding noise (including derived `scale()`/`center()` transforms on uncentered metadata), coerces pandas nullable extension dtypes (`Int64`, `Float64`, `boolean`, `string`, `ArrowDtype`) before Patsy formula parsing, and adjusts the random-split heavy-tail regression test margin from `0.02` to `0.015`.
- **Open empirical constants & blocking thresholds:** `8` open constants and thresholds remain honestly documented for `v0.8.0` (3 smooth empirical constants in `math_core.py`, the `1.5` HC2 dispersion df floor, the `max_strata = 128` explicit-`basis` cap, and 3 within-block mode thresholds inherited from `#10`).

### Community Contributions & Within-Block Stratified Fixes (#10, @kvnloo)
- **Within-block stratified residual df & cohort block mode (`block=`):** Resolved cohort `block_mode` once across all active `(stratum, block)` observations (stratum-order invariant, requiring `B_info > p_blk` informative clusters before `fixed_schur`) and enforced it symmetrically in per-stratum fits so sparse or single-pair strata stay marginally untested while still pooling residual df and a within-block dispersion trend in `fit_joint_stratum_global` (`strata_key=` and explicit embedding `basis=`).
- **Removed `0.99` correlation cap in random-intercept influences (`block=`):** `_score_influence_matrix` now uses the fitted correlation directly up to `1 - 1e-10` without clipping at `0.99`.
- **Informative-cluster df & exact GLS residual df (`block=`):** Excluded unpaired clusters with zero within-block contrast from cluster-robust sandwich df, kurtosis, and Step 4 smooth-test df; computed exact GLS within-block residual df `(D - B) - tr(W H)` (`rho_fit`) on random-intercept re-estimation passes and exact Fuller-Battese whitened cluster `v_pe` across all `q >= 1`.
- **Per-gene finite masking in `cell_isoclines()`:** Masked non-finite entries per gene and tracked diffusion reachability (`reached`) with NumPy 2.0.0 `which.ravel()` compatibility so untested or disconnected strata stay `NaN` rather than averaging `0.0` into neighbors.

## [0.6.1] - 2026-12-23

### Fixed
- Replace GNU-only `__restrict__` qualifiers in `src/isocline/_core_cpp.cpp` with a portable `ISOCLINE_RESTRICT` macro (`__restrict` on MSVC, `__restrict__` on GCC/Clang) so Windows (`win_amd64`) wheels compile cleanly on MSVC C++17 (unblocking PyPI wheel publishing with zero mathematical or Linux/macOS binary change vs v0.6.0).
- Add Windows (`windows-latest`) and macOS (`macos-15`) C++ compile + test jobs to `.github/workflows/ci.yml` so cross-platform wheel builds are gated before tagging.

## [0.6.0] - 2026-12-22

Unified release directly over live `0.3.3` (`5e9b626f`) combining arm-blind cellular state geometry, exact unequal-depth Poisson noise modeling, runtime-dispatched AVX2/AVX-512 C++ kernels, exact multi-row contrast estimability, random-intercept identifiability guards, and translation-equivariant asymmetric effect-size shrinkage.

### Key Fixes & Improvements
- **Exact non-negative unequal-depth Poisson residual & EB Fano shrinkage:** Replaced constant-depth variance subtraction with exact per-cell library-share residual `sum_i (Y_ig - p_i C_kdg)^2` in both C++ Pass 2 and Python, cutting 5x depth Smart-seq2 false calls to 0.075 mean (37/40 zero, max 1; 0/40 `pval_global` failures) and 0/20 on balanced set B half splits (both `auto` and `strata_key`).
- **Capped-window donor-replicated valley union:** Combined capped-`h` leave-one-donor-out pooled valley evidence (using the asymptotic large-`h` Uniform variance bound `3 / (80 * h)`, conservative for small `h`) with an exact 2nd-order-statistic donor-pair Bonferroni tail (`P_0(Z_(2) >= t) <= C(D_span, 2) * exp(-t^2)`), keeping continuous nulls at 0/240 across D = 6 to 1,000, recovering held-out Tabula Muris Senis pancreas 10x cell types (K=6, ARI 0.825 vs median 0.713 / K=12..47 in live v0.3.3 and 0.820 in unreleased v0.5.0; median 2v6 null cut 9.0 to 0.5, failing splits 23/28 to 14/28, while worst split is 251 vs 59 in v0.3.3 and 315 in unreleased v0.5.0), and keeping opposed-sign wrong-direction errors near zero at D >= 24 donors and >= 2.25 SD separation (1/480 on 8 seeds; 7..10/1,200 on 20 fresh cohorts at 2.5 SD; note 2.0 SD still fails at 298/480 for D = 24 vs 0 in v0.3.3, and D = 12 yields 95..384/2,400 across 40 fresh cohorts).
- **Translation-equivariant shared-mode asymmetric ASH (`lfsr`):** Diagnosed with community contribution from `@birnayt` (openevidence/isocline#9), who identified the shifted-null collapse of `asymmetric_ash_shrink` and contributed log-space row-max stabilization. Isocline v0.6.0 pins the shared global null mode strictly from null-spike Student-t responsibilities (symmetrized Half-Sample Mode init) before 250-cycle projected SQUAREM with aligned Dirichlet M-step, eliminating shifted-null `lfsr` blowups (100% to 0.0% across 0.5 to 5.0 SE) and cutting aging-muscle per-stratum `lfsr < 0.05` calls from 13,318 of 13,319 tested genes (99.99%) to 30 while reducing peak Python memory 1.91x (36.3 to 19.0 MB).
- **Random-intercept identifiability guard & Welch-Satterthwaite df:** Resolved the v0.3.3 `block="patient"` 1-pair plus singletons blowup by setting `rho = 0` (`df = Da - p`) inside the random-intercept solver whenever `df_within_raw < 1` (distinct from omitting `block=`) and computing exact contrast-subspace Welch-Satterthwaite effective df for `df_within_raw >= 1`. Cuts 1-pair + 20-singles (SD 1.0) bulk null calls from 0.47 (v0.3.3) to 0.15, 1-pair + 2-singles (SD 0.4) from 26.25 to 0.00, and single-cell `strata_key` 1-pair + 6-singles from 8/30 to 1/30 while preserving high-ICC null calibration (30.8 to 0.2) and paired power (note: extreme patient SD 1.5 with 1 pair + 12 singles still calls FPs in 33/40 runs, mean 2.95 vs 11.7 in v0.3.3).
- **Exact multi-row contrast estimability & scale invariance:** Fixed `_exact_split_L` row normalization and `strata_key=` scale invariance so rescaled multi-row contrasts and covariate scalings from 1e-9 to 1e9 produce 0 p-value call flips; exact dyadic integer summation in `_weighted_median_perm_invariant` eliminates gene-order tie flips.
- **NaN- & blank-safe `cell_isoclines()`:** Masked unsupported/NaN source strata before Laplace-Beltrami diffusion and mapped filtered all-zero blank cells (`strata == -1`) to `NaN` in dense output (with explicit masked expansion documented for `compact=True`).
- **Speed, memory & atlas scaling:** Runtime AVX2/AVX-512 dispatch inside pairwise gauge estimation (0 bit differences vs scalar), fused CSR passes, and an O(Da * G) leave-one-donor-out star gauge above 32 donors speed up real scRNA-seq cohorts 1.61x to 15.97x over v0.3.3 (17.78x on simulated muscat; core evaluation pack 6.27x; standalone disk-backed Kong h5ad 5.36x at 1,428 vs 2,736 MB), speed up 1M-2M fixtures 4.96x to 10.61x over live v0.3.3 (2M struct 232.24 to 21.89 s at 10.25 to 9.55 GB; 1M/2M Fixture 1 106.96/200.78 to 21.56/35.32 s while recovering K=8 vs K=1 collapse in v0.3.3; 1M Fixture 2 RAM 6.55 to 6.35 GB vs live v0.3.3 and 20.4 to 6.35 GB vs unreleased v0.5.0).

### Tradeoffs & Disclosed Limitations
- **muscat p_type=0.20 DB recall:** Unsplit exact K=3 (ARI 1.0000) cuts FDP from 0.0146 to 0.0000 and raises AUPRC (0.9156 to 0.9405) and AUCC@200 (0.9984 to 1.0000), while lowering DB recall from 0.4364 to 0.1818 (legacy p_type=0 DB rises 0.4727 to 0.5636).
- **Pancreas 2v6 tail vs live v0.3.3:** Across 28 2v6 null splits of TMS pancreas 10x, median false calls drop 9.0 to 0.5 and failing splits drop 23/28 to 14/28, while mean (14.46 to 21.93) and worst split (59 to 251) rise above v0.3.3 (still below unreleased v0.5.0's 315).
- **Unconstrained aging-muscle splits & stromal tails:** Across 200 unconstrained aging-muscle donor splits, mean calls rise from 0.375 (max 9) to 7.94 (max 401), reflecting recovered aging biology plus occasional non-age-imbalanced splits. Across 12 seeds of Kong 5x depth x missing stromal cells, zero-FP seeds rise 0/12 to 6/12 and mean drops 317.7 to 312.6, with 1 large fresh-seed tail (3105 FPs; other non-zero fresh seeds are 1, 9, and 27).
- **Synthetic overlapping diffuse/tight clouds:** Diffuse-vs-tight null mean is 7.2 (first 10 seeds 10.1 vs 0.1 in v0.3.3); opposed-sign wrong-direction calls stay near zero at D >= 24 and >= 2.25 SD separation (1/480 on 8 seeds; 7..10/1,200 on 20 fresh cohorts at 2.5 SD), while 2.0 SD still fails (298/480 at D = 24 vs 0 in v0.3.3) and at D = 12 fresh cohorts can stop at K = 2 (95/2,400 at 1,500 UMI, 384/2,400 at 2,000 UMI).
- **ASH runtime & >50% shift scope:** 250-cycle projected SQUAREM takes ~1.52 s on 22,146 genes (vs ~1.00 s for unconverged 400-step EM) while halving peak memory; assumes the largest group of genes is null (>50% identical +4 SE shift lowers recall to ~0.014).
- **Megascale runtime/RAM tradeoffs:** Against live v0.3.3, 1M Fixture 2 is slightly slower (166.42 to 185.03 s, RAM improved 6.55 to 6.35 GB), and 16-core 500k D=200 K=40 / 1M D=100 K=30 use more time and RAM (52.16 to 107.05 s / 4.13 to 10.09 GB; 105.78 to 125.54 s / 5.98 to 11.31 GB) because v0.3.3 collapsed both to K=1 (ARI 0.0) while v0.6.0 recovers all K=40/30 states (ARI 1.0000); against unreleased v0.5.0, exact unequal-depth Pass 2 adds 2 to 17 s while cutting 1M Fixture 2 RAM by 14.0 GB and 1M D=100 K=30 RAM by 2.09 GB.

<details>
<summary>Open Empirical Constants Inventory (0.5x / 1x / 2x Sensitivity Audit)</summary>

| Constant | Location | Value | Sensitivity Sweep (TMS aging / Kong CD6) | Status |
|---|---|---:|---|---|
| Count-weight regularization | `src/isocline/math_core.py:1228,1292,1649,1750` | 25.0 | 12.5/25/50: TMS 367/205/106, CD6 292/223/185 | Open empirical |
| Variance-trend trim | `src/isocline/math_core.py:819` | (0.10, 0.90) | 0.05/0.10/0.20: TMS 150/205/419, CD6 202/223/252 | Open empirical |
| EB Fano prior df `d0` | `src/isocline/math_core.py:666` | 2.0 | 1/2/4: TMS 229/205/166, CD6 223/223/225; nulls flat | Open empirical |
| EB Fano occupancy scale `c` | `src/isocline/math_core.py:662` | 1.0 | 0.5/1/2: TMS 183/205/217, CD6 223/223/223 | Open empirical |
| ASH null Dirichlet weight | `src/isocline/math_core.py:1535,1541` | 10.0 | 0/5/10/20: 0% shifted null; 30% +4SE FDP 6.0 to 1.2% | Open empirical |
| Molecule shrinkage weight | `src/isocline/math_core.py:709` | 10.0 | 5/10/20: TMS 205/205/199 (flat) | Harmless flat |
| Explicit-`basis` Ashman cutoff | `src/isocline/manifold.py:234,394,461,572` | 6.0 | Explicit-`basis` only (not default `basis="auto"`) | Open (v0.7.0) |
| Explicit-`basis` axis trim | `src/isocline/manifold.py:175,335` | 0.25 | Explicit-`basis` only (`min(0.01, 0.25*min_leaf/n)`) | Open (v0.7.0) |
| Explicit-`basis` max strata | `src/isocline/manifold.py:260` | 128 | Explicit-`basis` cap | Open (v0.7.0) |
| Explicit-`basis` eigengap | `src/isocline/api.py:979` | 1e-2 | Explicit-`basis` spectral component guard | Open (v0.7.0) |
| Uniform-null `Var(R^2)` bound | `src/isocline/state_geometry.py:776`, `_core_cpp.cpp:2565` | 3/(80*h) | Asymptotic large-h Uniform variance bound (conservative for small h) | Derived asymptotic |

</details>

---

## v0.3.3 — 2026-12-20

### Bug Fixes (Non-UMI Smart-seq2, Between-Group Depth Thinning & Structureless Basis)
- **Full-length non-UMI read-count amplification calibration (`kappa_amp`) & convergence:** Estimates technical read-amplification scale (`kappa_amp >= 1.0`) continuously via pair-zero-weighted low-occupancy Fano dispersion `w_g = (1 - p_det_g)^2` (no `N > D` step and no detection-quantile cutoff; stays near `1.0` on UMI and bulk/split-bulk matrices and tracks PCR read amplification on Smart-seq2), propagates donor `kappa` into `fit_joint_stratum_global` instead of hardcoded `1.0`, subtracts `kappa_amp * lam * c_pois` in `psi_cell`, and raises Firth IRLS `max_iter` to `100` (`120` block-Schur). On Tabula Muris Senis Smart-seq2 aging muscle (5 donor permutations), false calls drop from **5,179.6 / 14,485 (max 5,712)** to **0.0 / 14,485 (max 0)** (pseudobulk `edgeR-QLF` calls `102.2`), and real aging-contrast non-convergence drops from **1,784** to **2**.
- **Between-group sequencing-depth invariance & structureless basis:** Replaces `log1p` auto-PCA with 3-pass streaming Grassmannian CS-decomposition empirical-NB Pearson PCA (estimating global overdispersion `phi_glob` from top-quartile expressed genes, exact `GL(q)`-invariant SVD level equivalence, pooled Gavish–Donoho rank selection on the Grassmannian union, uniform unit-sphere L2 normalization at every retained rank (`n_keep >= 1`, mapping 1-axis embeddings to two depth-invariant strata)), discrete-deviance CR2 global sandwich variance, and exposure-proportional median-rate harmonic-mean weighting in Stage B. Cuts full 15,170-cell Kong between-group depth-thinning false calls (both A-vs-B and B-vs-A orders) from **503 / 1,079 / 6,563** to **1 / 2 / 3** at `3x / 5x / 20x` (frozen eval full mode `5x`: **1,132 -> 4**), cuts 2-cell-type 1D depth-thinning calls from **4 -> 0** across 12 runs, collapses structureless Poisson strata from **15 / 76 / 128** to **1 / 1 / 1** at `N = 2k / 10k / 150k`, and improves `muscat` cluster-free accuracy (`AUPRC 0.9114 -> 0.9169`, `TPR 0.6500 -> 0.6800`, `FDP 0.0152 -> 0.0049`, opposite-sign `db 0.4182 -> 0.4727`).
- **Rotation-invariant smooth spectral eigenspace blocks & cleanup:** Replaces signed smooth eigenmodes with `O(m)`-rotation-invariant eigenvalue-block F-tests combined by Weighted Simes, removes two unused non-public internal helpers (`build_standardized_atom` and `fit_paired_isocline_atom`), and validates `phi_cell_override` shape, finiteness, and non-negativity.
- **Open fixed internal constants (`9` remaining):** `ash_d >= 6.0` + `min_leaf_cells` / rejoin (`manifold.py`), `tau2_trend` bounds / `(0.10, 0.90)` bin trim (`math_core.py`), `rho_cap = 0.95` (`math_core.py`), `psi_cell` `500.0` clip (`math_core.py`), `max_strata = 128` (`manifold.py`), `max_comps = 50` (`api.py`), `expr_m` `0.75` quantile (`api.py`), smooth spectral eigenvalue-block gap `1e-2` (`api.py`), and Stage B harmonic-mean weight scale `25.0` (`math_core.py`).

## 0.3.2 — 2026-12-19
- Replaced the `D <= 512` `c4_bar` size switch in `src/isocline/math_core.py` with a unified exact row-chunked `O(D * p^2)` formula (`2.004x` `kappa4` cliff at `D = 512 -> 514` eliminated; `8e-16` parity vs dense reference across 25 layouts).
- Replaced hardcoded `w_eb = df_between / (df_between + 20.0)` ICC prior pseudocount with trigamma Empirical-Bayes variance-ratio shrinkage (`polygamma(1, df_b/2) + polygamma(1, df_w/2)`).
- Includes PR #6 (exclude saturated `h_ii == 1` rows from residual kurtosis).

## v0.3.1 — 2026-12-17

- **All-zero-block exclusion and convergence fix in block-Schur Firth QLF:** excludes per-gene all-zero blocks (`sum_{d in b} C_{d,g} == 0`) inside `solve_block_firth_qlf` (C++17 and NumPy fallback), masks excluded `mu == 0` rows out of expected-deviance moments (restoring end-to-end `bulk(block=)` C++/NumPy parity to 7.5e-10 on fully expressed genes), and raises `max_iter` from 25 to 60 (step tolerance 1e-8 / 1e-7). Drops Kang 2018 IFN-β (`block="replicate"`) non-converged genes from 8,081 / 12,224 (66.1%) to 1 / 12,224 (0.008%) and per-stratum median non-convergence from 46% to 0.0%, while maintaining solver-tolerance invariance (`beta <= 3.3e-8`, `delta_D <= 3.6e-10`) to appending all-zero blocks. Note: because explicit `+ patient` retains Firth pseudo-counts on empty blocks while `block="patient"` now excludes them by design, sparse patient-restricted genes intentionally differ between the two.
- **Continuous-count within-gene kurtosis and Bell–McCaffrey cluster df (closes #4, with @birnayt):** restricts `signal_free_kurtosis_and_geff` to full-support genes weighted by the existing `mu^2 / (mu^2 + 25)` rule so sparse discrete-Poisson `1 / mu` skewness and partial-zero blocks avoid inflating `kappa4`, computes `fit_joint_stratum_global` kurtosis on contrast-column-order-invariant unit-variance cluster residuals `r_{c,g}`, and applies exact Bell–McCaffrey (2002) Satterthwaite cluster df. Fixes `d0_global` cap saturation on Kang 2018 IFN-β (100.0 → 11.65, 12/12 ISGs) and patient-restricted blocked bulk (100.0 → 11.92, `kappa4` 2.576 → 0.000), restores `q > 1` column-order invariance (3.3e-10) and non-orthogonal numeric `q = 2` contrasts, and cuts unbalanced 2v10 / 3v9 Gaussian null FPR from 13.8% / 8.7% to 7.5–8.2% / 6.5–6.8% (exact O(B · p²) Bell–McCaffrey trace identity for all cluster counts, plus trace-relative V_exp whitening for unit-invariant q >= 2 contrasts and machine-epsilon block-SVD rank thresholding for tiny-scale covariates) while preserving heavy-tailed `t3` 3v3 null calibration (4.35% FPR, 0 FDR).
- **Avoid suffix collisions when deduplicating gene names (#5, @Ruheng-W):** `_deduplicate_names` tracks all original and generated names so duplicates skip existing suffixed names cleanly.
- **Benchmark transparency and meta-verification:** labels global pseudobulk explicitly, adds real R `edgeR-QLF` Leiden cluster-level pseudobulk comparators, relabels the in-house hurdle baseline accurately, and reports real textbook Scanpy PCA alongside oracle generating coordinates.

## v0.3.0 — 2026-12-17

- **Exact closed-form NB profile MLE in the pairwise compositional gauge:** replaces the Poisson plug-in abundance estimate in `pairwise_em_newton_step` (C++17 and NumPy fallback) with the exact cancellation-free quadratic NB profile MLE root. Unequal-depth pairwise bias (`L1/L2 = 20`, `phi = 1.0`, 10k null genes) drops from −2.747 to −0.101 log2FC (27× smaller), curvature rises from 184 to 3,500, and depth-confounded bulk gauge RMSE drops from 0.066 to 0.015.
- **Exact scaled-NB deviance moments up to `phi = 1,000`:** fixes the scaled-NB lookup invariant from `phi * k` to `phi` (`−37.7% E[D]` / `−87.1% V[D]` at `k = 10` → `0.00% / 0.00%`), adds exact precision-weight scaling (`mu * w`, `phi / w`), expands the bicubic table from 121 × 81 to 121 × 91 (`log10(phi) in [-6, 3]`), and widens the heavy-tail (`r < 2`) discrete sum right bound to `ceil(40 / -log(q)) + 50` (capped at 200,000; `< 0.01% E[D]`, `< 0.8%` summed / `< 1.7%` quadrature `V[D]` error up to `phi = 1,000`).
- **Outlier-proof manifold partitioning combined with the v0.2.1 Ashman's D rare-island guard:** replaces farthest-pair 2-means with trimmed within-donor principal-axis feasible-interval 1D Ward bisection (`max_axes = 5`, within-donor HVG selection for `basis="auto"` when `D * G <= 10^8`), a contrast-singleton leverage guard rejecting donors with `h_full >= 1 - 1e-6` and `h_full - h_nuisance > 1e-6` (exempting singleton nuisance covariates), and identifiability-preserving Voronoi polish. Preserves the v0.2.1 `min_leaf_cells` / `min_split_cells` separation (`Ashman's D >= 6.0` and mutual-nearest-neighbor rejoin), and newly requires `>= 2` cells/donor identifiability (`min_per_donor = 2`) specifically for sub-`min_split_cells` leaves so within-donor dispersion is defined. Eliminates single-outlier collapse (20 → 21 and 13 → 14 strata vs 17 → 1 and 12 → 1) and cuts 21-seed composition-only gradient null false discoveries from max 60/60 to max 1/60 (20/21 zeros; median 0/60), and 0, 1, 0, 0, 0 with 5 extreme outlier cells (down from 40, 40, 40, 40, 40).
- **Joint stratum-blocked global and influence-function smooth spectral testing:** replaces synthetic cross-stratum count pooling (`build_standardized_atom` and `fit_paired_isocline_atom`, which remain exported with the v0.2.1 plug-in `phi_cell_dg` and Winsorized `tau2_e` fixes plus `C_kdg.sum(axis=1)[supp]`) with native-count block-Schur Firth QLF (`block = stratum`, or `(stratum, block)` for paired designs) paired with leverage-adjusted donor/block-clustered Empirical-Bayes variance, plus precision-weighted influence-function smooth modes that remain active under `block=`, `offset=`, `weights=`, and `lfc_threshold=`. Missing-stratum dropout marker bias falls from −0.017 to −0.006 log2FC (0 FDR); Kang 2018 IFN-β (`block="replicate"`) recovers 12/12 ISGs with 4,218 significant genes and 1,073 smooth-mode `p < 0.01` calls.
- **Fuller–Battese whitened exchangeable GLS for random-intercept designs:** between-block `block=` contrasts always run exact `O(G · D · p^2)` Fuller–Battese whitened GLS Wald testing (2 outer pooled-ANOVA Empirical-Bayes ICC updates) with whitened `G_eff` and exact `R(rho_g)^{-1}` gauge-variance contraction, plus the restored `O(D · p)` `c_frob2` cross-term at `D > 512`. At `ICC = 0.8` (10 × 10 blocks, independent genes), `G_eff / G` rises from 0.0092 to 1.0000 (eliminating 109× fake inflation); on unbalanced `ICC = 0.8` designs (`m in [1, 10]`, 10 seeds), TPR at FDR 0.05 rises from 0.0% to 17.1% (AUPRC 0.4925 → 0.6786) at 6.46% null FPR.
- **Known regressions and tradeoffs:** Myocarditis heart donor-shuffled null† rises from 3.43% (47 FDR) to 8.91% (108 FDR; still 10× below edgeR); pure-DA 6-seed FDR calls move from 0, 1, 0, 0, 0, 0 to 3, 2, 2, 0, 2, 1; confounded-alt leaves 44/50 gradient-null FDR calls (vs 39/50; DE slope 0.802 vs 0.833; 9.0% background FPR) and nonlinear quadratic pure-DA null shows 32.0% FPR / 2/50 FDR (vs 20.0% / 0). Against v0.2.1's reported rare-island benchmarks, 5-seed rare-1% 56-cell recall is 90.0% with 4 BH false positives (0, 0, 1, 3, 0; 5/5 intact leaves; vs 94.0% in v0.2.1) and two-island 48-cell pure-DA nulls show 5/80 runs with a false call (6/16,000 genes, near nominal 5%, vs 0/80 in v0.2.1). Synthetic `basis="auto"` rare-1% recall drops from 85.0% (v0.2.0) / 80.0% (pre-rebase) to 8.3% because small-leaf admission isolates a 50-cell pure-rare leaf (45 case vs 5 control cells across 3 donors; post-polish Ashman's D = 7.11 vs remaining 9,950 cells), while `basis="X_pca"` stays 93.3%. Kang control shows 4 FDR calls (1.40% FPR, down from 6 in v0.2.0; 1 FDR pre-rebase). GSE152075† wall time measured 114.3 s on a 32-core Linux runner (vs 32.7 s in v0.2.0). *(†Measured on the pre-rebase v0.3.0 partitioner before integrating the v0.2.1 Ashman's D guard.)*

## v0.2.1 — 2026-12-17

- **Rare-island leaves with a symmetric Ashman's D guard** (#2, @birnayt): `min_leaf_cells = max(2*(p+1), 2*D)` is separated from `min_split_cells = max(2*(p+1), 10*D, N//200)` under an Ashman's D ≥ 6.0 disjoint-mode gate, with mutual-nearest-neighbor rejoin when D < 6.0.
  - Rare-1% 56-cell recall over 5 seeds rises from 0.0% to 94.0% (40/40 intact pure leaves).
  - Two-disjoint 48-cell pure-DA nulls stay at 0/80 BH false positives (0/16,000 genes); paired 96-cell island splits are fixed (52/52, 0/52 false positives); streaming 480k / 1.2M runs are unchanged (21 s / 47 s).
- **Null calibration and plug-in variance** (#3, @birnayt): the `psi_cell` clip rises from 20.0 to 500.0, `build_standardized_atom` propagates the exact plug-in `phi_cell_dg`, and paired `tau2_e` uses [0.10, 0.90] Winsorization. Kang control split 0 false discoveries fall from 11 (v0.2.0) to 2 (2.98% FPR), and Haber 2017 rises to 397 / 52 (from 373).
- **Docs:** clarified rejoin wording (any two mutually nearest leaves below `min_split_cells` with Ashman's D < 6.0, and 6σ equal-variance separation).

## v0.2.0 — 2026-12-17

- Row-chunked streaming accumulator and 3-pass exact within-donor PCA: 50M-cell RAM falls from 8.4 TB to 5.43 GB, and 10M-cell end-to-end `de()` runs in 5.02 GB, with backed `.h5ad`, Zarr and Dask input.
- Two-GEMM back-transform (91 min → 8.3 s, 658x faster) and O(G · D) gauge variance (20 min → 2.4 s, 500x faster).
- `block=` Schur paired and random-intercept designs (500 pairs in 1.0 GB / 59 s), general linear contrasts `L @ beta = 0`, `TREAT`, per-gene offsets and observation weights.
- Exact continuous NB deviance moments (< 0.05% error across 325 regimes) and a log-stride expander donor graph.
- Uncapped strata and rank lift rare-1% recall from 0% to 85% and bring unintegrated Myocarditis and UC null FPR below 5%.
- Precompiled C++17 + OpenMP wheels.

## v0.1.1 — 2026-12-16

- A monotone quantile-matched EB prior-df estimator removes the small-df paired-bulk cliff (airway `d0_global` 10,000 → 5.66; all 8/8 qPCR genes in the top 223, `ZBTB16` from #2,613 to #1; 0 monotonicity inversions across 192 stress configurations).
- Removes count-mutating OLS debiasing and defaults `basis='auto'` to condition-orthogonal within-donor PCA (10/10 Reyfman IPF markers keep their sign at 2.1x speed; 10M × 2k cells in 39.9 s on CPU, 41.4 s on H100).

## v0.1.0 — 2026-12-16

- First release: donor-aware continuous single-cell and bulk DE (C++20/OpenMP, optional CUDA).
- 98.3% opposing-gradient and 90.0% rare 1%-niche recall vs 0.0% for edgeR, limma and PyDESeq2; 1.0–7.7% blind donor-shuffled FPR across 1.04M clinical cells vs MAST 42–82% and edgeR 27.1% on Myocarditis; compositional storm bias +0.029; 10M cells (400M nonzeros) in 79 s.

---

## Archived Release Benchmark Summaries

Historical paired release tables and version-by-version tradeoff notes migrated from `README.md`.

## Benchmark Summary (v1.1.0 vs v1.2.0)

Isocline v1.2.0 introduces pure unit-weight Cauchy evidence combination across state and global scales, Frisch-Waugh-Lovell directional partial-leverage calibration inside C++ CR2, zero-dependency `.pbx` (PBX v1 & `pbx-manifest/v1`) ingestion, native macOS `std::thread` parallelism, typed backed streaming pages, exact streaming state counts with mathematically certified donor-profile bounds, and single-pass donor Fano scanning. All values below are from matched same-host 16-vCPU CPU-vs-CPU runs (`v1.1.0` vs `v1.2.0`, identical clean default environment, fresh subprocesses).

### v1.2.0 Accuracy, Boundary Calibration, Speed & Memory (Same-Host v1.1.0 vs v1.2.0)

| Benchmark | v1.1.0 | v1.2.0 | Notes |
|---|---:|---:|---|
| v1.2.0 Multi-donor 5-cohort mean pval / pvalglobal AUCC@500 | 0.5079 / 0.5845 | 0.5663 / 0.5844 | +5.84 pp pval over v1.1.0 (+11.96 pp over v1.0.0), 5/5 cohorts up |
| v1.2.0 Kong / Wilk / TMS / Haber / Kang AUCC@500 vs edgeR-QLF | 0.2686 / 0.3684 / 0.6139 / 0.5188 / 0.7696 | 0.3843 / 0.4051 / 0.6729 / 0.5736 / 0.7955 | Every single real multi-donor cohort improved |
| v1.2.0 Wilk strata-key / Kang auto / Kang strata-key discoveries | 488 / 3586 / 3261 | 851 / 4057 / 3859 | +363 Wilk strata, +471 Kang auto, +598 Kang strata |
| v1.2.0 Singleton boundary-age spline 10x corrupt null FP / planted TPR | 104.0 / 1.00 | 0.0 / 1.00 | Exact zero FPs (5/5 seeds) at 100% planted spline recall |
| v1.2.0 Pancreas unseen-21 worst FP / lfsr worst FP | 69 / 49 | 0 / 1 | Zero worst-split false calls across all 21 unseen splits |
| v1.2.0 Pancreas 28 2v6 null (mean / worst / pglob worst FP) | 0.71 / 8 / 6 | 0.21 / 4 / 2 | 3.4x lower mean FP, 2x lower worst FP |
| v1.2.0 Blocked Pancreas seed-3 stratakey total / worst FP (28 splits) | 10 / 5 | 4 / 3 | 2.5x lower total FP |
| v1.2.0 Heavy-tailed t3 1v6 / logdose D12 / outlier D12 FWER runs | 6 / 2 / 1 | 0 / 0 / 0 | Zero false-call runs across all 3 suites (D=6 log-dose stays 1 -> 1) |
| v1.2.0 Kong 5x depth raw / binary auto / Kong 10-perm mean FP | 0 / 0 / 4.9 | 0 / 0 / 0.6 | 11/11 Kong 5x depth nulls = 0; Kong 10-perm 8.2x lower |
| v1.2.0 TMS 5-perm mean / strat20 mean / Schurch WT5 max FP | 91.8 / 0.05 / 9 | 71.0 / 0.00 / 9 | TMS 5-perm lower; TMS strat20 hits exact zero; WT5 unchanged |
| v1.2.0 Backed gzip CSR 100k x 10k hi500 wall (s) / peak RSS (MiB) | 12.584 / 4009.3 | 6.060 / 561.4 | 2.08x faster and 7.14x lower RAM via typed uint16/uint32 pages |
| v1.2.0 Backed gzip CSR 1.1M x 20k clean wall (s) / peak RSS (MiB) | 10.359 / 2933.2 | 12.015 / 2915.1 | Lower peak RAM; +1.66 s single-run HDF5 I/O variance (350k backed 1.19x faster) |
| v1.2.0 In-memory CSR 2.0M x 25k x 500d (K=50, p=8) wall (s) / peak RSS (MiB) | 367.93 / 4592.7 | 218.12 / 4141.5 | 1.69x faster and -451 MiB lower RAM (streaming + Hold<8>) |
| v1.2.0 In-memory CSR 500k x 25k x 500d (K=50, p=8) wall (s) / peak RSS (MiB) | 376.25 / 3964.7 | 249.60 / 3714.5 | 1.51x faster and -250 MiB lower RAM |
| v1.2.0 In-memory CSR 300k x 25k x 250d (stratakey / auto, K=35) wall (s) | 49.17 / 54.19 | 31.86 / 36.86 | 1.54x / 1.47x faster and -239 / -419 MiB lower RAM |
| v1.2.0 In-memory CSR 1.0M x 25k x 120d (auto, K=14) wall (s) / peak RSS (MiB) | 20.60 / 6603.7 | 16.12 / 6537.3 | 1.28x faster and -66 MiB lower RAM |
| v1.2.0 In-memory CSR 300k x 25k x 120d (K=35, p=10) wall (s) / Kong auto wall (s) | 84.85 / 12.92 | 70.76 / 11.68 | 1.20x faster on high-p and 1.11x faster on Kong auto |
| v1.2.0 Schurch 12v12 AUROC / TPR at 5% FDR / FDP | 0.9239 / 0.7876 / 0.0308 | 0.9240 / 0.7872 / 0.0305 | Higher AUROC and lower FDP on 48v48 yeast bulk reference |
| v1.2.0 Real .pbx canary (25.9M nnz) max pval diff vs AnnData | 0.0 | 0.0 | Bit-exact zero-dependency .pbx v1 & manifest ingestion (v1.2.0-only) |
---

## Benchmark Summary (v1.0.0 vs v1.1.0)

Isocline v1.1.0 hardens zero-point identifiability, heteroscedastic and longitudinal calibration, per-gene/per-stratum null p-values, per-donor amplification-free dispersion testing, and megascale CPU/RAM scaling under one unified zero-tuning-knob statistical core, while introducing `isocline.meta_de` for disjoint-vocabulary cross-study meta-analysis. All values below are from matched same-host 16-vCPU CPU-vs-CPU runs (`v1.0.0` vs `v1.1.0`, fresh subprocesses).

### v1.1.0 Calibration, Accuracy, Speed & Scaling (Same-Host v1.0.0 vs v1.1.0)

| Benchmark | v1.0.0 | v1.1.0 | Notes |
|---|---:|---:|---|
| Backed gzip CSR 1.1M x 20k clean wall (s) / peak RSS (MiB) | 31.876 / 983.47 | 11.944 / 2935.06 | 16-vCPU Spot; 2.67x faster parallel HDF5 chunk-slice |
| Backed gzip CSR 350k x 16k wall (s) / peak RSS (MiB) | 11.328 / 808.35 | 6.354 / 1194.90 | 16-vCPU Spot; 1.78x faster, 0.0 parity |
| In-memory CSR 2.0M x 25k x 500d (K=50, p=8) wall (s) / peak RSS (MiB) | 297.406 / 8645.2 | 177.963 / 6807.6 | 16-vCPU Spot; 1.67x faster & -1838 MiB RAM |
| In-memory CSR 300k x 25k x 120d (K=35, p=10) wall (s) / peak RSS (MiB) | 71.142 / 2819.3 | 50.823 / 2574.4 | 16-vCPU Spot; 1.40x faster & -245 MiB RAM |
| In-memory CSR 1.0M x 25k x 120d (auto, K=14) wall (s) / peak RSS (MiB) | 15.10 / 6619.0 | 21.09 / 6599.9 | 16-vCPU Spot; -19 MiB RAM, CR2 + exact p_own |
| In-memory CSR 300k x 25k x 250d (stratakey, K=35) wall (s) / peak RSS (MiB) | 54.24 / 4310.0 | 50.58 / 3968.5 | 16-vCPU Spot; 1.07x faster & -342 MiB RAM |
| In-memory CSR 300k x 25k x 250d (auto, K=35) wall (s) / peak RSS (MiB) | 61.79 / 4361.3 | 56.56 / 4161.4 | 16-vCPU Spot; 1.09x faster & -200 MiB RAM |
| Kong IBD auto wall (s) | 11.23 | 13.54 | 16-vCPU Spot; CR2 + exact per-gene omnibus null |
| Multi-donor 5-cohort mean pval / pvalglobal AUCC@500 vs edgeR-QLF | 0.4467 / 0.4845 | 0.5079 / 0.5845 | +6.12 pp pval & +10.00 pp pval_global across 5/5 cohorts |
| Kong / Wilk / TMS / Haber AUCC@500 vs edgeR-QLF | 0.1419 / 0.2698 / 0.5451 / 0.5059 | 0.2686 / 0.3684 / 0.6139 / 0.5188 | All 4/4 cohorts improved vs v1.0.0 |
| Airway paired (block=cell / cell + dex) / unblocked discoveries | 4482 / 4482 / 1873 | 4102 / 4102 / 1402 | Exact block == formula parity |
| Schurch 12v12 TPR at 5% FDR / FDP / AUCC@500 | 0.7805 / 0.0289 / 0.8405 | 0.7876 / 0.0308 / 0.8422 | 48-vs-48 yeast bulk RNA-seq reference |
| Muscat raw AUPRC / binary 0/1 AUPRC / DB union TPR | 0.9326 / 0.9032 / 0.5517 | 0.9410 / 0.9081 / 0.4310 | Higher AUPRC; CR2 + unpooled p_own on D=6 |
| Rare 1%-niche 4x / 2.8x TPR | 0.9778 / 0.7222 | 0.9778 / 0.7444 | +2.22 pp TPR at 2.8x rare niche |
| Tight minority DE (5 scenarios, 25 seeds) min AUROC / max FDP | 0.0207 / 0.913 | 1.0000 / 0.039 | Rousseeuw-Leroy majority-null zero |
| Heteroscedastic arms & skewed covariates null (9 shapes, 45 seeds) max FP (%) | 42.1 | 0.1 | Bell-McCaffrey CR2 + Smyth upper-half chi2 EB |
| High-expression null p<0.05 (%) / K=20 stratum pval BH FDP (%) | 78.0 / 55.2 | 5.0 / 4.5 | Exact unpooled p_own + per-gene omnibus |
| Raw UMI inverse-burst disp AUROC / global 100% DD TPR (%) | 0.1440 / 91.4 | 0.9996 / 100.0 | Per-donor PGF+BF+intercept copies (bimodal 0.9677, ZIP 0.9947) |
| Paired crossover interaction TPR (%) / longitudinal covariate null FP (%) | 0.0 / 46.0 | 97.6 / 0.2 | Within-block interaction + replicate CR2 clustering |
| Kong 5x depth raw / binary auto / missing-stromal 20-seed mean FP | 0 / 0 / 27.25 | 0 / 0 / 0.90 | 11/11 Kong 5x depth nulls = 0; 30x lower stromal FP |
| TMS 5-perm mean / pvalglobal mean / Schurch WT5 max FP | 186.8 / 142.2 / 16 | 91.8 / 0.2 / 9 | All 3 real permutation nulls lowered |
| Pancreas 28 2v6 null (mean / worst / pglob worst FP) | 15.00 / 191 / 91 | 0.68 / 8 / 6 | 24x lower worst FP (191 -> 8) |
| Pancreas 4v4 12-split blocked null (mean / worst FP) | 30.67 / 114 | 0.00 / 0 | Zero false calls across all 12 splits |
| Blocked Pancreas seed-3 stratakey total / worst FP (28 splits) | 91 / 88 | 10 / 5 | 9x lower total FP (91 -> 10) |
| Extreme one-sided DE asymmetry 40% / 45% FDP | 0.0373 / 0.0557 | 0.0350 / 0.0497 | Both asymmetric stress tests improved |
| 1.0M planted-DE untouched disp / 120d unequal-cell gamma / 100k backed hi500 wall (s) | 0 / 2 / 7.372 | 0 / 0 / 12.896 | 0 disp FPs at 1.0M; >255 uint8 fallback tracked for v1.2.0 |

---

## Benchmark Summary (v0.11.0 vs v1.0.0)

Isocline v1.0.0 replaces the multi-stage heuristic pipeline with one unified convex log-normal-Poisson empirical-Bayes core (`9/11` legacy constant cliffs retired) powered by an 8-lane SIMD C++/OpenMP engine, exact likelihood-ratio sparse-arm zero-point estimation, and LAD Fano-intercept amplification with free-intercept background-offset spread testing. All values below are from matched same-host 16-vCPU CPU-vs-CPU runs (`v0.11.0` vs `v1.0.0`, fresh subprocesses; `n = 1` on backed 1.1M/100k/50k, `n = 2` on backed 350k, `n = 3` alternating on in-memory megascale and Kong auto, `n = 5` alternating on Airway, paired-block, and mixed-model bulk).

### v1.0.0 Speed, Scaling, Accuracy & Null Calibration (Same-Host v0.11.0 vs v1.0.0)

| Benchmark | v0.11.0 | v1.0.0 |
|---|---:|---:|
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) wall (s) | 56.47 | 20.52 |
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) peak RSS (MiB) | 6857.9 | 6578.2 |
| In-memory CSR 300k x 25k x 250d (`strata_key`, K=35) wall (s) | 213.03 | 62.71 |
| In-memory CSR 300k x 25k x 250d (`strata_key`, K=35) peak RSS (MiB) | 4624.1 | 4315.0 |
| In-memory CSR 300k x 25k x 250d (`auto`, K=35) wall (s) | 203.77 | 72.26 |
| In-memory CSR 200k x 20k x 40d (`strata_key` / `auto`, K=10) wall (s) | 8.79 / 11.73 | 3.95 / 6.42 |
| In-memory CSR 45k x 20k (8 states) wall (s) | 14.12 | 4.42 |
| Kong IBD `auto` wall (s) | 16.20 | 9.01 |
| Airway paired bulk (`block=cell`) wall (s) | 5.61 | 0.76 |
| Paired block 40d x 15k bulk wall (s) | 2.49 | 1.12 |
| Mixed-model 6w x 15k bulk wall (s) / peak RSS (MB) | 3.74 / 420.2 | 4.94 / 312.5 |
| Backed gzip CSR 1.1M x 20k clean wall (s) / peak RSS (MiB) | 35.03 / 1024.1 | 25.98 / 871.5 |
| Backed gzip CSR 350k x 16k wall (s) / peak RSS (MiB) | 17.64 / 860.4 | 9.92 / 816.8 |
| Backed gzip CSC 50k x 10k wall (s) | 5.59 | 3.62 |
| TMS aging muscle AUCC@500 vs edgeR-QLF / discoveries | 0.2032 / 408 | 0.5451 / 1135 |
| TMS 3-age multi-group discoveries (q=2) | 137 | 715 |
| Airway paired bulk (`block=cell` / `~ cell + dex`) discoveries | 3210 / 3319 | 4482 / 4482 |
| Airway unblocked bulk discoveries | 1141 | 1873 |
| Schurch 12v12 AUROC / AUCC@500 | 0.9183 / 0.8381 | 0.9275 / 0.8405 |
| Schurch 12v12 TPR at 5% FDR / FDP | 0.7301 / 0.0188 | 0.7805 / 0.0289 |
| Real Schurch 1v6 / 2v2 small-arm confirmed TPs (10 splits, mean) | 19.6 / 820.9 | 926.9 / 1206.2 |
| Muscat raw TPR / union TPR / DB union TPR (0.0000 FDP) | 0.6167 / 0.6633 / 0.4655 | 0.6333 / 0.7000 / 0.5517 |
| Muscat binary 0/1 AUPRC / TPR at 0.0000 FDP | 0.8941 / 0.5033 | 0.9032 / 0.5267 |
| Rare 1%-niche 4x / 2.8x TPR | 0.8944 / 0.6333 | 0.9778 / 0.7222 |
| Kang 1-pair partially paired (`auto` / `strata_key` / `none`) calls | 620 / 1156 / 589 | 1638 / 1400 / 1218 |
| Kong 5x depth binary 0/1 (`auto` / `strata_key` / `none` / `lfsr` FP) | 18 / 676 / 2070 / 911 | 0 / 0 / 0 / 0 |
| Kong missing-stromal 5x 20-seed null (mean / worst FP) | 43.20 / 576 | 27.25 / 241 |
| Pancreas 4v4 12-split blocked null (mean / worst FP) | 13.50 / 22 | 30.67 / 114 |
| Unseen 21 Pancreas 2v6 blocked null (median / worst / lfsr FP) | 0.0 / 37 / 0 | 0.0 / 111 / 54 |
| Pancreas 28 2v6 null (mean / worst FP) | 2.71 / 39 | 15.00 / 191 |
| Schurch WT5 6v6 null worst FP / Kong 10-perm mean FP / TMS 5-perm mean FP | 0 / 7.9 / 3.0 | 16 / 22.9 / 186.8 |
| Extreme one-sided DE asymmetry 40% / 45% FDP | 0.0315 / 0.0354 | 0.0373 / 0.0557 |
| Kong / Wilk / Haber AUCC@500 vs edgeR-QLF | 0.2393 / 0.3974 / 0.6190 | 0.1419 / 0.2698 / 0.5059 |
| Blocked Pancreas seed-3 `strata_key` total FP (28 splits) | 140 | 91 |
| Pancreas 4-age reference-level max dpval (`auto` / `strata_key`) | 0.000000 / 0.000446 | 0.000000 / 0.000000 |
| Heavy-tailed t3 1v6 / outlier D=6 / outlier D=12 FWER runs | 2 / 0 / 5 | 0 / 0 / 0 |
| Asymmetric PCR spread null / twin FP (1.0 vs 2.64x) | 1182 / 1066 | 0 / 2 |
| 1.0M-cell planted-DE untouched dispersion FP / 120d unequal-cell gamma FP | 0 / 0 | 0 / 0 |
| Sparse-arm null 20x1500 total FP (of 30,000 tests) | 0 | 0 |

### Prior Release Summary (v0.10.0 vs v0.11.0)

Isocline v0.11.0 ports empirical-Bayes moderation (`smyth_phipson_eb`), Stage-B mode refinement and jackknife, residual kurtosis and effective gene count (`signal_free_kurtosis_and_geff`), adaptive shrinkage SQUAREM, zero-copy `Da > 32` star gauge sums, and row-major joint stratum CR2 inference to 13 portable OpenMP C++ kernels, and synchronizes direct HDF5 chunk reads under `h5py._objects.phil`. Every row below was measured side-by-side in fresh isolated OS subprocesses on identical 16-vCPU hosts against live v0.10.0 (`n = 3` to `5` alternating runs for in-memory timing and `VmHWM` peak RSS; `n = 1` paired runs for the four backed HDF5 streaming rows, `n = 2` on 350k).

### v0.11.0 In-Memory Multi-Core Acceleration, Backed Streaming & Parity (Same-Host v0.10.0 vs v0.11.0)

| Benchmark | v0.10.0 | v0.11.0 |
|---|---:|---:|
| In-memory CSR 200k x 20k x 40d (`strata_key`, K=10) wall (s) | 17.15 | 8.74 |
| In-memory CSR 200k x 20k x 40d (`auto`, K=10) wall (s) | 19.39 | 11.61 |
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) wall (s) | 71.08 | 56.01 |
| In-memory CSR 1.0M x 25k x 120d (`auto`, K=14) peak RSS (MiB) | 6878.8 | 6866.0 |
| In-memory CSR 300k x 25k x 250d (`strata_key`, K=35) wall (s) | 292.25 | 210.28 |
| In-memory CSR 300k x 25k x 250d (`auto`, K=35) wall (s) | 273.25 | 204.45 |
| Kong IBD auto wall (s) | 24.48 | 16.21 |
| In-memory CSR 45k x 20k (8 states) wall (s) | 16.99 | 14.07 |
| Airway paired bulk (`block=cell`) wall (s) | 5.91 | 5.67 |
| Airway paired bulk (`block=cell`) peak RSS (MiB) | 299.2 | 289.5 |
| Backed gzip CSR 1.1M x 20k clean wall (s) | 31.37 | 30.11 |
| Backed gzip CSR 350k x 16k wall (s) | 19.11 | 17.54 |
| Backed gzip CSC 50k x 10k wall (s) | 6.29 | 5.54 |
| Backed gzip CSR 100k x 10k (1 empty row, max 500) wall (s) | 8.24 | 7.02 |
| Kong IBD AUCC@500 vs edgeR-QLF pseudobulk | 0.2393 | 0.2393 |
| Multi-donor 5-cohort mean AUCC@500 vs edgeR-QLF | 0.4534 | 0.4534 |
| Airway paired bulk (`block=cell` / `~ cell + dex`) discoveries | 3210 / 3319 | 3210 / 3319 |
| Squair-5 AUCC@500 (Spearman) | 0.2651 (0.4918) | 0.2651 (0.4918) |
| Schurch 12v12 TPR at 5% FDR (FDP) | 0.7301 (0.0188) | 0.7301 (0.0188) |
| Muscat raw TPR at 5% FDR (FDP 0.0000) | 0.6167 | 0.6167 |
| Pancreas 4-age reference-level max dpval (`auto`) | 0.000000 | 0.000000 |
| Pancreas 4-age reference-level max dpval (`strata_key`) | 0.000483 | 0.000446 |
| Kong missing-stromal 5x 20-seed null (mean / worst FP) | 43.20 / 576 | 43.20 / 576 |
| Pancreas 28 2v6 null (mean / worst FP) | 2.71 / 39 | 2.71 / 39 |
| Pancreas 4v4 12-split blocked null (mean / worst / lfsr FP) | 13.50 / 22 / 0 | 13.50 / 22 / 0 |
| Unseen 21 Pancreas 2v6 blocked null (median / worst / lfsr FP) | 0.0 / 37 / 0 | 0.0 / 37 / 0 |

Across all 11 tested real scRNA and bulk cohorts and all 5 null classes, v0.11.0 is numerically equivalent with 0 changed calls (within `1.71e-10` on Kang `strata_key` + `block` and within `3.48e-4` on ill-conditioned Pancreas 4-age `strata_key`, where reference-level drift improved from 0.000483 to 0.000446) and leaves all 11 open empirical constants unchanged (8/17 bit-exact output digests on 1.1M backed CSR). On 1.1M x 20k backed gzip CSR with an empty cell and a housekeeping count of 500, v0.11.0 completes in 54.80 s at 1,003.7 MiB peak RSS (`K=4`, 21 calls).

### Prior Release Summary (v0.9.1 vs v0.10.0)

Isocline v0.10.0 added backed HDF5 sparse row-window streaming (`RowWindows`), a lazy exact branch-and-bound QDA tournament (`K >= 3`, bounded 256 MiB scratch), 3-pass bucketed radix sorting, unique-df lookup deduplication, and observation-level reference-level-invariant `s_arm_inv` (delivering 17.1x speedup and 6.7x lower peak RAM on 1.1M x 20k backed gzip CSR and 193.7x speedup on 50k x 10k backed gzip CSC with 100% bit-exact parity).

### Prior Release Summary (v0.9.0 vs v0.9.1)

Isocline v0.9.1 upgraded multi-state `basis="auto"` p-value combination from Bonferroni to **unweighted Simes across all supported states (valid under PRDS)** while preserving `strata_key=`'s unweighted Simes combination of donor-clustered `pval_global` and per-type p-values, replaced the small-df `nu/(nu-2)` Stage-B VIF pole with smooth `(nu+2)/nu` (recovering +469 paired Airway calls under `~ cell + dex`, 91% of which are independently supported by paired PyDESeq2), added cancellation-free `expm1`/`log1p` Firth `delta_D`, tightened Stage-B EM stopping tolerances, and eliminated nested OpenMP thread spawning inside Windows mixed-model workers. Every row below was measured side-by-side in paired fresh OS subprocesses against live v0.9.0 on identical inputs.

### v0.9.1 Accuracy, Power & Null Calibration (Paired Fresh-Process v0.9.0 vs v0.9.1)

| Benchmark | v0.9.0 | v0.9.1 |
|---|---:|---:|
| Airway paired bulk (`block=cell`) discoveries | 2741 | 3210 |
| Airway paired bulk (`~ cell + dex`) discoveries | 2845 | 3319 |
| Blocked Pancreas seed-3 `strata_key` total FP (28 splits) | 140 | 140 |
| Blocked Pancreas seed-3 `strata_key` worst FP (28 splits) | 80 | 80 |
| TMS aging muscle `strata_key` discoveries | 1793 | 1795 |
| Wilk COVID `strata_key` discoveries | 937 | 939 |
| Kang `strata_key` (`~ stim + replicate` / `block=`) discoveries | 3681 / 4452 | 3682 / 4459 |
| Kong IBD `strata_key` discoveries | 270 | 270 |
| Kong IBD AUCC@500 vs pseudobulk | 0.2402 | 0.2407 |
| Kong IBD discoveries | 191 | 208 |
| Wilk COVID AUCC@500 vs pseudobulk | 0.3882 | 0.3900 |
| TMS aging muscle discoveries | 378 | 408 |
| TMS 3-age multi-group discoveries (q=2) | 133 | 137 |
| Muscat raw AUPRC (TPR 0.6167 at 0 FDP) | 0.9383 | 0.9359 |
| Muscat binary 0/1 TPR at 5% FDR | 0.4967 | 0.5033 |
| Rare 1%-niche 4x / 2.8x TPR (0-1 FP) | 0.8667 / 0.6000 | 0.8667 / 0.6000 |
| Unseen 21 Pancreas 2v6 splits worst FP | 37 | 37 |
| Kong 5x depth binary 0/1 auto (mean / lfsr FP) | 18 / 911 | 18 / 911 |
| TMS frozen 5-perm null (mean FP) | 3.00 | 3.00 |
| Schurch 12v12 TPR at 5% FDR | 0.7301 | 0.7301 |
| Squair-5 AUCC@500 | 0.2654 | 0.2651 |

### v0.9.0 Systems, Memory & Parity (Paired Fresh-Process v0.8.1 vs v0.9.0)

Isocline v0.9.0 was a **100% bitwise-exact native systems, memory, and portability release** over v0.8.1 (timing and memory rows below ran alternating 3x in fresh OS subprocesses with `VmHWM` peak RSS; High-p 50d x 60cov rejection ran 1x per version).

| Benchmark | v0.8.1 | v0.9.0 |
|---|---:|---:|
| 1M x 20k log1p count recovery wall (s) | 55.40 | 0.97 |
| 1M x 20k normalize_total recovery wall (s) | 57.48 | 0.76 |
| 200d x 20ct x 10k strata_key peak RSS (MB) | 3009.7 | 916.9 |
| 200d x 20ct x 10k strata_key wall (s) | 64.19 | 59.01 |
| 15k-gene 120x30 mixed model 6w wall (s) | 41.51 | 8.60 |
| 15k-gene 120x30 mixed model 1w wall (s) | 49.47 | 24.77 |
| 15k-gene 120x30 mixed model 1w peak RSS (MB) | 795.1 | 534.6 |
| 1M x 20k binary streaming peak RSS (MB) | 796.7 | 601.2 |
| 1M x 300g (20 nnz/cell) raw auto wall (s) | 2.16 | 1.98 |
| High-p 50d x 60cov unblocked rejection (ms) | 32844.2 | 1.77 |
| Squair-5 AUCC@500 | 0.2654 | 0.2654 |
| Schurch 12v12 TPR at 5% FDR | 0.7301 | 0.7301 |
| TMS aging muscle discoveries | 378 | 378 |
| TMS 3-age multi-group discoveries (q=2) | 133 | 133 |
| Kong 5x depth binary 0/1 auto (mean / lfsr FP) | 18 / 911 | 18 / 911 |
| Pancreas 28 2v6 (mean / worst FP) | 2.68 / 39 | 2.68 / 39 |

**Multi-core mixed-model note:** The 4.83x multi-core mixed-model (`block=`) speedup uses `OPENBLAS_NUM_THREADS=1` with `threadpoolctl` installed and OpenMP enabled; single-worker Linux runs stay serial without mutating global BLAS state and gain 2.00x speed with -260.5 MB lower peak RSS (macOS and non-OpenMP wheels run serial without OpenMP).

**Comparison against `dreampy` (v0.2.1):** On matched v0.8.0/v0.9.0 runs, Isocline beats `dreampy` on Squair-5 (0.2654 vs 0.2417 AUCC@500; 0.4918 vs 0.4722 Spearman), SEQC 613 (0.9273 vs 0.9190 AUROC; 2.0x higher top-200 AUCC), 40–45% asymmetric shifts (2.7% / 1.9% vs 38.5% / 46.7% FDP), and matched 10-seed High-ICC repeated measures (0/10 vs 2/10 runs >0, >18x faster), while `dreampy` achieves higher Schurch 12v12 recall (0.8012 vs 0.7301) at the cost of compositional-shift blowups.

### Prior Release History (v0.7.0 vs v0.8.0)

All v0.8.0 numbers below were measured from one compiled release wheel against v0.7.0 on identical inputs and paired runs. Every table cell matches the release metrics file.

### v0.8.0 Core Upgrades (Paired v0.7.0 vs v0.8.0)

Isocline v0.8.0 upgrades Stage-B compositional alignment to weighted signed VIF plus an O(D*G) 1-step Newton leave-one-donor/block-out jackknife, accelerates empirical-Bayes shrinkage with BLAS-dgemv SQUAREM, and hardens repeated-measures and non-raw inputs across in-memory and `backed="r"` matrices.

| Benchmark | v0.7.0 | v0.8.0 |
|---|---:|---:|
| Squair-5 AUCC@500 | 0.2519 | 0.2654 |
| Squair-5 LFC Spearman | 0.4758 | 0.4918 |
| Schurch 12v12 TPR at 5% FDR | 0.4396 | 0.7301 |
| Schurch 12v12 AUCC@500 | 0.7420 | 0.8381 |
| Schurch 12v12 wall time (s) | 7.82 | 3.95 |
| SEQC 613 TaqMan AUROC | 0.9405 | 0.9273 |
| SEQC 613 top-200 AUCC | 0.7911 | 0.6654 |
| SEQC 613 FDP at 5% FDR | 0.0632 | 0.0939 |
| SEQC 613 wall time (s) | 17.99 | 6.10 |
| Airway paired wall time (s) | 28.53 | 8.61 |
| 1M x 300 sparse raw auto wall (s) | 18.07 | 16.18 |
| Kang PBMC IFN-beta discoveries | 3781 | 3258 |
| Haber gut Salmonella discoveries | 707 | 697 |
| Muscat raw TPR at 5% FDR | 0.5900 | 0.6167 |
| Muscat binary 0/1 AUPRC | 0.8759 | 0.8930 |
| Muscat binary 0/1 TPR at 5% FDR | 0.4533 | 0.4967 |
| TMS aging muscle discoveries | 147 | 378 |
| Kong 5x depth raw (mean / disp FP) | 0 / 0 | 0 / 0 |
| Kong 5x depth normalized 1e4 (mean / disp FP) | 35 / 9037 | 0 / 0 |
| Kong 5x depth log1p(norm1e4) (mean / disp FP) | 360 / 11638 | 0 / 0 |
| Kong 5x depth binary 0/1 auto (mean / disp FP) | 1318 / 2438 | 18 / 0 |
| Kong 5x depth binary 0/1 auto global FP | 112 | 65 |
| Kong 5x depth binary 0/1 strata key (mean / disp FP) | 1805 / 5804 | 675 / 0 |
| High-ICC r=0.999 with covariate (runs >0 / p below 0.05 share) | 10 / 0.2915 | 0 / 0.0145 |
| Pancreas 28 2v6 (mean / worst FP) | 4.75 / 78 | 2.68 / 39 |
| Kong Stromal 20-seed drop-out (mean FP) | 53.45 | 43.15 |

**Non-raw input scope and boundaries:** Raw integer UMI counts remain the recommended input. Exact cell-level UMI recovery applies only when 100% of all non-empty cells satisfy exact integer-step scaling (`normalize_total(S) + log1p`, `log1p(raw_counts)`, or unlogged `normalize_total(S)` in float32 up to ~3e5 counts/gene); length-normalized `TPM`/`FPKM`, `log2(x+1)`, mixed UMI+TPM matrices, and subsetted normalized matrices are left unmodified and receive `NaN` for `pval_disp`/`padj_disp`. On strictly binary `0/1` matrices with heterogeneous cell types, pass `basis="auto"` or `strata_key=` rather than unstratified `basis=None` so pooled PAVA depth exposures condition on cell state.

### Historical Baseline (v0.6.1 vs v0.7.0)


All v0.7.0 numbers below were measured from one compiled release wheel against live main (v0.6.1 + PR #10) on identical inputs, with the runtimes below paired in the same container (except the shrinkage step). Every table cell is generated programmatically from the release metrics file.

### Core Accuracy & Real-Data Calibration

| Benchmark | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| SEQC MAQC-III TaqMan AUROC | 0.9406 | 0.9405 | Parity (FDP 0.0632) |
| SEQC MAQC-III AUCC@200 | 0.7910 | 0.7911 | Parity on bulk RNA-seq |
| Schurch 12v12 TPR (T00) | 0.4396 | 0.4396 | AUPRC 0.9036, WT50 max 0 |
| Squair-5 mean AUCC@500 | 0.2521 | 0.2519 | Parity (edgeR-LRT 0.277) |
| muscat ptype=0.20 AUPRC | 0.9405 | 0.9404 | AUCC@200 1.0000, FDP 0.0000 |
| muscat ptype=0.20 mean TPR | 0.5900 | 0.5900 | Parity at zero false discoveries |
| muscat ptype=0.20 DB TPR (mean + disp) | 0.2167 | 0.4500 | 2.08x per gene-by-cell-type (n=60; 20.7% to 43.1% per-gene, 0 FPs/191 calls) |
| muscat legacy (ptype=0) AUPRC | 0.9635 | 0.9634 | TPR 0.7067, DB 0.5636, FDP 0 |
| Haber Salmonella gut (sig genes) | 909 | 707 | 8/8 markers; PyDESeq2 prec 31.1% vs 25.0% |
| Kang IFN-beta PBMC (sig genes) | 3796 | 3729 | 12/12 canonical ISGs |
| Airway bulk RNA-seq (sig genes) | 3738 | 3738 | 8/8 qPCR markers |
| TMS aging muscle (sig genes) | 205 | 147 | 78/147 (53.1% v0.7.0); 236/378 (62.4% v0.8.1/v0.9.0); 253/408 (62.0% v0.9.1) |
| Kong IBD 12v6 (sig genes) | 854 | 810 | PyDESeq2 prec 92.7% vs 91.8% |
| Kong CD6 6v6 (sig genes) | 223 | 198 | PyDESeq2 prec 96.0% (190 supported) |
| TMS pancreas 10x state ARI | 0.8291 | 0.8448 | Higher state recovery (K=6) |

### Adversarial Nulls, Depth Shifts & Effect-Size Calibration

| Null / Stress Suite | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| TMS unconstrained 200 splits (mean / max) | 7.940 / 401 | 1.335 / 106 | 5.9x lower mean, 3.8x lower max |
| TMS pancreas 10x 28 unbalanced 2v6 nulls (mean / worst) | 10.86 / 132 | 4.75 / 78 | 0/28 above 100 FPs; 24/28 zero |
| TMS 5-perm mean (unstratified) | 5.20 | 2.20 | 2.4x reduction on Smart-seq2 |
| TMS balanced set A / B / C (mean FP) | 0.10 / 0.00 / 0.95 | 0.00 / 0.00 / 0.25 | Calibrated across all 60 balanced splits |
| TMS 5x depth 40-run auto (mean) | 0.075 | 0.000 | Zero pval_global false calls across 40 runs |
| Kong strata_key 9 perms (omni / global >0) | 2 / 6 | 0 / 0 | Controls donor pseudoreplication on strata_key |
| Wilk strata_key 8 perms (omni / global >0) | 7 / 6 | 4 / 2 | 3x fewer global false calls across 19 cell types |
| Companion dispersion 109 real nulls (>0) | 0 | 0 | 4/349 all real splits: 1/24 stromal, 3/28 pancreas |
| Extreme heavy-tail 220 nulls (>0) | 1 | 0 | t3, t4, t2.5 3v3, and ZINB t3 3v3 all zero |
| High-ICC r=0.99 10-seed block null (no cov, >0) | 5 | 0 | 0/10 on ~ g alone (covariate caveat below) |
| 1-pair + 12 / 20 singles block null (mean) | 0.12 / 0.15 | 0.00 / 0.03 | 1p+6s bulk 0.28; SC strata_key 0.03 |
| Wilk+Kong 17 donor perms (n>0) | 0 | 1 | 1 borderline gene (padj 0.0465) across 17 runs |
| Synthetic 5x depth shift (FP) | 0 | 0 | Zero in both arm orientations |
| Kong 15k 3x / 5x / 20x depth | 0 / 0 / 0 | 0 / 1 / 0 | Symmetric single-gene hit (CYBA) at 5x |
| Kong 6k 50x / 500x burst+5x | 0 / 0 | 0 / 0 | Zero in both orientations |
| Kong 5x x missing stromal (12 seeds, mean) | 312.67 | 282.25 | Max cut 3105 to 2906 |
| Diffuse vs tight cloud null (20 / 10 mean) | 7.20 / 10.10 | 1.70 / 0.90 | 4.2x lower across all 20 seeds (11.2x on first 10) |
| Arm-exclusive 3.0 SD diffuse cloud null (mean) | 3.25 | 10.50 | Higher mean on 3.0 SD arm-exclusive diffuse clouds |
| Opposed-sign 3.0 SD D=24 / 48 (of 480) | 50 / 101 | 27 / 22 | 4.6x lower at D=48 (2.5 SD D=48: 129 to 82) |
| Shifted-null lfsr 0.5..5.0 SE (%) | 0.0 | 0.0 | Zero at all shifts up to 5 SE |
| ASH predictor unit invariance (max dlfsr) | 0.8383 | 0.0000 | 0.0 dyadic; 2.2e-16 across 31.5M yr units |

### Runtime & Peak Memory (Paired v0.6.1 vs v0.7.0, 8 to 16 CPU Cores)

| Workload | v0.6.1 | v0.7.0 | Speedup & Peak RSS (VmHWM) |
|---|---:|---:|---|
| Core evaluation pack (3x median) | 111.78 s | 144.51 s | 0.77x; 2719.3 to 2845.0 MB |
| Kang IFN-beta PBMC (3x median) | 9.98 s | 11.10 s | 0.90x; 1067.1 to 1069.2 MB |
| Kong IBD 12v6 (3x median) | 29.42 s | 30.99 s | 0.95x; 1757.0 to 1757.1 MB |
| Kong CD6 6v6 (3x median) | 13.81 s | 14.93 s | 0.92x; 1765.3 to 1763.8 MB |
| Kong CD6 backed h5ad (same container) | 185.10 s | 179.62 s | Single paired run; 1891.8 to 2107.5 MB |
| TMS 20 balanced splits suite (3x median) | 98.05 s | 102.26 s | 0.96x; 735.9 to 748.3 MB |
| Haber gut runtime (3x median) | 25.96 s | 26.02 s | 1.00x; 2034.9 to 2000.0 MB |
| muscat ptype=0.20 (5x median) | 0.46 s | 0.52 s | 0.88x; 342.5 to 342.6 MB |
| 1M x 20k K=8 Fixture 1 (8c) | 20.06 s | 20.38 s | 0.98x; 6139.0 to 6252.4 MB |
| 2M x 20k K=8 Fixture 1 (8c, 1B nnz) | 33.68 s | 31.28 s | 1.08x faster; 10124.6 to 10229.0 MB |
| 1M x 20k Fixture 2 (8c, K=63) | 197.04 s | 149.26 s | 1.32x faster; 6315.9 to 6355.1 MB |
| 2M x 20k structureless 1B nnz (8c) | 17.49 s | 20.30 s | 0.86x; 9545.0 to 9547.0 MB |
| 500k x 20k D=200 K=40 atlas (16c) | 122.28 s | 95.69 s | 1.28x faster; 10043.0 to 10047.0 MB |
| 1.0M x 20k D=100 K=30 atlas (16c) | 140.29 s | 88.06 s | 1.59x faster; 11277.1 to 11276.3 MB |

---

## Master Benchmark Plates

![Figure 4: Isocline v0.7.0 calibration, companion dispersion, scale invariance, and million-cell scaling](figures/fig4_v070_breakthroughs.png)

*Isocline v0.7.0 against v0.6.1. (A) False calls when there is no real difference. (B) Changes found by adding the companion dispersion test. (C) Stability to predictor units and agreement with PyDESeq2. (D) Run time and peak memory. Orange marks where v0.7.0 is worse.*

*Figures 1–3 below preserve the locked v0.1.1 baseline overview plates alongside the v0.7.0 master plate above; exact v0.7.0 vs v0.6.1 numbers are reported in the tables above and in `CHANGELOG.md`.*

![Figure 1: Donor-replicated calibration and null control](figures/fig1_calibration_and_closure.png)

![Figure 2: Biological discovery and depth/composition robustness](figures/fig2_continuous_isoclines_and_biology.png)

![Figure 3: Blind held-out accuracy and million-cell scaling](figures/fig3_blind_heldout_and_scaling.png)

---

## Known Limitations & Tradeoffs

- **Calibration-versus-call-count trade:** Post-EB kurtosis moderation cuts TMS unconstrained nulls 5.9x and pancreas 2v6 nulls 2.3x, while trimming borderline calls on Haber (909 to 707, +6.1 pp precision), Kong IBD (854 to 810, +0.9 pp), Kong CD6 (223 to 198), and aging muscle (205 to 147).
- **Incumbent bulk & asymmetric-shift tradeoffs:** On Squair-5, v0.8.0 reaches AUCC@500 0.2654 (Spearman 0.4918, ahead of PyDESeq2 0.2636 / 0.4882) vs edgeR-LRT 0.277; on Schurch 12v12 yeast, T00 TPR reaches 0.7301 at 0.0188 FDP (zero WT5 false calls) vs ~0.80 at 0.023 FDP for DESeq2.
- **Symmetric Stage-B EM tradeoffs:** Symmetric Stage-B trades SEQC top-200 AUCC (0.7911 to 0.6654) and FDP (0.0632 to 0.0939), extreme 80% small-varied one-sided UP shifts (27% vs 5% null p below 0.05), 1 of 60 random 6v6 WT yeast splits (887 calls vs 0), and slightly lower gut PyDESeq2 overlap.
- **Single-donor-arm & binary-depth tradeoffs:** `max(1, 2/D_eff)^2` halves Pancreas 2v6 nulls (4.75/78 to 2.68/39) while lowering 1v6 power at SD 0.4 (2/100 vs 94/100; 1v6 at SD 0.15 and 2v6 at SD 0.4 stay 99-100/100; same under `block=`). On 5x binary depth shifts, isotonic exposure holds nulls near zero at lower recall (0-2/40 planted vs 36-40 raw; 250 calls & 12/12 ISGs on thinned Kang).
- **Companion dispersion scope & union FDR:** `pval_disp`/`padj_disp` return `NaN` on bulk, `q > 1`, `< 4` donors (or `< 4` blocks), or between-block `block=` contrasts with within-block covariates, and unioning two 5% tests omits joint FWER control (0 FPs in 191 `muscat` calls; 4/349 real null splits and 1 on the 32k disc).
- **Dispersion mean-shift coupling:** On equal-CV2 simulations with strong 4x mean shifts at 12v12 donors, mean-variance coupling triggers ~2.5 false dispersion calls out of 119 shifted genes in 15/20 runs (0–1/20 at 6v6).
- **High-ICC & repeated-measures `block=` calibration:** v0.8.0 eliminates high-ICC (`r ~ 0.999`) repeated-measures false calls with covariates (`0/30` across `~ g`, `~ g + batch`, and `~ g + ph`) and cuts Pancreas 2v6 seed-3 `de(..., block=)` `auto` false calls 814x (1,628 to 2; `lfsr` 0 vs blank in v0.7.0).
- **Unseen `de(..., block=)` 2v6 splits:** Across 21 unseen Pancreas split seeds (50–70), `~ g` on `24-M-60 + 30-M-4` gives median 0 (worst 37, 8/21 in 30–37 vs worst 15 in v0.7.0; 0/21 `lfsr`) and `21-F-54 + 24-M-60` drops worst 551 to 19 (0/21 above 20); `~ g + weight` gives median 0 (worst 17 and 1, 0/21 above 20 vs 589 in v0.7.0).
- **Repeated-measures 4v4 `lfsr` & `strata_key` tails:** On 12 splits of one 4v4 pancreas pair (`18-F-50, 18-M-52, 21-F-55, 30-M-4`), 10/12 splits give 0 `auto` `lfsr` calls while 2/12 give 111 and 197 in v0.9.1 (87 and 167 in v0.9.0; down from 457 and 575 without the LRT SE floor). On blocked Pancreas seed-3 `strata_key=` (28 splits), v0.9.1 matches v0.9.0 (140 total, worst 80) while preserving `strata_key=` shared-effect power across all labelled cohorts. Under the `(nu + 2) / nu` small-df VIF factor, simulated 4-pair nulls with one strong shared factor rise from 2 to 5 of 150 runs with a false call.
- **Planted-effect `bulk(block=)` power vs FDR:** On seeds 9001–9004 (muscle) and 9001–9002 (gut), v0.8.0 finds 2,252 vs 2,708 on muscle (ahead of 1-sample-per-donor 2,111 at 1.0% FDP; FDP 2.55% vs 5.38%) and 1,814 vs 2,125 on gut (vs 1-sample-per-donor 2,398 at 1.4%; FDP 0.49% vs 2.43%); bulk `1 pair + 6 singles` stays at mean 0.28.
- **`strata_key=` global tail & explicit-`basis` splits:** On 6 fresh gut shuffles with `strata_key=`, `padj` gave 0/6 false calls while unadjusted `pval_global` gave 25 calls in 1/6. On explicit `basis=`, the 2-GMM BIC split can also subdivide heavy-tailed or non-Gaussian clouds while keeping null DE calls at zero.
- **Other nonzero real-data nulls:** Annotated-type TMS 5-perm drops 120.8 to 92.6 (worst split 463); Wilk 3x depth stays at 5 calls; Kong 6k 20x depth stays at 1; default-path `pval_global` calls occur in 25/125 unrestricted TMS shuffles (326 total, max 137 vs 11/125 and 22 total in v0.7.0) and 9/28 pancreas 2v6 splits (max 80 in v0.9.1, 79 in v0.9.0 vs 7/28 max 27 in v0.7.0).
- **Single-gene & shallow-donor edge nulls:** Across 17 Wilk+Kong perms, 1 borderline gene crosses 0.05 (ENSG00000262372, padj 0.0465); Kong 15k 5x calls CYBA symmetrically; the 3 main non-zero pancreas 2v6 splits pair one 2,133-cell donor with a 51–135-cell donor (1–3 cells in a stratum).
- **Missing stromal & small-cohort tails:** On Kong 5x depth with stromal cells deleted from controls (20 original seeds), mean FP is 43.20 (worst 576) in v0.9.1 vs 43.15 (worst 575) in v0.9.0; on Wilk 3v3 healthy splits, one subgroup split calls 103 genes while 9/10 sit at 0 to 2.
- **Diffuse & opposed-sign clouds:** Across 20 diffuse-vs-tight seeds false calls drop 4.2x (7.20 to 1.70), and D=48 opposed-sign errors drop 4.6x at 3.0 SD (101 to 22); however, 3.0 SD arm-exclusive diffuse clouds rise (3.25 to 10.50), D=12 opposed-sign rises (8 to 13), and 2.0 SD remains open.
- **Honest v1.2.0 tradeoffs:** Adding exact Frisch-Waugh-Lovell directional partial-leverage variance scaling `(1 - 1/C_n) / (1 - sum s_c^2)` inside CR2 eliminates singleton boundary-donor spline blowups (`104.0 -> 0.0`), cuts Pancreas unseen-21 worst FP (`69 -> 0`) and Pancreas 28 (`0.71/8 -> 0.21/4`), and zeroes all heavy-tailed `t_3` 1v6 and D=12 log-dose/outlier FWER runs (`6/2/1 -> 0/0/0`; D=6 log-dose stays `1 -> 1`), while raising variance (`3.27x`) on single-replicate-arm `1v6` contrasts where one donor carries 85.7% of the contrast (`real_schurch_1v6_10` mean TP `924.8 -> 98.9` at `0.0000` FDP; replicated `2v2` stays `1225.2 -> 1213.6` and `12v12` stays `0.7876 -> 0.7872`) and slightly moderating 1-pair `Kang` (`1496 -> 1065`) and small-`D=6` `Muscat` (`raw TPR 0.6167 -> 0.5900`, `AUPRC 0.9410 -> 0.9286`, `FDP 0.0 -> 0.0056`). Under exact unit-weight Cauchy combination of state-level omnibus and standardized global-mean evidence, `5-cohort AUCC@500` jumps `+5.84 pp` (`0.5079 -> 0.5663`, improving all 5/5 cohorts) while `Haber` and `Kong strata_key` raw call counts adjust (`356 -> 238`, `1367 -> 1177`) and `4-age` reference-level relabeling on 1-df (`q=1`) pairwise contrasts `("age", hi, lo)` keeps `pval_level = 0.0` exact while unit-weight Cauchy combination surfaces pre-existing `pval_global` floating-point drift (`0.00118`) as `<= 0.000402` on `strata_key` (`<= 1e-6` on `auto`). The persistent 8-slot hugepage arena speeds up megascale runs `1.20x–2.08x` while modestly raising median peak RSS on `mixed_6w` (`690.59 -> 877.90 MiB`), `300k × 120d (K=35, p=10)` (`1639.3 -> 1763.6 MiB`), and mean peak RSS on `Kong auto` (`1457.89 -> 1554.83 MiB`), while cutting peak RSS on `500k` (`-250 MiB`), `2.0M` (`-451 MiB`), `300k × 250d` (`-239` to `-419 MiB`), and `backed hi500` (`4009.3 -> 561.4 MiB`, `7.14x` lower).
- **Honest v1.1.0 tradeoffs:** Removing cross-gene pooling in `pval`/`stratum_pval` and adding protective CR2 variance calibration eliminates severe heteroscedastic, longitudinal, and cross-stratum false-call inflation while preserving `0` false calls across all `11/11` `Kong 5x` depth nulls, cutting `Kong 10-perm` (`22.9 -> 4.9`), `Kong missing-stromal` (`27.25 -> 0.90`), `Pancreas 28` worst split (`191 -> 8`), and `Pancreas 4v4` (`30.67/114 -> 0.0/0`), and keeping `w4b` asymmetric PCR at `0`; mild expected tradeoffs under exact unpooled `p_own` and CR2 include `t_3 1v6` heavy-tailed FWER (`0/30 -> 6/30`, mean `0.27` FP/run; Gaussian `1v6` stays `0/30`), `t_3` outlier `D=12` (`0/15 -> 1/15`; `t_3` log-dose `D=12` improves `3/15 -> 2/15`), `real_airway_2v2_6` mean calls (`1,928.33 -> 1,344.83`), `real_schurch_1v6_10` mean TP (`926.9 -> 924.8`; `2v2` improves `1,206.2 -> 1,225.2`), `Muscat raw DB union TPR` (`0.5517 -> 0.4310`, while `AUPRC` rises `0.9326 -> 0.9410`), `Airway` discoveries (`4,482 -> 4,102` paired, `1,873 -> 1,402` unblocked), `Schurch` AUROC (`0.9275 -> 0.9239`, while TPR rises `0.7805 -> 0.7876` and `AUCC@500` rises `0.8405 -> 0.8422`), `mixed_6w` bulk peak RSS (`308.25 -> 694.83 MiB`, `2.25x`), modest wall overhead on `Kong auto` (`11.23 -> 13.54 s`) and `200k`/`1.0M` (`15.10 -> 21.09 s`, while high-`D`/high-`p` megascale `300k x 250d`, `300k p=10`, and `2M x 500d p=8` run `1.07x–1.67x` faster at `-200` to `-1,838 MiB` lower RAM), and headroom-gated backed streaming speeding up `1.1M` (`2.67x`) and `350k` (`1.78x`) at higher working RAM (`2935` / `1195 MiB`) while the `100k` overflow (`>255`) backed fallback runs slower (`7.372 -> 12.896 s`, `4012 MiB` peak RSS).
- **Honest v1.0.0 tradeoffs & `basis="auto"` scope:** `basis="auto"` discovers discrete expression-gap states directly from the raw count matrix; pass `basis="X_pca"` (or another continuous embedding) when resolving gapless opposing continuous trajectories or condition-shifted rare populations without shared non-DE markers. Venter's shortest-interval mode initializer keeps extreme one-sided DE asymmetry calibrated through 45% (`3.73%` FDP at 40%, `5.57%` FDP at 45%; unsupervised centering remains unidentifiable past 50%). Under `t_3` heavy-tailed log-dose covariates at small sample sizes (`D = 6`), `2/15` runs show false calls (`0/15` on outlier covariates, `0/30` on `t_3 1v6`, and `3/15` vs `6/15` at `D = 12`). Honest tradeoffs versus `v0.11.0` on `Pancreas Unseen 21` (median `0.0`, worst `37 -> 111`), `Pancreas 4v4` (`13.50 -> 30.67`), `TMS` 5-perm (`3.0 -> 186.8`), `Kong` 10-perm (`7.9 -> 22.9`), `Schurch WT5` (`0 -> 16`), `mixed_6w` wall time (`3.74s -> 4.94s` at `-108 MB` RAM), and `AUCC@500` ranking against `edgeR-QLF` on `Kong`/`Wilk`/`Haber` are documented in the release benchmark report.
- **Backed streaming temp spill & continuous-covariate leverage tradeoffs (v0.10.0):** `RowWindows` writes a temporary unlinked spill file in `$TMPDIR` (~3 B/nnz for UMI counts; checked up front for >= 2x free disk headroom before spooling, falling back cleanly if space is tight). Because the reference-level-invariant effective-donor factor projects `u = (I - P_X0) x1` without restricting to two unique levels, strongly skewed or single-outlier continuous covariates (e.g., 6-sample log-dose or single-outlier leverage designs) also engage mild Kish damping (`s_arm_inv > 1`), reducing heavy-tailed null false alarms alongside moderate-signal recall; on unbalanced single-pair partially paired cohorts (`1 pair + 1 stim + 6 ctrl`), mild unequal-arm leverage slightly trims borderline calls (Kang 1-pair 706 to 620) while preserving full power on balanced partially paired random-intercept designs.
- **Runtime & memory tradeoffs:** v0.9.0 resolves the v0.8.0 `strata_key=` memory overhead via streaming state accumulation (3,009.7 to 916.9 MB on 200d x 20ct x 10k) and accelerates million-cell `log1p`/`normalize_total` UMI recovery 57.2x–75.6x via C++ (`umi_rows_c`); on 1M x 20k 30-nnz/cell binary inputs, streaming cuts peak RSS by 195.5 MB (796.7 to 601.2 MB) with a 0.42 s wall tradeoff (1.06 to 1.48 s).
- **Large-atlas scaling notes:** In the batched run, v0.6.1 hit the 1,200 s cap on 500k D=200 K=40 while v0.7.0 took 65.6 s; the 122.3 to 95.7 s pair is a dedicated same-container run (10,043 to 10,047 MB), and smaller-state 1M/2M fixtures sit within 2-run range (bench JSON records spread 0.0 for n < 3 runs).
- **Open constants & geometry scope:** Isocline v1.2.0 preserves the `9/11` retired legacy empirical constants (`0` new constant cliffs added; 3,394 Python AST numeric literals across `src/isocline/*.py`) and all multi-stage heuristic gates; only `2` open empirical items remain (`state_geometry.py` gap-search grid constants and `evidence.py` variance-prior kernel width `WIDTH`), both documented in the release constant-cliff audit.

---
