# Data and study design

## Public inputs

The main experiment uses six dataset families in two public repositories. An archive is identified by its commit and its entire set of uncompressed files. Consult upstream documentation for data terms and attribution before reuse or redistribution.

| Local name | Public revision | Files | Uncompressed bytes |
|---|---|---:|---:|
| `data/apache.zip` | [ApacheJIT at ddfd547](https://github.com/hosseinkshvrz/apachejit/tree/ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5) | 62 | 137,498,830 |
| `data/benchmark.zip` | [Large Defect Prediction Benchmark at 0d40a69](https://github.com/awsm-research/Large-Defect-Prediction-Benchmark/tree/0d40a69f047d4f508f92e196b514a47bfa653da1) | 245 | 518,191,227 |

For manual retrieval use the [ApacheJIT ZIP](https://codeload.github.com/hosseinkshvrz/apachejit/zip/ddfd547ff8e3d3725f6a1fd0f177c0ebe085a4b5) and [benchmark ZIP](https://codeload.github.com/awsm-research/Large-Defect-Prediction-Benchmark/zip/0d40a69f047d4f508f92e196b514a47bfa653da1). Preserve the original ZIP comment. The compressed archive hash may vary with a generated root directory or compression settings. The original byte hashes are recorded in [sources.json](../config/sources.json). The checker authenticates the commit in the ZIP comment, strips one common path component, checks every regular member in [apache.csv](../config/apache.csv) and [benchmark.csv](../config/benchmark.csv), and rejects duplicates, missing files, unexpected files and changed bytes. It reads decompressed bytes as a stream. Empty directory records are ignored. The only input to the modeling scripts is a pair of verified ZIPs.

## Cohort construction

[corpora.py](../experiments/main/corpora.py) contains the complete project and release lists, file selection, features and split order. The train and calibration groups are disjoint from the replay inputs by the versioned IDs defined there. Some software entities recur across versions. A random subset of 128 potential inputs is drawn without replacement from each test partition. The six families have different outcome definitions and should be interpreted accordingly.

| Family | Contexts | Outcome, split and source |
|---|---:|---|
| ApacheJIT | 7 | Commit-level `buggy`. Sort by author time and commit ID. Use the first 60% to train, the following 15% to calibrate, and draw from the last 25%. Use `la` through `asexp`. [MSR data paper](https://doi.org/10.1145/3524842.3527996) and [data record](https://doi.org/10.5281/zenodo.5907847). |
| JIRA | 7 | File-level `RealBug`. Use the three listed releases in order. Restrict predictors to `CountDeclMethodPrivate` through `MAJOR_LINE`. The labeling convention follows the [affected-release study](https://doi.org/10.1109/ICSE.2019.00075). |
| TeraPromise | 7 | Three listed releases per project, `bug > 0`, metrics `wmc` through `avg_cc`. [Project and release study](https://doi.org/10.1145/1868328.1868342). |
| Eclipse | 1 | File-level Eclipse 2.0, 2.1 and 3.0 in order. Use `post > 0` after excluding the first four columns. [Eclipse defect data](https://doi.org/10.1109/PROMISE.2007.10). |
| AEEEM | 4 | JDT, Lucene, Mylyn and PDE. Use `bugs > 0` and the 14 columns after the identifier. Stratified 60/15/25 split. [Defect prediction benchmark](https://doi.org/10.1007/s10664-011-9173-9). |
| NASA | 8 | JM1, KC1, MC1 and PC1–PC5. Use the archive's `D''` subset and a final class value of `Y` as positive. Stratified 60/15/25 split. [Static attributes](https://ieeexplore.ieee.org/document/4027145/) and [dataset quality](https://ieeexplore.ieee.org/document/6464273/). |

For release triples, fit on the first release, calibrate on the second and sample the third. For stratification, split off 40% with the block seed and divide that remainder with the next seed. Preprocessing applies a signed log transform, training medians and training-only standardization. Temporal ordering does not establish when a defect label would first become observable in an operational system.

## Reference blocks and gates

The 34 contexts cross three seeds (137, 191, 263) with three registered model families (RF, LR, GB) for 306 blocks. See [models.py](../experiments/main/models.py) for the fitted parameters, sampling and seed offsets. RF uses 96 trees and GB uses 60 stages. LR allows up to 1,000 iterations. The eight reference-family shadows use separate bootstraps. Small RF and GB models use 32 trees or stages.

Each block provides 10 target score vectors. They comprise a bootstrap refit, a fit on the first 80% of the training order, the other three learners from RF, ET, LR and GB, three interpolations that put 5%, 20% or 50% weight on the refit score, the original scorer and its square. The term `early` denotes a training-order prefix. The stratified datasets have no chronological interpretation. Each target uses its own calibration quantiles 0.05, 0.10, …, 0.95. Equal numerical thresholds may recur. All 19 scenarios are retained. The result bit is 1 when target score is at least the selected threshold. A 1 denotes a risk flag.

## Queries and baselines

[algorithms.py](../experiments/main/algorithms.py) implements the selectors, and [planner.py](../experiments/main/planner.py) implements the proposed policy. Every method uses the same stopping rule. The adaptations below borrow query-selection criteria. The original studies had their own tasks, model banks and metrics.

| Source or control | Implementation for this study |
|---|---|
| Random | Seeded order without replacement. |
| [DeepGini](https://doi.org/10.1145/3395363.3397357) | Rank the registered binary probabilities by 2p(1−p). |
| [AKH](https://doi.org/10.1609/aaai.v39i16.33848) | Prioritize mistakes made by the registered model at 0.5. This baseline receives historical defect labels. |
| [k-center greedy](https://openreview.net/forum?id=H1aIuk-RW) | Select the farthest input from the current set under Euclidean distance in transformed software features, with a seeded first input. |
| [Query by committee](https://doi.org/10.1145/130385.130417) | Vote at 0.5 using the eight shadows. Order by binary vote variance using the fixed committee. |
| [FBI and FBImax](https://ieeexplore.ieee.org/document/10201933/) | Apply expected and worst residual alternative counts over threshold hypotheses. Equations 7–8 refer to the [full derivation](https://arxiv.org/abs/2208.03169). |
| [EC²](https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf) | Select by expected surviving cross-family hypothesis mass. |
| [Generalized binary search](https://nowak.ece.wisc.edu/GBS_arxiv_v4.pdf) | Maximize p(1−p), where p is the fraction of surviving proxy cuts that block the input. The reference cuts govern stopping and the fallback when all proxies have been eliminated. |
| [DK](https://doi.org/10.4230/LIPIcs.STACS.2017.26) | Use the surviving midpoint followed by an outward scan, adapted from robust search. |
| NoShift, Median, NoEarly | Respectively remove shadow rank displacement, substitute the midpoint for the chosen pivot while retaining the original trigger, or suppress the three early checks. |

All four adaptive baselines track feasible cuts for the registered model and eight shadow rank orders. FBI, FBImax and EC² score each input using both sets. GBS splits the shadow cuts alone. They fall back to ordered search if proxy support disappears. The finite family affects prioritization. Only an observed conflicting pair can terminate an audit with evidence. The original model, input IDs and hidden target labels share a storage file for efficient evaluation. The independent interactive implementation checks that the proposed selection rule can be run with one returned bit at a time.

## Estimation

For first evidence time T, the primary statistic is the mean of the 15 discovery indicators at integer budgets 2 through 16, equivalently max(17−T, 0)/15. Use T=25 when there is no evidence within 24 calls. The main table averages all 46,512 substitutions, including observationally compatible cases. A separate conditional analysis uses the full-pool visibility flag. Controls appear in neither substitution denominator.

The primary comparison is GateScope minus FBI. Resample 29 project-name clusters with replacement 10,000 times using seed 5119. Retain all rows of a drawn cluster, including repeated dataset contexts. Normalize by the total number of drawn rows and report the 2.5th and 97.5th percentiles. The sensitivity analysis combines JDT and PDE with Eclipse for 27 clusters. The diagnostic analysis also combines Mylyn with Eclipse for 26. Repeated thresholds and method variants do not constitute independent replications.
