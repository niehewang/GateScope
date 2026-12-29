# GateScope

**Regression testing for licensed defect predictors with hidden decision thresholds**

GateScope asks whether a sequence of binary risk decisions is consistent with **one fixed threshold on registered model scores**. The test can identify a conflicting pair without learning the service's threshold. Its evidence is limited to behavior on the queried inputs. A conflict alone cannot establish model identity, authorship, license status or intent.

This repository offers an offline numerical check, synthetic interface tests, and a full reconstruction from two versioned public archives. The original training data, fitted models and access credentials are absent. Every path below is relative to this directory.

## What the test sees

A registered scorer assigns one risk score to each candidate input. The endpoint reports only **block** (1) or **pass** (0). If one low-scoring item is blocked and a higher-scoring one passes, no common threshold explains both replies. Opposite replies at equal scores are equally decisive. A budget exhausted without such a pair leaves unqueried behavior unresolved.

[GateScope](experiments/main/planner.py) uses eight shadow models to prioritize requests. The [interactive auditor](experiments/replay/auditor.py) accepts a callback for the next decision. The [deterministic test](experiments/stress/cert.py) addresses a separate question about bounded inversion span on a strict order.

## Start with the offline checks

Use CPython 3.12.1 and a clean virtual environment. In the package directory, create the environment and activate it using the appropriate command for the shell.

```text
python -m venv .venv
```

| Shell | Activate |
|---|---|
| Linux or macOS | `. .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |

```text
python -m pip install -r requirements.txt
python -B reproduce.py smoke
python -B reproduce.py quick
```

The installation step needs a package index or a local wheel cache. Both checks run offline. Use normal Python with assertions enabled. Python isolated mode must be able to import the installed libraries because the two interactive workers run with `-I`.

* **smoke** checks archive validation on artificial ZIPs, all 14 selectors on all 256 labelings of an eight-item pool, three span promises, the independent trace verifier, and a local one-bit endpoint. The endpoint test includes 192 exhaustive six-item cases and 190 synthetic subprocess cases.
* **quick** uses compact result tables in [reference](reference/) to reconstruct discovery curves for all 26 main and diagnostic policies. It independently sums paired effects over resampled clusters and verifies the two reported intervals. It checks stress, replay and small exact-cost records without training a model. It uses the saved stopping counts, so checking how the counts were obtained requires the full run.

Expected values for the 46,512 substitution scenarios are below. The denominator includes scenarios that no query policy can identify from this pool.

| Policy | Area over 2–16 requests | By 8 | By 12 | By 24 |
|---|---:|---:|---:|---:|
| GateScope | 0.531655 | 0.571272 | 0.731317 | 0.779455 |
| FBI adaptation | 0.480150 | 0.454915 | 0.679889 | 0.760814 |
| Midpoint with original trigger | 0.506254 | 0.568412 | 0.734219 | 0.778982 |
| No early checks | 0.424232 | 0.432469 | 0.737272 | 0.779197 |

The paired area difference for GateScope minus FBI is 0.051505, with a 95% percentile interval of [0.045330, 0.057127] across 29 project-name clusters. The table also shows where other rules do better at a particular budget. The full-pool visibility count is 36,628. The 11,628 compatible controls are separate from the primary denominator.

## Reconstruct from public data

```text
python -B reproduce.py fetch
python -B reproduce.py check-data
python -B reproduce.py all
```

Within the replication scripts only `fetch` connects to the network. It retrieves about 168 MB from GitHub at the commits listed in [config/sources.json](config/sources.json). Each uncompressed file is checked against its byte count and SHA-256. No extracted file is written or executed. For an offline installation, copy the two original archives to `data/apache.zip` and `data/benchmark.zip` and start with `check-data`. Details and upstream citations are in [Data and study design](docs/DESIGN.md).

The reference run used a 64-bit Windows CPU environment, two processes for the main grid and single-thread numerical libraries per process. No GPU is required. The recorded stage execution times totaled about 15 minutes, excluding environment setup, input validation and analysis. Hardware and library builds affect timing and can change floating-point tie breaks. Leave at least 4 GB of free disk space after environment installation. The original main runner checks for 3 GB free while running.

## Run selected stages

Use `python -B reproduce.py COMMAND`. The runner creates an isolated source copy and an output directory for each stage under `work/`. The stage commands automatically produce missing upstream archives, then check their hashes. No single command silently downloads missing data.

| Command | Purpose | Main files produced |
|---|---|---|
| `history` | Reconstruct exploration, schedules, planning and held-out pilot | `work/{dev,tune,plan,pilot}/out/` |
| `main` | Fit the 306 reference blocks and compare 14 policies | `work/main/out/*.npz`, `summary.csv` |
| `verify` | Reconstruct binary decisions and first conflicting pairs independently | Console verification counts |
| `summary` | Run verification and calculate primary estimates | `work/stats/paired.csv.gz`, `main.csv`, `ci.csv`, `familyci.csv` |
| `stress` | Check small exact costs, pool sizes and departures from the fixed-threshold model | `work/stress/out/{exact,scaling}.csv`, `stress.csv.gz`, `ranks.csv.gz` |
| `replay` | Recreate all 6,460 individual audits over local pipes | `work/replay/out/{audits,requests}.csv`, `verified.json` |
| `probe` | Compare 12 additional diagnostic variants on the original 306 blocks | `work/probe/out/paired.csv.gz` and per-block archives |
| `compare` | Compare split membership, decisions, paths and counts to the recorded run | Console agreement or first divergent file names |
| `deeper` | Run primary and additional analyses after all four evaluation stages | `work/stats/extended.csv`, `stress.csv`, `examples.csv`, `ties.csv` and grouped reports |
| `all` | Execute all stages, verify and compare results, and calculate path, overlap and uniqueness statistics | All of the above |

The main experiment validates six development archives, so `main` also executes `dev` if needed. The outcomes of tuning and pilot runs never set parameters dynamically. The fitted settings are explicit in the source. The individual history commands are `dev`, `tune`, `plan` and `pilot`.

To recover the cut state and query type at every budget after `summary` or `all`, run `python -B analysis/paths.py work/main/out work/stats`. See the [output guide](docs/OUTPUTS.md) for the two resulting tables and for the mapping between replay field names and release actions.

## Inspect or troubleshoot

* [Study design, data and citations](docs/DESIGN.md) identifies cohorts, leakage precautions, policy adaptations and original sources.
* [Development record](docs/HISTORY.md) separates exploratory decisions, confirmatory outcomes and subsequent challenges.
* [Output guide and audit protocol](docs/OUTPUTS.md) covers the archive schema, scoring convention, lossless CSV parsing and one-bit interaction.
* [Reference entries](docs/references.bib) supply publication metadata for methods and datasets. Cite the paper associated with this package and the upstream sources appropriate to the data and methods reused.

Each command checks `SHA256SUMS` for the scientific code, configuration, requirements and compact results. Preserve the original bytes when copying these files. The supplied Git attributes preserve the expected line endings. A successful stage writes a local receipt with source, input and output hashes. Rerunning a command reuses a completed stage after integrity checks. A partial stage or altered output stops execution. Preserve that directory for diagnosis and use a fresh working copy for a clean rerun. Summary commands regenerate derived files under `work/stats/`.

The numerical comparison intentionally checks discrete outcomes separately from elapsed times. If a platform changes a trace, inspect the named block, software versions, input split and first divergent query before comparing summary statistics. For partial investigation use `summary` or `deeper` separately. A failed trajectory comparison must remain visible in any report of the replication.

The full run also includes the path analysis above and two further checks. For split sizes, overlap and repeated responses, run `python -B analysis/cohorts.py work/main/out work/stats` after the main experiment with verified archives in `data/`. For the sensitivity analysis with one occurrence per distinct response vector per block, run `python -B analysis/unique.py work/main/out work/stats` after the full run. It checks that repeated vectors have identical stopping costs and creates `work/stats/unique.csv`.

## Repository layout

| Location | Role |
|---|---|
| [config](config/) | Archive member hashes, source revisions, parameter values and dependencies |
| [experiments](experiments/) | Data splits, scoring, selection, exact bounds and two-process replay |
| [analysis](analysis/) | Verification, paired intervals, stratified summaries and trajectory comparisons |
| [reference](reference/) | Derived stopping counts, summaries and trajectory digests |
| [docs](docs/) | Design, policy selection, [query bound](docs/theory.md), schemas and third-party references |
| [scripts](scripts/) and [tests](tests/) | Distribution checks and independent tests on synthetic inputs |

## Data and dependencies

The repository distributes no benchmark archives, source records, fitted models or endpoint logs. The compact results identify study blocks by dataset, project, model and seed. See [data provenance](docs/DESIGN.md) for the upstream archives, revisions and studies to credit. Check each provider's terms before using or sharing its materials. The packages in [requirements.txt](requirements.txt) are installed separately and retain their own terms.

Use an environment outside the checkout for distribution checks. The [validation guide](docs/VALIDATION.md) explains the offline tests, integrity checks and their limits. See [SECURITY.md](SECURITY.md) for reporting guidance.

## Citation

Cite Hewang Nie and Xuemei Yuan, *GateScope*, software, with the revision you used. [CITATION.cff](CITATION.cff) contains the software attribution. Credit the data providers and the methods you use as well.

## License

No software license has been specified for this repository.
