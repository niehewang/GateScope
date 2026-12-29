# Output guide and audit protocol

## Files and indexing

The portable runner works in `work/STAGE/` and writes results to its `out/` subdirectory. Local input manifests bind the dependency files by their SHA-256 values. Completed stages have a local receipt. The results directory should be kept with its receipt when archiving a run.

An example main archive name is `ApacheJIT_activemq_137_RF.npz`. The four fields identify a dataset, a project, a seed and a registered learner. Load arrays with `allow_pickle=False`. All input, method, alternative and scenario indices are zero based. Within a trace the count of completed calls starts at one. Scenario index `k` selects the score vector at `k // 19` and the threshold at `k % 19`.

| Main archive fields | Meaning |
|---|---|
| `ids`, `train`, `cal` | Versioned input identifiers for the pool, fitting sample and calibration sample. |
| `q`, `labels` | Transformed features and historical defect outcomes. The archived endpoint bit is separate from this label. |
| `r`, `S` | The 128 registered scores and 8 × 128 shadow scores. |
| `names`, `scores`, `cuts`, `th` | Ten target names, ten vectors of 128 scores, 19 nominal quantiles and a 10 × 19 matrix of actual cutoffs. |
| `Y`, `visible`, `auc` | A 190 × 128 response matrix, a full-pool conflict indicator for each scenario and target-level ROC areas. |
| `methods`, `trace`, `calls`, `times` | Method names, a 14 × 190 × 24 index tensor padded with −1, 14 × 190 stopping codes and elapsed seconds per shared-prefix batch. |

The first 152 scenarios are substitutions. Rows 152–170 are the original scorer and rows 171–189 its square. A stopping code of 24 means the last allowed reply exposed a conflict. A code of 25 indicates that all 24 requests were spent without evidence. Use `min(calls, 24)` for actual request counts.

## Lossless reading

An ordinary CSV parser can interpret the target name `null` as missing or convert a reply string such as `00101` to a number. Preserve both. For a CSV that has a reply field, use the following settings.

```python
import pandas as pd

table = pd.read_csv(
    "work/stats/cases.csv.gz",
    keep_default_na=False,
    na_values=[""],
    float_precision="round_trip",
    dtype={"reply": str},
)
```

For a table without a reply field, omit the dtype argument. Keep the same null and float settings. **Use the exact NPZ arrays for all witness inequalities, tie counts and threshold comparisons.** Values rounded for presentation can create or erase apparent equalities. The example below reconstructs one actual transcript and checks its pair without reading the summary table.

```python
import numpy as np

with np.load("work/main/out/ApacheJIT_activemq_137_RF.npz", allow_pickle=False) as z:
    k = 8
    method = np.flatnonzero(z["methods"] == "GateScope").item()
    indices = z["trace"][method, k]
    indices = indices[indices >= 0]
    a, c = divmod(k, 19)
    bits = z["scores"][a, indices] >= z["th"][a, c]
    assert np.array_equal(bits, z["Y"][k, indices])
    r = z["r"]
    p = indices[bits][np.argmin(r[indices[bits]])]
    n = indices[~bits][np.argmax(r[indices[~bits]])]
    assert r[p] <= r[n] and len(indices) == z["calls"][method, k]
    print(list(zip(indices.tolist(), bits.astype(int).tolist())), (int(p), int(n)))
```

For bits defined by score ≥ threshold, a compatible threshold must be strictly greater than the highest score with bit 0 and at most the lowest score with bit 1. Missing sides are unbounded. A positive witness consists of one input from each side whose registered scores violate this strict ordering. Equal scores with opposite bits are sufficient.

## Interactive replay

The auditor in [auditor.py](../experiments/replay/auditor.py) exposes `audit(r, S, ask, seed=137, B=24)`. The callback takes one pool index and returns an integer or Boolean bit. The result holds `trace`, a list of index-bit pairs, `count`, and `witness`, a pair of positive and negative indices or a null value. An inconclusive result applies only to the observed prefix.

The supervisor uses two separate local Python processes and newline-delimited standard input and output. It gives the auditor only `r`, `S`, seed and budget. It gives the gate only target scores, cutoffs and budget. Each episode arms the gate with a scenario number and starts the auditor. Every query is forwarded to the gate. Its returned bit is passed to the auditor before the next query. Only after the auditor finishes does the supervisor compare the wire transcript with the saved record. Both workers reject malformed commands and the gate rejects repeated or excess queries. The workers share host permissions. This is a functional separation test with trusted scripts.

| Result | Interpretation |
|---|---|
| `requests.csv` | One row per relayed request with observed and recorded index, bit, equality indicators and round-trip time. |
| `audits.csv` | One row per validated audit with source digest, alternative, quantile, request count, stop, pair and timings. |
| `verified.json` | Coverage totals and the digests of both logs. Accept a run only after verification completes. A raised error or `failed.json` leaves incomplete logs for diagnosis. |

The recorded run contains 83,538 requests in 6,460 audits, with 4,095 witnessed conflicts. `audit_ns` includes prior construction, selection, coordination and local pipes from the start signal to the final reply. It excludes startup, context preparation and post-hoc validation. `gate_roundtrip_ns` measures request forwarding and the return of one bit. The gate uses stored scores, so these measurements exclude remote networking and model inference.

### Reading the two witness indices

**In the replay output, `accepted_index` means blocked (1) and `rejected_index` means passed (0).** The words “accepted” and “rejected” in the original auditor docstring follow the Boolean predicate. They are reversed relative to the service's release actions. Keep the original log intact and map the fields in memory.

| Interpretation for release testing | Original column in `audits.csv` | Required reply |
|---|---|---|
| `blocked_index` | `accepted_index` | 1, flagged for review |
| `passed_index` | `rejected_index` | 0, allowed through |

```python
import pandas as pd

audits = pd.read_csv(
    "work/replay/out/audits.csv",
    keep_default_na=False,
    na_values=[""],
    float_precision="round_trip",
    dtype={"accepted_index": "Int64", "rejected_index": "Int64"},
).rename(columns={"accepted_index": "blocked_index", "rejected_index": "passed_index"})
```

The returned witness is ordered `[blocked_index, passed_index]`. The exact registered score of the blocked input must be less than or equal to that of the passed input. Both fields are empty for an inconclusive session. The same direction applies to `block` and `pass` in `work/stats/cases.csv.gz`, where the values are input identifiers. The comparison script checks this convention against the observed replies and archived scores for every replay witness.

### Reconstructing the state before each request

After `python -B reproduce.py summary`, run `python -B analysis/paths.py work/main/out work/stats`. The script reads the saved trajectories and writes `paths.csv.gz` by block and `query.csv` summed by method and query number. Each row counts live sessions before the next request. The live count is the sum of interior queries (`pivots`), checks outside the feasible interval while several cuts remain (`forced`), and checks after a unique cut remains (`singleton`). The respective conflict counts for the two types of checks are `hit1` and `hit2`. Only the 152 substitution scenarios per block enter these reports. An interior query cannot produce a conflict immediately.

## Cohort and response checks

After the main experiment, `python -B analysis/cohorts.py work/main/out work/stats` reconstructs the selected pools from the two verified archives. It checks their identifiers, labels and transformed features against each of the three reference models. The command creates three tables in `work/stats/`.

* `sizes.csv` gives the original feature dimension and split sizes per project and seed, before sampling the test pool. The script checks that sizes agree across seeds and writes one row per project within each dataset.
* `overlap.csv` counts each pool once per seed. For cross-release data it strips version prefixes and synthetic row indices before matching names. Feature matches require equality in every column after the signed log transform and training-median imputation, before standardization. The columns can overlap. The distinct count deduplicates record identifiers across seeds within a project.
* `repetitions.csv` counts repeated thresholds and repeated response vectors within each substitute across its 19 calibration levels. It also counts original and squared-score controls with unequal response vectors at a matched level. Such disagreements are possible because linear interpolation of quantiles need not commute with squaring.

## Verification levels

1. The offline tables in `reference/` contain per-scenario stopping codes and aggregate results. `paired.csv.gz` includes only block-level identifiers and derived quantities. `probe.csv.gz` and `stress.csv.gz` add diagnostic and sensitivity outcomes. `quick` reproduces all discovery rates and checks primary cluster intervals directly.
2. [verify.py](../analysis/verify.py) rebuilds the 190 response vectors in each main block, checks split disjointness, enumerates feasible cutoffs and compares every queried item with the observed prefix. It checks 813,960 method-scenario trajectories, comprising 13,190,351 requests in the recorded run.
3. [compare.py](../analysis/compare.py) compares newly generated discrete results to `reference/trajectories.csv`. Each signature includes the array name, kind, shape and byte length. Strings use ASCII-escaped JSON, integers use little-endian 32-bit storage and Booleans use one byte. Main signatures cover identities, historical labels, methods, alternative names, responses, visibility, stops and traces. Stress signatures cover methods, conditions, responses and traces. Diagnostic signatures cover method names, stops and traces. These are discrete checks. They omit floating scores and timings.
4. [summary.py](../analysis/summary.py) and [deeper.py](../analysis/deeper.py) produce full tables and selected examples. The latter includes study-specific reference assertions and stops when the expected population or selected example changes. Preserve differences and investigate the upstream block before interpreting such a failure.
