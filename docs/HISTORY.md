# Policy selection and held-out evaluation

Only the first three experiments informed the parameters of the planner. The development and pilot results are kept separate from the 34-context confirmation. The package provides the stage implementations and a compact [history table](../reference/history.csv) with the mean area and discovery rates at 8 and 12 calls for every explored policy.

| Stage | Inputs and decision |
|---|---|
| `dev` | Groovy, Kafka and Zeppelin from ApacheJIT, seeds 31 and 47. The pool size was 256, with seven alternatives at 17 quantiles, 714 scenarios in total. Eleven policies were compared. The initial guard scheduled binary search before exterior checks. It detected 0.7997 by 12 calls, but detected none by 8. The FBI adaptation detected 0.5658 by 8. This motivated an explicit early-efficiency objective. |
| `tune` | Reuse the six development blocks. Cross 16 schedules with five tilt and selection combinations. The best fixed schedule reached area 0.5146, below the development FBI score of 0.5521. |
| `plan` | Reuse those blocks for 12 joint configurations and two additional controls. The selected joint planner reached development area 0.5961 with rho 0.85, width 0.22 and shift 1. Earlier exploration is capped at three external checks. Search switches to midpoint or outward selection after 12 calls. The original search function has other defaults, so the main experiment passes the selected values explicitly. |
| `pilot` | Test the fixed design on Spark, ZooKeeper and Derby, with seeds 101, 107 and 113 and references RF and LR. The 18 pilot blocks yielded area 0.5009 versus 0.4501 for FBI. By 12 calls DK reached 0.7058 and GateScope 0.7054. The pilot checked transfer to new projects before the main comparison. |
| `main` | Exclude all development and pilot project names. Use the same 14 policies, 34 contexts, three seeds, three reference families and primary area contrast. The sole primary interval compares GateScope with FBI on all substitutions. The control and visibility counts remain separate. |
| `stress` | Use the 34 seed-137 RF blocks. Check exact decision-tree costs, smaller prefixes, rank compression, fixed bit flips, changes in per-item routing and score rounding. The stress conditions change the contract. A witness under a mixed policy cannot identify its cause. |
| `replay` | Use those same 34 blocks for 6,460 separate process-based audits. Compare every observed bit, query index, first conflict and stop to the saved trajectories. This checks implementation equivalence on the recorded cases. |
| `probe` | Challenge the selection mechanism on all 306 blocks after the primary run. Replay eight controls plus four certificate-based schedules. The original selection rule and the primary contrast remain unchanged. |

## Interpretation of the diagnostics

The original Median variant changes the pivot yet retains the trigger based on the selected joint score. Own computes the trigger from the midpoint's own two-step score. Greedy takes positive immediate opportunities before midpoint selection. Split uses the same trigger with the most uncertain interior input. Fixed uses 0.10 as the trigger. One and Four use prefixes of the shadow bank. Half and Double rescale the 0.85 trigger factor to 0.425 and 1.7. In these variants the same three-check cap, tie seed, cut update and budget remain in force.

Cert1, Cert2 and Cert4 apply the deterministic schedule with span parameters 1, 2 and 4 to a stable sort of the complete pool. Each actual reply is checked against the original scores, including ties. Remaining budget is spent near the surviving interval. Hybrid starts with up to four recorded GateScope calls, then applies the span-2 schedule and reuses replies. Timing across one-case and shared-prefix implementations is not directly comparable.

The distinct-rank experiment in `stress` keeps the first input at each registered score. This can remove equal-score contradictions. It counts guaranteed detections only when the sequence is legal or its largest 1-before-0 distance is within the chosen span. The 55 small cases cover every n from 2 to 11 and every w from 1 through n−1. The functions named `lower` and `bound` implement one proved formula. The independent comparison uses explicit enumeration and an optimal decision-tree recursion. See the [query bound](theory.md) for the cases and their implementation.

## Comparing replications

The runner builds an input manifest for each dependent experiment. It checks the hashes of all required upstream files before use. The scripts compare discrete decisions between runs independently of local timing. The development summaries are compared at their recorded precision of eight decimal places. The compact results and trajectory digests support this comparison. Inspect the full score arrays produced by a new run to verify an individual witness.
