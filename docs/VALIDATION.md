# Validation

Use a clean checkout, a separate Python 3.12.1 environment and the dependencies in [requirements.txt](../requirements.txt). Run these commands from the root. The checks require no network or data archives after dependency installation.

```text
python -B scripts/release_audit.py
python -B -m unittest discover -s tests -v
python -B reproduce.py smoke
python -B reproduce.py quick
```

The distribution check requires only the Python standard library. It compares actual files against a fixed allowlist, validates the scientific manifest and checks text, compressed results, local links, software attribution and workflow commands. The allowlist is intentionally strict. Use a fresh checkout without a local environment, downloaded data or generated outputs. The scientific runner itself allows `data/`, `work/` and virtual environments.

In a complete Git checkout, `python -B scripts/release_audit.py --history` also reads local references, annotated tags, commit headers and messages, historical paths and file contents reachable from the available references and HEAD. It rejects shallow history and reports findings by category, without echoing the matched text. This local check cannot inspect references absent from the checkout, remote settings, web pages or external files. It does not change history. A source archive without Git metadata supports the tree check only.

The exact-cost test independently solves the short decision trees and checks the recorded counts. The smoke test exercises the selection and replay code. The quick check reads the recorded numerical summaries and per-scenario stopping codes. To verify the raw trajectories, follow the [full reconstruction instructions](../README.md). The two archives are deliberately absent from automated checks.

The hash manifest identifies one scientific snapshot. Changes to the design, source or evidence require checking the numerical consequences before replacing the manifest and its digest. Preserve all alternative and control outcomes, including cases with no observed conflict. A change in a presentation file does not require new scientific results.
