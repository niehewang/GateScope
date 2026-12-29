# Security policy

Use the repository's private vulnerability reporting option if available. Otherwise, open a public issue that only requests a private contact channel. Keep reproduction details confidential until a maintainer responds. In a private report, include the affected revision, platform, and a minimal synthetic example. Remove identifying paths, access details, personal data and real transcripts.

## Trust boundaries

* Read the code before running it. Use a clean environment with ordinary user privileges.
* Only `python -B reproduce.py fetch` requests the two upstream data archives. Run `check-data` before using manually supplied archives. Keep local inputs and generated files in directories you control.
* The two workers in the replay use separate processes on the same host. They trust the supervisor and share its operating system permissions. They provide no isolation against malicious code.
* The integrity manifest detects accidental changes to scientific inputs and code. Verify the source of the checkout separately.
* For a live service, use only systems and inputs you are authorized to test. Treat a conflicting pair as grounds for investigation. It does not establish the origin of a model.
