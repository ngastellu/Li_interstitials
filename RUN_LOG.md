# RUN_LOG

Ledger of the jobs submitted in this project (see CLAUDE.md, "Job receipts and RUN_LOG.md").
The tables between the `run-log` markers are rewritten by `python3 update_run_log.py` from the
`submissions.json` receipts, `generation.json` records and status files in the `results/`
folders. Objectives already in a table are kept, so a missing one can be filled in by hand.
Paths are relative to the project root. Times are UTC.

<!-- run-log:updated never -->

## Jobs

<!-- run-log:jobs:begin -->
| Submitted (UTC) | Job | By | Step | Host | Calculation | Objective | Status | Outputs |
|---|---|---|---|---|---|---|---|---|
<!-- run-log:jobs:end -->

## Structure sets (step 1, no Slurm job)

<!-- run-log:structures:begin -->
| Created (UTC) | By | Host | Structures | Objective | Folder |
|---|---|---|---|---|---|
<!-- run-log:structures:end -->

## Notes

Free text, never touched by `update_run_log.py` (smoke tests, cancelled jobs and why, decisions).
