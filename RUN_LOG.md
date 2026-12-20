# RUN_LOG

Ledger of the jobs submitted in this project (see CLAUDE.md, "Job receipts and RUN_LOG.md").
The tables between the `run-log` markers are rewritten by `python3 update_run_log.py` from the
`submissions.json` receipts, `generation.json` records and status files in the `results/`
folders. Objectives already in a table are kept, so a missing one can be filled in by hand.
Paths are relative to the project root. Times are UTC.

<!-- run-log:updated 2026-12-20T16:53:00.916767+00:00 -->

## Jobs

<!-- run-log:jobs:begin -->
| Submitted (UTC) | Job | By | Step | Host | Calculation | Objective | Status | Outputs |
|---|---|---|---|---|---|---|---|---|
| 2026-12-17 22:49 | 29641758 | user | 01_generate_structures | LPO | host_relax | relax host LPO structure | PENDING | — |
| 2026-12-19 13:19 | 29769838 | user | 01_generate_structures | LPO | host_relax_admm | prelim relaxation of pristine at HSE06 lvl of theory | COMPLETED | summary.json, relaxed.hdf5, trajectory.hdf5 |
| 2026-12-20 16:48 | 29865396 | user | 03_relax_pdos | LPO | Li_i_00_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:49 | 29865399 | user | 03_relax_pdos | LPO | Li_i_02_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:49 | 29865401 | user | 03_relax_pdos | LPO | Li_i_05_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:52 | 29865511 | user | 03_relax_pdos | LPO | Li_i_00_admm | (not recorded: fill in) | PENDING | — |
| 2026-12-20 16:52 | 29865517 | user | 03_relax_pdos | LPO | Li_i_02_admm | (not recorded: fill in) | PENDING | — |
| 2026-12-20 16:52 | 29865520 | user | 03_relax_pdos | LPO | Li_i_03_admm | (not recorded: fill in) | PENDING | — |
<!-- run-log:jobs:end -->

## Structure sets (step 1, no Slurm job)

<!-- run-log:structures:begin -->
| Created (UTC) | By | Host | Structures | Objective | Folder |
|---|---|---|---|---|---|
| 2026-12-20 16:11 | user | LPO | 9 | generate LPO structures with 1 inerstitial Li (min dist = 1 angstrom) | 01_generate_structures/results/LPO |
<!-- run-log:structures:end -->

## Notes

Free text, never touched by `update_run_log.py` (smoke tests, cancelled jobs and why, decisions).
