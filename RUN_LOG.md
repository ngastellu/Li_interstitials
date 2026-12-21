# RUN_LOG

Ledger of the jobs submitted in this project (see CLAUDE.md, "Job receipts and RUN_LOG.md").
The tables between the `run-log` markers are rewritten by `python3 update_run_log.py` from the
`submissions.json` receipts, `generation.json` records and status files in the `results/`
folders. Objectives already in a table are kept, so a missing one can be filled in by hand.
Paths are relative to the project root. Times are UTC.

<!-- run-log:updated 2026-12-21T17:39:24.898895+00:00 -->

## Jobs

<!-- run-log:jobs:begin -->
| Submitted (UTC) | Job | By | Step | Host | Calculation | Objective | Status | Outputs |
|---|---|---|---|---|---|---|---|---|
| 2026-12-17 22:49 | 29641758 | user | 01_generate_structures | LPO | host_relax | relax host LPO structure | PENDING | — |
| 2026-12-19 13:19 | 29769838 | user | 01_generate_structures | LPO | host_relax_admm | prelim relaxation of pristine at HSE06 lvl of theory | COMPLETED | summary.json, relaxed.hdf5, trajectory.hdf5 |
| 2026-12-20 16:48 | 29865396 | user | 03_relax_pdos | LPO | Li_i_00_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:49 | 29865399 | user | 03_relax_pdos | LPO | Li_i_02_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:49 | 29865401 | user | 03_relax_pdos | LPO | Li_i_05_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:52 | 29865511 | user | 03_relax_pdos | LPO | Li_i_00_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:52 | 29865517 | user | 03_relax_pdos | LPO | Li_i_02_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-20 16:52 | 29865520 | user | 03_relax_pdos | LPO | Li_i_03_admm | (not recorded: fill in) | CANCELLED | — |
| 2026-12-21 17:04 | 29938706 | unknown (no receipt) | 03_relax_pdos | LPO | Li_i_05_admm | (not recorded: fill in) | FAILED | — |
| 2026-12-21 17:35 | 29941599 | claude | 03_relax_pdos | LPO | Li_i_05_admm_scf | Memory/time probe: single-point HSE06(ADMM) SCF of unrelaxed Li_i_05 at 2 nodes x 8 ranks x 24 threads, to size relax_pdos runs after OOM of job 29938706 | CANCELLED | — |
| 2026-12-21 17:35 | 29941600 | claude | 03_relax_pdos | LPO | Li_i_05_admm_scf_1node | Memory/time probe: same SCF as Li_i_05_admm_scf on 1 node x 8 ranks x 24 threads; with it, separates per-rank copied from rank-distributed memory | CANCELLED | — |
| 2026-12-21 17:37 | 29941634 | claude | 03_relax_pdos | LPO | Li_i_05_admm_scf | Memory/time probe: single-point HSE06(ADMM) SCF of unrelaxed Li_i_05 at 2 nodes x 8 ranks x 24 threads, to size relax_pdos runs after OOM of job 29938706 | RUNNING | — |
| 2026-12-21 17:37 | 29941635 | claude | 03_relax_pdos | LPO | Li_i_05_admm_scf_1node | Memory/time probe: same SCF as Li_i_05_admm_scf on 1 node x 8 ranks x 24 threads; with it, separates per-rank copied from rank-distributed memory | RUNNING | — |
| 2026-12-21 17:39 | 29941743 | claude | 03_relax_pdos | LPO | Li_i_00_admm_scf | Memory/time probe: single-point HSE06(ADMM) SCF of unrelaxed Li_i_00 at 2 nodes x 8 ranks x 24 threads, second structure alongside Li_i_05 | PENDING | — |
| 2026-12-21 17:39 | 29941744 | claude | 03_relax_pdos | LPO | Li_i_00_admm_scf_1node | Memory/time probe: same SCF as Li_i_00_admm_scf on 1 node x 8 ranks x 24 threads; separates per-rank copied from rank-distributed memory | PENDING | — |
<!-- run-log:jobs:end -->

## Structure sets (step 1, no Slurm job)

<!-- run-log:structures:begin -->
| Created (UTC) | By | Host | Structures | Objective | Folder |
|---|---|---|---|---|---|
| 2026-12-20 16:11 | user | LPO | 9 | generate LPO structures with 1 inerstitial Li (min dist = 1 angstrom) | 01_generate_structures/results/LPO |
<!-- run-log:structures:end -->

## Notes

Free text, never touched by `update_run_log.py` (smoke tests, cancelled jobs and why, decisions).

- 2026-12-21: 29938706 (Li_i_05_admm, 1 node, 32 ranks x 4 threads, 500G, def-bevankir, hand
  submission without receipt) was OOM-killed after 20 min, in the first exchange-matrix build
  (sacct MaxRSS 488 GB). Memory probes with `03_relax_pdos/scf.py` (single-point SCF, per-rank
  memory log): 29941599 (2 nodes x 8x24) and 29941600 (1 node x 8x24) were cancelled while
  pending, at the user's request, to move to account def-bevankir. Resubmitted the same as
  29941634 (Li_i_05_admm_scf) and 29941635 (Li_i_05_admm_scf_1node).
