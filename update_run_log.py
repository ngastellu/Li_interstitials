#!/usr/bin/env python3
"""Refresh RUN_LOG.md from the job receipts and outputs found in the results folders.

    python3 update_run_log.py             # rewrite the auto tables of RUN_LOG.md, print changes
    python3 update_run_log.py --dry-run   # print what would change, write nothing
    python3 update_run_log.py --no-sacct  # skip the Slurm query (statuses from files only)

Sources, searched under every step folder NN_*/results/ (see CLAUDE.md, "Job receipts"):
- submissions.json: list of receipts written by each driver's `submit` (job_id,
  submitted_utc, objective, submitted_by, ...). One table row per job.
- slurm-<jobid>[_<task>].out with no receipt for that job: a hand submission, logged as
  "unknown (no receipt)".
- pipeline.status / stage.status / summary.json / failure.json / convergence.json: the status
  of the folder's latest job. A FAILED/TIMEOUT/CANCELLED/... state from sacct overrides a stale
  status file; PENDING/RUNNING from sacct wins over the files.
- <host>/generation.json: structure sets from step 1 (no Slurm job).

Only the blocks between the run-log markers are rewritten. Objectives already in a table are
kept, so one filled in by hand survives; text outside the markers is never touched. Files
written since the previous update are listed on stdout.

Standard library only (with utils.py): runs under the plain python3 of the login node,
or locally.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from utils import sacct_states   # utils.py sits next to this script

ROOT = Path(__file__).resolve().parent
LOG = ROOT/'RUN_LOG.md'
PLACEHOLDER = '(not recorded: fill in)'
# Outputs worth naming in the table, in this order
KEY_FILES = ('summary.json', 'failure.json', 'convergence.json', 'kpoints.json', 'relaxed.hdf5',
             'pdos.hdf5', 'pdos.json', 'trajectory.hdf5')
STATUS_FILES = ('pipeline.status', 'stage.status')
SLURM_ACTIVE = {'PENDING', 'RUNNING', 'REQUEUED', 'RESIZING', 'SUSPENDED', 'CONFIGURING',
                'COMPLETING'}
SLURM_BAD = {'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED',
             'BOOT_FAIL', 'DEADLINE'}
TABLES = {
    'jobs': ['Submitted (UTC)', 'Job', 'By', 'Step', 'Host', 'Calculation', 'Objective',
             'Status', 'Outputs'],
    'structures': ['Created (UTC)', 'By', 'Host', 'Structures', 'Objective', 'Folder'],
}
KEYS = {'jobs': 'Job', 'structures': 'Folder'}   # column identifying a row across updates
UPDATED = re.compile(r'<!-- run-log:updated (\S+) -->')

TEMPLATE = """# RUN_LOG

Ledger of the jobs submitted in this project (see CLAUDE.md, "Job receipts and RUN_LOG.md").
The tables between the `run-log` markers are rewritten by `python3 update_run_log.py`.
Paths are relative to the project root. Times are UTC.

<!-- run-log:updated never -->

## Jobs

<!-- run-log:jobs:begin -->
<!-- run-log:jobs:end -->

## Structure sets (step 1, no Slurm job)

<!-- run-log:structures:begin -->
<!-- run-log:structures:end -->

## Notes

Free text, never touched by `update_run_log.py`.
"""


def warn(message):
    print('WARNING:', message)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        warn(f'cannot read {rel(path)}: {error}')
        return None


def rel(path):
    return str(path.relative_to(ROOT))


def fmt_time(value):
    """ISO 8601 string or POSIX timestamp -> 'YYYY-MM-DD HH:MM' in UTC ('' if unusable)."""
    try:
        if isinstance(value, (int, float)):
            t = datetime.fromtimestamp(value, timezone.utc)
        else:
            # fromisoformat accepts a trailing Z only from Python 3.11
            t = datetime.fromisoformat(re.sub(r'Z$', '+00:00', str(value)))
            t = t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t
        return t.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M')
    except (TypeError, ValueError):
        return ''


def step_dirs():
    return [d for d in sorted(ROOT.iterdir())
            if d.is_dir() and re.match(r'\d\d_', d.name) and (d/'results').is_dir()]


def locate(folder):
    """(step, host, calculation) of a folder under <step>/results/<host>/..."""
    parts = folder.relative_to(ROOT).parts
    return parts[0], (parts[2] if len(parts) > 2 else ''), ('/'.join(parts[3:]) or '.')


# ---------------------------------------------------------------- markdown tables

def cells(line):
    """Cells of one markdown table row; a pipe escaped as \\| stays inside its cell."""
    return [c.strip().replace('\\|', '|') for c in re.split(r'(?<!\\)\|', line.strip())[1:-1]]


def esc(text):
    return str(text).replace('\n', ' ').replace('|', '\\|').strip()


def block(name):
    return re.compile(rf'(<!-- run-log:{name}:begin -->\n)(.*?)(<!-- run-log:{name}:end -->)',
                      re.S)


def parse_table(text, name):
    """Rows already in RUN_LOG.md, as {key: {column: value}}."""
    m = block(name).search(text)
    if not m:
        raise SystemExit(f'RUN_LOG.md lacks the run-log:{name} markers; restore them first.')
    rows = [cells(l) for l in m.group(2).splitlines() if l.lstrip().startswith('|')]
    rows = [r for r in rows if not all(re.fullmatch(r':?-+:?', c) for c in r)]
    if not rows:
        return {}
    header, body = rows[0], rows[1:]
    if KEYS[name] not in header:
        warn(f'unexpected header in the {name} table; previous rows ignored')
        return {}
    return {r[header.index(KEYS[name])]: dict(zip(header, r)) for r in body
            if len(r) == len(header)}


def render_table(name, rows):
    columns = TABLES[name]
    lines = ['| '+' | '.join(columns)+' |', '|'+'---|'*len(columns)]
    lines += ['| '+' | '.join(esc(row[c]) for c in columns)+' |' for row in rows]
    return '\n'.join(lines)+'\n'


# ---------------------------------------------------------------- status

def summarize(states):
    counts = Counter(states)
    if len(counts) == 1:
        return next(iter(counts))
    return ', '.join(f'{s}×{n}' for s, n in counts.most_common())


def folder_status(folder):
    """Status word written by the job itself ('' if it has written nothing yet)."""
    for name in STATUS_FILES:
        if (folder/name).is_file():
            lines = (folder/name).read_text().strip().splitlines()
            if lines:
                return lines[-1].split(':')[0].strip()
    summary = (folder/'summary.json')
    if summary.is_file() and (read_json(summary) or {}).get('completed', True):
        return 'COMPLETED'
    if (folder/'convergence.json').is_file():
        return 'COMPLETED'
    if (folder/'failure.json').is_file():
        return 'FAILED'
    return ''


def job_status(job, folder, is_latest, slurm, previous):
    states = (slurm or {}).get(job)
    from_slurm = summarize(states) if states else ''
    if not is_latest:
        # the folder's status files describe a later job
        return from_slurm or previous or 'superseded'
    from_files = folder_status(folder)
    if states and SLURM_ACTIVE & set(states):
        return from_slurm
    if states and SLURM_BAD & set(states) and from_files != 'COMPLETED':
        return from_slurm
    if not states and previous and from_files != 'COMPLETED' and \
            SLURM_BAD & set(re.findall(r'[A-Z_]+', previous)):
        # a Slurm failure seen by an earlier update outranks a stale status file
        return previous
    return from_files or from_slurm or previous or 'submitted'


# ---------------------------------------------------------------- collection

def collect_jobs():
    """{job id: record} from the receipts, then from SLURM logs that have no receipt."""
    jobs = {}
    for step in step_dirs():
        for receipt in sorted((step/'results').rglob('submissions.json')):
            history = read_json(receipt)
            if not isinstance(history, list):
                warn(f'{rel(receipt)} is not a list of receipts; skipped')
                continue
            for entry in history:
                job = str(entry.get('job_id', '')).strip()
                if not job:
                    continue
                if job in jobs:
                    warn(f'job {job} has receipts in {rel(jobs[job]["folder"])} and '
                         f'{rel(receipt.parent)}; keeping the first')
                    continue
                jobs[job] = dict(folder=receipt.parent,
                                 submitted=fmt_time(entry.get('submitted_utc')),
                                 by=entry.get('submitted_by') or 'unknown',
                                 objective=(entry.get('objective') or '').strip())
    for step in step_dirs():
        for log in sorted((step/'results').rglob('slurm-*.out')):
            m = re.fullmatch(r'slurm-(\d+)(?:_\d+)?\.out', log.name)
            if m and m.group(1) not in jobs:
                jobs[m.group(1)] = dict(folder=log.parent, submitted=fmt_time(log.stat().st_mtime),
                                        by='unknown (no receipt)', objective='')
    return jobs


def collect_structures():
    sets = []
    for step in step_dirs():
        for record in sorted((step/'results').glob('*/generation.json')):
            g = read_json(record)
            if not isinstance(g, dict):
                continue
            n = g.get('n_structures', len(g.get('structures', [])))
            sets.append(dict(folder=record.parent, created=fmt_time(g.get('created_utc')),
                             by=g.get('submitted_by') or 'unknown', n=n,
                             objective=(g.get('objective') or '').strip()))
    return sets


def keep_objective(previous, recorded):
    """A hand-filled objective in the table wins over the receipt's."""
    old = (previous or {}).get('Objective', '')
    if old and old != PLACEHOLDER:
        return old
    return recorded or PLACEHOLDER


def new_files(since):
    """{folder: [file names]} of files under the results trees modified after `since`."""
    found = defaultdict(list)
    for step in step_dirs():
        for f in (step/'results').rglob('*'):
            if f.is_file() and f.stat().st_mtime > since.timestamp():
                found[rel(f.parent)].append(f.name)
    return found


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dry-run', action='store_true', help='print changes, write nothing')
    parser.add_argument('--no-sacct', action='store_true', help='do not query Slurm')
    args = parser.parse_args()

    text = LOG.read_text() if LOG.is_file() else TEMPLATE
    old_jobs, old_sets = parse_table(text, 'jobs'), parse_table(text, 'structures')
    m = UPDATED.search(text)
    try:
        last_update = datetime.fromisoformat(m.group(1)) if m else None
    except ValueError:
        last_update = None

    jobs = collect_jobs()
    slurm = None if args.no_sacct else sacct_states(set(jobs))
    if slurm is None and jobs and not args.no_sacct:
        print('sacct unavailable: statuses come from the status files only.')
    latest = {}   # folder -> its most recent job (Slurm IDs increase with time)
    for job, record in jobs.items():
        if record['folder'] not in latest or int(job) > int(latest[record['folder']]):
            latest[record['folder']] = job

    job_rows, changes = [], []
    for job, r in jobs.items():
        step, host, calc = locate(r['folder'])
        previous = old_jobs.get(job)
        status = job_status(job, r['folder'], latest[r['folder']] == job, slurm,
                            (previous or {}).get('Status'))
        outputs = ', '.join(f for f in KEY_FILES if (r['folder']/f).exists()) or '—'
        job_rows.append({'Submitted (UTC)': r['submitted'], 'Job': job, 'By': r['by'],
                         'Step': step, 'Host': host, 'Calculation': calc,
                         'Objective': keep_objective(previous, r['objective']),
                         'Status': status, 'Outputs': outputs})
        if previous is None:
            changes.append(f'new job {job} ({step}/{host}/{calc}): {status}')
        elif previous.get('Status') != status:
            changes.append(f'job {job} ({host}/{calc}): {previous.get("Status")} -> {status}')
    for job in old_jobs.keys() - jobs.keys():
        # keep rows whose folder has gone (moved/deleted) rather than silently losing history
        row = old_jobs[job]
        job_rows.append({c: row.get(c, '') for c in TABLES['jobs']})
        changes.append(f'job {job}: no receipt or log found any more; row kept as it was')
    job_rows.sort(key=lambda r: (r['Submitted (UTC)'], r['Job']))

    set_rows = []
    for s in collect_structures():
        folder = rel(s['folder'])
        previous = old_sets.get(folder)
        set_rows.append({'Created (UTC)': s['created'], 'By': s['by'],
                         'Host': locate(s['folder'])[1], 'Structures': s['n'],
                         'Objective': keep_objective(previous, s['objective']),
                         'Folder': folder})
        if previous is None:
            changes.append(f'new structure set {folder} ({s["n"]} structures)')
    for folder in old_sets.keys() - {r['Folder'] for r in set_rows}:
        set_rows.append({c: old_sets[folder].get(c, '') for c in TABLES['structures']})
    set_rows.sort(key=lambda r: (r['Created (UTC)'], r['Folder']))

    missing = [j for j, r in jobs.items() if r['objective'] == '' and
               keep_objective(old_jobs.get(j), '') == PLACEHOLDER]
    now = datetime.now(timezone.utc)
    text = block('jobs').sub(lambda m: m.group(1)+render_table('jobs', job_rows)+m.group(3), text)
    text = block('structures').sub(
        lambda m: m.group(1)+render_table('structures', set_rows)+m.group(3), text)
    stamp = f'<!-- run-log:updated {now.isoformat()} -->'
    text = UPDATED.sub(stamp, text) if m else text.replace('## Jobs', stamp+'\n\n## Jobs', 1)

    print('\n'.join(changes) if changes else 'No new jobs or status changes.')
    if missing:
        print(f'No objective recorded for job(s) {", ".join(sorted(missing))}: fill it in '
              'in RUN_LOG.md.')
    if last_update:
        found = new_files(last_update)
        print(f'\nFiles written since the last update ({fmt_time(last_update.timestamp())} UTC):'
              if found else '\nNo files written since the last update.')
        for folder, names in sorted(found.items()):
            shown = ', '.join(sorted(names)[:6])+(f', … (+{len(names)-6})' if len(names) > 6 else '')
            print(f'  {folder}: {shown}')
    if args.dry_run:
        print('\n--dry-run: RUN_LOG.md not written.')
    else:
        LOG.write_text(text)
        print(f'\nRUN_LOG.md updated ({len(job_rows)} jobs, {len(set_rows)} structure sets).')


if __name__ == '__main__':
    main()
