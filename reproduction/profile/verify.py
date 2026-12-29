"""Independently compare new Profile forecasts against the frozen historical results."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from runtime import D, ROOT, local

metrics = ('MSE', 'MAE', 'level12', 'wave12', 'levelH', 'waveH')
spec = json.loads(local(D / 'reports/datasets.json').read_text())
tolerance = 1e-6


def digest(path):
    h = hashlib.sha256()
    with local(path).open('rb') as f:
        for data in iter(lambda: f.read(4 << 20), b''):
            h.update(data)
    return h.hexdigest()


def check_frozen():
    for line in local(D / 'source.sha256').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if digest(D / name) != expected:
            raise ValueError(f'Frozen input changed: {name}')


def rows(p):
    with local(p).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_rows(p, data):
    with local(p).open('x', newline='') as f:
        w = csv.DictWriter(f, list(data[0]))
        w.writeheader()
        w.writerows(data)


def collect(run, tasks=None, save=False):
    tasks = list(spec) if tasks is None else tasks
    rd = local(run) / 'results'
    reference = {(r['task'], int(r['H'])):r for r in rows(D/'reference.csv')}
    if len(reference) != 30: raise ValueError('Expected 30 archived rows')
    actual, comparison, grouped, audits = [], [], [], []
    for n in tasks:
        rr = rows(rd / f'{n}.csv')
        audit, = rows(rd / f'{n}.audit.csv')
        if audit['task'] != n or int(audit['channels']) != spec[n]['columns']:
            raise ValueError('Incorrect channel coverage: '+n)
        if not (0 <= float(audit['scorer_gap']) < 1e-9 and
                0 <= float(audit['prefix_gap']) < 1e-4 and
                0 <= float(audit['feedback_gap']) < 1e-10):
            raise ValueError('Numerical or causal check failed: '+n)
        audits.append(audit)
        if [int(r['H']) for r in rr] != spec[n]['horizons']:
            raise ValueError('Wrong horizon coverage: '+n)
        for r in rr:
            h = int(r['H'])
            expected = reference[n,h]
            origins = spec[n]['end_test'] - spec[n]['first'] - h + 1
            if r['task'] != n or r['arm'] != 'Profile' or not int(r['count']) == origins == int(expected['count']):
                raise ValueError('Origin mismatch: '+n)
            row = dict(task=n, H=h, count=origins)
            for key in metrics:
                value, ref = float(r[key]), float(expected[key])
                if not math.isfinite(value+ref): raise ValueError('Non-finite: '+n)
                row[key] = value
                row['reference_'+key] = ref
                row['abs_gap_'+key] = abs(value-ref)
            comparison.append(row)
            actual.append(r)
        grouped.append(dict(task=n, count=sum(int(r['count']) for r in rr),
                            **{k:statistics.fmean(float(r[k]) for r in rr) for k in metrics}))
    gaps = {k:max(r['abs_gap_'+k] for r in comparison) for k in metrics}
    summary = dict(arm='Profile', tasks=len(grouped), rows=len(actual),
                   cases=sum(row['count'] for row in grouped),
                   macro={k:statistics.fmean(row[k] for row in grouped) for k in metrics},
                   max_abs_gap=gaps, tolerance=tolerance, passed=max(gaps.values()) <= tolerance)
    if len(tasks) == 9 and (len(actual) != 30 or summary['cases'] != 191596):
        raise ValueError('Full benchmark coverage check failed')
    if save:
        save_rows(rd / 'profile_lengths.csv', actual)
        save_rows(rd / 'profile_tasks.csv', grouped)
        save_rows(rd / 'profile_comparison.csv', comparison)
        save_rows(rd / 'profile_checks.csv', audits)
        with local(rd / 'profile_summary.json').open('x') as f:
            json.dump(summary, f, indent=2)
            f.write('\n')
    print(json.dumps(summary, indent=2), flush=True)
    if not summary['passed']: raise ValueError('Historical tolerance exceeded')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default=str(D), help='Run directory relative to the repository root')
    ap.add_argument('--save', action='store_true', help='Write new summary files, refusing overwrites')
    ap.add_argument('--tasks', nargs='+', choices=spec)
    args = ap.parse_args()
    check_frozen()
    collect(args.run, args.tasks, args.save)
