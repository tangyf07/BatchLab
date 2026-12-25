"""Run matched workloads. Only Python's standard library is required."""
import argparse
import csv
from pathlib import Path
import statistics
import subprocess
import random

ROOT = Path(__file__).resolve().parents[1]
WORK = {
    # requests, target requests/s (0 = burst), capacity, per-request budget in us
    'paced': (5000, 20000, 512, 100000),
    'burst': (20000, 0, 20000, 5000000),
    'overload': (20000, 0, 64, 200),
}
MODES = [(1, 0), (8, 200), (16, 500)]  # max batch, wait (us)


def run(case, mode):
    n, rate, cap, budget = WORK[case]
    batch, wait = mode
    opts = ['--requests', n, '--rate', rate, '--capacity', cap,
            '--budget-us', budget, '--batch', batch, '--wait-us', wait]
    out = subprocess.check_output([str(ROOT / 'build/bench'), *map(str, opts)],
                                  cwd=ROOT, text=True, timeout=60)
    row = next(csv.DictReader(out.splitlines()))
    if sum(int(row[k]) for k in ['ok', 'timeout', 'full', 'errors']) != n or int(row['errors']):
        raise RuntimeError(row)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeat', default=3, type=int, choices=range(1, 21))
    ap.add_argument('--out', default='results/local.csv')
    args = ap.parse_args()
    rows = []
    order = [(name, mode) for name in WORK for mode in MODES]
    rng = random.Random(2027)
    for rep in range(1, 1+args.repeat):
        rng.shuffle(order)
        for name, mode in order:
            rows.append(dict(case=name, run=rep, **run(name, mode)))
    dest = ROOT / args.out
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('case     limit wait_us  avg_batch  success/s   p99_us    ok_%  full_%  timeout_%')
    for name in WORK:
        for limit, wait in MODES:
            sub = [r for r in rows if r['case'] == name and int(r['batch_limit']) == limit
                   and int(r['wait_us']) == wait]
            def med(key):
                data = [float(r[key]) for r in sub if float(r[key]) >= 0]
                return statistics.median(data) if data else float('nan')
            def percent(key):
                return sum(int(r[key]) for r in sub)*100/sum(int(r['requests']) for r in sub)
            print(f"{name:8} {limit:5} {wait:7} {med('mean_batch'):10.2f} "
                  f"{med('success_per_s'):10.0f} {med('p99_us'):8.0f} "
                  f"{percent('ok'):7.2f} {percent('full'):7.2f} {percent('timeout'):10.2f}")
    print('CSV:', args.out)


if __name__ == '__main__':
    main()
