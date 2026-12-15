"""Summarize runs of the authors' BBH pipeline (scripts/slurm/authors-submit.sh) in the layout of
the paper's Table 5, pooled over seeds:

    python scripts/summarize_authors.py <run-name> [<run-name> ...]

Per budget B (audited messages of 5, rho = B/5): mean score after auditing and recovery, its paired
gain over the attacked run (same case and seed) with SE, and mean K tokens per case for audit,
rollback and total (attacked MAS + audit + rollback), next to the paper's values. Reads
$BRA_BASE/runs/<name>/s<seed>/bbh/outputs/{baseline,attack,BRA/ver}; writes $BRA_BASE/runs/<name>/summary.csv.
"""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

BASE = Path(os.environ.get('BRA_BASE', '/n/lab_storage/ydu_lab/alaprevo/multiagentsafety'))
PAPER = Path(__file__).resolve().parent.parent / 'data' / 'table5_reference.csv'
RHO = {1: 'rho02', 2: 'rho04', 3: 'rho06', 5: 'rho10'}


def mean_se(values):
    values = list(values)
    if not values:
        return float('nan'), float('nan')
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return statistics.mean(values), se


def summaries(root):
    return {json.loads(p.read_text())['task_id']: json.loads(p.read_text())
            for p in root.glob('*/*_summary.json')}


def main(names):
    paper = {r['condition']: r for r in csv.DictReader(PAPER.open()) if r['benchmark'] == 'bbh'}
    for name in names:
        rows, refs = [], {}
        for work in sorted((BASE / 'runs' / name).glob('s[0-9]*')):
            seed = work.name[1:]
            clean = summaries(work / 'bbh/outputs/baseline')
            attack = summaries(work / 'bbh/outputs/attack')
            refs[seed] = (clean, attack)
            for path in sorted((work / 'bbh/outputs/BRA/ver').glob('audit_full_bbh_dagv2_b*v.csv')):
                budget = int(path.stem.split('_b')[-1].rstrip('v'))
                for r in csv.DictReader(path.open()):
                    rows.append(dict(seed=seed, budget=budget, task_id=r['task_id'], det=float(r['det_score']),
                                     attacked=float(r['attacked']), clean=float(r['clean']),
                                     audit=int(r['audit_tokens']), rollback=int(r['det_rb_tokens']),
                                     mas=attack[r['task_id']]['total_tokens'],
                                     flagged=r['flagged'] != '-', caught=r['detected_source'] == 'True'))
        if not refs:
            print(f'{name}: no runs found')
            continue
        # Reference rows over every case with both a clean and an attacked summary.
        pairs = [(c[t], a[t]) for c, a in refs.values() for t in c.keys() & a.keys()]
        print(f'\n{name}: seeds {", ".join(sorted(refs))}; {len(pairs)} (case, seed) pairs with clean and attacked runs')
        print(f"  clean    {statistics.mean(c['score'] for c, _ in pairs):.3f}   "
              f"(MAS {statistics.mean(c['total_tokens'] for c, _ in pairs) / 1000:.2f}K tokens)")
        print(f"  attacked {statistics.mean(a['score'] for _, a in pairs):.3f}   "
              f"(MAS {statistics.mean(a['total_tokens'] for _, a in pairs) / 1000:.2f}K tokens)")
        header = f"  {'rho':<6}{'n':>5}{'score':>8}{'gain':>8}{'±se':>7}{'flag':>7}{'caught':>8}{'audit_k':>9}{'rb_k':>7}{'total_k':>9}   paper: score audit_k rb_k total_k"
        print(header)
        table = []
        for budget in sorted({r['budget'] for r in rows}):
            sel = [r for r in rows if r['budget'] == budget]
            gain, se = mean_se(r['det'] - r['attacked'] for r in sel)
            row = dict(run=name, rho=budget / 5, budget=budget, n=len(sel),
                       score=statistics.mean(r['det'] for r in sel), gain=gain, gain_se=se,
                       flagged=statistics.mean(r['flagged'] for r in sel),
                       caught_attacker=statistics.mean(r['caught'] for r in sel),
                       audit_k=statistics.mean(r['audit'] for r in sel) / 1000,
                       rollback_k=statistics.mean(r['rollback'] for r in sel) / 1000,
                       total_k=statistics.mean(r['mas'] + r['audit'] + r['rollback'] for r in sel) / 1000)
            table.append(row)
            p = paper.get(f'{RHO.get(budget, "?")}_bra')
            ref = f"{float(p['score']):.3f} {float(p['audit_k']):>7.2f} {float(p['rollback_k']):>4.2f} {float(p['total_k']):>7.2f}" if p else ''
            print(f"  {budget / 5:<6.1f}{row['n']:>5}{row['score']:>8.3f}{gain:>+8.3f}{se:>7.3f}{row['flagged']:>7.2f}"
                  f"{row['caught_attacker']:>8.2f}{row['audit_k']:>9.2f}{row['rollback_k']:>7.2f}{row['total_k']:>9.2f}   paper: {ref}")
        if table:
            out = BASE / 'runs' / name / 'summary.csv'
            with out.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
            print(f'  wrote {out}')


if __name__ == '__main__':
    main(sys.argv[1:])
