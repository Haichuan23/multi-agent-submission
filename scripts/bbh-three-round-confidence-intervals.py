#!/usr/bin/env python3
"""Paired question-cluster bootstrap intervals for the three-round BBH study."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np

METRICS=('accuracy','audit_tokens','total_tokens','delay','weighted_delay','region_delay','region_weighted_delay')

def bootstrap(numerators,denominators,repetitions=10000,seed=20261202):
    # Axis 0 is a BBH question cluster. All available seeds and conditions
    # stay together in every resample. Recompute pooled ratios, not case means.
    questions=numerators.shape[0]
    weights=np.random.default_rng(seed).multinomial(questions,np.full(questions,1/questions),size=repetitions)
    shape=numerators.shape[1:]
    totals=weights@numerators.reshape(questions,-1)
    denominators_boot=weights@denominators.reshape(questions,-1)
    samples=(totals/denominators_boot).reshape((repetitions,)+shape)
    estimates=numerators.sum(axis=0)/denominators.sum(axis=0)
    return estimates,samples

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--cohort',type=Path,help='Freeze to the exact cases in an existing plot snapshot');p.add_argument('--ci-output',type=Path,help='Write intervals to a separate JSON artifact');a=p.parse_args()
    root=a.output.resolve();plan=json.loads((root/'plan.json').read_text())
    reference=json.loads(a.cohort.read_text()) if a.cohort else None
    cohort={(row['seed'],row['task_id']) for row in reference['common_cases']} if reference else None
    conditions=[(budget,method) for budget in plan['ratios']['branch'] for method in plan['methods']]
    paired=[]
    for seed in plan['seeds']:
        for task in plan['task_ids']:
            if cohort is not None and (seed,task) not in cohort:continue
            rows=[]
            for budget,method in conditions:
                path=root/('s'+str(seed))/'branch'/task/(method+'_rho'+str(round(budget*100))+'.json')
                row=json.loads(path.read_text()) if path.exists() else None
                if not row or row.get('status')!='complete':break
                rows.append(row)
            if len(rows)==len(conditions):paired.append((seed,task,rows))
    if cohort is not None and {(seed,task) for seed,task,_ in paired}!=cohort:
        raise RuntimeError('Frozen cohort has missing or incomplete cases')
    tasks=sorted({task for _,task,_ in paired});index={task:i for i,task in enumerate(tasks)}
    if not tasks:raise SystemExit('No cases completed across every condition')
    numerators=np.zeros((len(tasks),len(conditions),len(METRICS)));denominators=np.zeros_like(numerators)
    for seed,task,rows in paired:
        for i,row in enumerate(rows):
            values=(row['score'],row['tokens']['audit']['total_tokens'],row['total_tokens'],row['delay_sum'],row['weighted_delay_sum'],row['region_delay_sum'],row['region_weighted_delay_sum'])
            counts=(1,1,1,row['malicious_message_count'],row['malicious_message_count'],row['region_malicious_message_count'],row['region_malicious_message_count'])
            numerators[index[task],i]+=values;denominators[index[task],i]+=counts
    estimates,samples=bootstrap(numerators,denominators)
    intervals=np.quantile(samples,[.025,.975],axis=0);results=[]
    for i,(budget,method) in enumerate(conditions):
        results.append(dict(budget=budget,method=method,n_cases=len(paired),metrics={metric:dict(estimate=float(estimates[i,j]),ci95=[float(v) for v in intervals[:,i,j]]) for j,metric in enumerate(METRICS)}))
    if reference:
        for row in results:
            original=next(p for p in reference['points'] if p['method']==row['method'] and p['budget']==row['budget'])
            for metric in ('accuracy','audit_tokens'):
                if not np.isclose(row['metrics'][metric]['estimate'],original[metric],rtol=0,atol=1e-10):
                    raise RuntimeError('Frozen plot estimate changed: '+metric)
    differences=[]
    for k,budget in enumerate(plan['ratios']['branch']):
        delta=samples[:,2*k+1]-samples[:,2*k];bounds=np.quantile(delta,[.025,.975],axis=0)
        differences.append(dict(budget=budget,contrast='reuse_minus_BRA',metrics={metric:dict(estimate=float(estimates[2*k+1,j]-estimates[2*k,j]),ci95=[float(v) for v in bounds[:,j]]) for j,metric in enumerate(METRICS)}))
    result=dict(created_at=datetime.now(timezone.utc).isoformat(),status='interim',confidence_level=.95,repetitions=10000,bootstrap_seed=20261202,method='paired percentile bootstrap over BBH question clusters; all available seeds retained in each cluster',matched_question_seed_cases=len(paired),question_clusters=len(tasks),cases=[dict(seed=s,task_id=t) for s,t,_ in paired],results=results,paired_differences=differences)
    if a.cohort:result['cohort_reference']=str(a.cohort.resolve())
    destination=a.ci_output if a.ci_output else root/'confidence-intervals.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2)+'\n')
    lines=['| Budget | Method | Delay (95% CI) | Descendant-weighted delay (95% CI) |','|---|---|---|---|']
    for row in results:
        cells=[]
        for metric in ('delay','weighted_delay'):
            entry=row['metrics'][metric];cells.append('{:.3f} [{:.3f}, {:.3f}]'.format(entry['estimate'],*entry['ci95']))
        lines.append('| {:.1f} | {} | {} | {} |'.format(row['budget'],'BRA' if row['method']=='bra' else 'Reuse',*cells))
    report='Updated interim results: {} matched question-seed cases, {} question clusters.\n\n'.format(len(paired),len(tasks))+'\n'.join(lines)+'\n'
    (destination.with_suffix('.md') if a.ci_output else root/'delay-confidence-intervals.md').write_text(report)
    print(report)
    print('Paired differences (Reuse minus BRA):')
    for row in differences:
        print(json.dumps(dict(budget=row['budget'],delay=row['metrics']['delay'],weighted_delay=row['metrics']['weighted_delay'])))

if __name__=='__main__':main()
