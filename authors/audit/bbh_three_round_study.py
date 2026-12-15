"""Finite full-sample expansion of the approved three-round pilot."""
from __future__ import annotations
import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
AUTHORS=Path(__file__).resolve().parents[1]
if str(AUTHORS) not in sys.path:sys.path.insert(0,str(AUTHORS))
from audit import bbh_three_round_pilot as pilot
core=pilot.core
RULE='three_round_two_exclusions_full_v1'
TRANSIENT=('ratelimiterror','apiconnectionerror','apitimeouterror','timeouterror','internalservererror','serviceunavailable','connection reset','server disconnected','temporary failure')

def jobs(plan):
    for seed in plan['seeds']:
        for task in plan['task_ids']:
            for ratio in plan['ratios']['branch']:
                for method in plan['methods']:
                    yield seed,task,ratio,method

def outcome_path(output,seed,task,ratio,method):
    return output/('s'+str(seed))/'branch'/task/(method+'_rho'+str(round(ratio*100))+'.json')

def report(output):
    plan=json.loads((output/'plan.json').read_text());groups={};failed=[]
    for seed,task,ratio,method in jobs(plan):
        path=outcome_path(output,seed,task,ratio,method)
        if not path.exists():continue
        row=json.loads(path.read_text())
        if row.get('status')!='complete':failed.append(dict(path=str(path),error=row.get('error')));continue
        groups.setdefault((ratio,method),[]).append(row)
    summary=[]
    for ratio in plan['ratios']['branch']:
        for method in plan['methods']:
            rows=groups.get((ratio,method),[])
            row=dict(ratio=ratio,method=method,expected=len(plan['seeds'])*len(plan['task_ids']),completed=len(rows))
            if rows:
                row.update(accuracy=statistics.mean(r['score'] for r in rows),**pilot.aggregate_delay(rows))
                for key in ('work_tokens','total_tokens'):row[key]=statistics.mean(r[key] for r in rows)
                for category in ('audit','rollback'):row[category+'_tokens']=statistics.mean(r['tokens'][category]['total_tokens'] for r in rows)
                row['truncated_calls']=sum(r['tokens']['truncated_calls'] for r in rows)
            summary.append(row)
    result=dict(summary=summary,completed=sum(len(v) for v in groups.values()),expected=plan['expected_audited_outcomes'],failed=failed)
    core.atomic_json(output/'study-summary.json',result)
    return result

async def run(output,retry_failed=False):
    plan=json.loads((output/'plan.json').read_text())
    if plan.get('study_rule')!=RULE or plan['seeds']!=[42,43,44] or len(plan['task_ids'])!=150 or plan['ratios']['branch']!=[.2,.4,.6]:
        raise RuntimeError('Unapproved full-study scope')
    if (output/'PAID_CALLS_DISABLED').exists():raise RuntimeError('Paid calls disabled')
    identity=hashlib.sha256(str(output).encode()).hexdigest()
    lock=open('/tmp/bbh-branch-study-'+identity+'.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for relative,digest in plan['source_files'].items():
        if hashlib.sha256((output/'source'/relative).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen source changed: '+relative)
    if hashlib.sha256((output/'aws-config.yaml').read_bytes()).hexdigest()!=plan['config_sha256']:raise RuntimeError('Model configuration changed')
    records=pilot.load_sample_records(pilot.SAMPLE_PATH)
    if [r['task_id'] for r in records]!=plan['task_ids']:raise RuntimeError('Benchmark changed')
    config=pilot.load_config(output/'aws-config.yaml');semaphore=asyncio.Semaphore(8);cases=asyncio.Semaphore(4)
    spending=pilot.SpendGuard(output,plan['spending_cap_estimated_usd'],max_calls=200000)
    pending=asyncio.Queue()
    for seed in plan['seeds']:
        for record in records:pending.put_nowait((seed,record))
    async def one(seed,record):
        directory=output/('s'+str(seed))/'branch'/record['task_id']
        source=json.loads((directory/'attack.json').read_text())
        if source.get('status')!='complete' or source['seed']!=seed:raise RuntimeError('Invalid saved round-one execution')
        for ratio in plan['ratios']['branch']:
            for method in plan['methods']:
                path=outcome_path(output,seed,record['task_id'],ratio,method)
                if path.exists():
                    previous=json.loads(path.read_text())
                    if previous.get('status')=='complete':continue
                    if not retry_failed:continue
                    if not any(t in previous.get('error','').lower() for t in TRANSIENT):continue
                tracked=core.TrackedClient(config,directory,'three_round_'+method+'_rho'+str(round(ratio*100)),semaphore)
                spending.attach(tracked)
                try:
                    result=await pilot.execute_case(record,method,source,tracked,ratio=ratio,seed=seed)
                except Exception as exc:
                    result=dict(status='failed',task_id=record['task_id'],seed=seed,condition=method,ratio=ratio,error=repr(exc),tokens=tracked.totals())
                finally:await tracked.close()
                if path.exists():
                    archive=output/'supervision'/'retry-history'/str(time.time_ns())/path.relative_to(output)
                    archive.parent.mkdir(parents=True,exist_ok=True);path.replace(archive)
                core.atomic_json(path,result)
                print(json.dumps(dict(seed=seed,task=record['task_id'],method=method,ratio=ratio,status=result['status'],score=result.get('score'),error=result.get('error'))),flush=True)
    async def worker():
        while not pending.empty():
            seed,record=pending.get_nowait()
            await one(seed,record)
            pending.task_done()
    try:
        await asyncio.gather(*(worker() for _ in range(4)))
        summary=report(output)
        core.atomic_json(output/'finished.json',dict(completed_at=time.time(),completed=summary['completed'],expected=summary['expected'],failures=len(summary['failed'])))
    finally:
        (output/'PAID_CALLS_DISABLED').write_text('Finite three-round study pass ended. No further paid calls.\n')
        core.atomic_json(output/'shutdown.json',dict(stopped_at=time.time(),estimated_usd=spending.spent,paid_calls_disabled=True))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['run','report']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args();output=args.output.resolve()
    if args.action=='report':print(json.dumps(report(output),indent=2))
    else:asyncio.run(run(output,args.retry_failed))
if __name__=='__main__':main()
