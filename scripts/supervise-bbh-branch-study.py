#!/usr/bin/env python3
"""Supervise the finite AWS BBH study without changing its scientific protocol.

No credentials or inference are used by this monitor. It can restart a stopped
controller or retry bounded transient infrastructure failures, but never edits
prompts, metrics, source, budgets, or benchmark selection.
"""
import argparse
import fcntl
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
ATTEMPT_SCRIPT = ROOT/'scripts/run-bbh-branch-attempt.sh'
TRANSIENT = ('ratelimiterror', 'apiconnectionerror', 'apitimeouterror', 'timeouterror',
             'internalservererror', 'serviceunavailable', 'connection reset',
             'connection refused', 'temporary failure in name resolution',
             'server disconnected', 'resource temporarily unavailable')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def scan(output):
    plan = json.loads((output / 'plan.json').read_text())
    counts = Counter()
    problems = []
    ledger_tokens = 0
    ledger_calls = 0
    for path in output.glob('s*/*/*/*.json'):
        row = json.loads(path.read_text())
        if 'status' not in row:
            continue
        counts[row['status']] += 1
        if row['status'] != 'complete':
            problems.append(dict(path=str(path.relative_to(output)), status=row['status'], error=row.get('error','')))
    # Cumulative provider usage includes successful responses from failed attempts.
    for path in output.glob('s*/*/*/*.calls.jsonl'):
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # concurrent final line may still be being written
            if not event['cache_hit']:
                ledger_tokens += event['total_tokens']
                ledger_calls += 1
    return dict(expected=plan['expected_outcomes'], counts=dict(counts), problems=problems,
                provider_reported_tokens=ledger_tokens, successful_provider_calls=ledger_calls)


def retryable(problems):
    failures = [problem for problem in problems if problem['status'] != 'blocked']
    return bool(failures) and all(any(word in problem['error'].lower() for word in TRANSIENT) for problem in failures)


def session_active(name):
    return subprocess.run(['tmux','-L','networkproject','has-session','-t',name],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode == 0


def controller_locked(output):
    import fcntl
    identity = hashlib.sha256(str(output).encode()).hexdigest()
    with open('/tmp/bbh-branch-study-' + identity + '.lock','a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def start_controller(output, session, retry):
    command = ['bash', str(ATTEMPT_SCRIPT), str(output)]
    if retry:
        command.append('--retry-failed')
    subprocess.run(['tmux','-L','networkproject','new-session','-d','-s',session] + command,
                   cwd=str(ROOT),check=True)


def archive_retry(output, problems, attempt):
    archive = output/'supervision'/('before-retry-' + str(attempt))
    archive.mkdir(parents=True,exist_ok=False)
    for problem in problems:
        source = output/problem['path']
        target = archive/problem['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(str(source),str(target))
    for name in ('PAID_CALLS_DISABLED','finished.json'):
        source = output/name
        if source.exists():
            source.replace(archive/name)


def step(output, session, state, max_restarts):
    status = scan(output)
    status.update(updated_at=timestamp(), restarts=state.get('restarts',0))
    active = session_active(session) or controller_locked(output)
    if active:
        state['missing_checks'] = 0
        status['state'] = 'running'
        return status, False
    complete = status['counts'].get('complete',0)
    if complete == status['expected']:
        (output/'PAID_CALLS_DISABLED').write_text('All planned outcomes complete. No further paid calls.\n')
        status['state'] = 'complete_paid_calls_disabled'
        atomic_json(output/'shutdown.json', status)
        return status, True
    # Respect manually placed stop markers; only a known finite-pass marker with
    # retryable infrastructure errors may be archived under the new authorization.
    marker = output/'PAID_CALLS_DISABLED'
    if marker.exists() and not ((output/'finished.json').exists() and retryable(status['problems'])):
        status['state'] = 'stopped_needs_review'
        atomic_json(output/'NEEDS_REVIEW.json',status)
        return status, True
    state['missing_checks'] = state.get('missing_checks',0) + 1
    if state['missing_checks'] < 2:
        status['state'] = 'confirming_controller_exit'
        return status, False
    exit_file = ROOT/'logs'/(session+'.exit')
    exit_code = exit_file.read_text().strip() if exit_file.exists() else None
    # Unexplained code errors and invalid model verdicts need inspection, not a
    # blind replay. Missing exit status or TERM/KILL can be routine interruptions.
    routine_exit = exit_code in (None,'137','143','-9','-15')
    safe_retry = retryable(status['problems'])
    unknown_problem = bool(status['problems']) and not safe_retry
    if unknown_problem or (not routine_exit and not safe_retry) or state.get('restarts',0) >= max_restarts:
        status.update(state='stopped_needs_review',controller_exit=exit_code)
        marker.write_text('Supervision stopped: inspection required before more paid calls.\n')
        atomic_json(output/'NEEDS_REVIEW.json',status)
        return status, True
    attempt = state.get('restarts',0) + 1
    archive_retry(output,status['problems'],attempt)
    if exit_file.exists():
        exit_file.replace(output/'supervision'/('before-retry-'+str(attempt))/'controller.exit')
    start_controller(output,session,safe_retry)
    state.update(restarts=attempt,missing_checks=0)
    status.update(state='restarted',restarts=attempt,retried_transient_failures=safe_retry)
    return status, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--session',default='bbh-branch-qwen32-v1')
    parser.add_argument('--interval',type=int,default=120)
    parser.add_argument('--max-restarts',type=int,default=3)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--attempt-script',type=Path,default=ATTEMPT_SCRIPT)
    args=parser.parse_args()
    globals()['ATTEMPT_SCRIPT'] = args.attempt_script.resolve()
    output=args.output.resolve()
    lock_id=hashlib.sha256(str(output).encode()).hexdigest()
    supervisor_lock=open('/tmp/bbh-branch-supervisor-'+lock_id+'.lock','a')
    try:
        fcntl.flock(supervisor_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('This study already has a supervisor on this host.')
    supervision=output/'supervision'
    supervision.mkdir(exist_ok=True)
    state_path=supervision/'state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    digest=hashlib.sha256((output/'plan.json').read_bytes()).hexdigest()
    if state.get('plan_sha256',digest) != digest:
        raise SystemExit('Experiment plan changed; supervision requires review.')
    state['plan_sha256']=digest
    while True:
        status,done=step(output,args.session,state,args.max_restarts)
        atomic_json(state_path,state)
        atomic_json(supervision/'status.json',status)
        print(json.dumps(status),flush=True)
        if done or args.once:
            break
        time.sleep(max(10,args.interval))


if __name__=='__main__':
    main()
