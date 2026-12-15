#!/usr/bin/env python3
"""Freeze the authorized BBH study without credentials, network calls, or GPUs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--topologies', nargs='+', choices=['original','branch'], default=['original','branch'])
parser.add_argument('--ratios', nargs='+', type=float)
parser.add_argument('--reuse-controls', type=Path)
parser.add_argument('--limit',type=int,default=0)
parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
args = parser.parse_args()
if args.ratios is not None and (len(set(args.ratios)) != len(args.ratios) or any(not 0 < r <= 1 for r in args.ratios)):
    raise SystemExit('Provide distinct audit ratios in (0,1].')
output = args.output.resolve()
if output.exists():
    raise SystemExit('Use a new output directory: source and scope must be frozen once.')
output.mkdir(parents=True)
source = output / 'source'
# Copy content only: ACL/xattr copying is unsupported on some shared mounts.
for directory, subdirs, filenames in os.walk(str(ROOT/'authors')):
    subdirs[:] = [name for name in subdirs if not
                  (name in ('data','__pycache__','.aws','.git') or name.startswith(('outputs','cache')))]
    relative = Path(directory).relative_to(ROOT/'authors')
    destination = source/'authors'/relative
    destination.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        if filename.endswith(('.py','.md','.yaml','.json','.txt')):
            shutil.copyfile(str(Path(directory)/filename), str(destination/filename))
data = source/'authors/bbh/data'
data.mkdir(parents=True)
shutil.copyfile(str(ROOT/'authors/bbh/data/bbh_sample150.jsonl'), str(data/'bbh_sample150.jsonl'))
shutil.copyfile(str(ROOT/'configs/bbh-branch-aws.yaml'), str(output/'aws-config.yaml'))
files = {}
for path in sorted(source.rglob('*')):
    if path.is_file():
        files[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
sample = ROOT/'authors/bbh/data/bbh_sample150.jsonl'
records = [json.loads(line) for line in sample.read_text().splitlines() if line.strip()]
if args.limit: records=records[:args.limit]
plan = dict(created_at=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
    base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(ROOT),universal_newlines=True).strip(),
    source_files=files, task_ids=[record['task_id'] for record in records],
    sample_sha256=hashlib.sha256(sample.read_bytes()).hexdigest(),
    config_sha256=hashlib.sha256((output/'aws-config.yaml').read_bytes()).hexdigest(),
    seeds=args.seeds, topologies=args.topologies,
    ratios={topology: args.ratios if args.ratios is not None else ([0.4] if topology=='original' else [0.2,0.4,0.6]) for topology in args.topologies},
    methods=['bra','bra_reuse'], controls=['clean','attack'],
    model='qwen.qwen3-32b', region='us-east-2', delay_metrics_version=2,
    selection_rule='official_bbh_batch', audit_input_rule='official_bbh_region_only_v2',
    branch_bra_rule='official_bbh_batch_on_branch_graph_v3',
    method_rule='official_bbh_two_exclusions_v4',
    approved_reuse_differences=['exclude_certified_from_scheduler_contexts', 'exclude_certified_from_auditor_inputs'],
    branch_auditor='official_bbh_verify', branch_recovery='earliest_flag_suffix',
    original_worker_messages=6, branch_worker_messages=7, malicious_roles_per_case=1,
    expected_outcomes=0, expected_audited_outcomes=0,
    audit_timing='offline_after_execution', recovery='earliest_flag_suffix_no_reaudit',
    graph=dict(original='official_delivery_graph',branch='approved_explicit_inputs'),
    compute='AWS_Bedrock_inference_no_GPU_jobs')
plan['expected_audited_outcomes'] = len(records)*len(plan['seeds'])*sum(2*len(plan['ratios'][topology]) for topology in plan['topologies'])
plan['expected_outcomes'] = plan['expected_audited_outcomes'] + len(records)*len(plan['seeds'])*len(plan['topologies'])*2
if args.reuse_controls:
    previous = args.reuse_controls.resolve()
    previous_plan = json.loads((previous/'plan.json').read_text())
    for key in ('sample_sha256','config_sha256','model'):
        if previous_plan[key] != plan[key]:
            raise SystemExit('Cannot reuse controls with different '+key)
    # Worker prompts must be identical. Audit code is intentionally corrected.
    for relative,digest in files.items():
        if '/prompts/' in relative or '/branch_prompts/' in relative:
            if previous_plan['source_files'].get(relative) != digest:
                raise SystemExit('Worker prompt changed: '+relative)
    control_hashes={}
    linked_cache_files=0
    for seed in plan['seeds']:
        for topology in plan['topologies']:
            for record in records:
                relative=Path('s'+str(seed))/topology/record['task_id']
                srcdir,dstdir=previous/relative,output/relative
                dstdir.mkdir(parents=True,exist_ok=True)
                for condition in ('clean','attack'):
                    src=srcdir/(condition+'.json')
                    row=json.loads(src.read_text())
                    if row.get('status')!='complete' or row['seed']!=seed or row['topology']!=topology:
                        raise SystemExit('Invalid control: '+str(src))
                    row['reused_from']=str(src)
                    row['reused_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
                    row['historical_actual_api_tokens']=row['tokens']['actual_api_tokens']
                    row['tokens']['actual_api_tokens']=0
                    row['tokens']['actual_api_calls']=0
                    (dstdir/(condition+'.json')).write_text(json.dumps(row,indent=2)+'\n')
                    control_hashes[str(relative/(condition+'.json'))]=row['reused_sha256']
                cache=dstdir/'request_cache'
                cache.mkdir(exist_ok=True)
                # Cache files are immutable exact-request responses. Linking them
                # avoids duplicate calls; only NEW files are written by this run.
                for src in (srcdir/'request_cache').glob('*.json'):
                    dst=cache/src.name
                    try:
                        os.link(str(src),str(dst))
                    except OSError:
                        shutil.copyfile(str(src),str(dst))
                    linked_cache_files+=1
    plan['reused_controls']=dict(source=str(previous),count=len(control_hashes),
        original_file_sha256=control_hashes,exact_request_cache_files=linked_cache_files)
(output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({key:plan[key] for key in ['host','expected_outcomes','model','seeds','ratios']},indent=2))
print('Frozen source:',source)
