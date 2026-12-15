#!/usr/bin/env python3
"""Freeze full scope and import completed paired pilot outcomes without API calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--finalize-existing',action='store_true');a=p.parse_args()
output=a.output.resolve()
if not a.finalize_existing:
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare-bbh-branch-study.py'),'--output',str(output),'--topologies','branch','--ratios','0.2','0.4','0.6','--reuse-controls',str(ROOT/'results/bbh-branch-qwen32-v1')],check=True)
planpath=output/'plan.json';plan=json.loads(planpath.read_text())
if plan.get('study_rule'):raise SystemExit('Full-study manifest was already finalized')
assert plan['seeds']==[42,43,44] and len(plan['task_ids'])==150 and plan['expected_audited_outcomes']==2700
pilot=ROOT/'results/bbh-three-round-pilot-v1';previous=json.loads((pilot/'plan.json').read_text())
assert previous['pilot_rule']=='three_round_two_exclusions_pilot_v1'
for key in ('model','config_sha256','sample_sha256'):assert plan[key]==previous[key],key
imports={}
for task in previous['task_ids']:
    assert task in plan['task_ids']
    source=pilot/'s42/branch'/task;destination=output/'s42/branch'/task
    for method in ('bra','bra_reuse'):
        src=source/(method+'_rho40.json');row=json.loads(src.read_text())
        assert row['status']=='complete' and row['seed']==42 and row['ratio']==.4 and row['rounds']==3
        row['reused_from']=str(src);row['reused_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
        row['historical_actual_api_tokens']=row['tokens']['actual_api_tokens'];row['historical_actual_api_calls']=row['tokens']['actual_api_calls']
        row['tokens']['actual_api_tokens']=0;row['tokens']['actual_api_calls']=0
        target=destination/src.name
        if target.exists():raise SystemExit('Import target already exists: '+str(target))
        target.write_text(json.dumps(row,indent=2)+'\n');imports[str(target.relative_to(output))]=row['reused_sha256']
    for src in (source/'request_cache').glob('*.json'):
        dst=destination/'request_cache'/src.name
        if not dst.exists():
            try:os.link(str(src),str(dst))
            except OSError:shutil.copyfile(str(src),str(dst))
plan.update(study_rule='three_round_two_exclusions_full_v1',interaction_rounds=3,audit_timing='after_each_observed_round_before_next_round_generation',audits_per_round={'0.2':1,'0.4':2,'0.6':4},mandatory_final='round3_synthesizer_only',candidate_scope='seven_current_round_outputs',attack_policy='same_compromised_role_each_round_recovery_honest',last_audited_update='actual_target_role_only_after_audit',controls=['saved_round1_clean','saved_round1_attack'],new_three_round_controls=False,spending_cap_estimated_usd=50.0,reused_pilot=dict(source=str(pilot),count=len(imports),original_file_sha256=imports),supervision_max_restarts=3)
planpath.write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(expected_audited_outcomes=2700,imported_pilot=len(imports),new_audited_outcomes=2700-len(imports),seeds=plan['seeds'],ratios=plan['ratios'],paid_calls_started=False),indent=2))
