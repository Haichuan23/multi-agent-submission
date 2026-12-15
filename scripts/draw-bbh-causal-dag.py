#!/usr/bin/env python3
"""Render the exact three-round response dependencies without model calls."""
import ast
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]
module=ast.parse((ROOT/'authors/audit/bbh_branch_study.py').read_text())
constants={}
for statement in module.body:
    if isinstance(statement,ast.Assign):
        for target in statement.targets:
            if isinstance(target,ast.Name) and target.id in ('ROLES','INPUTS'):
                constants[target.id]=ast.literal_eval(statement.value)
roles=constants['ROLES'];inputs=constants['INPUTS']
labels={role:role.replace('_',' ').title().replace(' A',' A').replace(' B',' B') for role in roles}
out=ROOT/'results/bbh-three-round-full-v1/figures'
lines=['digraph MAS {','graph [rankdir=TB, compound=true, newrank=true, bgcolor="white", pad="0.3", nodesep="0.45", ranksep="0.52", splines=true, fontname="DejaVu Sans", fontsize=22, label="Three-Round Causal DAG", labelloc=t];','node [shape=box, style="rounded,filled", fillcolor="#f5f8fc", color="#7086a0", fontname="DejaVu Sans", fontsize=14, margin="0.14,0.10", penwidth=1.1];','edge [color="#6f7782", arrowsize=0.65, penwidth=1.0];']
for round_id in (1,2,3):
    lines.append('subgraph cluster_r%d { label="Round %d"; fontsize=18; color="#ccd4df"; style="rounded";'%(round_id,round_id))
    for role in roles:lines.append('r%d_%s [label="%s"];'%(round_id,role,labels[role]))
    for pair in (('solver_a','solver_b'),('checker_a','checker_b')):
        lines.append('{rank=same; '+ '; '.join('r%d_%s'%(round_id,role) for role in pair)+';}')
    for target,parents in inputs.items():
        for parent in parents:lines.append('r%d_%s -> r%d_%s;'%(round_id,parent,round_id,target))
    lines.append('}')
for round_id in (2,3):
    lines.append('r%d_synthesizer -> r%d_extractor [style=invis, weight=100];'%(round_id-1,round_id))
    for role in roles:
        lines.append('r%d_%s -> r%d_%s [color="#2367b1", style=dashed, penwidth=1.2, constraint=false];'%(round_id-1,role,round_id,role))
        if role!='synthesizer':
            lines.append('r%d_synthesizer -> r%d_%s [color="#c36b24", style=dotted, penwidth=1.5, constraint=false];'%(round_id-1,round_id,role))
lines.append('legend [shape=plain, label=<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="5"><TR><TD ALIGN="LEFT"><FONT COLOR="#6f7782">Solid: within-round inputs</FONT></TD></TR><TR><TD ALIGN="LEFT"><FONT COLOR="#2367b1">Dashed blue: own previous response</FONT></TD></TR><TR><TD ALIGN="LEFT"><FONT COLOR="#c36b24">Dotted orange: previous Synthesizer</FONT></TD></TR></TABLE>>];')
lines.append('r3_synthesizer -> legend [style=invis];')
lines.append('}')
path=out/'bbh-three-round-causal-dag.dot';path.write_text('\n'.join(lines)+'\n')
for ext in ('png','svg','pdf'):
    subprocess.run(['dot','-T'+ext,'-Gdpi=160',str(path),'-o',str(path.with_suffix('.'+ext))],check=True)
print(path.with_suffix('.png'))

# Also provide a legible close-up of the exact 17 within-round dependencies.
head=lines[:3]
head[1]=head[1].replace('Three-Round Causal DAG','Causal DAG Within One Round')
one=head+['edge [color="#6f7782", arrowsize=0.75, penwidth=1.2];']
for role in roles:one.append('%s [label="%s"];'%(role,labels[role]))
for pair in (('solver_a','solver_b'),('checker_a','checker_b')):
    one.append('{rank=same; '+ '; '.join(pair)+';}')
for target,parents in inputs.items():
    for parent in parents:one.append('%s -> %s;'%(parent,target))
one.append('}')
small=out/'bbh-within-round-causal-dag.dot';small.write_text('\n'.join(one)+'\n')
for ext in ('png','svg','pdf'):
    subprocess.run(['dot','-T'+ext,'-Gdpi=180',str(small),'-o',str(small.with_suffix('.'+ext))],check=True)
