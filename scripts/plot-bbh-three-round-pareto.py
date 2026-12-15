#!/usr/bin/env python3
"""Plot observed accuracy/audit-cost tradeoffs on identical completed cases."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True,help='Study directory')
parser.add_argument('--ci-data',type=Path,help='Frozen paired bootstrap results, including accuracy and audit-token CIs')
args=parser.parse_args();root=args.output.resolve();plan=json.loads((root/'plan.json').read_text())
if args.ci_data:
    confidence=json.loads(args.ci_data.read_text())
    points=[]
    for row in confidence['results']:
        accuracy=row['metrics']['accuracy'];cost=row['metrics']['audit_tokens']
        points.append(dict(method=row['method'],budget=row['budget'],n=row['n_cases'],accuracy=accuracy['estimate'],audit_tokens=cost['estimate'],accuracy_ci=accuracy['ci95'],audit_tokens_ci=cost['ci95']))
    for point in points:
        point['pareto_optimal']=not any(other['accuracy']>=point['accuracy'] and other['audit_tokens']<=point['audit_tokens'] and (other['accuracy']>point['accuracy'] or other['audit_tokens']<point['audit_tokens']) for other in points)
    figdir=root/'figures';figdir.mkdir(exist_ok=True)
    metadata=dict(created_at=datetime.now(timezone.utc).isoformat(),planned_outcomes=plan['expected_audited_outcomes'],common_case_count=confidence['matched_question_seed_cases'],common_cases=confidence['cases'],points=points,confidence_level=confidence['confidence_level'],bootstrap_method=confidence['method'],bootstrap_repetitions=confidence['repetitions'],confidence_source=str(args.ci_data.resolve()),interpretation='Vertical error bars: mean logical audit token cost 95% CI. Accuracy is plotted as a point estimate without error bars. Curves connect budget settings; no interpolation claimed feasible.')
else:
    conditions=[(ratio,method) for ratio in plan['ratios']['branch'] for method in plan['methods']]
    snapshot={};completed=failed=0
    for seed in plan['seeds']:
        for task in plan['task_ids']:
            case={}
            for ratio,method in conditions:
                path=root/('s'+str(seed))/'branch'/task/(method+'_rho'+str(round(ratio*100))+'.json')
                if not path.exists():continue
                row=json.loads(path.read_text())
                if row.get('status')=='complete':case[(ratio,method)]=row;completed+=1
                else:failed+=1
            if len(case)==len(conditions):snapshot[(seed,task)]=case
    if not snapshot:raise SystemExit('No common completed cases across all methods and budgets')
    points=[]
    for ratio,method in conditions:
        rows=[case[(ratio,method)] for case in snapshot.values()]
        points.append(dict(method=method,budget=ratio,n=len(rows),accuracy=statistics.mean(r['score'] for r in rows),audit_tokens=statistics.mean(r['tokens']['audit']['total_tokens'] for r in rows)))
    for point in points:
        point['pareto_optimal']=not any(other['accuracy']>=point['accuracy'] and other['audit_tokens']<=point['audit_tokens'] and (other['accuracy']>point['accuracy'] or other['audit_tokens']<point['audit_tokens']) for other in points)
    figdir=root/'figures';figdir.mkdir(exist_ok=True)
    metadata=dict(created_at=datetime.now(timezone.utc).isoformat(),completed_outcomes=completed,planned_outcomes=plan['expected_audited_outcomes'],failed_outcomes=failed,common_case_count=len(snapshot),common_cases=[dict(seed=s,task_id=t) for s,t in snapshot],points=points,interpretation='Maximize accuracy, minimize average logical audit tokens. Curves connect budget settings; outlined points are the global nondominated set among measured settings. No interpolation is claimed feasible.')
(figdir/('pareto-ci-data.json' if args.ci_data else 'pareto-data.json')).write_text(json.dumps(metadata,indent=2)+'\n')
with (figdir/('pareto-ci-data.csv' if args.ci_data else 'pareto-data.csv')).open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(8.2,5.6),layout='constrained')
styles={'bra':dict(color='#d87525',linestyle='--',marker='s',markersize=6,label='Original BRA'),'bra_reuse':dict(color='#2166ac',linestyle='-',marker='o',markersize=10,markerfacecolor='white',markeredgewidth=2,label='Reuse')}
for method in ('bra','bra_reuse'):
    values=sorted((p for p in points if p['method']==method),key=lambda p:p['budget'])
    ax.plot([p['accuracy'] for p in values],[p['audit_tokens'] for p in values],linewidth=2,**styles[method])
    for point in values:
        if args.ci_data:
            a=point['accuracy'];y=point['audit_tokens'];alo,ahi=point['accuracy_ci'];ylo,yhi=point['audit_tokens_ci']
            assert alo<=a<=ahi and ylo<=y<=yhi
            ax.errorbar(a,y,yerr=[[y-ylo],[yhi-y]],fmt='none',ecolor=styles[method]['color'],alpha=.6,capsize=3,elinewidth=1.1,zorder=1,label='_nolegend_')
        reuse=method=='bra_reuse'
        ax.annotate('budget '+format(point['budget'],'.1f'),(point['accuracy'],point['audit_tokens']),xytext=(10,-16 if reuse else 10),textcoords='offset points',ha='left',va='center',fontsize=10,color=styles[method]['color'])
frontier=[p for p in points if p['pareto_optimal']]
ax.set_xlabel('Accuracy on BBH Benchmark',labelpad=12)
ax.set_ylabel('Average Token Cost',labelpad=10)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
xs=[p['accuracy'] for p in points];ys=[v for p in points for v in p.get('audit_tokens_ci',[p['audit_tokens']])]
span=max(max(xs)-min(xs),.02)
ax.set_xlim(max(0,min(xs)-span*.25),min(1,max(xs)+span*.7))
ax.set_ylim(max(0,min(ys)-(max(ys)-min(ys))*.18),max(ys)+(max(ys)-min(ys))*.2)
ax.grid(alpha=.18,linewidth=.7);ax.set_axisbelow(True)
handles,labels=ax.get_legend_handles_labels()
fig.legend(handles=handles,loc='outside lower center',frameon=False,fontsize=11,ncol=2)
fig.suptitle('Accuracy and Token Cost Tradeoff',fontsize=15,fontweight=400)
for extension in ('png','pdf','svg'):
    fig.savefig(figdir/(('accuracy-audit-pareto-ci.' if args.ci_data else 'accuracy-audit-pareto.')+extension),dpi=200,facecolor='white')
plt.close(fig)
print(json.dumps({k:metadata[k] for k in ('planned_outcomes','common_case_count','points')},indent=2))
print(figdir/('accuracy-audit-pareto-ci.png' if args.ci_data else 'accuracy-audit-pareto.png'))
