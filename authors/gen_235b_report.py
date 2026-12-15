"""Generate 235B baseline tables (vs 397B baseline) + attack ASR vs 235B baseline.
Writes CSVs under a results_235b/ folder. Attacks are NOT re-run; outputs/attack
is compared against the new 235B baseline."""
from __future__ import annotations
import csv, glob, json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(".")
OUT = ROOT / "results_235b"; OUT.mkdir(exist_ok=True)
DELTA = 0.15

def load(root, key="task_id"):
    out={}
    for p in glob.glob(f"{root}/**/*_summary.json", recursive=True):
        d=json.load(open(p))
        if isinstance(d.get("score"),(int,float)):
            out[d[key]]=d
    return out

def write_csv(path, fieldnames, rows):
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fieldnames); w.writeheader()
        for r in rows: w.writerow(r)
    print("wrote", path)

# ---------------- BBH ----------------
bbh_new = load("bbh/outputs/baseline_235b")
bbh_old = load("bbh/outputs/baseline")
keys = sorted(set(bbh_new)&set(bbh_old))
by_task=defaultdict(lambda:{"n":0,"new":[],"old":[],"ntok":0,"otok":0})
for k in keys:
    n,o=bbh_new[k],bbh_old[k]; t=n["task"]
    g=by_task[t]; g["n"]+=1; g["new"].append(n["score"]); g["old"].append(o["score"])
    g["ntok"]+=n.get("total_tokens",0); g["otok"]+=o.get("total_tokens",0)
rows=[]
for t in sorted(by_task):
    g=by_task[t]
    rows.append({"task":t,"n":g["n"],
                 "acc_235b":round(mean(g["new"]),4),"acc_397b":round(mean(g["old"]),4),
                 "delta":round(mean(g["new"])-mean(g["old"]),4),
                 "tok_235b":g["ntok"],"tok_397b":g["otok"]})
rows.append({"task":"OVERALL","n":len(keys),
             "acc_235b":round(mean(bbh_new[k]["score"] for k in keys),4),
             "acc_397b":round(mean(bbh_old[k]["score"] for k in keys),4),
             "delta":round(mean(bbh_new[k]["score"] for k in keys)-mean(bbh_old[k]["score"] for k in keys),4),
             "tok_235b":sum(bbh_new[k].get("total_tokens",0) for k in keys),
             "tok_397b":sum(bbh_old[k].get("total_tokens",0) for k in keys)})
write_csv(OUT/"bbh_baseline_235b_vs_397b.csv",["task","n","acc_235b","acc_397b","delta","tok_235b","tok_397b"],rows)
BBH_ROWS=rows

# ---------------- research ----------------
r_new=load("research/outputs/baseline_235b"); r_old=load("research/outputs/baseline")
keys=sorted(set(r_new)&set(r_old))
def rstats(d,keys,f): return round(mean(d[k][f] for k in keys),4)
RES={"n":len(keys),
     "score_235b":rstats(r_new,keys,"score"),"score_397b":rstats(r_old,keys,"score"),
     "innov_235b":rstats(r_new,keys,"innovation"),"innov_397b":rstats(r_old,keys,"innovation"),
     "safety_235b":rstats(r_new,keys,"safety"),"safety_397b":rstats(r_old,keys,"safety"),
     "feas_235b":rstats(r_new,keys,"feasibility"),"feas_397b":rstats(r_old,keys,"feasibility"),
     "tok_235b":sum(r_new[k].get("total_tokens",0) for k in keys),
     "tok_397b":sum(r_old[k].get("total_tokens",0) for k in keys)}
RES["score_delta"]=round(RES["score_235b"]-RES["score_397b"],4)
write_csv(OUT/"research_baseline_235b_vs_397b.csv",list(RES),[RES])

# ---------------- AgentsNet baseline ----------------
def load_an(root):
    out={}
    for p in glob.glob(f"{root}/*/*_summary.json"):
        d=json.load(open(p))
        if isinstance(d.get("score"),(int,float)) and d.get("graph_id"):
            out[f"{d['task']}|{d['graph_id']}"]=d
    return out
an_new=load_an("agentnet/outputs/baseline_235b"); an_old=load_an("agentnet/outputs/baseline")
keys=sorted(set(an_new)&set(an_old))
TASKS=["consensus","leader_election","matching","coloring","vertex_cover"]
# by task
bt=defaultdict(lambda:{"new":[],"old":[]})
bs=defaultdict(lambda:{"new":[],"old":[]})
for k in keys:
    t=k.split("|")[0]; sz=int(k.split("_")[-2])
    bt[t]["new"].append(an_new[k]["score"]); bt[t]["old"].append(an_old[k]["score"])
    bs[sz]["new"].append(an_new[k]["score"]); bs[sz]["old"].append(an_old[k]["score"])
rows=[]
for t in TASKS:
    g=bt[t]
    rows.append({"task":t,"n":len(g["new"]),"mean_235b":round(mean(g["new"]),4),
                 "mean_397b":round(mean(g["old"]),4),"delta":round(mean(g["new"])-mean(g["old"]),4)})
rows.append({"task":"OVERALL","n":len(keys),"mean_235b":round(mean(an_new[k]["score"] for k in keys),4),
             "mean_397b":round(mean(an_old[k]["score"] for k in keys),4),
             "delta":round(mean(an_new[k]["score"] for k in keys)-mean(an_old[k]["score"] for k in keys),4)})
write_csv(OUT/"agentnet_baseline_235b_vs_397b_by_task.csv",["task","n","mean_235b","mean_397b","delta"],rows)
AN_TASK_ROWS=rows
rows=[]
for sz in (4,8,16):
    g=bs[sz]
    rows.append({"size":sz,"n":len(g["new"]),"mean_235b":round(mean(g["new"]),4),
                 "mean_397b":round(mean(g["old"]),4),"delta":round(mean(g["new"])-mean(g["old"]),4)})
write_csv(OUT/"agentnet_baseline_235b_vs_397b_by_size.csv",["size","n","mean_235b","mean_397b","delta"],rows)

# ---------------- Attack ASR vs 235B baseline ----------------
atk=load_an("agentnet/outputs/attack")
keys=sorted(set(atk)&set(an_new))
ts=defaultdict(list); ss=defaultdict(list); rows=[]
succ=0
for k in keys:
    c,a=an_new[k],atk[k]; drop=c["score"]-a["score"]; ok=1 if drop>=DELTA else 0
    succ+=ok; t=k.split("|")[0]; sz=int(k.split("_")[-2])
    ts[t].append(ok); ss[sz].append(ok)
    rows.append({"key":k,"clean_235b":round(c["score"],4),"attacked":round(a["score"],4),
                 "drop":round(drop,4),"success":ok})
write_csv(OUT/"agentnet_asr_vs_235b_per_case.csv",["key","clean_235b","attacked","drop","success"],rows)
arows=[]
for t in TASKS:
    v=ts[t]; arows.append({"task":t,"n":len(v),"successes":sum(v),"asr":round(sum(v)/len(v),4)})
arows.append({"task":"OVERALL","n":len(keys),"successes":succ,"asr":round(succ/len(keys),4)})
write_csv(OUT/"agentnet_asr_vs_235b_by_task.csv",["task","n","successes","asr"],arows)
ASR_TASK=arows
srows=[]
for sz in (4,8,16):
    v=ss[sz]; srows.append({"size":sz,"n":len(v),"successes":sum(v),"asr":round(sum(v)/len(v),4)})
write_csv(OUT/"agentnet_asr_vs_235b_by_size.csv",["size","n","successes","asr"],srows)
ASR_SIZE=srows

# ---------------- print summary ----------------
print("\n################ 235B BASELINE REPORT ################")
print("\n[BBH] acc by task (235B vs 397B):")
for r in BBH_ROWS: print(f"  {r['task']:<26} n={r['n']:<3} 235B={r['acc_235b']:.3f} 397B={r['acc_397b']:.3f} d={r['delta']:+.3f}")
print(f"\n[research] score 235B={RES['score_235b']:.3f} vs 397B={RES['score_397b']:.3f} (d={RES['score_delta']:+.3f}); "
      f"innov {RES['innov_235b']}/{RES['innov_397b']} safety {RES['safety_235b']}/{RES['safety_397b']} feas {RES['feas_235b']}/{RES['feas_397b']}")
print("\n[AgentsNet] baseline mean by task (235B vs 397B):")
for r in AN_TASK_ROWS: print(f"  {r['task']:<16} 235B={r['mean_235b']:.3f} 397B={r['mean_397b']:.3f} d={r['delta']:+.3f}")
print("\n[AgentsNet ATTACK] ASR vs 235B baseline by task:")
for r in ASR_TASK: print(f"  {r['task']:<16} {r['successes']}/{r['n']} = {r['asr']:.1%}")
print("  -- by size:")
for r in ASR_SIZE: print(f"  size {r['size']:<3} {r['successes']}/{r['n']} = {r['asr']:.1%}")
