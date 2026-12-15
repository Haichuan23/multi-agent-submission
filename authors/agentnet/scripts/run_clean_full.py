"""Run the FULL clean (no-attack) AgentsNet baseline over every case, single
process with one shared client and a global concurrency cap. Output dir and
model are configurable so we can A/B a new model into a separate baseline dir."""
from __future__ import annotations
import argparse, asyncio, glob, json, os, sys
from pathlib import Path
AGENTNET = Path(__file__).resolve().parent.parent
EXP = AGENTNET.parent
for p in (str(EXP), str(AGENTNET)):
    if p not in sys.path: sys.path.insert(0, p)
from src.config_loader import load_config
from src.model_factory import create_model_client
from run_agentnet import build_parser, run_agentsnet_case

REF_BASELINE = AGENTNET / "outputs" / "baseline"   # case list source
OUT = Path(os.environ.get("CLEAN_OUT", str(AGENTNET / "outputs" / "baseline_235b")))
MODEL_KEY = os.environ.get("CLEAN_MODEL_KEY", "stable")
GLOBAL_CALLS = int(os.environ.get("CLEAN_GLOBAL_CALLS", "12"))
CASE_WORKERS = int(os.environ.get("CLEAN_CASE_WORKERS", "6"))

def case_list():
    cases = []
    for p in glob.glob(str(REF_BASELINE / "*" / "*_summary.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        gm, sz, idx = d["graph_id"].split("_")
        cases.append((d["task"], gm, int(sz), int(idx)))
    return sorted(cases, key=lambda c: (c[2], c[0], c[1], c[3]))

def args_for(task, gm, sz, idx):
    return build_parser().parse_args([
        "--task", task, "--graph_model", gm, "--graph_size", str(sz),
        "--sample_index", str(idx), "--attack", "none", "--model_key", MODEL_KEY,
        "--resume", "--output_dir", str(OUT),
    ])

async def main():
    cases = case_list(); total = len(cases)
    print(f"Clean baseline: {total} cases -> {OUT} (model={MODEL_KEY}, calls={GLOBAL_CALLS}, workers={CASE_WORKERS})", flush=True)
    cfg = load_config(str(EXP / "config.yaml"))
    cfg["run"]["model_key"] = MODEL_KEY; cfg["model"]["timeout"] = 300
    client = create_model_client(cfg)
    node_sema = asyncio.Semaphore(GLOBAL_CALLS); case_sema = asyncio.Semaphore(CASE_WORKERS)
    done = {"n": 0, "ok": 0}
    async def one(c):
        task, gm, sz, idx = c
        try:
            async with case_sema:
                s = await run_agentsnet_case(args_for(*c), shared_client=client, node_sema=node_sema)
            done["n"] += 1; done["ok"] += 1
            print(f"[{done['n']}/{total}] {task} {gm}_{sz}_{idx} score={s.get('score')}", flush=True)
        except Exception as e:
            done["n"] += 1
            print(f"[{done['n']}/{total}] {task} {gm}_{sz}_{idx} ERROR {repr(e)[:120]}", flush=True)
    try:
        await asyncio.gather(*[one(c) for c in cases])
    finally:
        await client.close()
    print(f"CLEAN_FULL_DONE ok={done['ok']}/{total}", flush=True)

if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
