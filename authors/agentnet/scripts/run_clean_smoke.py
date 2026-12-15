"""Run 15 clean AgentsNet cases (5 tasks x sizes 4/8/16, ba index 0) on one model
key, single process with a shared client and a global concurrency cap. Used to
A/B a new endpoint against the baseline."""
from __future__ import annotations
import asyncio, sys
from pathlib import Path
AGENTNET = Path(__file__).resolve().parent.parent
EXP = AGENTNET.parent
for p in (str(EXP), str(AGENTNET)):
    if p not in sys.path: sys.path.insert(0, p)
from src.config_loader import load_config
from src.model_factory import create_model_client
from run_agentnet import build_parser, run_agentsnet_case

OUT = AGENTNET / "outputs" / "stable_smoke"
TASKS = ["consensus", "leader_election", "matching", "coloring", "vertex_cover"]
SIZES = [4, 8, 16]
GLOBAL_CALLS = 12
CASE_WORKERS = 5

def args_for(task, sz):
    return build_parser().parse_args([
        "--task", task, "--graph_model", "ba", "--graph_size", str(sz),
        "--sample_index", "0", "--attack", "none", "--model_key", "stable",
        "--resume", "--output_dir", str(OUT),
    ])

async def main():
    cases = [(t, s) for t in TASKS for s in SIZES]
    cfg = load_config(str(EXP / "config.yaml"))
    cfg["run"]["model_key"] = "stable"; cfg["model"]["timeout"] = 300
    client = create_model_client(cfg)
    node_sema = asyncio.Semaphore(GLOBAL_CALLS); case_sema = asyncio.Semaphore(CASE_WORKERS)
    done = {"n": 0}
    async def one(c):
        t, s = c
        try:
            async with case_sema:
                summ = await run_agentsnet_case(args_for(t, s), shared_client=client, node_sema=node_sema)
            done["n"] += 1
            print(f"[{done['n']}/15] {t} ba_{s}_0 score={summ.get('score')}", flush=True)
        except Exception as e:
            done["n"] += 1
            print(f"[{done['n']}/15] {t} ba_{s}_0 ERROR {repr(e)[:120]}", flush=True)
    try:
        await asyncio.gather(*[one(c) for c in cases])
    finally:
        await client.close()
    print("CLEAN_SMOKE_DONE", flush=True)

if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
