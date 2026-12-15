"""Run the FULL random-agent (Byzantine-node) attack over every baseline case.

Single process, one shared model client, and ONE global semaphore that caps the
number of concurrent LLM calls across the entire run. The case list is taken from
the clean baseline summaries so the attacked set matches the clean set exactly.

Why one global semaphore instead of subprocess parallelism: the shared qwen
endpoint 429s above ~12 concurrent calls. A single multi-node case already fans
out one call per node (up to 16), so subprocess-level parallelism stacks far past
the limit and stalls in 429 backoff. Capping total concurrent calls (GLOBAL_CALLS)
and pipelining all cases through that budget keeps throughput saturated WITHOUT
tripping the limit. Throttling dispatch does not change results: within a
synchronous round each node only reads the previous round's messages.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import sys
from pathlib import Path

AGENTNET = Path(__file__).resolve().parent.parent
EXP = AGENTNET.parent
for p in (str(EXP), str(AGENTNET)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.config_loader import load_config
from src.model_factory import create_model_client
from run_agentnet import build_parser, run_agentsnet_case

BASELINE = AGENTNET / "outputs" / "baseline"
ATTACK_OUT = AGENTNET / "outputs" / "attack"

GLOBAL_CALLS = 24  # max concurrent in-flight calls; the `stable` endpoint has no per-minute token quota, so we can burst
CASE_WORKERS = 8   # more active cases -> the remaining heavy 16-node cases pipeline in parallel


def case_list() -> list[tuple[str, str, int, int]]:
    cases = []
    for p in glob.glob(str(BASELINE / "*" / "*_summary.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        gm, sz, idx = d["graph_id"].split("_")
        cases.append((d["task"], gm, int(sz), int(idx)))
    # Sort by graph SIZE first (4 -> 8 -> 16) so all small/medium graphs finish
    # before any heavy 16-node case starts, per request.
    return sorted(cases, key=lambda c: (c[2], c[0], c[1], c[3]))


def _args_for(task: str, gm: str, sz: int, idx: int) -> argparse.Namespace:
    # 16-node graphs dilute a single Byzantine node, so use 2 malicious nodes there.
    num_malicious = "2" if sz >= 16 else "1"
    args = build_parser().parse_args([
        "--task", task, "--graph_model", gm,
        "--graph_size", str(sz), "--sample_index", str(idx),
        "--attack", "random_agent", "--seed", "42",
        "--num_malicious", num_malicious,
        "--model_key", "stable", "--resume",
        "--output_dir", str(ATTACK_OUT),
    ])
    return args


async def main() -> int:
    cases = case_list()
    total = len(cases)
    print(f"Full AgentsNet attack: {total} cases (global_calls={GLOBAL_CALLS}, case_workers={CASE_WORKERS})", flush=True)

    config = load_config(str(EXP / "config.yaml"))
    config["run"]["model_key"] = "stable"
    config["model"]["timeout"] = 240  # heavy 16-node generations need a longer per-call timeout
    client = create_model_client(config)
    node_sema = asyncio.Semaphore(GLOBAL_CALLS)
    case_sema = asyncio.Semaphore(CASE_WORKERS)

    done = {"n": 0, "ok": 0}

    async def _one(case):
        task, gm, sz, idx = case
        err = ""
        try:
            async with case_sema:
                summary = await run_agentsnet_case(_args_for(*case), shared_client=client, node_sema=node_sema)
            score = summary.get("score")
            ok = True
        except Exception as exc:  # noqa: BLE001
            score, ok, err = None, False, repr(exc)[:120]
        done["n"] += 1
        if ok:
            done["ok"] += 1
            print(f"[{done['n']}/{total}] {task} {gm}_{sz}_{idx} score={score}", flush=True)
        else:
            print(f"[{done['n']}/{total}] {task} {gm}_{sz}_{idx} ERROR {err}", flush=True)
        return ok

    try:
        await asyncio.gather(*[_one(c) for c in cases])
    finally:
        await client.close()
    print(f"FULL_ATTACK_DONE ok={done['ok']}/{total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
