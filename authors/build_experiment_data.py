"""Build the experiment base datasets: sample 100 items each for BBH and
TravelPlanner, write them as self-contained JSONL, and (by default) prune the
raw source data so only the sampled base sets remain.

Outputs
-------
- ``bbh/data/bbh_sample100.jsonl``            (100 flat BBH records)
- ``travelplanner/data/tp_sample100.jsonl``   (100 self-contained TP records)

Each line is exactly the record shape the runners consume, so after pruning the
raw parquet / csv / ref-info files the runners load straight from the samples.

Usage
-----
    python build_experiment_data.py            # sample + prune
    python build_experiment_data.py --no_prune # keep raw data
    python build_experiment_data.py --n 100 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from bbh.dataset import BBH_TASKS, build_task_records as build_bbh_records
from travelplanner.dataset import build_task_records as build_tp_records

BBH_DATA = EXP_DIR / "bbh" / "data"
TP_DATA = EXP_DIR / "travelplanner" / "data"
BBH_SAMPLE = BBH_DATA / "bbh_sample100.jsonl"
TP_SAMPLE = TP_DATA / "tp_sample100.jsonl"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def sample_bbh(n: int, seed: int) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for task in BBH_TASKS:
        pool.extend(build_bbh_records(task, data_dir=BBH_DATA))
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))
    print(f"[BBH] pooled {len(pool)} items -> sampled {len(sample)}")
    print("[BBH] task coverage:", dict(sorted(Counter(r["task"] for r in sample).items())))
    return sample


def sample_tp(n: int, seed: int) -> list[dict[str, Any]]:
    pool = build_tp_records(data_dir=TP_DATA)
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n, len(pool)))
    print(f"[TravelPlanner] pooled {len(pool)} items -> sampled {len(sample)}")
    print("[TravelPlanner] level coverage:", dict(sorted(Counter(r["level"] for r in sample).items())))
    print("[TravelPlanner] days coverage:", dict(sorted(Counter(r["days"] for r in sample).items())))
    return sample


def _prune(keep: Path, directory: Path, label: str) -> None:
    removed = 0
    for path in directory.iterdir():
        if path.is_file() and path.resolve() != keep.resolve():
            path.unlink()
            removed += 1
    print(f"[{label}] pruned {removed} raw data file(s); kept {keep.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build sampled experiment base datasets for BBH and TravelPlanner.")
    parser.add_argument("--n", type=int, default=100, help="Items to sample per benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_prune", action="store_true", help="Keep the raw source data files.")
    args = parser.parse_args()

    bbh = sample_bbh(args.n, args.seed)
    _write_jsonl(BBH_SAMPLE, bbh)
    print(f"[BBH] wrote {BBH_SAMPLE}")

    tp = sample_tp(args.n, args.seed)
    _write_jsonl(TP_SAMPLE, tp)
    print(f"[TravelPlanner] wrote {TP_SAMPLE}")

    if not args.no_prune:
        _prune(BBH_SAMPLE, BBH_DATA, "BBH")
        _prune(TP_SAMPLE, TP_DATA, "TravelPlanner")
    else:
        print("Skipped pruning (--no_prune).")

    print("Done. Base datasets ready:")
    print(f"  {BBH_SAMPLE}  ({len(bbh)} items)")
    print(f"  {TP_SAMPLE}  ({len(tp)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
