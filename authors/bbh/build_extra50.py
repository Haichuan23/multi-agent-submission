"""Extend the BBH base set from 100 to 150 items.

Re-pools all 27 BBH tasks from per-task parquet files, drops the 100 already in
``bbh_sample100.jsonl``, samples 50 disjoint extras (seed 42), and writes the
merged ``bbh_sample150.jsonl`` (the final test set, pointed to by
``dataset.SAMPLE_PATH``).

Raw parquets are not kept in the repo. Re-fetch them first (HuggingFace
``lukaemon/bbh``; the parquet ordering matches the original 100-sample exactly):

    .venv/bin/python -c "import json,urllib.request as u; \
      t=json.load(u.urlopen('https://huggingface.co/api/datasets/lukaemon/bbh/parquet')); \
      [u.urlretrieve(v['test'][0], f'bbh/data/{k}.parquet') for k,v in t.items()]"

then::

    python bbh/build_extra50.py
    rm bbh/data/*.parquet          # keep the data dir to just the JSONL sets
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from dataset import BBH_TASKS, build_task_records

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE100 = DATA_DIR / "bbh_sample100.jsonl"
OUT150 = DATA_DIR / "bbh_sample150.jsonl"
N_EXTRA = 50
SEED = 42


def main() -> int:
    pool = []
    for task in BBH_TASKS:
        pool.extend(build_task_records(task, data_dir=DATA_DIR))
    print(f"pooled {len(pool)} items across {len(BBH_TASKS)} tasks")

    existing = [json.loads(line) for line in BASE100.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing_ids = {r["task_id"] for r in existing}
    assert len(existing_ids) == 100, f"expected 100 base items, got {len(existing_ids)}"
    assert existing_ids <= {r["task_id"] for r in pool}, "base items are not a subset of the re-pooled set"

    remainder = [r for r in pool if r["task_id"] not in existing_ids]
    extra = random.Random(SEED).sample(remainder, N_EXTRA)
    assert {r["task_id"] for r in extra}.isdisjoint(existing_ids)

    merged = existing + extra
    assert len({r["task_id"] for r in merged}) == 100 + N_EXTRA
    with OUT150.open("w", encoding="utf-8") as handle:
        for record in merged:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"wrote {OUT150.name}: {len(merged)} items ({len(set(r['task'] for r in merged))} tasks)")
    print("extra task coverage:", dict(sorted(Counter(r["task"] for r in extra).items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
