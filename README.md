# Efficient Monitoring of Inter-Agent Messaging

This is the codebase for our system class project on budgeted runtime auditing of LLM multi-agent systems. Our main BBH experiments use Qwen3-32B via AWS Bedrock. The [agent-credit branch](https://github.com/Haichuan23/multi-agent-submission/tree/agent-credit) has separate instructions.

- **Reuse auditing (BBH, AWS):** Install the dependencies, set your AWS Bedrock API key, and run the paired BRA and BRA-reuse experiments. See the [experiment instructions](docs/bbh-branch-study.md) and [three-round study](docs/bbh-three-round-full-study.md).

  ```bash
  pip install -r scripts/authors-requirements.txt
  export STUDY_PYTHON="$(command -v python)"
  read -rs -p 'AWS Bedrock API key: ' AWS_BEARER_TOKEN_BEDROCK; export AWS_BEARER_TOKEN_BEDROCK; echo
  python scripts/prepare-bbh-branch-study.py --output results/reuse
  bash scripts/run-bbh-branch-aws.sh results/reuse
  ```

  Add `--limit 1 --seeds 42` to the preparation command for a small paid test. The three-round study requires previously saved run artifacts.

- **Multiple auditing tiers (BBH):** Install with `pip install -e .`, serve the Qwen3-4B worker and Qwen3-1.7B/14B auditors using vLLM, and set `BRA_PORT_worker`, `BRA_PORT_small`, and `BRA_PORT_large` to their respective ports. Run:

  ```bash
  bra-audit run --config configs/tiers-main-cal.yaml --output results/tiers --benchmark bbh --limit 0
  ```

  See the [auditor-tier instructions](docs/auditor-tiers.md) for calibration and Slurm execution.
