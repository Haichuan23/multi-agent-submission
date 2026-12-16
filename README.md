# Efficient Monitoring of Inter-Agent Messaging

This is the codebase for our system class project on budgeted runtime auditing of LLM multi-agent systems. Our main BBH experiments use Qwen3-32B via AWS Bedrock.

## Setup and AWS connection

From the repository root, install the dependencies and configure your AWS Bedrock API key (US East, Ohio):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/authors-requirements.txt
export STUDY_PYTHON="$(command -v python)"
read -rs -p 'AWS Bedrock API key: ' AWS_BEARER_TOKEN_BEDROCK; export AWS_BEARER_TOKEN_BEDROCK; echo
export LLM_API_KEY="$AWS_BEARER_TOKEN_BEDROCK"
export LLM_BASE_URL="https://bedrock-mantle.us-east-2.api.aws/v1"
```

## Original method (BRA)

Add the following model alias under `model.models` in `authors/config.yaml`:

```yaml
aws_qwen32:
  model_name: qwen.qwen3-32b
  disable_thinking: true
```

Generate clean and attacked BBH outputs, then run the original BRA auditor:

```bash
python authors/bbh/run_bbh.py --model_key aws_qwen32 --limit 1 --output_dir authors/bbh/outputs/baseline
python authors/bbh/run_bbh.py --model_key aws_qwen32 --limit 1 --attack random_agent --output_dir authors/bbh/outputs/attack
python authors/audit/run_audit_BBH_and_research.py --benchmark bbh --auditor_key aws_qwen32 --budget 2 --audit_mode verify --skip_oracle --all
```

Remove `--limit 1` from the generation commands to run all sampled BBH tasks. AWS inference incurs API charges.

## Our Proposed Method

- **Reuse auditing:** Run the paired BRA and BRA-reuse BBH experiments using the AWS setup above.

  ```bash
  python scripts/prepare-bbh-branch-study.py --output results/reuse
  bash scripts/run-bbh-branch-aws.sh results/reuse
  ```

  See the [experiment instructions](docs/bbh-branch-study.md) and [three-round study](docs/bbh-three-round-full-study.md). Add `--limit 1 --seeds 42` to preparation for a small paid test. The three-round study requires previously saved run artifacts.

- **Multiple auditing tiers:** Install with `pip install -e .`, serve the Qwen3-4B worker and Qwen3-1.7B/14B auditors via vLLM, and set `BRA_PORT_worker`, `BRA_PORT_small`, and `BRA_PORT_large` to their respective ports.

  ```bash
  bra-audit run --config configs/tiers-main-cal.yaml --output results/tiers --benchmark bbh --limit 0
  ```

  See the [auditor-tier instructions](docs/auditor-tiers.md) for calibration and Slurm execution.

- **Agent credit:** See the [agent-credit branch](https://github.com/Haichuan23/multi-agent-submission/tree/agent-credit) for the implementation and separate running instructions.
