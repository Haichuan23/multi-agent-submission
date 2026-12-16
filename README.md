# BRA-Audit with agent credit

BRA audits each task from scratch and forgets. Agent credit remembers across tasks which agent
looks compromised, and replaces that agent's turns *before* they run. Details:
[docs/credit.md](docs/credit.md).

## How credit works (`src/bra_audit/credit.py`)

Tasks run in **episodes** of 10 with the same agents. Across an episode, a ledger keeps a
suspicion score per agent:

1. **Score:** a Beta posterior over the agent's unsafe-output rate (suspicion = its mean).
2. **Update:** every audit verdict adds soft evidence to the agents whose outputs it covered,
   treating the auditor as noisy (a flag is evidence, not proof). Blame goes to the outputs the
   auditor names, or is split across the region.
3. **Decay:** each round, old evidence fades toward the prior, so trust can't be banked.
4. **Quarantine:** when one agent's suspicion leads every other's by a margin (0.05), its turns
   are written by BRA's sanitized replacement until the lead disappears.

BRA's auditor misses many attacks, and an attacker strikes every task. Quarantine stops it on
later tasks without needing another catch.

**Test attack:** one of five agents argues for a fixed wrong answer (the *decoy*) and tells later
agents it is verified.

## Results (BBH, Qwen3-4B agents)

**8B auditor**, ρ = 0.2, 1,500 tasks (`configs/credit-local-full.yaml`):

| | BRA | + credit quarantine | + random quarantine |
|---|---|---|---|
| accuracy (no attack 78.0) | 72.4 | **75.6** (p = 1e-4) | 72.8 |
| attack success | 15% | **7%** | 13% |
| tokens per task | 37.0K | **29.1K** | 35.1K |

Random quarantine doesn't help, so the gain comes from identifying the attacker. Credit also
helps at ρ = 0.4 (+4.6 points) and against a sleeper attacker (+1.9), and changes nothing with
no attacker.

**14B auditor**, ρ = 0.4, 450 tasks (`configs/credit-14b.yaml`): the 14B auditor catches 92% of
attacks, so BRA is already strong (72.4%) and credit leaves accuracy unchanged (−0.2, n.s.). It
still cuts tokens by 37% and attack success from 5.0% to 3.6%. Malicious turns go undetected
for 0.07 rounds on average instead of 0.60. 99% of quarantines hit the attacker.

**Limits:** small models, BBH only, one attacker. Quarantine needs the auditor to flag the
attacker at least once, and assumes a trusted replacement.

## Run it

```bash
bra-audit run --config configs/credit-smoke.yaml --output results/credit-smoke --limit 0   # offline check
SEEDS=42 sbatch --account=ACCOUNT --partition=gpu scripts/slurm-credit.sh \
  configs/credit-local-full.yaml results/credit-full 150 rho02_bra,rho02_bra_credit_quarantine
python scripts/credit-report.py results/credit-full rho02_bra rho02_bra_credit_quarantine
```
