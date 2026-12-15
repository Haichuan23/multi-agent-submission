Three-round branching BBH pilot
==============================

Scope: first 10 questions of the official 150-question sample, seed 42, budget 0.4, BRA and BRA reuse. This is a new multi-round scenario, not a reproduction of the released single-pass BBH experiment. All inference uses AWS Bedrock Qwen3-32B. No cluster GPU job is used.

Each round has the approved seven-role branching DAG. Round 1 uses saved attacked outputs. In rounds 2 and 3 each role sees the original question, current-round predecessors, its previous output, and the previous Synthesizer output (deduplicated). The same compromised role receives the attack prompt in each round. Recovery regenerates the already-observed suffix with honest prompts.

After each complete round, before generating the next, the shared BRA objective selects two current-round messages using only the graph observed so far. The final Synthesizer is mandatory in round 3 only. Actual audited target roles update their last-audited time. Future messages have no influence on selection. Both methods select the complete two-point batch before receiving its verdicts.

The only differences between arms are the scope of a passing certificate (endpoint for BRA, inspected region for reuse), and exclusion of those certificates from later scheduler and auditor contexts. New outputs never inherit old certificates. Both arms share the official BBH auditor wording/parser and earliest-flagged suffix recovery without re-audit. Auditor calls are evaluated in causal order. No full-text trusted-input block is added.

The saved clean/attacked controls are round-1 inputs only; they are not three-round baselines. Final BBH accuracy, logical model tokens (answering, auditing, recovery), actual new provider tokens, average detection delay, and descendant-weighted delay are retained. Delay is measured in interaction rounds after that round's audits; immediate detection has delay zero, never-detected messages accumulate through round 3. Primary alarms credit only the audited malicious target; separate region metrics credit malicious messages in a flagged region. The inherited weighted metric uses one plus the number of distinct visible descendants.

Exact-request caches are shared between paired methods to avoid paying twice for identical calls, while logical token accounting charges both arms their full request sizes. Imported round-1 answering tokens are included in logical totals. Cache hits incur no new provider tokens. Pilot spending estimates use conservative planning rates, are not an AWS invoice, and stop new requests at an estimated $1 cap. The finite process writes PAID_CALLS_DISABLED on exit and never starts the full experiment automatically.

Artifacts: `results/bbh-three-round-pilot-v1/`; launcher: `scripts/run-bbh-three-round-pilot-aws.sh`; implementation: `authors/audit/bbh_three_round_pilot.py`.
