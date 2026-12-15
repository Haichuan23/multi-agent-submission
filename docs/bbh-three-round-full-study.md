Full three-round branching BBH study
===================================

This expands the approved ten-question pilot to the paper's fixed 150-question BBH sample and the existing three seeds (42, 43, 44). It is not the entire upstream BBH question collection. Both BRA and BRA reuse run at budgets 0.2, 0.4, and 0.6: 450 question/seed cases per method/budget, 2,700 audited outcomes total. The 20 completed seed-42 pilot outcomes at budget 0.4 are imported, preserving logical costs and excluding their historical provider charges from new spending.

The seven-role graph, per-round inputs, fixed compromised role across rounds, official auditor wording/parser, region certificates, suffix recovery, last-audit age update, and delay metrics match the pilot. Round-one answering is imported from the saved paired attacked execution. Rounds two and three are generated separately when the actual audited histories require different outputs. Exact matching requests are cached; each arm is charged its logical usage regardless of cache hits.

At each round boundary the shared BRA scheduler chooses floor(7 * budget) current-round messages, giving 1, 2, or 4 auditor calls per round (3, 6, or 12 per outcome). The final Synthesizer is mandatory only in round 3. The batch is selected before its audits execute. Successful audits can shrink later auditor inputs within the batch; updated certificates enter scheduling at the next round boundary. Only the graph observed so far is available. No sequential within-round reselection is introduced.

This expansion adds no new scientific deviation and no new three-round clean/no-audit baselines. Imported clean records are historical one-round controls, not three-round baseline results.

All model inference is AWS Bedrock Qwen3-32B in us-east-2. The local process is an API client, with no GPU allocation. The finite study has an estimated $50 spending guard and a 200,000-response guard. These are operational limits, not an AWS invoice. On exit it disables further paid calls. A detached supervisor can restart interrupted controllers or retry explicitly recognized transient infrastructure errors at most three times. Other failures stop supervision and write NEEDS_REVIEW.json; it does not change the scientific protocol.

Artifacts: results/bbh-three-round-full-v1. Controller log: logs/bbh-three-round-full-v1.log. Monitoring: results/bbh-three-round-full-v1/supervision/status.json. Final metrics: study-summary.json. The frozen source and manifest are stored with the results.
