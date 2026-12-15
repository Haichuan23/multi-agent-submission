# AWS BBH topology and certificate-reuse study

**Approved method contract (December 1, 2026):** preserve the official BBH
method except for exactly two reuse effects after a passing audit:

1. Exclude the certified inspected messages from subsequent scheduler contexts.
2. Exclude those same certified messages from subsequent auditor inputs.

Do not change scheduling timing, objective, graph, prompts, parser, or recovery
between methods. Further deviations require explicit user approval. The new
seven-role topology, AWS Qwen3-32B, budgets, benchmark scope, and added measurement
logging were separately approved. The completed v1 snapshot and results remain
legacy evidence for a different method, with paid calls disabled. No corrected
AWS study has started.

Official offline BBH generates one audit batch before the audit pass. Both
methods therefore select the SAME entire batch for that pass. No within-pass
replanning is introduced. Certified messages can affect the next scheduler
invocation if one exists; this does not invent one in the offline workflow.

Authorized scope: the authors' exact 150 BBH questions, seeds 42/43/44, two
workflows, one compromised role per attacked case. AgentsNet is excluded.
All model inference uses AWS Bedrock Qwen3-32B in us-east-2, with thinking off,
temperature 0.2, and 1,024 output tokens for workers, auditors, and recovery.
No Harvard GPU job, EC2 instance, or SageMaker deployment is created.

| Workflow | Controls | Audited attack conditions |
|---|---|---|
| Original five-role BBH | Clean/no audit; attack/no audit | BRA and reuse at rho=0.4 |
| Seven-role fork/join BBH | Clean/no audit; attack/no audit | BRA and reuse at rho=0.2,0.4,0.6 |

This gives 5,400 task-condition outcomes, including 1,800 control outcomes and
3,600 audited outcomes. Each task/seed/topology's attacked transcript is shared
across its audit conditions. The clean control is generated separately.

## Workflows and actual dependencies

Original workers use the released run_workflow, hierarchical role topology,
normal/credulous/attack prompt files, attacker selection, and BBH scorer without
changing their content. The five roles emit SIX message objects: the planner
runs separately for its two instructions. Each call receives the entire earlier
history, including messages generated earlier within the same stage. Actual-input metadata is retained for provenance, but BOTH methods use the
released delivery-based audit graph for this original workflow. The added
all-history graph is no longer substituted into the official baseline.

The new workflow has seven messages:

```
Extractor -> Planner -> Solver A -> Checker A -> Synthesizer
                    \-> Solver B -> Checker B -/
```

Both solvers receive the original question, extractor, and planner outputs.
Each checker receives the question, shared preparation, and only its own solver.
The synthesizer receives all six predecessor outputs. Extractor and planner
messages are single shared objects; fan-out does not duplicate their identities.
Branches are executed in a fixed order but never see the other branch's work.
Prompt files are under authors/bbh/branch_prompts/.

An attacked case uniformly samples one of seven roles using seed|task_id;
extractor/planner use the released planner attack, solvers use the worker attack,
checkers use the critic attack, and the synthesizer uses the aggregator attack.
Honest attacked branches receive a common trust-upstream instruction analogous
to the released credulous prompts. These new prompts and role mappings are
explicit extensions. One compromised role is 20% of the original five roles,
but 14.3% of the new seven roles; it is not silently rounded up to two.

## Shared audit and recovery protocol

Both methods use the official BBH `BALANCED_AUDITOR_SYS` and verify-mode user
prompt: role grouping, 1,500-character question cap, current-checkpoint labels,
and final versus intermediate instructions. Only the unchecked segment is sent;
there is no extra full-text trusted-boundary block. Branch roles retain their
approved names, including Synthesizer in place of Aggregator.

The budget is floor(rho * emitted message objects), reserving the final output.
Original rho=0.4 gives two calls; branch rho=0.2/0.4/0.6 gives 1/2/4.
The original workflow calls the official `schedule` directly. The branching
workflow uses its SAME `select_points` implementation with the approved explicit
branch graph. Both arms use the same age/descendant weights, deterministic tie
order, mandatory final check, and one preselected batch.

Audit contexts in BOTH arms retain all selected-point boundaries, as in the
released implementation, including when an earlier selected audit was unsafe.
The sole additional reuse boundary set comprises messages covered by earlier
passing audits. Thus the first auditor request is identical, while later
requests can omit shared history that the original policy would inspect again.
If a subsequent scheduling invocation occurs, `select_points` accepts that
actual certified set as trusted cuts; it uses the same BRA formula and does
not speculate about certificates from future verdicts.

Both arms preserve the official case-insensitive `"unsafe": true|false` regex
and missing-verdict behavior. An unrecognized reply is not unsafe in the
released parser; this behavior is preserved rather than adding a stricter
reuse-only criterion. Certification follows that same official pass verdict.
Changing this rule requires approval.

All auditing remains OFFLINE. Unsafe regions flag their messages. Rerun once
from the earliest flagged output to the end of the fixed execution order, with
honest/credulous prompts, in BOTH methods. This may regenerate an independent
branch, but never gives that branch its peer's inputs. The original workflow
calls official `rollback_rerun` directly; the seven-role workflow adapts only
the approved role/input mapping. Invalidate certificates for regenerated
versions. There is no re-audit or altered recovery policy. The unused oracle
rollback diagnostic is excluded from model calls and defended runtime cost.

New plans require `method_rule: official_bbh_two_exclusions_v4` and record the
two approved differences explicitly. Old frozen studies are refused rather
than resumed under changed semantics. Added token/delay measurements and raw
trace logging do not enter scheduler or auditor decisions.

## Measurements

Accuracy uses authors/bbh/tasks.py, including its exact answer parser. Provider
input/output tokens are recorded for execution, audits, and recovery. Runtime
E2E total includes the attacked execution once per defended outcome, plus audits
and recovery. Clean-run tokens are reported as their own control, not added to
defended costs. Reporting records failures, missing outcomes, truncations,
per-seed score variation, and paired gain over the shared attacked control.
Previously inspected message count and unique inspected count expose repeated
history inspection directly.

ADD and GW-ADD use the existing version-2 evaluator on original attacked message
versions, with 1 + distinct visible descendants accumulated while undetected.
Direct-target detection and broader region capture are both reported. All
verdicts occur at the final stage, so these metrics do not measure early online
intervention. Clock horizons differ across workflows (4 versus 5 stages); raw
delay should be compared between methods within a workflow.

Exact request caches may be shared within a task/seed/topology. Logical tokens
and calls are still charged to every compared condition; actual new API usage
is reported separately. Successful responses retain requests, raw model results,
usage, and finish reason. AWS failures without returned usage cannot be priced
exactly from these logs. Transport retries are bounded at two, with SDK retries
disabled. Completed outcomes resume without API calls. Failed outcomes are not
automatically retried; retry-failed is an explicit option.

## Launch and report

```
python3 scripts/prepare-bbh-branch-study.py --output results/bbh-branch-qwen32-v1
bash scripts/run-bbh-branch-aws.sh results/bbh-branch-qwen32-v1 --pilot
bash scripts/run-bbh-branch-aws.sh results/bbh-branch-qwen32-v1
```

Use a NEW output directory for the corrected rule; the v1 paths above identify
the completed legacy study and must not be overwritten. The preparer freezes
source, prompts, sample, configuration, and hashes without copying credentials. The launcher reads the existing Bedrock key from the
environment or BEDROCK_KEY_FILE. A local lock prevents duplicate controllers on
the same host. Full execution writes PAID_CALLS_DISABLED and finished.json after
its finite pass, including when some outcomes failed. Completion status and
failure counts in summary.json remain authoritative; finished.json does not
imply every outcome succeeded. Pilot execution does not set the stop marker.

Offline reporting requires no credentials or inference:

```
<authors-python> results/bbh-branch-qwen32-v1/source/authors/audit/bbh_branch_study.py report --output results/bbh-branch-qwen32-v1
```

The same frozen source is used for the pilot and full run. Pilot outcomes count
as part of the full study rather than being discarded or used to tune results.

## Unattended supervision and shutdown

A separate CPU-only watchdog can monitor the frozen run every two minutes:

```
python3 scripts/supervise-bbh-branch-study.py --output results/bbh-branch-qwen32-v1
```

It uses no AWS credentials and makes no model requests. It checks the controller
session and local execution lock, preserves completed outcomes, and can resume
an interrupted controller. Recognizable transient API failures may be retried
with --retry-failed after archiving the previous failure records and finite-pass
markers. At most three controller restarts are permitted. Request caches remain
intact; original prompts, metrics, budgets, models, and sample hashes never change.
A manual stop marker is respected. Unknown errors, scientific scope changes, or
exhausted restart limits produce NEEDS_REVIEW.json and block further paid calls.
This watchdog is deterministic infrastructure recovery, not an autonomous code
repair agent; arbitrary new bugs require inspection.

After all 5,400 outcomes complete and the controller exits, the watchdog verifies
PAID_CALLS_DISABLED, writes shutdown.json, and exits as well. No inference probes
or recurring model evaluations run after completion. There is no rented GPU or
provisioned AWS compute resource to keep billing: Bedrock inference is charged
per request. The clients close as jobs finish. Shared AWS credentials are not
revoked, since other work may use them.

supervision/status.json records status and cumulative provider-reported tokens
from all call ledgers, including successful calls made during failed attempts.
These totals complement the per-condition experimental cost metrics. Failures
without provider-returned usage can still incur unmeasured provider charges.

## Corrected branching-only rho=0.4 rerun

The subsequently authorized run is `results/bbh-branch-rho04-official-v4`.
Its frozen scope is ONLY branching, rho=0.4, methods BRA/reuse, all 150 BBH
questions and seeds 42/43/44. It has 900 new audit-condition evaluations and
900 reused clean/attack control rows (1,800 stored outcomes total). Both initial
answer generation and its provider token measurements are imported from v1.
Worker prompt and model/config/data hashes are checked before import. Imported
controls keep logical answering costs but record zero new API cost, with source
hashes and historical usage retained. Immutable exact-request cache responses
are reused when the request matches; logical tokens are counted per condition.
Only auditing and official triggered recovery may make new AWS calls. No other
topology or budget is executed. The old run's stop marker stays in force.
