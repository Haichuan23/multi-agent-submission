# Whole-region certificate reuse

The `bra_reuse` strategy is ported from the earlier `multiagentsafety` experiment
(`docs/scheduler-ablation.md` in that workspace). It is available in the
`src/bra_audit` reconstruction runner. The authors' BBH and AgentsNet runners
under `authors/` do not yet expose this strategy; this import does not claim to
reproduce their protocol or launch a new experiment.

A successful whole-region audit certifies every output actually inspected,
including upstream history up to existing certified boundaries. Later audits
stop at those boundaries. Rejected or malformed verdicts grant no certificates.
The greedy scheduler uses a causal exposure objective: a projected certificate
can reduce subsequent exposure, but cannot erase exposure before its audit.
Runtime certificates are granted only after an actual passing verdict.

Certificates store a SHA-256 fingerprint of the output and its direct dependency
contents, the audit round, and the issuing endpoint. Recovery removes trust from
regenerated outputs and affected descendants. A stale boundary raises an error.
A certificate covers a particular output version, not future outputs of an agent.
The scheduler still fills the configured nominal audit budget; reuse reduces
repeated context inspection and changes placement, rather than automatically
reducing the number of selected audit calls.

Existing `bra`, `random`, and auditor-tier behavior is preserved. To select reuse,
set `strategy: bra_reuse` in a condition. `configs/reuse-smoke.yaml` pairs the two
strategies with the offline fixture backend:

```bash
bra-audit run --config configs/reuse-smoke.yaml --output results/reuse-smoke --limit 1
```

This is a plumbing check, not a model performance result. The port includes
branching-graph coverage, causal exposure, certificate version checking, and
recovery tests. It copies no credentials, historical result caches, paid-run
controllers, or AWS configuration.
