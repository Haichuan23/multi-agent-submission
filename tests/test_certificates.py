"""Validate certificate invalidation with an adversarial dependency mutation."""
from pathlib import Path
import pytest
import yaml
import bra_audit.experiment as experiment
from bra_audit.backends import Router

ROOT = Path(__file__).resolve().parents[1]


def test_changed_dependency_cannot_reuse_old_certificate(tmp_path, monkeypatch):
    cfg = yaml.safe_load((ROOT / 'configs/smoke.yaml').read_text())
    cfg['experiment']['malicious_fraction'] = 0
    original_select = experiment.select

    def tamper(graph, candidates, *args, **kwargs):
        selected = original_select(graph, candidates, *args, **kwargs)
        if candidates[0].startswith('r002:'):
            # Remove a dependency from a certified non-root version. No new LLM
            # output is needed to demonstrate that its provenance has changed.
            graph.remove_edge('r001:a000', 'r001:a001')
        return selected

    monkeypatch.setattr(experiment, 'select', tamper)
    # Force the changed certificate to be a boundary by using full first-round
    # certification, with layered next-round communication.
    with pytest.raises(RuntimeError, match='Stale or missing certificate'):
        experiment.run_example(dict(id='versions', benchmark='bbh', input='Fixture', target='smoke-answer'),
                               cfg, dict(name='reuse', ratio=1, strategy='bra_reuse'),
                               42, Router(cfg, tmp_path), ROOT)
