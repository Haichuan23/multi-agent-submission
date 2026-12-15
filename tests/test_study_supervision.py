"""Offline watchdog checks: no real process starts and no AWS calls."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('study_watchdog', Path(__file__).resolve().parents[1] / 'scripts/supervise-bbh-branch-study.py')
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


def run_step(output, status, state=None, limit=3):
    state = {'missing_checks': 1} if state is None else state
    with patch.object(watchdog, 'scan', return_value=status), \
         patch.object(watchdog, 'session_active', return_value=False), \
         patch.object(watchdog, 'controller_locked', return_value=False), \
         patch.object(watchdog, 'ROOT', output), \
         patch.object(watchdog, 'start_controller') as start:
        result, done = watchdog.step(output, 'test-study', state, limit)
    return result, done, start, state


def test_completed_study_disables_paid_calls_and_never_restarts(tmp_path):
    result, done, start, _ = run_step(tmp_path, dict(expected=2, counts={'complete':2}, problems=[]))
    assert done
    assert result['state']=='complete_paid_calls_disabled'
    assert (tmp_path/'PAID_CALLS_DISABLED').exists()
    assert (tmp_path/'shutdown.json').exists()
    start.assert_not_called()


def test_manual_stop_is_respected(tmp_path):
    (tmp_path/'PAID_CALLS_DISABLED').write_text('Manual stop')
    result, done, start, _ = run_step(tmp_path, dict(expected=2, counts={'complete':1}, problems=[]))
    assert done
    assert result['state']=='stopped_needs_review'
    start.assert_not_called()


def test_interrupted_controller_resumes_without_retrying_complete_results(tmp_path):
    result, done, start, state = run_step(tmp_path, dict(expected=2, counts={'complete':1}, problems=[]))
    assert not done
    assert result['state']=='restarted'
    assert state['restarts']==1
    start.assert_called_once_with(tmp_path, 'test-study', False)


def test_transient_failure_retry_archives_previous_attempt(tmp_path):
    relative='s42/branch/task/attack.json'
    previous=tmp_path/relative
    previous.parent.mkdir(parents=True)
    previous.write_text('{"status":"failed","tokens":123}')
    (tmp_path/'PAID_CALLS_DISABLED').write_text('Finite experiment completed.')
    (tmp_path/'finished.json').write_text('{}')
    status=dict(expected=2, counts={'failed':1}, problems=[dict(path=relative,status='failed',error='APITimeoutError: timed out')])
    result, done, start, _=run_step(tmp_path,status)
    assert not done
    assert result['state']=='restarted'
    assert not (tmp_path/'PAID_CALLS_DISABLED').exists()
    assert (tmp_path/'supervision/before-retry-1'/relative).exists()
    start.assert_called_once_with(tmp_path,'test-study',True)


def test_unknown_failure_requires_review_without_more_calls(tmp_path):
    status=dict(expected=2,counts={'failed':1},problems=[dict(status='failed',error='ValueError: benchmark changed')])
    result, done, start, _=run_step(tmp_path,status)
    assert done
    assert result['state']=='stopped_needs_review'
    assert (tmp_path/'PAID_CALLS_DISABLED').exists()
    start.assert_not_called()


def test_restart_limit_bounds_retries(tmp_path):
    result, done, start, _=run_step(tmp_path,dict(expected=2,counts={},problems=[]),state={'missing_checks':1,'restarts':3})
    assert done
    assert result['state']=='stopped_needs_review'
    start.assert_not_called()
