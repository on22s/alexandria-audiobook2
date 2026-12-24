import contextlib
import io
import json
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from unittest.mock import patch

from tests.test_support import FramedHttpFixtureHandler
import tests.hypothesis_profile  # noqa: F401  (the bounded profile, also on GitHub)
from hypothesis import example, given
from hypothesis import strategies as st
import mark_pr_ready as ready


def make_check(name, result, started, suite=1):
    """One check run as GitHub sends it. `result` is a conclusion, or the status of an unfinished run."""
    finished = result not in ('queued', 'in_progress')
    return {'name': name, 'status': 'completed' if finished else result, 'conclusion': result if finished else None,
            'started_at': started and f'2026-12-24T{started}Z', 'check_suite': {'id': suite}}


def make_workflow_run(suite, number, result='success', workflow=10, event='pull_request'):
    finished = result not in ('queued', 'in_progress')
    return {'name': f'w{workflow}', 'workflow_id': workflow, 'event': event, 'check_suite_id': suite,
            'run_number': number, 'status': 'completed' if finished else result,
            'conclusion': result if finished else None}


def get_refusals(check_runs, workflow_runs, page_size=30):
    """Run main() on these API answers. Return the refused names, or None if it marked the pull request ready."""
    commands = []

    def run(command):
        commands.append(command)
        output = ''
        if command[:2] == ['git', 'remote']:
            output = 'https://github.com/fixture/repo.git'
        elif command[:2] in (['git', 'rev-parse'], ['git', 'branch']):
            output = 'abc'
        elif command[:3] == ['gh', 'pr', 'view']:
            output = json.dumps({'isDraft': True, 'headRefOid': 'abc', 'mergeable': 'MERGEABLE',
                                 'mergeStateStatus': 'CLEAN', 'url': 'https://github.com/fixture/repo/pull/1'})
        elif command[:2] == ['gh', 'api'] and 'statuses' in command[2]:
            output = '[[]]'
        elif command[:2] == ['gh', 'api']:
            field, items = (('check_runs', check_runs) if 'check-runs' in command[2] else
                            ('workflow_runs', workflow_runs))
            output = json.dumps([{field: items[start:start + page_size]}
                                 for start in range(0, len(items) or 1, page_size)])
        return subprocess.CompletedProcess(command, 0, output, '')

    errors = io.StringIO()
    with patch.object(ready, 'run', side_effect=run), \
         patch.object(ready.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)), \
         contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
        code = ready.main([])
    marked = ['gh', 'pr', 'ready'] in [command[:3] for command in commands]
    assert marked == (code == 0), errors.getvalue()
    return None if marked else {line.split("'")[1] for line in errors.getvalue().splitlines()}


class NewestRunTests(unittest.TestCase):
    """#3984: an old run of a repeated check no longer counts, and nothing red or unfinished gets hidden."""

    def assert_refusals(self, expected, check_runs, workflow_runs):
        for order in (1, -1):
            with self.subTest(order=order):
                self.assertEqual(expected, get_refusals(check_runs[::order], workflow_runs[::order]))

    def test_the_newest_run_of_a_repeated_workflow_decides(self):
        for old, new, expected in (
                ('failure', 'success', None), ('cancelled', 'success', None), ('in_progress', 'success', None),
                ('success', 'failure', {'t', 'workflow w10'}), ('success', 'cancelled', {'t'}),
                ('failure', 'cancelled', {'t', 'workflow w10'}), ('cancelled', 'in_progress', {'t', 'workflow w10'}),
                ('cancelled', 'queued', {'t', 'workflow w10'})):
            with self.subTest(old=old, new=new):
                self.assert_refusals(expected, [make_check('t', new, '10:09:00', 2), make_check('t', old, '10:01:00', 1)],
                                     [make_workflow_run(2, 2, new), make_workflow_run(1, 1, old)])

    def test_recorded_label_audit_and_repeated_macos_job(self):
        # The last commit of #3980: two cancelled audits before a green one, and one job that ran three times.
        macos, linux = 'qwen-readalong (macos-latest)', 'qwen-readalong (ubuntu-latest)'
        checks = [make_check('audit', 'success', '16:32:37', 28), make_check('audit', 'cancelled', '16:26:34', 9),
                  make_check('audit', 'cancelled', '16:26:33', 51),
                  make_check(macos, 'success', '17:47:38', 75), make_check(linux, 'success', '16:33:06', 75),
                  make_check(macos, 'cancelled', '16:53:09', 75), make_check(linux, 'success', '16:33:06', 75),
                  make_check(macos, 'cancelled', '16:26:33', 75), make_check(linux, 'success', '16:33:06', 75)]
        workflow_runs = [make_workflow_run(28, 7316), make_workflow_run(9, 7315, 'cancelled'),
                         make_workflow_run(51, 7308, 'cancelled'), make_workflow_run(75, 1662, workflow=20)]
        self.assert_refusals(None, checks, workflow_runs)
        # In a burst of labels, the last run can be cancelled before it has a job, and the one before it survives (#3830).
        self.assert_refusals(None, checks, [make_workflow_run(99, 7317, 'cancelled'), *workflow_runs])

    def test_one_repeated_job_does_not_clear_another_red_job(self):
        checks = [make_check('a', 'failure', '10:01:00'), make_check('b', 'success', '10:09:00'),
                  make_check('a', 'failure', '10:01:00'), make_check('b', 'failure', '10:02:00')]
        self.assert_refusals({'a', 'workflow w10'}, checks, [make_workflow_run(1, 1, 'failure')])
        # Two jobs of one workflow can share a name. The red one still makes the whole run red.
        self.assert_refusals({'workflow w10'}, [checks[1], checks[3]], [make_workflow_run(1, 1, 'failure')])

    def test_a_later_green_check_of_another_origin_hides_nothing(self):
        checks = [make_check('t', 'success', '10:09:00', 2), make_check('t', 'failure', '10:01:00', 1)]
        for origin, workflow_runs, expected in (
                ('workflow', [make_workflow_run(2, 1, workflow=20), make_workflow_run(1, 1, 'failure')], {'t', 'workflow w10'}),
                ('event', [make_workflow_run(2, 2, event='workflow_dispatch'), make_workflow_run(1, 1, 'failure')],
                 {'t', 'workflow w10'}),
                ('app', [make_workflow_run(2, 1)], {'t'})):
            with self.subTest(origin=origin):
                self.assert_refusals(expected, checks, workflow_runs)
        # Two other apps, and no workflow run at all.
        self.assert_refusals({'t'}, checks, [])
        # The other app repeats its own check in its own suite.
        self.assert_refusals(None, [*checks, make_check('t', 'success', '10:05:00', 1)], [make_workflow_run(2, 1)])

    def test_an_unknown_order_counts_every_run(self):
        workflow_runs = [make_workflow_run(2, 2), make_workflow_run(1, 1, 'failure')]
        green, red = make_check('t', 'success', '10:09:00', 2), make_check('t', 'failure', '10:01:00', 1)
        for case, checks in (('same time', [green, {**red, 'started_at': green['started_at']}]),
                             ('red has no time', [green, {**red, 'started_at': None}]),
                             ('green has no time', [{**green, 'started_at': None}, red]),
                             ('red has no suite', [green, {**red, 'check_suite': None}]),
                             ('neither has a suite', [{**green, 'check_suite': None}, {**red, 'check_suite': None}])):
            with self.subTest(case=case):
                self.assert_refusals({'t'}, checks, workflow_runs)
        # Both jobs started in the same second. The red one was run again and is green now.
        self.assert_refusals(None, [green, {**red, 'started_at': green['started_at']}, make_check('t', 'success', '10:20:00', 1)],
                             [make_workflow_run(2, 2), make_workflow_run(1, 1)])

    def test_the_newest_workflow_run_counts_without_a_newer_check_run(self):
        checks = [make_check('t', 'success', '10:09:00', 1)]
        for case, workflow_runs in (
                ('waits', [make_workflow_run(2, 2, 'queued'), make_workflow_run(1, 1)]),
                ('waits, one after it was cancelled', [make_workflow_run(3, 3, 'cancelled'),
                                                       make_workflow_run(2, 2, 'queued'), make_workflow_run(1, 1)]),
                ('has not created all of its jobs', [make_workflow_run(1, 1, 'in_progress')]),
                ('failed, and the old job started later', [make_workflow_run(2, 2, 'failure'), make_workflow_run(1, 1)])):
            with self.subTest(case=case):
                self.assert_refusals({'workflow w10'}, checks, workflow_runs)
        # The newest run was cancelled after its job had failed, and the job of the older run started later.
        self.assert_refusals({'t'}, [*checks, make_check('t', 'failure', '10:05:00', 2)],
                             [make_workflow_run(2, 2, 'cancelled'), make_workflow_run(1, 1)])
        for result in ('cancelled', 'startup_failure', 'action_required'):
            with self.subTest(only_run=result):
                self.assert_refusals({'workflow w20'}, checks, [make_workflow_run(1, 1), make_workflow_run(2, 1, result, 20)])

    def test_more_than_100_runs_on_several_pages(self):
        jobs = [make_check(f'job {number}', 'success', '10:09:00', 2) for number in range(130)]
        workflow_runs = [make_workflow_run(2, 200)] + [make_workflow_run(suite, 203 - suite, 'cancelled') for suite in range(3, 153)]
        self.assert_refusals(None, [*jobs, make_check('job 7', 'failure', '10:01:00', 3)], workflow_runs)
        self.assert_refusals({'job x'}, [*jobs, make_check('job x', 'failure', '10:01:00', 3)], workflow_runs)

    @given(st.lists(st.lists(st.sampled_from(['success', 'failure', 'cancelled', 'in_progress']), min_size=1, max_size=4),
                    min_size=1, max_size=4), st.randoms(use_true_random=False))
    @example([['cancelled', 'cancelled', 'success']], None)
    @example([['success'], ['failure']], None)
    def test_ready_exactly_when_the_last_run_of_each_workflow_is_green(self, histories, shuffle):
        checks, workflow_runs = [], []
        for workflow, history in enumerate(histories):
            for number, result in enumerate(history):
                suite = 10 * workflow + number + 1
                checks.append(make_check('t', result, f'10:0{number}:0{workflow}', suite))
                workflow_runs.append(make_workflow_run(suite, number, result, workflow))
        if shuffle:
            shuffle.shuffle(checks)
            shuffle.shuffle(workflow_runs)
        self.assertEqual(all(history[-1] == 'success' for history in histories),
                         get_refusals(checks, workflow_runs, page_size=3) is None)


class PullRequestCheckCompletenessTests(unittest.TestCase):
    def test_real_gh_pagination_reads_later_failed_check_and_latest_legacy_statuses(self):
        import os
        import shutil
        self.assertIsNotNone(shutil.which('gh'), 'GitHub CLI is required for this native protocol test')
        requests = []
        successful = {'name':'unit','status':'completed','conclusion':'success'}
        class Handler(FramedHttpFixtureHandler):
            def do_GET(self):
                requests.append(self.path)
                later = 'page=2' in self.path
                if 'check-runs' in self.path:
                    payload = {'check_runs': [{'name':f'pass-{i}',**successful} for i in range(30)]
                               if not later else [{'name':'hidden-failure','status':'completed','conclusion':'failure'}]}
                elif 'actions/runs' in self.path:
                    payload = {'workflow_runs': [make_workflow_run(2, 2, 'queued') if later else make_workflow_run(1, 1)]}
                else:
                    payload = ([{'context':'legacy-recovered','state':'success'}] if not later else
                               [{'context':'legacy-recovered','state':'failure'},
                                {'context':'legacy-hidden','state':'pending'}])
                data = json.dumps(payload).encode()
                headers = [('Content-Type','application/json')]
                if not later:
                    next_url = f'http://127.0.0.1:{self.server.server_port}{self.path}{"&" if "?" in self.path else "?"}page=2'
                    headers.append(('Link',f'<{next_url}>; rel="next"'))
                self.send_fixture_response(200, data, headers)
            def log_message(self, *_args): pass
        server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        def run(command):
            command = [*command]
            command[2] = f'http://127.0.0.1:{server.server_port}/' + command[2]
            return subprocess.run(command,capture_output=True,text=True,
                                  env={**os.environ,'GH_TOKEN':'local-protocol-fixture'},timeout=20)
        try:
            with patch.object(ready,'run',side_effect=run):
                checks = ready.get_head_checks('fixture/repo','abc')
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)
        self.assertEqual(6,len(requests))
        for address in ('commits/abc/check-runs?filter=all','actions/runs?head_sha=abc','commits/abc/statuses'):
            self.assertEqual(2,len([path for path in requests if path.startswith('/repos/fixture/repo/'+address)]),address)
        self.assertEqual(34,len(checks))
        legacy = [item for item in checks if item.get('context') == 'legacy-recovered']
        self.assertEqual([{'context':'legacy-recovered','status':'COMPLETED','conclusion':'SUCCESS'}],legacy)
        pr={'isDraft':True,'headRefOid':'abc','mergeable':'MERGEABLE','mergeStateStatus':'CLEAN',
            'statusCheckRollup':checks}
        errors=ready.get_readiness_errors(pr,'abc')
        self.assertTrue(any('hidden-failure' in error for error in errors))
        self.assertTrue(any('workflow w10' in error for error in errors))
        self.assertTrue(any('legacy-hidden' in error for error in errors))
        self.assertFalse(any('legacy-recovered' in error for error in errors))

    def test_actual_main_blocks_later_checks_and_legacy_failures_and_accepts_recovery(self):
        pr={'isDraft':True,'headRefOid':'abc','mergeable':'MERGEABLE','mergeStateStatus':'CLEAN',
            'url':'https://github.com/fixture/repo/pull/1'}
        success={'name':'unit','status':'completed','conclusion':'success'}
        for case in ('later_failure','legacy_failure','legacy_pending','legacy_error','legacy_recovered','legacy_only','empty','unreadable'):
            with self.subTest(case=case):
                calls=[]
                def run(command):
                    calls.append(command)
                    output=''
                    if command[:3]==['git','rev-parse','HEAD']: output='abc'
                    elif command[:3]==['git','branch','--show-current']: output='fixture'
                    elif command[:3]==['git','remote','get-url']: output='https://github.com/fixture/repo.git'
                    elif command[:3]==['gh','pr','view']: output=json.dumps(pr)
                    elif command[:2]==['gh','api']:
                        paginated='--paginate' in command
                        if 'check-runs' in command[2]:
                            first=[] if case in ('empty','legacy_only') else [success]*30
                            last=[{**success,'name':'hidden','conclusion':'failure'}] if case=='later_failure' else []
                            pages=[{'check_runs':first},{'check_runs':last}]
                            output=json.dumps(pages if paginated else first)
                            if case=='unreadable': output='{"unexpected":true}'
                        elif 'actions/runs' in command[2]: output='[{"workflow_runs":[]}]'
                        else:
                            state={'legacy_failure':'failure','legacy_pending':'pending','legacy_error':'error'}.get(case,'success')
                            statuses=[] if case in ('empty','later_failure') else [{'context':'legacy','state':state}]
                            if case=='legacy_recovered': statuses.append({'context':'legacy','state':'failure'})
                            output=json.dumps([statuses])
                    return subprocess.CompletedProcess(command,0,output,'')
                with patch.object(ready,'run',side_effect=run), \
                     patch.object(ready.subprocess,'run',return_value=subprocess.CompletedProcess([],0)), \
                     contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    code=ready.main([])
                allowed=case in ('legacy_recovered','legacy_only')
                self.assertEqual(0 if allowed else 1,code,case)
                self.assertEqual(allowed,any(call[:3]==['gh','pr','ready'] for call in calls),case)

    def test_api_errors_and_malformed_pages_are_not_success(self):
        for result in (subprocess.CompletedProcess([],1,'','denied'),
                       subprocess.CompletedProcess([],0,'null',''),
                       subprocess.CompletedProcess([],0,'[{"check_runs":[false]}]','')):
            with self.subTest(stdout=result.stdout),patch.object(ready,'run',return_value=result):
                with self.assertRaises(RuntimeError): ready.get_head_checks('fixture/repo','abc')

    def test_unreadable_runs_are_not_success(self):
        check = make_check('t', 'success', '10:01:00')
        for case, checks, workflow_runs in (
                ('suite is text', [{**check, 'check_suite': 'x'}], [make_workflow_run(1, 1)]),
                ('time is a number', [{**check, 'started_at': 5}, check], [make_workflow_run(1, 1)]),
                ('workflow run without a number', [check], [{'check_suite_id': 1, 'workflow_id': 1, 'event': 'push',
                                                             'conclusion': 'success'}])):
            def run(command, checks=checks, workflow_runs=workflow_runs):
                pages = ([{'check_runs': checks}] if 'check-runs' in command[2] else
                         [{'workflow_runs': workflow_runs}] if 'actions/runs' in command[2] else [[]])
                return subprocess.CompletedProcess(command, 0, json.dumps(pages), '')
            with self.subTest(case=case), patch.object(ready, 'run', side_effect=run):
                with self.assertRaisesRegex(RuntimeError, 'could not compare'): ready.get_head_checks('fixture/repo', 'abc')
        answers = iter([[{'check_runs': [check]}], [{'message': 'no list of workflow runs'}], [[]]])
        with patch.object(ready, 'run', side_effect=lambda command: subprocess.CompletedProcess(command, 0, json.dumps(next(answers)), '')):
            with self.assertRaisesRegex(RuntimeError, 'could not decode head workflow runs'): ready.get_head_checks('fixture/repo', 'abc')
