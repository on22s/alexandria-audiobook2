"""Native disposable checkout exercises generation and metadata modes separately."""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tests.test_support import get_bash_executable, get_isolated_git_environment

ROOT=Path(__file__).resolve().parents[2]


def shell_path(path):
    """A path usable inside a POSIX shell command (Git Bash accepts C:/x)."""
    return str(path).replace(os.sep, "/")


def shell_quote(text):
    """Quote one shell word, including the spaces this workspace's paths have."""
    return "'" + str(text).replace("'", "'\"'\"'") + "'"


def fixture_environment(overrides=None):
    """The environment a disposable fixture checkout's scripts must run under.

    The fixture supplies its OWN fake interpreter and that interpreter IS the
    subject: these tests exist to see the real scripts call it. A valid
    AA2_PYTHON inherited from the caller's shell is a real interpreter, and the
    scripts under test correctly prefer an explicit override - so the fixture
    would run real Python against scripts that only exist as fixture stubs and
    fail for a reason the test never meant to create.

    Dropping that one variable is the fixture's decision, not a production
    change: AA2_PYTHON still wins for every real caller, and the resolver tests
    that pin that behaviour keep setting it deliberately. Everything else -
    PATH, HOME, locale - is inherited unchanged apart from Git isolation.
    os.environ itself is never modified, so the caller's environment comes
    back exactly as it was found.
    """
    environment = get_isolated_git_environment()
    environment.pop("AA2_PYTHON", None)
    if overrides:
        environment.update(overrides)
    return environment


class DerivedMetadataTests(unittest.TestCase):
    def test_goal_audit_direct_script_records_provenance_without_pythonpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals = root / 'goals.md'
            audit = root / 'audit.json'
            output = root / 'output.json'
            goals.write_text('### 1.1 Fixture\n`fixture.json`\n', encoding='utf-8')
            audit.write_text(json.dumps({'artifacts': [
                {'artifact': 'fixture.json', 'classification': 'exploratory'}]}),
                encoding='utf-8')
            result = subprocess.run(
                [sys.executable, '-I', '-B',
                 str(ROOT / 'app/experiments/goal_evidence_audit.py'),
                 '--goals', str(goals), '--audit', str(audit), '--out', str(output)],
                cwd=tmp, capture_output=True, text=True, timeout=30, env=get_isolated_git_environment())
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertNotIn(b"\r", output.read_bytes())
            provenance = json.loads(output.read_text(encoding='utf-8'))['provenance']
            self.assertNotIn('error', provenance)
            self.assertEqual('goal_evidence_audit.py', provenance['script'])
            self.assertTrue(provenance['git']['commit'])
            # NEW records name the digest scheme; historical artifacts keep
            # whatever they recorded.
            self.assertEqual('sha256-lf-v1',
                             provenance['git']['harness_sha256_scheme'])

    def run_goal_audit(self, root, goals, audit, output):
        return subprocess.run(
            [sys.executable, '-I', '-B',
             str(ROOT / 'app/experiments/goal_evidence_audit.py'),
             '--goals', str(goals), '--audit', str(audit), '--out', str(output)],
            cwd=root, capture_output=True, text=True, timeout=30, env=get_isolated_git_environment())

    def goal_audit_fixture(self, root):
        goals = root / 'goals.md'
        audit = root / 'audit.json'
        output = root / 'output.json'
        goals.write_text('### 1.1 Fixture\n`fixture.json`\n', encoding='utf-8')
        audit.write_text(json.dumps({'artifacts': [
            {'artifact': 'fixture.json', 'classification': 'exploratory'}]}),
            encoding='utf-8')
        result = self.run_goal_audit(root, goals, audit, output)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.seed_clean_goal_origin(output)
        return goals, audit, output

    def seed_clean_goal_origin(self, output):
        """Give retention controls a proven clean origin, not ambient dirt."""
        document = json.loads(output.read_text(encoding='utf-8'))
        document['provenance']['git'] = self.verifiable_provenance()['git']
        self.write_document(output, document)

    def stamp(self, output, value='2000-01-01T00:00:00'):
        document = json.loads(output.read_text(encoding='utf-8'))
        document['provenance']['written'] = value
        output.write_text(json.dumps(document, indent=1, ensure_ascii=False),
                          encoding='utf-8')
        return output.read_text(encoding='utf-8')

    def verifiable_provenance(self):
        """A stored provenance block that really reproduces the real HEAD.

        Independent of the ambient working tree on purpose: a clean record at a
        commit verifies from that commit's blobs alone.
        """
        sys.path.insert(0, str(ROOT / 'app'))
        from experiments.manifest import HARNESS_DIGEST_SCHEME
        from experiments.provenance import get_harness_commit_proof, get_harness_sha256_at_commit
        commit = subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
            text=True, timeout=10).strip()
        return {'script': 'goal_evidence_audit.py',
                'git': {'commit': commit, 'dirty': False, 'source_state': 'clean',
                        'harness_commit_proof': get_harness_commit_proof(str(ROOT), commit),
                        'harness_sha256_scheme': HARNESS_DIGEST_SCHEME,
                        'harness_sha256': get_harness_sha256_at_commit(
                            str(ROOT), commit, scheme=HARNESS_DIGEST_SCHEME)}}

    def check_goal_audit(self, root, goals, audit, output):
        return subprocess.run(
            [sys.executable, '-I', '-B',
             str(ROOT / 'app/experiments/goal_evidence_audit.py'),
             '--goals', str(goals), '--audit', str(audit),
             '--out', str(output), '--check'],
            cwd=root, capture_output=True, text=True, timeout=30, env=get_isolated_git_environment())

    def write_document(self, output, document):
        output.write_text(json.dumps(document, indent=1, ensure_ascii=False),
                          encoding='utf-8')

    def test_goal_audit_check_validates_stored_provenance_before_fresh_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            document = json.loads(output.read_text(encoding='utf-8'))
            document['provenance'] = self.verifiable_provenance()
            self.write_document(output, document)
            current = self.check_goal_audit(root, goals, audit, output)
            self.assertEqual(0, current.returncode,
                             current.stdout + current.stderr)
            # The rows are current, but a clean record whose harness is not its
            # commit cannot identify the code that wrote the file.
            document['provenance']['git']['harness_sha256'] = '0' * 64
            self.write_document(output, document)
            broken = self.check_goal_audit(root, goals, audit, output)
            self.assertNotEqual(0, broken.returncode)
            self.assertIn('provenance-inconsistent', broken.stderr)
            self.assertNotIn('is stale', broken.stderr)
            # Rows alone are a different diagnostic.
            document['provenance'] = self.verifiable_provenance()
            document['rows'][0]['title'] = 'Changed'
            self.write_document(output, document)
            stale = self.check_goal_audit(root, goals, audit, output)
            self.assertNotEqual(0, stale.returncode)
            self.assertIn('goal evidence audit is stale', stale.stderr)
            self.assertNotIn('provenance-inconsistent', stale.stderr)

    def test_goal_audit_check_calls_unknown_source_state_unverifiable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            document = json.loads(output.read_text(encoding='utf-8'))
            provenance = self.verifiable_provenance()
            provenance['git'].update({'dirty': None,
                                      'harness_sha256': '0' * 64})
            document['provenance'] = provenance
            self.write_document(output, document)
            checked = self.check_goal_audit(root, goals, audit, output)
        self.assertNotEqual(0, checked.returncode)
        self.assertIn('provenance-unverifiable', checked.stderr)
        self.assertNotIn('provenance-inconsistent', checked.stderr)

    def test_goal_audit_repeat_generation_keeps_bytes_and_write_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            kept = self.stamp(output)
            result = self.run_goal_audit(root, goals, audit, output)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual(kept, output.read_text(encoding='utf-8'))
            self.assertEqual('2000-01-01T00:00:00',
                             json.loads(kept)['provenance']['written'])

    def test_goal_audit_keeps_verified_clean_provenance_across_ref_only_changes(self):
        from copy import deepcopy
        from experiments.goal_evidence_audit import _same_except_write_time
        old = {'rows': [], 'provenance': self.verifiable_provenance()}
        old['provenance']['git']['branch'] = 'previous-branch'
        new = deepcopy(old)
        new['provenance']['git'].update({'commit': '1' * 40, 'branch': 'new-branch'})
        with mock.patch('experiments.provenance.check_harness_provenance',
                        return_value=('verified', 'fixture')) as verify:
            self.assertTrue(_same_except_write_time(old, new))
            self.assertEqual([mock.call(old['provenance'], require_current=True),
                              mock.call(new['provenance'], require_current=True)], verify.call_args_list)
        for field, value in (('harness_sha256_scheme', 'unknown'), ('harness_sha256', '0' * 64)):
            with self.subTest(field=field):
                changed = deepcopy(new)
                changed['provenance']['git'][field] = value
                self.assertFalse(_same_except_write_time(old, changed))
        old['provenance']['git']['commit'] = '0' * 40
        self.assertFalse(_same_except_write_time(old, new))

    def test_goal_audit_repairs_corrupt_output_only_in_generation_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            expected = json.loads(output.read_text(encoding='utf-8'))
            expected.pop('provenance')
            for corrupt in (b'', b'{"provenance":', b'\xff'):
                with self.subTest(corrupt=corrupt):
                    output.write_bytes(corrupt)
                    command = [sys.executable, '-I', '-B',
                               str(ROOT / 'app/experiments/goal_evidence_audit.py'),
                               '--goals', str(goals), '--audit', str(audit),
                               '--out', str(output), '--check']
                    checked = subprocess.run(command, cwd=root, capture_output=True,
                                             text=True, timeout=30, env=get_isolated_git_environment())
                    self.assertNotEqual(0, checked.returncode)
                    self.assertIn('goal evidence audit is unreadable', checked.stderr)
                    self.assertEqual(corrupt, output.read_bytes())
                    repaired = self.run_goal_audit(root, goals, audit, output)
                    self.assertEqual(0, repaired.returncode,
                                     repaired.stdout + repaired.stderr)
                    document = json.loads(output.read_text(encoding='utf-8'))
                    provenance = document.pop('provenance')
                    self.assertNotIn('error', provenance)
                    self.assertEqual(expected, document)
                    self.seed_clean_goal_origin(output)
                    kept = output.read_bytes()
                    repeated = self.run_goal_audit(root, goals, audit, output)
                    self.assertEqual(0, repeated.returncode,
                                     repeated.stdout + repeated.stderr)
                    self.assertEqual(kept, output.read_bytes())
                    current = subprocess.run(command, cwd=root, capture_output=True,
                                             text=True, timeout=30, env=get_isolated_git_environment())
                    self.assertEqual(0, current.returncode, current.stdout + current.stderr)

    def test_goal_audit_rewrites_when_goals_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            self.stamp(output)
            goals.write_text('### 1.1 Renamed\n`fixture.json`\n', encoding='utf-8')
            result = self.run_goal_audit(root, goals, audit, output)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            document = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual('Renamed', document['rows'][0]['title'])
            self.assertNotEqual('2000-01-01T00:00:00',
                                document['provenance']['written'])

    def test_goal_audit_retains_origin_when_only_recorded_host_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            self.stamp(output)
            document = json.loads(output.read_text(encoding='utf-8'))
            document['provenance']['host'] = 'stale-host'
            output.write_text(json.dumps(document, indent=1, ensure_ascii=False),
                              encoding='utf-8')
            result = self.run_goal_audit(root, goals, audit, output)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            document = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual('stale-host', document['provenance']['host'])
            self.assertEqual('2000-01-01T00:00:00', document['provenance']['written'])

    def test_goal_audit_retains_origin_when_equivalent_input_path_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            self.stamp(output)
            other = root / 'goals-2.md'
            other.write_text(goals.read_text(encoding='utf-8'), encoding='utf-8')
            result = self.run_goal_audit(root, other, audit, output)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            document = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual('goals.md', document['provenance']['args']['goals'])
            self.assertEqual('2000-01-01T00:00:00', document['provenance']['written'])

    def test_goal_audit_repairs_recorded_provenance_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            goals, audit, output = self.goal_audit_fixture(root)
            self.stamp(output)
            document = json.loads(output.read_text(encoding='utf-8'))
            document['provenance']['git'] = {'error': 'previous run failed'}
            output.write_text(json.dumps(document, indent=1, ensure_ascii=False),
                              encoding='utf-8')
            result = self.run_goal_audit(root, goals, audit, output)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            provenance = json.loads(output.read_text(encoding='utf-8'))['provenance']
            self.assertNotIn('error', provenance)
            self.assertNotIn('error', provenance['git'])
            self.assertEqual('goal_evidence_audit.py', provenance['script'])
            self.assertTrue(provenance['git']['commit'])
            self.assertNotEqual('2000-01-01T00:00:00', provenance['written'])

    def fake_interpreter(self, python, root):
        """A disposable interpreter: a shell launcher around a Python payload.

        WHY NOT A `#!<sys.executable>` SHEBANG. MEASURED on Windows: sys.executable
        contains spaces, so the kernel ends the shebang at the first one and the
        fixture tries to execute a program named `...\\aa2` - every fixture test
        then fails as "Permission denied" for a reason unrelated to what it
        asserts. The launcher quotes both paths, so POSIX and Git Bash run it.

        The payload stays ordinary Python so the scripts still take their real
        invocation path, including the heredoc that `$python - <file>` feeds to
        stdin: sys.argv[0] is the payload, argv[1] is the flag.
        """
        payload = python.with_name("fixture_interpreter.py")
        payload.write_text('import json,pathlib,sys\nroot=pathlib.Path('+repr(str(root))+')\n'
            'with (root/"calls").open("a") as handle:handle.write(json.dumps(sys.argv[1:])+"\\n")\n'
            'if sys.argv[1]=="app/ruff_gate.py" and (root/"fail-lint").exists():sys.exit(1)\n'
            'if sys.argv[1]=="app/ruff_gate.py" and (root/"missing-ruff").exists():\n'
            ' sys.path.insert(0,str(root/"app"))\n import ruff_gate\n from unittest.mock import patch\n'
            ' with patch.object(ruff_gate,"run_ruff",side_effect=FileNotFoundError("ruff")):\n'
            '  sys.exit(ruff_gate.main())\n'
            'if sys.argv[1]=="-":\n sys.argv=sys.argv[1:];exec(sys.stdin.read())\n'
            'elif sys.argv[1].endswith("collect_results.py") and "--check" not in sys.argv:\n (root/"RESULTS_INDEX.md").write_text("resolved\\n")\n')
        python.write_text('#!/bin/sh\nexec %s %s "$@"\n'
            % (shell_quote(shell_path(sys.executable)), shell_quote(shell_path(payload))))
        python.chmod(0o755)
        return python

    def fixture(self, root):
        subprocess.run(['git','init','-q','-b','main',str(root)],check=True, env=get_isolated_git_environment())
        for key,value in (('user.name','fixture'),('user.email','fixture@example.invalid')):
            subprocess.run(['git','-C',str(root),'config',key,value],check=True, env=get_isolated_git_environment())
        (root/'tools').mkdir();(root/'app/env/bin').mkdir(parents=True)
        for name in ('ready.sh','resolve_generated.sh','tools/regen_derived.sh','tools/install_git_hooks.sh',
                     'tools/stage_derived.sh'):
            shutil.copyfile(ROOT/name,root/name);(root/name).chmod(0o755)
        python=self.fake_interpreter(root/'app/env/bin/python',root)
        for name in ('results_index.csv','LEGACY_ATTRIBUTION_AUDIT_2026-08-05.md','ab_test_runtime/audit/artifact_structural_audit.json',
                     'ab_test_runtime/audit/legacy_attribution_audit.json',
                     'ab_test_runtime/audit/goal_evidence_audit.json','app/tests/unit_test_inventory.json',
                     'app/static/i18n/ui.en.json'):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('base\n')
        (root/'GOALS.md').write_text('header\n')
        (root/'RESULTS_INDEX.md').write_text('base\n')
        return python

    def run_script(self, root, name, *args):
        return subprocess.run([get_bash_executable(),str(root/name),*args],cwd=root,capture_output=True,text=True,timeout=10,
                              env=fixture_environment())

    def test_goals_pointer_update_preserves_crlf_before_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            goals = root / 'GOALS.md'
            original = b'header\r\n' * 29 + b'met goals begin at line 99\r\n# Part II - Met\r\n'
            goals.write_bytes(original)
            payload = root / 'app/env/bin/fixture_interpreter.py'
            with payload.open('a', encoding='utf-8') as handle:
                handle.write('\nif sys.argv[1].endswith("goal_evidence_audit.py"):\n'
                             ' (root/"audit_goals").write_bytes((root/"GOALS.md").read_bytes())\n')
            result = self.run_script(root, 'tools/regen_derived.sh', '--quiet')
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            expected = original.replace(b'line 99', b'line 31')
            self.assertEqual(expected, goals.read_bytes())
            self.assertEqual(expected, (root / 'audit_goals').read_bytes())
            self.assertFalse((root / 'GOALS.md.bak').exists())

    def test_goals_pointer_noop_preserves_bytes_and_file_identity(self):
        for pointer in (b'met goals begin at line 31', b'no line pointer here'):
            with self.subTest(pointer=pointer), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root)
                goals = root / 'GOALS.md'
                original = b'header\r\n' * 29 + pointer + b'\r\n# Part II - Met\r\n'
                goals.write_bytes(original)
                os.utime(goals, ns=(1_000_000_000, 1_000_000_000))
                before = goals.stat()
                result = self.run_script(root, 'tools/regen_derived.sh', '--quiet')
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertEqual(original, goals.read_bytes())
                self.assertEqual(before.st_mtime_ns, goals.stat().st_mtime_ns)
                self.assertEqual(before.st_ino, goals.stat().st_ino)

    def test_fixture_environment_ignores_ambient_override_and_leaves_caller_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            canary=root/'ambient-python'
            canary.write_text('#!/bin/sh\nprintf ran >> "$0.ran"\nexit 64\n');canary.chmod(0o755)
            for label,value in (('valid',shell_path(canary)),
                                ('missing',shell_path(root/'no such python')),
                                ('unset',None)):
                with self.subTest(ambient=label),mock.patch.dict(os.environ,{}):
                    if value is None:
                        os.environ.pop('AA2_PYTHON',None)
                    else:
                        os.environ['AA2_PYTHON']=value
                    before=dict(get_isolated_git_environment())
                    calls=root/'calls'
                    if calls.exists():calls.unlink()
                    marker=Path(str(canary)+'.ran')
                    if marker.exists():marker.unlink()
                    result=self.run_script(root,'tools/regen_derived.sh','--quiet')
                    self.assertEqual(0,result.returncode,result.stdout+result.stderr)
                    self.assertEqual(value,os.environ.get('AA2_PYTHON'))
                    self.assertFalse(marker.exists(),
                                     'the inherited AA2_PYTHON ran as the fixture interpreter')
                    calls=[json.loads(line) for line in calls.read_text().splitlines()]
                    self.assertEqual(6,len(calls),calls)
                    self.assertEqual(before,dict(get_isolated_git_environment()),
                                     'the fixture run changed the caller environment')

    def test_metadata_queries_do_not_execute_generators_and_match_existing_interfaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);python=self.fixture(root)
            result=self.run_script(root,'tools/regen_derived.sh','--metadata')
            self.assertEqual(0,result.returncode,result.stderr)
            self.assertFalse((root/'calls').exists(),'query executed generators')
            lines=result.stdout.splitlines();self.assertEqual(shell_path(python),lines[0])
            self.assertEqual(self.run_script(root,'tools/regen_derived.sh','--python').stdout.strip(),lines[0])
            self.assertEqual(self.run_script(root,'tools/regen_derived.sh','--paths').stdout.splitlines(),lines[1:])
            self.assertFalse((root/'calls').exists())

    def test_ready_regenerates_once_then_checks_and_runs_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            # Keep regenerated content identical so the production staging gate passes.
            (root/'RESULTS_INDEX.md').write_text('resolved\n')
            subprocess.run(['git','-C',tmp,'add','-A'],check=True, env=get_isolated_git_environment())
            subprocess.run(['git','-C',tmp,'commit','-qm','base'],check=True, env=get_isolated_git_environment())
            result=self.run_script(root,'ready.sh','--shard','2/3')
            self.assertEqual(0,result.returncode,result.stdout+result.stderr)
            calls=[json.loads(line) for line in (root/'calls').read_text().splitlines()]
            self.assertEqual([
                'audit_experiment_artifacts.py', 'audit_legacy_attribution.py',
                'collect_results.py', 'goal_evidence_audit.py', 'extract_ui_catalog.py',
                'update_test_inventory.py', 'ruff_gate.py', 'verify_release.py'],
                [Path(args[0]).name for args in calls])
            self.assertFalse(any('--check' in args for args in calls),
                             'ready must delegate checks instead of repeating them')
            self.assertEqual(['verify_release.py','--skip-evidence-recheck','--local-units','--shard','2/3'],
                             calls[-1])

            (root/'fail-lint').touch()
            result=self.run_script(root,'ready.sh','--shard','2/3')
            self.assertEqual(1,result.returncode,result.stdout+result.stderr)
            calls=[json.loads(line) for line in (root/'calls').read_text().splitlines()]
            self.assertEqual(['app/ruff_gate.py'],calls[-1])

            (root/'fail-lint').unlink()
            (root/'missing-ruff').touch()
            for name in ('ruff_gate.py','requirements-lint.txt'):
                shutil.copyfile(ROOT/'app'/name,root/'app'/name)
            result=self.run_script(root,'ready.sh')
            self.assertEqual(1,result.returncode,result.stdout+result.stderr)
            self.assertIn('uv venv ~/.local/share/aa2-lint',result.stderr)
            self.assertIn('ln -sf ~/.local/share/aa2-lint/bin/ruff ~/.local/bin/ruff',result.stderr)
            calls=[json.loads(line) for line in (root/'calls').read_text().splitlines()]
            self.assertEqual(['app/ruff_gate.py'],calls[-1])

    def test_ready_targets_its_own_checkout_when_invoked_from_another_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            caller=Path(tmp)/'caller';target=Path(tmp)/'target'
            for root in (caller,target):
                root.mkdir()
                self.fixture(root)
                if root == caller:
                    (root/'RESULTS_INDEX.md').write_text('resolved\n')
                subprocess.run(['git','-C',str(root),'add','-A'],check=True, env=get_isolated_git_environment())
                subprocess.run(['git','-C',str(root),'commit','-qm','base'],check=True, env=get_isolated_git_environment())
            result=subprocess.run([get_bash_executable(),str(target/'ready.sh')],cwd=caller,
                                  capture_output=True,text=True,timeout=10,env=fixture_environment())
            self.assertEqual(2,result.returncode,result.stdout+result.stderr)
            self.assertFalse((caller/'calls').exists(),'generator ran in caller checkout')
            calls=[json.loads(line) for line in (target/'calls').read_text().splitlines()]
            self.assertEqual(['audit_experiment_artifacts.py','audit_legacy_attribution.py',
                              'collect_results.py','goal_evidence_audit.py','extract_ui_catalog.py',
                              'update_test_inventory.py'],
                             [Path(args[0]).name for args in calls])
            self.assertEqual('resolved\n',(target/'RESULTS_INDEX.md').read_text())
            self.assertIn('NOT READY: regeneration changed',result.stdout)

    def make_pointer_conflict(self, root):
        def git(*args):
            return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True,
                                  env=get_isolated_git_environment(), check=args[0] != 'merge')

        def goals(number):
            (root / 'GOALS.md').write_text(''.join(f'header{i}\n' for i in range(29)) +
                                           f'met goals begin at line {number}\n\n# Part II\nreal prose\n')

        goals(10)
        git('add', '-A')
        git('commit', '-qm', 'base')
        git('checkout', '-qb', 'side')
        goals(11)
        git('commit', '-qam', 'side')
        git('checkout', '-q', 'main')
        goals(12)
        git('commit', '-qam', 'main')
        self.assertEqual(1, git('merge', 'side').returncode)
        self.assertIn('<<<<<<<', (root / 'GOALS.md').read_text())

    def test_pointer_only_resolver_refuses_empty_paths_before_editing(self):
        for extra in ('', '\\n   \\n'):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root)
                helper = root / 'tools/regen_derived.sh'
                helper.write_text(
                    '#!/bin/bash\n'
                    'printf "%s\\n" "$*" >> queries\n'
                    f'printf "{extra}"\n')
                self.make_pointer_conflict(root)
                before = (root / 'GOALS.md').read_bytes()
                result = self.run_script(root, 'resolve_generated.sh')
                self.assertEqual(1, result.returncode, result.stdout + result.stderr)
                self.assertIn('derived file paths were empty', result.stderr)
                self.assertEqual(before, (root / 'GOALS.md').read_bytes())
                self.assertEqual(['--paths'], (root / 'queries').read_text().splitlines())
                self.assertFalse((root / 'calls').exists())

    def test_pointer_only_resolver_queries_paths_and_python_once_and_regenerates_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            helper=root/'tools/regen_derived.sh';helper.rename(root/'tools/regen_real.sh')
            helper.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> '+repr(str(root/'queries'))+'\nexec bash '+repr(str(root/'tools/regen_real.sh'))+' "$@"\n');helper.chmod(0o755)
            self.make_pointer_conflict(root)
            result=self.run_script(root,'resolve_generated.sh')
            self.assertEqual(0,result.returncode,result.stdout+result.stderr)
            self.assertEqual(['--paths','--python',''],(root/'queries').read_text().splitlines())
            calls=[json.loads(line) for line in (root/'calls').read_text().splitlines()]
            self.assertEqual(8,len(calls))
            self.assertEqual(['-', '-'], [args[0] for args in calls[:2]])
            self.assertEqual('', subprocess.check_output(
                ['git', 'diff', '--name-only', '--diff-filter=U'], cwd=root,
                text=True, env=get_isolated_git_environment()))
            self.assertNotIn('<<<<<<<',(root/'GOALS.md').read_text())
            self.assertIn('met goals begin at line 32',(root/'GOALS.md').read_text())
            self.assertIn('real prose',(root/'GOALS.md').read_text())

    def test_derived_only_resolver_queries_paths_once_and_skips_python_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            payload = root / 'app/env/bin/fixture_interpreter.py'
            with payload.open('a', encoding='utf-8') as handle:
                handle.write(
                    '\nif sys.argv[1].endswith("extract_ui_catalog.py") and "--check" not in sys.argv:\n'
                    ' (root/"app/static/i18n/ui.en.json").write_text("{\\"ok\\": true}\\n")\n'
                )
            helper = root / 'tools/regen_derived.sh'
            helper.rename(root / 'tools/regen_real.sh')
            helper.write_text(
                '#!/bin/bash\nprintf "%s\\n" "$*" >> ' + shell_quote(shell_path(root / 'queries')) +
                '\nexec bash ' + shell_quote(shell_path(root / 'tools/regen_real.sh')) + ' "$@"\n'
            )
            helper.chmod(0o755)
            def git(*args):
                return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True,
                                      env=get_isolated_git_environment(), check=args[0] != 'merge')
            ui = root / 'app/static/i18n/ui.en.json'
            ui.write_text('{"k": "base"}\n')
            git('add', '-A')
            git('commit', '-qm', 'base')
            git('checkout', '-qb', 'side')
            ui.write_text('{"k": "side"}\n')
            git('commit', '-qam', 'side')
            git('checkout', '-q', 'main')
            ui.write_text('{"k": "main"}\n')
            git('commit', '-qam', 'main')
            self.assertEqual(1, git('merge', 'side').returncode)
            result = self.run_script(root, 'resolve_generated.sh')
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual(['--paths', ''], (root / 'queries').read_text().splitlines())
            self.assertEqual('', git('diff', '--name-only', '--diff-filter=U').stdout)
            self.assertEqual('{"ok": true}\n', ui.read_text())
