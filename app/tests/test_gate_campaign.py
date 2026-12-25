"""Real gate input hashes, PCM and publisher admission, without inference."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tests import hypothesis_profile
from hypothesis import example, given
from hypothesis import strategies as st

import gate_campaign as campaign
import promote_adapters
from tests.test_identity_gate_completion import make_inputs, measured_document


class GateCampaignTests(unittest.TestCase):
    def test_campaign_writers_serialize_and_preserve_durable_results(self):
        for operation in ('result', 'completion', 'restart'):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as tmp:
                gates, queue, journal = self.prepare(Path(tmp))
                campaign.save_campaign_start(queue, journal)
                original_id = campaign.get_campaign_document(journal)['campaign_id']
                if operation == 'completion':
                    campaign.save_campaign_result(journal, 'b', 0, lines=10)
                measured = threading.Event()
                release = threading.Event()
                attempted = threading.Event()
                entered = threading.Event()
                errors = []
                measure = campaign.get_measured_campaign_member
                read = campaign.get_campaign_document
                write = campaign.atomic_json_write

                def blocked_measure(*args):
                    if threading.current_thread().name == 'campaign-first':
                        measured.set()
                        if not release.wait(5):
                            raise RuntimeError('fixture did not release measurement')
                    return measure(*args)

                def observed_read(*args):
                    if threading.current_thread().name == 'campaign-second':
                        entered.set()
                    return read(*args)

                def observed_write(*args, **kwargs):
                    if threading.current_thread().name == 'campaign-second':
                        entered.set()
                    return write(*args)

                def worker(first):
                    try:
                        if first:
                            campaign.save_campaign_result(journal, 'a', 0, lines=10)
                        else:
                            attempted.set()
                            if operation == 'result':
                                campaign.save_campaign_result(journal, 'b', 0, lines=10)
                            elif operation == 'completion':
                                campaign.save_campaign_completion(journal, lines=10)
                            else:
                                campaign.save_campaign_start(queue, journal)
                    except Exception as error:
                        errors.append(error)

                first = threading.Thread(target=worker, args=(True,), name='campaign-first')
                second = threading.Thread(target=worker, args=(False,), name='campaign-second')
                with patch.object(campaign, 'get_measured_campaign_member', blocked_measure), \
                     patch.object(campaign, 'get_campaign_document', observed_read), \
                     patch.object(campaign, 'atomic_json_write', observed_write):
                    first.start()
                    try:
                        self.assertTrue(measured.wait(2))
                        second.start()
                        self.assertTrue(attempted.wait(2))
                        self.assertFalse(entered.wait(.2), 'writer entered a live journal transaction')
                    finally:
                        release.set()
                        first.join(5)
                        if second.ident is not None:
                            second.join(5)
                self.assertFalse(first.is_alive())
                self.assertFalse(second.is_alive())
                self.assertEqual([], errors)
                saved = campaign.get_campaign_document(journal)
                if operation == 'restart':
                    self.assertNotEqual(original_id, saved['campaign_id'])
                    self.assertTrue(all('rc' not in row for row in saved['members'].values()))
                else:
                    self.assertTrue(all(row['rc'] == 0 and row['sha256']
                                        for row in saved['members'].values()))
                    if operation == 'completion':
                        self.assertEqual('complete', saved['status'])

    def prepare(self, root):
        gates = root / 'gates'
        gates.mkdir()
        queue = root / 'queue.tsv'
        rows = []
        for name in ('a', 'b'):
            adapter, data = make_inputs(root / name)
            gate = measured_document(adapter, data)
            gate['provenance'] = {'commit': 'known-fixture'}
            (gates / f'gate_promote__{name}.json').write_text(json.dumps(gate))
            rows.append(f'{name}\t{adapter}\t{data}')
        queue.write_text('\n'.join(rows) + '\n')
        journal = gates / campaign.JOURNAL_NAME
        return gates, queue, journal

    def read(self, gates, name):
        reader = promote_adapters.get_gate_evidence
        baseline = os.environ.get('GATE_CAMPAIGN_BASELINE')
        if baseline:
            tree = ast.parse(Path(baseline).read_text())
            node = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == 'get_gate_evidence')
            namespace = dict(promote_adapters.__dict__)
            exec(compile(ast.Module(body=[node], type_ignores=[]), baseline, 'exec'), namespace)
            reader = namespace['get_gate_evidence']
        with patch.object(promote_adapters, 'GATES', str(gates)), \
             patch.object(promote_adapters, 'GATE_PREFIX', 'gate_promote__'), \
             patch.object(promote_adapters, 'get_gate_evidence', reader):
            return promote_adapters.gate_result(name)

    def test_interrupted_campaign_refuses_both_new_and_old_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            gates, queue, journal = self.prepare(Path(tmp))
            self.assertIsNotNone(self.read(gates, 'a'))  # legacy gate policy
            campaign.save_campaign_start(queue, journal)
            campaign.save_campaign_result(journal, 'a', 0, lines=10)
            self.assertIsNone(self.read(gates, 'a'))
            self.assertIsNone(self.read(gates, 'b'))
            before = journal.read_bytes()
            with self.assertRaises(ValueError):
                campaign.save_campaign_completion(journal, lines=10)
            self.assertEqual(before, journal.read_bytes())
            campaign.save_campaign_result(journal, 'b', 0, lines=10)
            campaign.save_campaign_completion(journal, lines=10)
            self.assertIsNotNone(self.read(gates, 'a'))
            self.assertIsNotNone(self.read(gates, 'b'))
            # Restart invalidates prior completion before any new measurement.
            campaign.save_campaign_start(queue, journal)
            self.assertIsNone(self.read(gates, 'a'))

    def test_changed_other_member_refuses_whole_completed_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            gates, queue, journal = self.prepare(Path(tmp))
            campaign.save_campaign_start(queue, journal)
            for name in ('a', 'b'):
                campaign.save_campaign_result(journal, name, 0, lines=10)
            campaign.save_campaign_completion(journal, lines=10)
            before = journal.read_bytes()
            path = gates / 'gate_promote__b.json'
            path.write_bytes(path.read_bytes() + b'\n')
            self.assertIsNone(self.read(gates, 'a'))
            self.assertIsNone(self.read(gates, 'b'))
            self.assertEqual(before, journal.read_bytes())

    def test_measured_rejection_completes_campaign_but_keeps_false_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            gates, queue, journal = self.prepare(Path(tmp))
            row = queue.read_text().splitlines()[0].split('\t')
            doc = measured_document(Path(row[1]), Path(row[2]), [0.4] * 10)
            doc['provenance'] = {'commit': 'known-fixture'}
            (gates / 'gate_promote__a.json').write_text(json.dumps(doc))
            campaign.save_campaign_start(queue, journal)
            with self.assertRaises(ValueError):
                campaign.save_campaign_result(journal, 'a', False, lines=10)
            campaign.save_campaign_result(journal, 'a', 3, lines=10)
            campaign.save_campaign_result(journal, 'b', 0, lines=10)
            campaign.save_campaign_completion(journal, lines=10)
            self.assertIs(self.read(gates, 'a')['passed'], False)
            self.assertEqual('complete', json.loads(journal.read_text())['status'])

    def test_view_record_cannot_describe_an_incomplete_campaign_as_measured(self):
        from experiments import record_views
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gates, queue, journal = self.prepare(root)
            destination = root / 'ab_test_runtime/experiments'
            destination.parent.mkdir()
            gates.rename(destination)
            journal = destination / campaign.JOURNAL_NAME
            campaign.save_campaign_start(queue, journal)
            with self.assertRaises(ValueError):
                record_views.gate_score('a', str(root))
            for name in ('a', 'b'):
                campaign.save_campaign_result(journal, name, 0, lines=10)
            campaign.save_campaign_completion(journal, lines=10)
            evidence = record_views.gate_score('a', str(root))
            self.assertEqual(0.8, evidence['median_ecapa'])
            self.assertIs(evidence['passed'], True)

    def test_failed_or_forged_measurement_cannot_complete(self):
        for kind in ('technical', 'wrong_status', 'missing_scores', 'provenance_error'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                gates, queue, journal = self.prepare(Path(tmp))
                campaign.save_campaign_start(queue, journal)
                path = gates / 'gate_promote__a.json'
                doc = json.loads(path.read_text())
                if kind == 'missing_scores':
                    doc.pop('ecapa_scores')
                elif kind == 'provenance_error':
                    doc['provenance'] = {'error': 'missing dependency'}
                path.write_text(json.dumps(doc))
                if kind == 'technical':
                    campaign.save_campaign_result(journal, 'a', 7, lines=10)
                else:
                    with self.assertRaises(ValueError):
                        campaign.save_campaign_result(journal, 'a', 3 if kind == 'wrong_status' else 0, lines=10)
                with self.assertRaises(ValueError):
                    campaign.save_campaign_completion(journal, lines=10)
                self.assertIsNone(self.read(gates, 'a'))

    def test_corrupt_journal_refuses_but_unrelated_standalone_gate_keeps_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            gates, queue, journal = self.prepare(Path(tmp))
            standalone = gates / 'gate_promote__standalone.json'
            standalone.write_text('{"passed": true}')
            campaign.save_campaign_start(queue, journal)
            self.assertIsNotNone(self.read(gates, 'standalone'))
            for contents in ('broken', '[]', '{"schema_version":1}'):
                journal.write_text(contents)
                self.assertIsNone(self.read(gates, 'a'))
                self.assertIsNone(self.read(gates, 'standalone'))


def _patch_default_encoding(encoding_name):
    real_text_encoding = io.text_encoding

    def forced_text_encoding(encoding, stacklevel=2):
        if encoding is None or encoding == 'locale':
            return encoding_name
        return real_text_encoding(encoding, stacklevel)

    return patch.object(io, 'text_encoding', side_effect=forced_text_encoding)


_QUEUE_FIELD_CHARS = st.characters(
    blacklist_categories=('Cc', 'Cs', 'Zl', 'Zp'),
    blacklist_characters=('\t',),
)
_MEMBER_NAME_CHARS = st.characters(
    blacklist_categories=('Cc', 'Cs', 'Zl', 'Zp'),
    blacklist_characters=('\t', '/', '\\', ':'),
)
_VALID_MEMBER_NAME = st.text(_MEMBER_NAME_CHARS, min_size=1, max_size=24).filter(
    lambda s: (
        not s.startswith('#')
        and s not in ('.', '..')
        and PurePosixPath(s).name == s
        and PureWindowsPath(s).name == s
        and Path(s).name == s
        and len(s.splitlines()) == 1
    )
)
_VALID_QUEUE_PATH = st.text(_QUEUE_FIELD_CHARS, min_size=1, max_size=40).filter(
    lambda s: len(s.splitlines()) == 1
)
_QUEUE_COMMENT = st.text(_QUEUE_FIELD_CHARS, min_size=0, max_size=32).map(
    lambda s: '#' + s
).filter(lambda s: len(s.splitlines()) == 1)
_QUEUE_ENTRIES = st.lists(
    st.tuples(_VALID_MEMBER_NAME, _VALID_QUEUE_PATH, _VALID_QUEUE_PATH),
    min_size=1,
    max_size=5,
    unique_by=lambda row: row[0],
)
_INVALID_UTF8_BYTES = st.sampled_from((
    b'\x80',
    b'\xc0\xaf',
    b'\xe2\x28\xa1',
    b'\xed\xa0\x80',
    b'\xff',
))
_ASCII_TOKEN = st.text(
    st.characters(min_codepoint=0x21, max_codepoint=0x7E,
                  blacklist_characters=('#', '/', '\\', ':', '\t')),
    min_size=1,
    max_size=12,
).filter(lambda s: s not in ('.', '..'))


class GateCampaignUtf8QueueTests(unittest.TestCase):
    def test_save_campaign_start_reads_utf8_queue_under_c_locale_subprocess(self):
        app_dir = Path(__file__).resolve().parents[1]
        script = '\n'.join((
            'import subprocess, sys',
            'from pathlib import Path',
            'import gate_campaign',
            'root = Path(sys.argv[1])',
            'queue = root / "queue.tsv"',
            'expected = {',
            '    "caf\\u00e9_voice": {"adapter": "models/caf\\u00e9/adapter", "dataset": "models/caf\\u00e9/data"},',
            '    "\\u58f0_\\u3042": {"adapter": "models/\\u58f0/adapter", "dataset": "models/\\u3042/data"},',
            '    "\\u0433\\u043e\\u043b\\u043e\\u0441": {"adapter": "models/\\u0433\\u043e\\u043b\\u043e\\u0441/adapter", "dataset": "models/\\u0433\\u043e\\u043b\\u043e\\u0441/data"},',
            '}',
            'lines = ["# \\u30b3\\u30e1\\u30f3\\u30c8 caf\\u00e9"]',
            'for name, row in expected.items():',
            '    lines.append(f"{name}\\t{row[\'adapter\']}\\t{row[\'dataset\']}")',
            'queue.write_bytes(("\\n".join(lines) + "\\n").encode("utf-8"))',
            'direct_journal = root / "direct_journal.json"',
            'gate_campaign.save_campaign_start(queue, direct_journal)',
            'direct_doc = gate_campaign.get_campaign_document(direct_journal)',
            'assert direct_doc["schema_version"] == 1, direct_doc',
            'assert direct_doc["status"] == "running", direct_doc',
            'assert direct_doc["members"] == expected, direct_doc["members"]',
            'cli_journal = root / "cli_journal.json"',
            'cli_proc = subprocess.run(',
            '    [sys.executable, "-X", "warn_default_encoding",',
            '     "-W", "error::EncodingWarning:__main__",',
            '     str(Path(gate_campaign.__file__)), "start", str(queue), str(cli_journal)],',
            '    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,',
            ')',
            'assert cli_proc.returncode == 0, (cli_proc.returncode, cli_proc.stdout, cli_proc.stderr)',
            'cli_doc = gate_campaign.get_campaign_document(cli_journal)',
            'assert cli_doc["members"] == expected, cli_doc["members"]',
            'bad_queue = root / "bad_queue.tsv"',
            'bad_queue.write_bytes(b"bad\\xffname\\tmodels/a\\tmodels/d\\n")',
            'bad_journal = root / "bad_journal.json"',
            'try:',
            '    gate_campaign.save_campaign_start(bad_queue, bad_journal)',
            'except UnicodeDecodeError:',
            '    pass',
            'else:',
            '    raise AssertionError("expected UnicodeDecodeError for invalid UTF-8 queue")',
            'assert not bad_journal.exists()',
            'bad_cli_journal = root / "bad_cli_journal.json"',
            'bad_proc = subprocess.run(',
            '    [sys.executable, "-X", "warn_default_encoding",',
            '     "-W", "error::EncodingWarning:__main__",',
            '     str(Path(gate_campaign.__file__)), "start", str(bad_queue), str(bad_cli_journal)],',
            '    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,',
            ')',
            'assert bad_proc.returncode == 1, (bad_proc.returncode, bad_proc.stdout, bad_proc.stderr)',
            'assert "REFUSING re-gate campaign" in bad_proc.stderr, bad_proc.stderr',
            'assert not bad_cli_journal.exists()',
        ))
        env = dict(os.environ)
        env.update({
            'LC_ALL': 'C',
            'LANG': 'C',
            'LC_CTYPE': 'C',
            'PYTHONUTF8': '0',
            'PYTHONCOERCECLOCALE': '0',
            'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONPATH': os.pathsep.join((str(app_dir), str(app_dir.parent))),
        })
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, '-X', 'warn_default_encoding',
                 '-W', 'error::EncodingWarning:gate_campaign',
                 '-c', script, tmp],
                cwd=str(app_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=30,
            )
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)

    def test_save_campaign_start_avoids_cp1252_mojibake_and_preserves_bom_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / 'queue.tsv'
            journal = root / campaign.JOURNAL_NAME
            expected = {
                'caf\u00e9': {'adapter': 'models/caf\u00e9/adapter', 'dataset': 'models/caf\u00e9/data'},
                '\u3042_voice': {'adapter': 'models/\u3042/adapter', 'dataset': 'models/\u3042/data'},
            }
            content = (
                '# \u30b3\u30e1\u30f3\u30c8\n'
                'caf\u00e9\tmodels/caf\u00e9/adapter\tmodels/caf\u00e9/data\n'
                '\u3042_voice\tmodels/\u3042/adapter\tmodels/\u3042/data\n'
            )
            queue.write_bytes(content.encode('utf-8'))
            with _patch_default_encoding('cp1252'):
                campaign.save_campaign_start(queue, journal)
                saved = campaign.get_campaign_document(journal)
            self.assertEqual(expected, saved['members'])

            bom_queue = root / 'bom_queue.tsv'
            bom_journal = root / 'bom_journal.json'
            bom_queue.write_bytes(b'\xef\xbb\xbf# comment\nalpha\tmodels/a\tmodels/d\n')
            with _patch_default_encoding('cp1252'):
                with self.assertRaises(ValueError):
                    campaign.save_campaign_start(bom_queue, bom_journal)
            self.assertFalse(bom_journal.exists())

    def test_utf8_campaign_lifecycle_preserves_exact_gate_sha256_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gates = root / 'gates'
            gates.mkdir()
            queue = root / 'queue.tsv'
            names = ('caf\u00e9_voice', '\u58f0_\u3042')
            rows = ['# non-ASCII queue: caf\u00e9 \u58f0']
            raw_by_name = {}
            for name in names:
                adapter, data = make_inputs(root / name)
                gate = measured_document(adapter, data)
                gate['provenance'] = {'commit': 'known-fixture', 'label': name}
                gate_bytes = json.dumps(gate, ensure_ascii=False).encode('utf-8')
                (gates / f'gate_promote__{name}.json').write_bytes(gate_bytes)
                raw_by_name[name] = gate_bytes
                rows.append(f'{name}\t{adapter}\t{data}')
            queue.write_bytes(('\n'.join(rows) + '\n').encode('utf-8'))
            journal = gates / campaign.JOURNAL_NAME
            with _patch_default_encoding('cp1252'):
                campaign.save_campaign_start(queue, journal)
                for name in names:
                    campaign.save_campaign_result(journal, name, 0, lines=10)
                campaign.save_campaign_completion(journal, lines=10)
                saved = campaign.get_campaign_document(journal)
                self.assertEqual('complete', saved['status'])
                for name in names:
                    expected_sha = hashlib.sha256(raw_by_name[name]).hexdigest()
                    self.assertEqual(expected_sha, saved['members'][name]['sha256'])
                    gate_path = gates / f'gate_promote__{name}.json'
                    doc, digest = campaign.get_campaign_gate_evidence_snapshot(gate_path)
                    self.assertEqual(expected_sha, digest)
                    self.assertEqual(name, doc['provenance']['label'])
                    self.assertEqual(doc, campaign.get_campaign_gate_evidence(gate_path))
                tampered = gates / f'gate_promote__{names[0]}.json'
                tampered.write_bytes(raw_by_name[names[0]] + b' ')
                with self.assertRaises(ValueError):
                    campaign.get_campaign_gate_evidence_snapshot(gates / f'gate_promote__{names[1]}.json')

    @example(
        default_encoding='ascii',
        comments=['# \u30b3\u30e1\u30f3\u30c8'],
        entries=[('caf\u00e9', 'models/caf\u00e9/adapter', 'models/caf\u00e9/data')],
        newline='\n',
        trailing_newline=True,
    )
    @example(
        default_encoding='cp1252',
        comments=['# header'],
        entries=[
            ('caf\u00e9', 'models/caf\u00e9/a', 'models/caf\u00e9/d'),
            ('\u58f0_\u3042', 'models/\u58f0/a', 'models/\u3042/d'),
        ],
        newline='\r\n',
        trailing_newline=False,
    )
    @given(
        default_encoding=st.sampled_from(('ascii', 'cp1252', 'latin-1')),
        comments=st.lists(_QUEUE_COMMENT, min_size=0, max_size=3),
        entries=_QUEUE_ENTRIES,
        newline=st.sampled_from(('\n', '\r\n')),
        trailing_newline=st.booleans(),
    )
    def test_property_save_campaign_start_roundtrips_utf8_queues_under_non_utf8_default_encoding(
        self, default_encoding, comments, entries, newline, trailing_newline
    ):
        lines = list(comments)
        for name, adapter, dataset in entries:
            lines.append(f'{name}\t{adapter}\t{dataset}')
        payload = newline.join(lines) + (newline if trailing_newline else '')
        expected = {
            name: {'adapter': adapter, 'dataset': dataset}
            for name, adapter, dataset in entries
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / 'queue.tsv'
            journal = root / campaign.JOURNAL_NAME
            queue.write_bytes(payload.encode('utf-8'))
            with _patch_default_encoding(default_encoding):
                campaign.save_campaign_start(queue, journal)
                saved = campaign.get_campaign_document(journal)
            self.assertEqual(1, saved['schema_version'])
            self.assertEqual('running', saved['status'])
            self.assertEqual(expected, saved['members'])
            self.assertEqual(saved, json.loads(journal.read_bytes()))

    @example(default_encoding='latin-1', prefix='voice', bad_bytes=b'\xff', suffix='end')
    @given(
        default_encoding=st.sampled_from(('ascii', 'cp1252', 'latin-1')),
        prefix=_ASCII_TOKEN,
        bad_bytes=_INVALID_UTF8_BYTES,
        suffix=_ASCII_TOKEN,
    )
    def test_property_save_campaign_start_rejects_invalid_utf8_queues(
        self, default_encoding, prefix, bad_bytes, suffix
    ):
        raw = prefix.encode('ascii') + bad_bytes + suffix.encode('ascii') + b'\tmodels/a\tmodels/d\n'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / 'queue.tsv'
            journal = root / campaign.JOURNAL_NAME
            queue.write_bytes(raw)
            with _patch_default_encoding(default_encoding):
                with self.assertRaises(UnicodeDecodeError):
                    campaign.save_campaign_start(queue, journal)
            self.assertFalse(journal.exists())

    def test_property_tests_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(2, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)
