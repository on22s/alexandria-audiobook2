"""Native Bash archived runner with independent CPU worker exit statuses."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from tests.test_support import get_isolated_git_environment, requires_linux_queue_tools

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get('ARCHIVED_CORPUS_SOURCE', ROOT / 'run_chains/archive/run_random_corpus.sh'))


@requires_linux_queue_tools
class ArchivedCorpusFailureTests(unittest.TestCase):
    def run_case(self, codes, *, mapping=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'run_chains/archive'
            archive.mkdir(parents=True)
            shutil.copytree(ROOT / 'run_chains/lib', archive.parent / 'lib')
            chain = archive / 'run_random_corpus.sh'
            shutil.copyfile(SOURCE, chain)
            worker = root / 'run_with_restart.sh'
            if mapping:
                (root / '.local_books.tsv').write_text(''.join(
                    f'local_book_{key}_pair\tClip {key}.wav|Text $USER {key}.txt\n' for key in 'abh'))
            worker.write_text('#!' + sys.executable + '\nimport json,os,sys\nfrom pathlib import Path\n'
                'p=Path(os.environ["CPU_DISPATCHES"])\n'
                'count=len(p.read_text().splitlines()) if p.exists() else 0\n'
                'with p.open("a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                'sys.exit(json.loads(os.environ["CPU_EXIT_CODES"])[count])\n')
            worker.chmod(0o755)
            env = {**os.environ, 'HF_TOKEN': 'cpu-fixture', 'AUDIO_DIR': str(root / 'audio with spaces'),
                   'SOURCE_DIR': str(root / 'sources with spaces'), 'CPU_DISPATCHES': str(root / 'dispatch.jsonl'),
                   'CPU_EXIT_CODES': json.dumps(codes)}
            result = subprocess.run(['bash', str(chain)], env=env, capture_output=True, text=True, timeout=10)
            log = root / 'dispatch.jsonl'
            dispatches = [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []
            return result, dispatches

    def test_failed_workers_still_attempt_later_pairs_and_cannot_print_success(self):
        for codes in ([1, 0, 0], [0, 2, 0], [1, 2, 7]):
            with self.subTest(codes=codes):
                result, dispatches = self.run_case(codes)
                self.assertEqual(1, result.returncode, result.stdout + result.stderr)
                self.assertEqual(3, len(dispatches))
                self.assertNotIn('Random corpus test complete', result.stdout)
                self.assertIn('random_corpus FAILED', result.stdout)
                for index, code in enumerate(codes, 1):
                    if code:
                        self.assertIn(f'corpus_{index} = failed:{code}', result.stdout)
                self.assertTrue(all('--limit' in args and args[args.index('--limit') + 1] == '5'
                                    for args in dispatches))

    def test_missing_mapping_refuses_before_worker(self):
        result, dispatches = self.run_case([0, 0, 0], mapping=False)
        self.assertNotEqual(0, result.returncode)
        self.assertIn(".local_books.tsv", result.stderr)
        self.assertEqual([], dispatches)

    def test_success_requires_all_three_workers(self):
        result, dispatches = self.run_case([0, 0, 0])
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual(3, len(dispatches))
        for key, args in zip("bha", dispatches, strict=True):
            self.assertEqual(f"Clip {key}.wav", Path(args[args.index("--audio") + 1]).name)
            self.assertEqual(f"Text $USER {key}.txt", Path(args[args.index("--source") + 1]).name)
        self.assertIn('3/3 stages ok', result.stdout)
        self.assertIn('Random corpus test complete', result.stdout)

    def test_interrupt_preserves_130_and_does_not_dispatch_more_pairs(self):
        result, dispatches = self.run_case([130, 0, 0])
        self.assertEqual(130, result.returncode)
        self.assertEqual(1, len(dispatches))
        self.assertNotIn('Random corpus test complete', result.stdout)

    def test_dated_chains_resolve_all_books_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "ab_test_runtime"
            runtime.mkdir()
            shutil.copytree(ROOT / "run_chains/lib", root / "run_chains/lib")
            interpreter = root / "app/env/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            cache = root / "dedup_analysis/embeddings_cache.pkl"
            cache.parent.mkdir()
            cache.write_bytes(b"fixture")
            env = get_isolated_git_environment({"ALEXANDRIA_SIBLING_PYTHON": str(root / "missing")})

            def run_chain(chain):
                result = subprocess.run(["bash", str(chain)], cwd=root, capture_output=True,
                                        text=True, timeout=10, env=env)
                self.assertEqual(1, result.returncode)
                self.assertNotIn("no embedding cache", result.stderr)
                self.assertNotIn("Sample Orbit", result.stderr + result.stdout)
                return result.stderr

            rows = [{"dataset": "sample_local_book_a.zip", "book": "local_book_a"},
                    {"dataset": "other_local_book_b.zip", "book": "local_book_b"},
                    {"dataset": "plain.zip", "book": "plain"}]
            selection = runtime / "tight_selection_books.json"
            selection.write_text(json.dumps({"books": rows}))
            regate = runtime / "regate_all75_list.tsv"
            regate.write_text("".join(f"tag{i}\t{r['dataset']}\t{r['book']}\t0.2\n" for i, r in enumerate(rows)))
            mapping = root / ".local_books.tsv"
            for name in ("half_arm_20260905", "middle_arm_20260905", "tight_selection_finish_seed1_20260905",
                         "tight_selection_wide_20260905", "tight_selection_wide_20260905b",
                         "regate_all75_guarded_20260906"):
                chain = runtime / (name + ".sh")
                shutil.copyfile(ROOT / "ab_test_runtime" / chain.name, chain)
                for missing in ("local_book_a", "local_book_b", None):
                    with self.subTest(chain=name, missing=missing):
                        mapping.unlink(missing_ok=True)
                        if missing != "local_book_a":
                            mapping.write_text("local_book_a\tSample Orbit\n" +
                                               ("" if missing else "local_book_b\tBlue Moon\n"))
                        error = run_chain(chain)
                        if missing:
                            self.assertIn(".local_books.tsv", error)
                            self.assertIn(missing, error)
                            self.assertNotIn("no speechbrain interpreter", error)
                        else:
                            self.assertIn("no speechbrain interpreter", error)
                if not name.startswith("regate"):
                    for content, failure in (("{", "JSONDecodeError"), ("{}", "KeyError")):
                        with self.subTest(chain=name, failure=failure):
                            selection.write_text(content)
                            error = run_chain(chain)
                            self.assertIn(failure, error)
                            self.assertNotIn("no speechbrain interpreter", error)
                    selection.write_text(json.dumps({"books": rows}))
            for source in (selection, regate):
                result = subprocess.run(["bash", "-c", 'source run_chains/lib/local_books.sh && '
                                         'get_local_dataset_rows "$PWD" "$1" "$2"', "test", str(source), sys.executable],
                                        cwd=root, capture_output=True, text=True, timeout=10, check=True)
                first = "tag0" if source == regate else "sample_local_book_a.zip"
                self.assertEqual([first, "sample_sample_orbit.zip", "Sample Orbit"],
                                 result.stdout.splitlines()[0].split("\t")[:3])
                self.assertEqual(["plain.zip", "plain"], result.stdout.splitlines()[2].split("\t")[1:3])

    def test_unreadable_local_inputs_fail_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mapping = root / '.local_books.tsv'
            mapping.write_text('local_book_a\tSample Orbit\n')
            mapping.chmod(0)
            for helper in ('get_local_book "$1" local_book_a', 'get_local_dataset_rows "$1" "$1/missing.tsv" "$2"'):
                if helper.startswith('get_local_book ') and os.geteuid() == 0:
                    continue  # Root can read mode 000.
                with self.subTest(helper=helper):
                    result = subprocess.run(['bash', '-c', 'source "$3" && ' + helper, 'test', str(root),
                                             sys.executable, str(ROOT / 'run_chains/lib/local_books.sh')],
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(1, result.returncode)
                    self.assertEqual('', result.stdout)
                    if helper.startswith('get_local_book '):
                        self.assertIn('Provide the ignored .local_books.tsv', result.stderr)

    def test_dataset_ids_restore_exact_inputs_without_changing_the_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            listing = root / 'rows.json'
            listing.write_text(json.dumps({'books': [{'dataset': 'local_dataset_001.zip',
                                                      'book': 'local_source_001'},
                                                     {'dataset': 'local_dataset_001.zip',
                                                      'book': 'local_source_001', 'tag': 'prior_gate'}]}))
            mapping = root / '.local_books.tsv'
            for missing in ('local_source_001', 'local_dataset_001', None):
                with self.subTest(missing=missing):
                    entries = {'local_source_001': 'Sample $USER & Orbit', 'local_dataset_001': "Pilot's [a].zip"}
                    mapping.write_text(''.join(f'{k}\t{v}\n' for k, v in entries.items() if k != missing))
                    result = subprocess.run(['bash', '-c', 'source "$3" && get_local_dataset_rows "$1" "$1/rows.json" "$2"',
                                             'test', str(root), sys.executable, str(ROOT / 'run_chains/lib/local_books.sh')],
                                            capture_output=True, text=True, timeout=10)
                    if missing:
                        self.assertEqual(1, result.returncode)
                        self.assertIn(missing, result.stderr)
                    else:
                        self.assertEqual(0, result.returncode, result.stderr)
                        self.assertEqual("local_dataset_001.zip\tPilot's [a].zip\tSample $USER & Orbit\t\n"
                                         "prior_gate\tPilot's [a].zip\tSample $USER & Orbit\t\n", result.stdout)

    def test_restored_zip_name_keeps_ampersand_and_drops_crlf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.local_books.tsv').write_bytes(b'local_book_a\tSun & Moon\r\n')
            listing = root / 'rows.tsv'
            listing.write_text('tag\tpre_local_book_a.zip\tlocal_book_a\t1\n')
            result = subprocess.run(['bash', '-c', f'source {ROOT}/run_chains/lib/local_books.sh && '
                                     'get_local_dataset_rows "$1" "$2" "$3"', 'test', str(root), str(listing),
                                     sys.executable], capture_output=True, text=True, timeout=10, check=True)
            self.assertEqual(['tag', 'pre_sun_&_moon.zip', 'Sun & Moon', '1'],
                             result.stdout.rstrip('\n').split('\t'))
