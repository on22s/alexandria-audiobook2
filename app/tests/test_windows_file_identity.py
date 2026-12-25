"""One file keeps one identity on Windows, whichever Python reads it (#3812).

The simulated numbers follow the C code of Python 3.12 to 3.14 (Python/fileutils.c
and win32_xstat in Modules/posixmodule.c): a path and an open file share the
64-bit volume number and the 128-bit file ID, and only a path gets the creation
time as ``st_ctime``. Every other value comes from a real file.
"""
import ast
from collections import OrderedDict
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import TypeAdapter, ValidationError

import audio_encoder_identity
import pcm_worker_contract
import utils
import windows_export_staging_directory as staging
import windows_file_identity as rule
from audio_take_history import _version
from tests.test_support import app_python_files

ROOT = Path(__file__).resolve().parents[2]
VOLUME = 0x9AFC1C6E9AFC0D21                      # An NTFS serial; its low half is the short number.
CREATED_NS = 1_700_000_000_123_456_700
NTFS, REFS = 0, 0x700                            # The high half of the 128-bit file ID.
PYTHON_312 = SimpleNamespace(platform='win32', version_info=(3, 12, 0))
PLAIN = {name: getattr(os, name) for name in ('stat', 'lstat', 'fstat')}


class WindowsStat:
    """``os.stat_result`` as Windows fills it: ten values, and the rest by name."""
    def __init__(self, values, fields):
        if len(values) != 10:
            raise TypeError('a stat result has ten positional values')
        self.values, self.fields = tuple(values), dict(fields)

    def __reduce__(self):
        return WindowsStat, (self.values, dict(self.fields))

    def __getitem__(self, index):
        return self.values[index]

    def __getattr__(self, name):
        names = ('st_mode', 'st_ino', 'st_dev', 'st_nlink', 'st_uid', 'st_gid', 'st_size')
        if name in names:
            return self.values[names.index(name)]
        if name.startswith('st_') and name in self.fields:
            return self.fields[name]
        raise AttributeError(name)


def get_short_id(info):
    """The low half of the ID of a real file, also where the tests run on ReFS."""
    return info.st_ino & 0xFFFFFFFFFFFFFFFF


def get_windows_stat(info, *, opened, id_high=NTFS):
    changed_ns = info.st_mtime_ns + 5_000_000_000
    times = {'st_atime': info.st_atime_ns, 'st_mtime': info.st_mtime_ns, 'st_birthtime': CREATED_NS,
             'st_ctime': changed_ns if opened else CREATED_NS}
    fields = {**{name: value / 1e9 for name, value in times.items()},
              **{name + '_ns': value for name, value in times.items()}, 'st_file_attributes': 32}
    return WindowsStat((info.st_mode, id_high << 64 | get_short_id(info), VOLUME, info.st_nlink, 0, 0,
                        info.st_size, *(times[name] // 10**9 for name in ('st_atime', 'st_mtime', 'st_ctime'))),
                       fields)


def get_stat_with_own_numbers(info):
    """The values of this system in the form that the rule reads, so that every other reader agrees with it."""
    fields = {name: getattr(info, name) for name in dir(info) if name.startswith('st_')}
    return WindowsStat(tuple(info), {**fields, 'st_birthtime': info.st_ctime, 'st_birthtime_ns': info.st_ctime_ns})


class SimulatedWindows:
    """Give ``os`` the three calls of Python 3.12 on Windows, then load the rule."""
    def __init__(self, *, id_high=NTFS, with_rule=True, with_own_numbers=False):
        self.id_high, self.with_rule, self.with_own_numbers = id_high, with_rule, with_own_numbers

    def __enter__(self):
        def get_call(name):
            def call(*args, **kwargs):
                info = PLAIN[name](*args, **kwargs)
                if self.with_own_numbers:
                    return get_stat_with_own_numbers(info)
                opened = name == 'fstat' or type(args[0]) is int
                return get_windows_stat(info, opened=opened, id_high=self.id_high)
            return call
        calls = {name: get_call(name) for name in PLAIN}
        sets = {name: {calls.get(getattr(call, '__name__', ''), call) for call in getattr(os, name)}
                for name in ('supports_dir_fd', 'supports_fd', 'supports_follow_symlinks')}
        self.patches = [patch.multiple(os, **calls, **sets), patch.object(rule, 'sys', PYTHON_312)]
        for item in self.patches:
            item.start()
        if self.with_rule:
            rule.ensure_windows_file_identity()
        return self

    def __exit__(self, *_):
        for item in reversed(self.patches):
            item.stop()


class OneIdentityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'line_0001.wav'
        self.path.write_bytes(b'finished audio')

    def get_versions(self):
        with open(self.path, 'rb') as stream:
            found = [os.stat(self.path), os.lstat(self.path), os.stat(stream.fileno()), os.fstat(stream.fileno())]
            if sys.version_info >= (3, 11):      # Python 3.10's pathlib stores the calls when it loads.
                found += [self.path.stat(), self.path.lstat()]
            return [_version(info) for info in found]

    def test_a_path_and_its_open_file_give_one_version(self):
        for id_high in (NTFS, REFS):
            with self.subTest(id_high=id_high):
                with SimulatedWindows(id_high=id_high, with_rule=False):
                    self.assertEqual(2, len(set(self.get_versions())), 'The simulation shows no split')
                with SimulatedWindows(id_high=id_high):
                    self.assertEqual(1, len(set(self.get_versions())))

    def test_a_result_has_the_meaning_that_python_3_10_gave_it(self):
        plain = PLAIN['stat'](self.path)
        with SimulatedWindows(), open(self.path, 'rb') as stream:
            for info in (os.stat(self.path), os.fstat(stream.fileno())):
                self.assertEqual((VOLUME & 0xFFFFFFFF, get_short_id(plain), plain.st_size, plain.st_mtime_ns, CREATED_NS),
                                 _version(info))
                self.assertEqual((CREATED_NS // 10**9, CREATED_NS / 1e9), (info[9], info.st_ctime))
                self.assertEqual((CREATED_NS, CREATED_NS / 1e9), (info.st_birthtime_ns, info.st_birthtime))
                self.assertEqual((plain.st_mode, plain.st_nlink, plain.st_atime_ns, 32),
                                 (info.st_mode, info.st_nlink, info.st_atime_ns, info.st_file_attributes))
                self.assertEqual((int(plain.st_atime), int(plain.st_mtime)), (info[7], info[8]))

    def test_a_replaced_file_of_the_same_size_and_times_stays_a_different_file(self):
        with SimulatedWindows():
            before = _version(os.stat(self.path))
            times = os.stat(self.path)
            other = self.path.with_name('other.wav')
            other.write_bytes(b'FINISHED AUDIO')
            os.utime(other, ns=(times.st_atime_ns, times.st_mtime_ns))
            os.replace(other, self.path)
            after = _version(os.stat(self.path))
            self.assertEqual(before[2:], after[2:])
            self.assertNotEqual(before, after)

    def test_file_ids_that_differ_only_above_64_bits_stay_different(self):
        versions = set()
        for id_high in (REFS, REFS + 1):
            with SimulatedWindows(id_high=id_high):
                versions.add(_version(os.stat(self.path)))
        self.assertEqual(2, len(versions))

    def test_saved_prompts_and_settings_can_be_read(self):
        # The Setup tab answered 500: this reader compares the path with the open file.
        self.path.write_text('{"voice": "calm"}', encoding='utf-8')
        with SimulatedWindows(with_rule=False), self.assertRaises(OSError):
            utils.read_file_snapshot(str(self.path))
        with SimulatedWindows():
            payload, _version_and_token = utils.read_file_snapshot(str(self.path))
        self.assertEqual({'voice': 'calm'}, json.loads(payload))

    def test_a_real_file_has_one_version_after_a_later_change(self):
        # On Windows this uses the real calls: only the open file shows the time of os.utime.
        os.utime(self.path, ns=(CREATED_NS, CREATED_NS))
        self.assertEqual(1, len(set(self.get_versions())))
        self.assertLess(self.path.stat().st_dev, 2**64)


class ReplacedCallTests(unittest.TestCase):
    def test_other_systems_and_older_pythons_keep_their_own_calls(self):
        for platform, version in (('linux', (3, 12)), ('darwin', (3, 14)), ('win32', (3, 10, 11)),
                                  ('win32', (3, 11, 9))):
            with self.subTest(platform=platform, version=version), SimulatedWindows(with_rule=False), \
                    patch.object(rule, 'sys', SimpleNamespace(platform=platform, version_info=version)):
                before = (os.stat, os.lstat, os.fstat)
                rule.ensure_windows_file_identity()
                self.assertEqual(before, (os.stat, os.lstat, os.fstat))

    def test_a_second_request_changes_nothing(self):
        with SimulatedWindows():
            before = (os.stat, os.lstat, os.fstat)
            rule.ensure_windows_file_identity()
            self.assertEqual(before, (os.stat, os.lstat, os.fstat))

    def test_the_standard_library_still_finds_what_each_call_supports(self):
        def get_support():
            return {(group, name): getattr(os, name) in getattr(os, group) for name in PLAIN
                    for group in ('supports_dir_fd', 'supports_fd', 'supports_follow_symlinks')}
        with SimulatedWindows(with_rule=False):
            before = get_support()
        self.assertEqual({True, False}, set(before.values()))
        with SimulatedWindows():
            self.assertEqual(before, get_support())

    def test_every_argument_reaches_the_call(self):
        # Without follow_symlinks=False, a link would show the identity of its target.
        seen = []

        def stat(*args, **kwargs):
            seen.append((args, kwargs))
            return get_windows_stat(PLAIN['stat'](__file__), opened=False)
        kept = rule._KeptCall(stat)
        kept('line_0001.wav', dir_fd=3, follow_symlinks=False)
        self.assertEqual([(('line_0001.wav',), {'dir_fd': 3, 'follow_symlinks': False})], seen)
        self.assertEqual('stat', getattr(kept, '__name__', None))

    def test_a_class_can_store_a_call_like_the_built_in(self):
        with SimulatedWindows():
            class Holder:
                stat = os.stat
            self.assertEqual(os.stat(ROOT).st_ino, Holder().stat(ROOT).st_ino)


class FakeKernel:
    """The two queries of kernel32 for one file. A volume without long IDs refuses the second."""
    def __init__(self, info, *, id_high=NTFS, long_id=True, zero_id=False, short_id=None):
        self.info, self.id_high, self.long_id, self.zero_id = info, id_high, long_id, zero_id
        self.short_id = get_short_id(info) if short_id is None else short_id
        self.long_queries = 0

    def GetFileInformationByHandle(self, _handle, target):
        found = target._obj
        found.volume, found.links, found.attributes = VOLUME & 0xFFFFFFFF, self.info.st_nlink, 32
        found.index_high, found.index_low = divmod(self.short_id, 2**32)
        found.size_high, found.size_low = 0, self.info.st_size
        return 1

    def GetFileInformationByHandleEx(self, handle, kind, target, size):
        self.long_queries += 1
        if (handle, kind, size) != (1, 18, 24) or not self.long_id:
            return 0
        words = ctypes.cast(target, ctypes.POINTER(ctypes.c_uint64))
        words[0] = VOLUME
        words[1] = 0 if self.zero_id else get_short_id(self.info)
        words[2] = 0 if self.zero_id else self.id_high
        return 1


def get_native_information(kernel):
    handle = object.__new__(staging._Handle)
    handle.api, handle.handle = kernel, 1
    return handle.information()


class NativeHandleTests(unittest.TestCase):
    def setUp(self):
        stream = tempfile.TemporaryFile()
        self.addCleanup(stream.close)
        stream.write(b'finished audio')
        stream.flush()
        self.descriptor = stream.fileno()
        self.info = PLAIN['fstat'](self.descriptor)

    def test_the_native_identity_is_the_one_that_python_reports(self):
        for id_high in (NTFS, REFS):
            with self.subTest(id_high=id_high), SimulatedWindows(id_high=id_high):
                info = get_native_information(FakeKernel(self.info, id_high=id_high))
                python = os.fstat(self.descriptor)
                self.assertEqual((python.st_dev, python.st_ino), staging._identity(info))
                self.assertEqual((32, self.info.st_nlink, 14), (info.attributes, info.links, info.size_low))

    def test_every_bit_of_a_long_file_id_is_kept(self):
        # The last row is a real ReFS folder: only a high half, and a short ID that is not the low half.
        for low, high, short in ((2**64 - 1, NTFS, None), (2**64 - 1, 2**64 - 1, None), (0, 0x703, 0x3000000000000703)):
            info = SimpleNamespace(st_ino=low, st_nlink=1, st_size=14)
            with self.subTest(low=low, high=high), SimulatedWindows():
                found = get_native_information(FakeKernel(info, id_high=high, short_id=short))
                self.assertEqual((VOLUME & 0xFFFFFFFF, high << 64 | low), staging._identity(found))

    def test_a_volume_without_long_ids_keeps_the_short_numbers(self):
        for options in ({'long_id': False}, {'zero_id': True}):
            with self.subTest(**options), SimulatedWindows():
                info = get_native_information(FakeKernel(self.info, **options))
                self.assertEqual((VOLUME & 0xFFFFFFFF, get_short_id(self.info)), staging._identity(info))

    def test_python_3_10_asks_only_for_the_short_numbers(self):
        with patch.object(rule, 'sys', SimpleNamespace(platform='win32', version_info=(3, 10, 11))):
            kernel = FakeKernel(self.info, id_high=REFS)
            self.assertEqual((VOLUME & 0xFFFFFFFF, get_short_id(self.info)),
                             staging._identity(get_native_information(kernel)))
            self.assertEqual(0, kernel.long_queries)


def is_accepted(part, value):
    try:
        return part.validate_python(value) == value
    except ValidationError:
        return False


class LongFileIdTests(unittest.TestCase):
    def test_a_media_worker_accepts_a_128_bit_file_id(self):
        for contract in (pcm_worker_contract, audio_encoder_identity):
            part = TypeAdapter(contract.VersionPart)
            for value, expected in ((0, True), (2**128 - 1, True), (-1, False), (2**128, False), (1.0, False),
                                    (True, False)):
                with self.subTest(contract=contract.__name__, value=value):
                    self.assertEqual(expected, is_accepted(part, value))


FIELDS = frozenset(('st_dev', 'st_ino', 'st_ctime', 'st_ctime_ns'))
# These readers do without the rule: each compares device and ID only, and takes both sides in one process.
SAME_SOURCE = {
    'alexandria_run_manifest.py': 'an inherited lock against its path',
    'alexandria_zip_publication.py': 'ZIP volumes, path against path',
    'app/benchmark_environment_identity.py': 'an untracked file, path against open file',
    'app/experiments/validation_helpers.py': 'evidence of one validation run',
    'tools/api_fuzz/guard/apifuzz_guard.py': 'Linux only',
    'tools/api_fuzz/sandbox.py': 'Linux only',
    'tools/diagnostics/macos_369_native_probe.py': 'macOS only',
}


class SourceTree:
    """The imports that every production module runs while it loads."""
    def __init__(self):
        self.files, self.trees = OrderedDict(), {}
        for folder, prefix in (('app', ''), ('app/routers', 'routers.'), ('app/experiments', 'experiments.'),
                               ('.', ''), ('tools/voice_lab', '')):
            for path in sorted((ROOT / folder).glob('*.py')):
                self.files.setdefault(prefix + path.stem, path)
        for path in app_python_files(ROOT / 'tools'):
            if path not in self.files.values():
                self.files[path.relative_to(ROOT).as_posix()] = path

    def get_tree(self, name):
        if name not in self.trees:
            self.trees[name] = ast.parse(self.files[name].read_bytes())
        return self.trees[name]

    def get_loading_nodes(self, name):
        pending = [self.get_tree(name)]
        while pending:
            node = pending.pop()
            yield node
            pending.extend(child for child in ast.iter_child_nodes(node)
                           if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))

    def get_imports(self, name):
        found = set()
        package = name.rpartition('.')[0] if name.startswith(('routers.', 'experiments.')) else ''
        for node in self.get_loading_nodes(name):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = '.'.join(part for part in (package if node.level else '', node.module) if part)
                found.update({module, *(f'{module}.{alias.name}' for alias in node.names)})
        return found & self.files.keys()

    def is_rule_requested(self, name):
        return any(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name)
                   and node.value.func.id == 'ensure_windows_file_identity'
                   for node in self.get_tree(name).body)

    def is_rule_loaded(self, name):
        seen, pending = set(), [name]
        while pending:
            module = pending.pop()
            if module in seen:
                continue
            seen.add(module)
            if self.is_rule_requested(module):
                return True
            pending.extend(self.get_imports(module))
        return False

    def is_identity_reader(self, name):
        return any(isinstance(node, ast.Attribute) and node.attr in FIELDS
                   or isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in FIELDS
                   for node in ast.walk(self.get_tree(name)))


class EveryReaderLoadsTheRuleTests(unittest.TestCase):
    def test_every_module_that_reads_an_identity_loads_the_rule(self):
        tree = SourceTree()
        readers = [name for name in tree.files if name != 'windows_file_identity' and tree.is_identity_reader(name)]
        self.assertGreater(len(readers), 50)
        without = {tree.files[name].relative_to(ROOT).as_posix() for name in readers if not tree.is_rule_loaded(name)}
        self.assertEqual(set(SAME_SOURCE), without,
                         'Call ensure_windows_file_identity() at the top of a module that reads st_dev, st_ino or '
                         'st_ctime. Without it, Python 3.12 on Windows takes an unchanged file for another one.')

    def test_a_started_program_has_the_rule_before_its_first_function_runs(self):
        # A fresh process, as the app and its helpers start: importing the reader is enough.
        code = ('from types import SimpleNamespace\n'
                'import windows_file_identity as rule\n'
                'rule.sys = SimpleNamespace(platform="win32", version_info=(3, 12))\n'
                'rule.get_kept_stat_result = lambda info: info\n'
                'import os, {0}\n'
                'print(type(os.stat).__name__, type(os.lstat).__name__, type(os.fstat).__name__)\n')
        for module in ('loaded_module_code', 'adapter_publication', 'direct_path_admission', 'source_upload_stage'):
            with self.subTest(module=module):
                done = subprocess.run([sys.executable, '-c', code.format(module)], cwd=ROOT / 'app',
                                      capture_output=True, text=True, timeout=60)
                self.assertEqual('_KeptCall _KeptCall _KeptCall', done.stdout.strip(), done.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
