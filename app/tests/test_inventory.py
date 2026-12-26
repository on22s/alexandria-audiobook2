from tests.test_support import HANG_SECONDS, get_isolated_git_environment, isolate_git_environment
import ast
import atexit
import contextlib
import importlib
import inspect
import io
import json
import logging
import os
from pathlib import Path
import skip_registry
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


INVENTORY_PATH = Path(__file__).with_name("unit_test_inventory.json")
EXCLUDED_TEST_MODULES = {"test_api"}  # Script-style live API suite, not unittest.


def open_prior_reader(path):
    """Open a reader whose snapshot survives a concurrent replacement."""
    if os.name != "nt":
        return path.open("rb")
    import ctypes
    import msvcrt
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32,
                                     ctypes.c_uint32, ctypes.c_void_p,
                                     ctypes.c_uint32, ctypes.c_uint32,
                                     ctypes.c_void_p]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    handle = kernel32.CreateFileW(str(path), 0x80000000, 0x1 | 0x2 | 0x4,
                                  None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    descriptor = None
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel32.CloseHandle(handle)
        raise
    try:
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def get_test_directory(test_directory=None):
    """Return the discovery root, allowing private fixture trees."""
    return Path(test_directory) if test_directory is not None else Path(__file__).parent


def _tracked_test_modules(test_directory=None):
    """Module stems for test files git tracks, or None if git cannot answer.

    This working tree is shared between concurrent sessions on different
    branches, so an untracked test file belonging to someone else's branch sits
    beside ours. Discovering from the filesystem swept those into the checked-in
    inventory, and CI - which only has the committed files - then reported every
    one of them as "no longer discovered". That broke the build three times in
    one day. Only files under version control can be in a checked-in inventory.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", "test*.py"],
            cwd=get_test_directory(test_directory), capture_output=True, timeout=10, env=get_isolated_git_environment())
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return {Path(name).stem
            for name in result.stdout.decode("utf-8").split("\0") if name}


def _iter_tests(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from _iter_tests(test)
        else:
            yield test


def _iter_module_statements(body):
    """Yield statements at module scope, recursing into compound control flow."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            yield from _iter_module_statements(node.body)
            yield from _iter_module_statements(getattr(node, "orelse", []))
            for handler in getattr(node, "handlers", []):
                yield from _iter_module_statements(handler.body)
            yield from _iter_module_statements(getattr(node, "finalbody", []))
        elif isinstance(node, ast.Match):
            for case in node.cases:
                yield from _iter_module_statements(case.body)


def _module_level_functions(body):
    """Yield function definitions that are not nested in a class or function.

    Includes definitions inside a top-level ``if``/``try``/``with``/loop or
    ``match`` statement, together with their ``else``, ``except`` and
    ``finally`` arms, so a test defined under ``if __name__ == "__main__":``
    or a ``case`` body cannot hide either.
    """
    for node in _iter_module_statements(body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _assignment_target_names(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _assignment_target_names(elt)
    elif isinstance(target, ast.Starred):
        yield from _assignment_target_names(target.value)


def _expr_is_func(value, defined_functions):
    return (
        isinstance(value, ast.Lambda)
        or (isinstance(value, ast.Name) and value.id in defined_functions)
    )


def _iter_assignment_name_values(target, value):
    """Yield ``(name, expr_or_None)`` pairs for an assignment target and RHS."""
    if isinstance(target, ast.Name):
        yield target.id, value
    elif (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and not any(isinstance(elt, ast.Starred) for elt in (*target.elts, *value.elts))
        and len(target.elts) == len(value.elts)
    ):
        for sub_target, sub_value in zip(target.elts, value.elts, strict=True):
            yield from _iter_assignment_name_values(sub_target, sub_value)
    else:
        for name in _assignment_target_names(target):
            yield name, None


def _module_level_test_aliases(body, module, defined_functions):
    """Yield module-level ``test*`` assignments bound to functions or lambdas.

    Non-callable constants (``test_data = [1]``, ``test_results = []``) are
    ignored. A name is flagged when assigned a ``lambda``, assigned a module-
    level function name (even under ``if __name__ == "__main__":``, including
    tuple/list unpacking), or bound to a Python function object in the imported
    module namespace.
    """
    module_vars = vars(module)
    for node in _iter_module_statements(body):
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = (node.target,)
            value = node.value
        else:
            continue
        for target in targets:
            for name, bound_value in _iter_assignment_name_values(target, value):
                if not name.startswith("test"):
                    continue
                if (
                    bound_value is not None
                    and _expr_is_func(bound_value, defined_functions)
                ) or (
                    name in module_vars and inspect.isfunction(module_vars[name])
                ):
                    yield name


def _uncollected_test_classes(module, *, exempt_classes=None):
    """Classes defined here whose tests unittest will never collect.

    unittest only collects ``TestCase`` subclasses, so a class that follows the
    pytest naming convention (``Test*`` with ``test*`` methods) imports and
    discovers cleanly while none of its tests run. A class is flagged only when
    every one of these holds:

    * it is defined in this module - an imported class belongs to its own
      module, and there it may be a legitimate helper;
    * it is not a ``unittest.TestCase``;
    * it does not appear in the ``__mro__`` of any ``TestCase`` defined here or
      in ``exempt_classes`` (cross-module ``Test*`` mixins used by another
      discovered module's ``TestCase``);
    * its name starts with ``Test``, which is the convention that makes a plain
      class look like a test class in the first place; and
    * it defines its own ``test*`` *functions* (unwrapping ``@staticmethod`` and
      ``@classmethod`` descriptors via ``__func__``).

    ``vars(cls)`` is used rather than ``dir(cls)`` so an inherited ``test*``
    name or ``testing`` switch cannot attribute the base class's members to the
    child. ``inspect.isfunction`` (after unwrapping ``staticmethod`` and
    ``classmethod``) excludes a non-method attribute that merely shares the
    prefix (``test_data = [1]``, a dataclass field, an Enum member, a ``Mock``).
    Membership in ``TestCase`` is asked of ``unittest`` itself (``issubclass``),
    which also handles the mixin bases used throughout this suite.

    A plain class that holds ``test*`` helpers without being named ``Test*`` is
    not flagged: neither runner would collect it, and fakes/stubs legitimately
    use such names (``test_connection``) without being tests. A plain class
    nested inside a ``TestCase`` is out of scope too: this guard reads module
    members only, and ``unittest`` neither sees nor claims nested classes.
    """
    classes = [value for _, value in inspect.getmembers(module, inspect.isclass)
               if value.__module__ == module.__name__]
    exempt = set(exempt_classes or ())
    for value in classes:
        if issubclass(value, unittest.TestCase):
            exempt.update(value.__mro__)
    names = []
    for value in classes:
        if value in exempt or not value.__name__.startswith("Test"):
            continue
        methods = []
        for name, member in vars(value).items():
            if not name.startswith("test"):
                continue
            while isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if inspect.isfunction(member):
                methods.append(name)
        methods.sort()
        if methods:
            names.append(value.__name__ + " (" + ", ".join(methods) + ")")
    return names


def _discovery_failures(path, collected, module, *, exempt_classes=None):
    """Why a tracked test module would silently not run some of its tests.

    unittest collects TestCase methods, or whatever ``load_tests`` returns; it
    never collects module-level functions or methods of a plain class, and it
    does not await an ``async`` test method on a plain TestCase. A pytest-style
    module therefore imports and discovers cleanly while running none of its
    tests. Return those shapes so discovery fails loud instead of recording a
    plausible-looking ``[]``.

    A helper named ``test_*`` that is not a test is rejected too: the naming
    rule is what makes discovery ambiguous, so the message tells the author to
    rename the helper rather than exempting it here.

    This also means a future shared helper module named ``test_*.py`` that
    collects no tests will block ``verify_release.py`` and ``ready.sh``. That
    is intended: name helpers something other than ``test_*.py``, or add the
    module to ``EXCLUDED_TEST_MODULES`` if it is deliberately not a test.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), str(path))
    functions = list(_module_level_functions(tree.body))
    defined_functions = {node.name for node in functions}
    collected_ids = {test.id() for test in collected}
    # FunctionTestCase.id() is the function's own name, so a function wrapped
    # by load_tests is represented here exactly; a bare test_* function is not.
    problems = []
    uncollected = []
    seen = set()
    for name in [*(node.name for node in functions),
                 *_module_level_test_aliases(tree.body, module, defined_functions)]:
        if name.startswith("test") and name not in collected_ids and name not in seen:
            uncollected.append(name)
            seen.add(name)
    if uncollected:
        problems.append(
            "unittest does not collect these module-level test functions "
            "(rename a non-test helper so it does not start with 'test'): "
            + ", ".join(uncollected))
    plain_classes = _uncollected_test_classes(module, exempt_classes=exempt_classes)
    if plain_classes:
        problems.append(
            "these classes follow the test naming convention but do not subclass "
            "unittest.TestCase, so unittest never collects them; make each one a "
            "unittest.TestCase subclass or rename it: " + ", ".join(plain_classes))
    unawaited = [f"{type(test).__name__}.{getattr(test, '_testMethodName', '')}"
                 for test in collected
                 if isinstance(test, unittest.TestCase)
                 and not isinstance(test, unittest.IsolatedAsyncioTestCase)
                 and inspect.iscoroutinefunction(
                     getattr(type(test), getattr(test, "_testMethodName", ""), None))]
    if unawaited:
        problems.append("async test methods on a non-IsolatedAsyncioTestCase are "
                        "never awaited: " + ", ".join(unawaited))
    if not collected_ids and not problems:
        problems.append("module yields no unittest tests")
    return problems


class InventoryUnavailable(RuntimeError):
    """Discovery could not import every tracked test module.

    Raised instead of returning the modules that happened to import: a partial
    inventory is a plausible-looking answer, and comparing one against the
    committed file would report drift where nothing was compared.
    """

    def __init__(self, failures):
        self.failures = tuple(failures)
        super().__init__(
            "cannot verify the unit test inventory: "
            + "; ".join(f"{name}: {reason}" for name, reason in self.failures))


def _import_failure_reason(error):
    """Name the missing module an import failure actually asked for."""
    if isinstance(error, ModuleNotFoundError) and getattr(error, "name", None):
        return f"missing module {error.name!r}"
    return f"{type(error).__name__}: {error}"


_OS_NAME = os.name
_LLAMA_NULL_HANDLE_ATTRS = ("outnull_file", "errnull_file")
_tracked_llama_null_handles = []
_llama_null_cleanup_registered = False


def _is_protected_standard_stream(handle, fd=None):
    """Protect current and original streams and any wrapper sharing their fd.

    A closed stream can leave 0, 1 or 2 free for an unrelated open, so use
    the descriptors the streams still report, including redirected ones.
    """
    streams = tuple(getattr(sys, name, None) for name in (
        "stdin", "stdout", "stderr", "__stdin__", "__stdout__", "__stderr__",
    ))
    if handle is None:
        return False
    if any(handle is stream for stream in streams):
        return True
    if fd is None:
        if handle.closed:
            return False
        fd = handle.fileno()
    for stream in streams:
        with contextlib.suppress(AttributeError, OSError, ValueError):
            if fd == stream.fileno():
                return True
    return False


def _is_windows_null_device_fd(fd):
    """Return True only when a Windows descriptor resolves to \\Device\\Null."""
    if _OS_NAME != "nt":
        return False
    import ctypes
    import msvcrt

    class _UnicodeString(ctypes.Structure):
        _fields_ = [
            ("Length", ctypes.c_uint16),
            ("MaximumLength", ctypes.c_uint16),
            ("Buffer", ctypes.c_void_p),
        ]

    handle = msvcrt.get_osfhandle(fd)
    if handle in (0, -1, ctypes.c_void_p(-1).value):
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetFileType.argtypes = [ctypes.c_void_p]
    kernel32.GetFileType.restype = ctypes.c_uint32
    if kernel32.GetFileType(handle) != 0x0002:  # FILE_TYPE_CHAR
        return False
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtQueryObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    ntdll.NtQueryObject.restype = ctypes.c_uint32
    size = 1024
    for _ in range(2):
        buf = ctypes.create_string_buffer(size)
        needed = ctypes.c_uint32(0)
        status = ntdll.NtQueryObject(handle, 1, buf, size, ctypes.byref(needed))
        if status == 0:
            break
        if (
            status in (0xC0000004, 0x80000005, 0xC0000023)
            and size < needed.value <= 65536
        ):
            size = needed.value
            continue
        return False
    else:
        return False
    info = _UnicodeString.from_buffer(buf)
    if not info.Buffer or info.Length % 2 != 0:
        return False
    buf_start = ctypes.addressof(buf)
    if info.Buffer < buf_start or info.Buffer + info.Length > buf_start + size:
        return False
    offset = info.Buffer - buf_start
    return (
        buf.raw[offset : offset + info.Length].decode("utf-16-le").casefold()
        == "\\device\\null"
    )


def _is_llama_null_handle(handle):
    """Return True only for a real os.devnull IOBase handle outside stdio."""
    if (
        not isinstance(handle, io.IOBase)
        or handle.closed
        or getattr(handle, "name", None) != os.devnull
    ):
        return False
    # An opener can return a regular file while preserving the requested name.
    fd = handle.fileno()
    if not isinstance(fd, int) or isinstance(fd, bool) or fd < 0:
        return False
    if _is_protected_standard_stream(handle, fd):
        return False
    actual = os.fstat(fd)
    if not stat.S_ISCHR(actual.st_mode):
        return False
    if actual.st_dev == 0 and actual.st_ino == 0:
        return _is_windows_null_device_fd(fd)
    expected = os.stat(os.devnull)
    return (
        stat.S_ISCHR(expected.st_mode)
        and os.path.samestat(actual, expected)
        and getattr(actual, "st_rdev", None) == getattr(expected, "st_rdev", None)
    )


def _collect_llama_null_handles():
    """Record any live llama_cpp._utils /dev/null handles not yet tracked."""
    module = sys.modules.get("llama_cpp._utils")
    if module is None:
        return
    for attr in _LLAMA_NULL_HANDLE_ATTRS:
        # Discovery calls this in finally. Preserve its error and inspect the peer.
        with contextlib.suppress(Exception):
            handle = getattr(module, attr, None)
            if _is_llama_null_handle(handle) and not any(
                handle is item for item in _tracked_llama_null_handles
            ):
                _tracked_llama_null_handles.append(handle)


def _close_llama_null_handles():
    """Close tracked llama_cpp._utils /dev/null handles unless still active."""
    global _llama_null_cleanup_registered
    _collect_llama_null_handles()
    pending = list(_tracked_llama_null_handles)
    _tracked_llama_null_handles.clear()
    _llama_null_cleanup_registered = False
    for handle in pending:
        # A stale descriptor or a broken stream must not strand its peer.
        with contextlib.suppress(Exception):
            if handle.closed:
                continue
            if _is_protected_standard_stream(handle):
                _tracked_llama_null_handles.append(handle)
            elif _is_llama_null_handle(handle):
                handle.close()


def _register_llama_null_cleanup():
    """Close llama_cpp._utils' import-time /dev/null handles at process exit.

    llama_cpp._utils (0.3.23) opens outnull_file and errnull_file at import
    time without registering cleanup, so discovery importing modules that pull
    in llama_cpp (such as alexandria_preparer_rocm_compatible via
    test_preparer_run_state) emits ResourceWarning at shutdown. Keeping the
    handles open until atexit preserves llama_cpp.suppress_stdout_stderr for
    the rest of the process while closing them before shutdown GC.
    """
    global _llama_null_cleanup_registered
    _collect_llama_null_handles()
    if _tracked_llama_null_handles and not _llama_null_cleanup_registered:
        atexit.register(_close_llama_null_handles)
        _llama_null_cleanup_registered = True


def _import_and_collect_inventory(directory, modules):
    """Import tracked test modules and verify unittest discovery on each."""
    inventory = {}
    failures = []
    loaded = []
    exempt_classes = set()
    for module_name in modules:
        qualified = f"{__package__}.{module_name}"
        try:
            module = importlib.import_module(qualified)
        except Exception as error:
            failures.append((qualified, _import_failure_reason(error)))
            continue
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        collected = list(_iter_tests(suite))
        for _, value in inspect.getmembers(module, inspect.isclass):
            if value.__module__ == module.__name__ and issubclass(value, unittest.TestCase):
                exempt_classes.update(value.__mro__)
        for test in collected:
            if isinstance(test, unittest.TestCase):
                exempt_classes.update(type(test).__mro__)
        loaded.append((module_name, qualified, module, collected))
    for module_name, qualified, module, collected in loaded:
        test_ids = sorted(test.id() for test in collected)
        for reason in _discovery_failures(
                directory / f"{module_name}.py", collected, module,
                exempt_classes=exempt_classes):
            failures.append((qualified, reason))
        inventory[module_name] = test_ids
    if failures:
        raise InventoryUnavailable(failures)
    return inventory


def get_unit_test_inventory(test_directory=None, *, module_names=None):
    """Return every discoverable unittest module and its stable test IDs."""
    directory = get_test_directory(test_directory)
    tracked = _tracked_test_modules(directory)
    modules = sorted(
        path.stem for path in directory.glob("test*.py")
        if path.stem not in EXCLUDED_TEST_MODULES
        # Fall back to the filesystem when git cannot answer (a source export,
        # a container without git) rather than reporting an empty inventory.
        and (tracked is None or path.stem in tracked)
    )
    if module_names is not None:
        requested = set(module_names)
        if not requested or any(not isinstance(name, str) or not name for name in requested):
            raise ValueError('Targeted inventory requires at least one nonempty tracked module name')
        unknown = requested - set(modules)
        if unknown:
            raise ValueError('Unknown tracked test modules: ' + ', '.join(repr(name) for name in sorted(unknown)))
        modules = [name for name in modules if name in requested]
    try:
        return _import_and_collect_inventory(directory, modules)
    finally:
        _register_llama_null_cleanup()


class TestInventoryTests(unittest.TestCase):
    def test_targeted_cli_works_without_site_packages_and_full_check_still_refuses(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            # Keep utils' parent-directory imports inside this private fixture,
            # rather than accidentally finding modules in the shared temp root.
            root = Path(directory) / 'app'
            root.mkdir()
            (root / 'tests').mkdir()
            (root / 'tests/__init__.py').touch()
            app = Path(__file__).resolve().parents[1]
            shutil.copyfile(app / 'update_test_inventory.py', root / 'update_test_inventory.py')
            shutil.copyfile(app / 'api_test_support.py', root / 'api_test_support.py')
            shutil.copyfile(app / 'utils.py', root / 'utils.py')
            shutil.copyfile(app / 'json_depth.py', root / 'json_depth.py')
            shutil.copyfile(app.parent / 'gpu_stats.py', root.parent / 'gpu_stats.py')
            shutil.copyfile(app / 'loaded_module_code.py', root / 'loaded_module_code.py')
            shutil.copyfile(app / 'windows_file_identity.py', root / 'windows_file_identity.py')
            shutil.copyfile(app / 'skip_registry.py', root / 'skip_registry.py')
            shutil.copyfile(Path(__file__), root / 'tests/test_inventory.py')
            shutil.copyfile(Path(__file__).with_name('test_support.py'), root / 'tests/test_support.py')
            shutil.copyfile(Path(__file__).with_name('lock_watch.py'), root / 'tests/lock_watch.py')
            (root / 'tests/test_small.py').write_text('import unittest\nclass Small(unittest.TestCase):\n def test_small(self): pass\n')
            (root / 'tests/test_heavy.py').write_text('import torch\n')
            inventory = root / 'tests/unit_test_inventory.json'
            inventory.write_text(json.dumps({'test_small':['before'], 'test_heavy':['preserved']}))
            subprocess.run(['git','init','-q',str(root)], check=True, capture_output=True, env=get_isolated_git_environment())
            subprocess.run(['git','-C',str(root),'add','tests/test_small.py','tests/test_heavy.py'], check=True, capture_output=True, env=get_isolated_git_environment())
            environment = {key:value for key,value in get_isolated_git_environment().items()
                           if not key.startswith('PYTHON')}
            selected = subprocess.run([sys.executable,'-S','update_test_inventory.py','--module','test_small'],
                cwd=root, env=environment, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(0, selected.returncode, selected.stdout + selected.stderr)
            self.assertIn('TARGETED UPDATE ONLY', selected.stdout)
            self.assertEqual(['preserved'], json.loads(inventory.read_text())['test_heavy'])
            self.assertEqual(['tests.test_small.Small.test_small'], json.loads(inventory.read_text())['test_small'])
            self.assertNotIn(b'\r', inventory.read_bytes())
            before = inventory.read_bytes()
            full = subprocess.run([sys.executable,'-S','update_test_inventory.py','--check'],
                cwd=root, env=environment, capture_output=True, text=True, encoding='utf-8', timeout=15)
            self.assertEqual(2, full.returncode, full.stdout + full.stderr)
            self.assertIn("missing module 'torch'", full.stdout)
            self.assertIn('Nothing was compared', full.stdout)
            self.assertEqual(before, inventory.read_bytes())

    def test_targeted_discovery_does_not_import_unrelated_ml_modules(self):
        import types
        from unittest.mock import patch
        class Example(unittest.TestCase):
            def test_example(self):
                pass
        Example.__module__ = 'tests.test_small'
        module = types.ModuleType('tests.test_small')
        module.Example = Example
        imported = []
        def load(name):
            imported.append(name)
            if name.endswith('test_heavy'):
                raise ModuleNotFoundError("No module named 'torch'", name='torch')
            return module
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['test_small.py', 'test_heavy.py']:
                (root / name).touch()
            with patch(__name__ + '._tracked_test_modules', return_value={'test_small', 'test_heavy'}), \
                    patch('importlib.import_module', side_effect=load):
                selected = get_unit_test_inventory(root, module_names=['test_small'])
                self.assertEqual(['test_small'], list(selected))
                self.assertEqual(['tests.test_small'], imported)
                self.assertEqual(1, len(selected['test_small']))
                with self.assertRaises(InventoryUnavailable):
                    get_unit_test_inventory(root)
                with self.assertRaises(ValueError):
                    get_unit_test_inventory(root, module_names=['../untracked'])

    def test_targeted_writer_retains_other_ids_and_lf_bytes(self):
        from unittest.mock import patch
        import update_test_inventory as updater
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inventory.json'
            path.write_text(json.dumps({'test_old':['old'], 'test_new':['before']}))
            with patch.object(updater, 'get_unit_test_inventory', return_value={'test_new':['after']}):
                updater.write_inventory(path, module_names=['test_new'])
            self.assertEqual({'test_old':['old'], 'test_new':['after']}, json.loads(path.read_text()))
            self.assertNotIn(b'\r', path.read_bytes())

    def test_targeted_writer_refuses_unreadable_base_without_replacing_it(self):
        from unittest.mock import patch
        import update_test_inventory as updater
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inventory.json'
            path.write_bytes(b'invalid json')
            with patch.object(updater, 'get_unit_test_inventory', return_value={'test_new':['after']}):
                with self.assertRaises(ValueError):
                    updater.write_inventory(path, module_names=['test_new'])
            self.assertEqual(b'invalid json', path.read_bytes())

    def test_unit_test_inventory_is_stable(self):
        from update_test_inventory import get_inventory_differences

        expected = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        actual = get_unit_test_inventory()

        self.assertNotIn("test_api", actual)
        differences = get_inventory_differences(expected, actual)
        self.assertEqual([], differences, "Unit test inventory drift:\n" + "\n".join(differences))

    def test_inventory_differences_are_compact_and_actionable(self):
        from update_test_inventory import get_inventory_differences

        differences = get_inventory_differences(
            {"test_example": ["test_example.Example.test_removed"]},
            {"test_example": ["test_example.Example.test_added"]},
        )
        self.assertEqual([
            "Missing from inventory: test_example.Example.test_added",
            "No longer discovered: test_example.Example.test_removed",
        ], differences)

    def test_inventory_writer_is_deterministic_and_check_is_read_only(self):
        import tempfile
        from unittest.mock import patch
        import update_test_inventory as updater

        inventory = {"test_z": ["z"], "test_a": ["a"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "inventory.json")
            with patch.object(updater, "get_unit_test_inventory", return_value=inventory):
                updater.write_inventory(path)
                first = path.read_bytes()
                self.assertLess(first.index(b'"test_a"'), first.index(b'"test_z"'))
                updater.write_inventory(path)
                self.assertEqual(first, path.read_bytes())
                self.assertEqual([], updater.check_inventory(path))
                self.assertEqual(first, path.read_bytes())


class InventoryFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root / "tests"
        self.directory.mkdir()
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, env=get_isolated_git_environment())
        (self.directory / "test_fixture.py").write_text(
            "import unittest\nclass Fixture(unittest.TestCase):\n"
            "    def test_tracked(self):\n        pass\n", encoding="utf-8")
        (self.directory / "test_api.py").write_text("raise RuntimeError('excluded')\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.root), "add", "tests/test_fixture.py", "tests/test_api.py"], check=True, env=get_isolated_git_environment())

    def start_fixture_reader(self, directory=None, *, wait_file=None, git_available=True):
        directory = self.directory if directory is None else directory
        code = (
            "import json,os,sys,time\nfrom pathlib import Path\n"
            "import tests.test_inventory as inventory\nimport update_test_inventory as updater\n"
            "import tests\ntests.__path__=[sys.argv[1]]\nroot=Path(sys.argv[1])\n"
        )
        if wait_file is not None:
            code += "(root/'ready').touch()\nwhile not Path(sys.argv[2]).exists():time.sleep(0.01)\n"
        code += ("tracked=inventory._tracked_test_modules(root)\n"
                 "print(json.dumps({'inventory':inventory.get_unit_test_inventory(root),"
                 "'untracked':updater.find_untracked_test_modules(root),"
                 "'tracked':None if tracked is None else sorted(tracked)}))\n")
        environment = get_isolated_git_environment()
        environment["PYTHONPATH"] = str(Path(__file__).parent.parent)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if not git_available:
            (self.root / "no-git").mkdir(exist_ok=True)
            environment["PATH"] = str(self.root / "no-git")
        return subprocess.Popen([sys.executable, "-c", code, str(directory), str(wait_file)],
                                cwd=self.root, env=environment, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def read_fixture(self, directory=None, *, git_available=True):
        child = self.start_fixture_reader(directory, git_available=git_available)
        return self.read_child(child)

    def read_child(self, child):
        try:
            stdout, stderr = child.communicate(timeout=10)
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()
        self.assertEqual(0, child.returncode, stderr)
        return json.loads(stdout)


class TrackedOnlyDiscoveryTest(InventoryFixtureTests):
    """The inventory is checked in, so it can only contain tracked files.

    This tree is shared between concurrent sessions on different branches. An
    untracked test file from another branch used to be swept into the inventory
    here and then reported missing by CI, which only sees committed files.
    """

    def test_an_untracked_test_file_is_not_inventoried(self):
        untracked = self.directory / "test_zz_untracked_probe.py"
        untracked.write_text(
            "import unittest\n\n\n"
            "class Probe(unittest.TestCase):\n"
            "    def test_probe(self):\n        pass\n",
            encoding="utf-8")
        self.assertNotIn("test_zz_untracked_probe", self.read_fixture()["inventory"])

    def test_tracked_files_are_still_discovered(self):
        self.assertEqual({"test_fixture": ["tests.test_fixture.Fixture.test_tracked"]},
                         self.read_fixture()["inventory"])

    def test_discovery_falls_back_when_git_is_unavailable(self):
        # A source export without git must still produce an inventory rather
        # than an empty one.
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("test_fixture.py", "test_api.py"):
                (directory / name).write_bytes((self.directory / name).read_bytes())
            report = self.read_fixture(directory, git_available=False)
            self.assertIsNone(report["tracked"], "git still answered; the fallback was not exercised")
            self.assertEqual({"test_fixture": ["tests.test_fixture.Fixture.test_tracked"]},
                             report["inventory"])
            self.assertEqual([], report["untracked"])


class UntrackedTestWarningTest(InventoryFixtureTests):
    """Excluding untracked files from the inventory created an ordering trap.

    Write a new test file, regenerate the inventory, then git add and commit:
    the inventory was generated while the file was still untracked, so CI
    discovers tests it does not list and the build goes red. This happened on
    PR #233, one PR after the exclusion was introduced.
    """

    def test_a_new_untracked_test_file_is_reported(self):
        probe = self.directory / "test_zz_untracked_warning_probe.py"
        probe.write_text("import unittest\n", encoding="utf-8")
        self.assertEqual([probe.name], self.read_fixture()["untracked"])

    def test_a_tracked_file_is_not_reported(self):
        # Asserting the whole tree is clean would fail during normal work -
        # a new test file is untracked exactly when you are writing it, which
        # is when you run the suite most. Assert the behaviour instead.
        self.assertEqual([], self.read_fixture()["untracked"])


class InventoryFixtureIsolationTests(InventoryFixtureTests):
    def get_checkout_snapshot(self):
        directory = Path(__file__).parent
        index = subprocess.run(["git", "rev-parse", "--git-path", "index"],
                               cwd=directory, capture_output=True, text=True, check=True).stdout.strip()
        index = Path(index)
        if not index.is_absolute():
            index = directory / index
        return ({path.name: path.read_bytes() for path in directory.glob("test*.py")},
                index.read_bytes())

    def test_hard_exit_after_each_actual_probe_write_leaves_only_private_residue(self):
        before = self.get_checkout_snapshot()
        for class_name, method_name, probe_name in (
            ("TrackedOnlyDiscoveryTest", "test_an_untracked_test_file_is_not_inventoried", "test_zz_untracked_probe.py"),
            ("UntrackedTestWarningTest", "test_a_new_untracked_test_file_is_reported", "test_zz_untracked_warning_probe.py")):
            with self.subTest(class_name=class_name):
                state = self.root / "child-root"
                code = ("import os\nfrom pathlib import Path\nimport tests.test_inventory as module\n"
                        f"case=module.{class_name}({method_name!r})\ncase.setUp()\n"
                        f"Path({str(state)!r}).write_text(str(case.directory))\n"
                        "case.read_fixture=lambda:os._exit(23)\n"
                        f"case.{method_name}()\n")
                environment = get_isolated_git_environment()
                environment.update(PYTHONPATH=str(Path(__file__).parent.parent),
                                   PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(self.root))
                result = subprocess.run([sys.executable, "-c", code], cwd=self.root, env=environment,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(23, result.returncode, result.stderr)
                directory = Path(state.read_text())
                self.assertTrue(directory.is_relative_to(self.root))
                self.assertTrue((directory / probe_name).is_file())
                self.assertEqual(before, self.get_checkout_snapshot())

    def test_overlapping_private_readers_keep_fixed_probe_names_and_indexes_independent(self):
        before = self.get_checkout_snapshot()
        other = InventoryFixtureTests()
        other.setUp()
        self.addCleanup(other.doCleanups)
        probe_name = "test_zz_untracked_probe.py"
        (self.directory / probe_name).write_text("first private probe\n")
        (other.directory / probe_name).write_text("second private probe\n")
        indexes = [(case.root / ".git/index").read_bytes() for case in (self, other)]
        release = self.root / "release"
        children = [case.start_fixture_reader(wait_file=release) for case in (self, other)]
        try:
            deadline = time.monotonic() + 5
            while not all((case.directory / "ready").exists() for case in (self, other)):
                self.assertLess(time.monotonic(), deadline, "private readers did not reach barrier")
                time.sleep(0.01)
            release.touch()
            for child in children:
                result = self.read_child(child)
                self.assertEqual({"test_fixture": ["tests.test_fixture.Fixture.test_tracked"]}, result["inventory"])
                self.assertEqual([probe_name], result["untracked"])
            self.assertEqual("first private probe\n", (self.directory / probe_name).read_text())
            self.assertEqual(indexes[1], (other.root / ".git/index").read_bytes())
            other.doCleanups()
            self.assertTrue((self.directory / probe_name).exists())
            self.assertEqual(indexes[0], (self.root / ".git/index").read_bytes())
            self.assertEqual(before, self.get_checkout_snapshot())
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.communicate()




class InventoryCheckWarningTests(unittest.TestCase):
    @isolate_git_environment()
    def test_check_warns_about_actual_untracked_tests_without_writing_inventory(self):
        import contextlib
        import io
        import tempfile
        import tests.test_inventory as inventory_module
        import update_test_inventory as updater
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            tests=root/'app/tests'
            tests.mkdir(parents=True)
            subprocess.run(['git','init','-q'],cwd=root,check=True, env=get_isolated_git_environment())
            (tests/'test_tracked.py').write_text('# tracked fixture\n',encoding='utf-8')
            (tests/'test_new.py').write_text('# new local fixture\n',encoding='utf-8')
            (tests/'test_api.py').write_text('# explicitly excluded\n',encoding='utf-8')
            subprocess.run(['git','add','app/tests/test_tracked.py'],cwd=root,check=True, env=get_isolated_git_environment())
            path=tests/'unit_test_inventory.json'
            expected={'test_tracked':['tests.test_tracked.Example.test_one']}
            path.write_text(updater.format_inventory(expected),encoding='utf-8')
            before=path.read_bytes()
            actual_check=updater.check_inventory
            for current,code in ((expected,0),({'test_tracked':[]},1)):
                with self.subTest(code=code), \
                     patch.object(updater,'__file__',str(root/'app/update_test_inventory.py')), \
                     patch.object(inventory_module,'__file__',str(tests/'test_inventory.py')), \
                     patch.object(updater,'get_unit_test_inventory',return_value=current), \
                     patch.object(updater,'check_inventory',side_effect=lambda:actual_check(path)), \
                     patch.object(updater,'write_inventory') as write:
                    output=io.StringIO()
                    with contextlib.redirect_stdout(output):
                        result=updater.main(['--check'])
                    self.assertEqual(code,result)
                    self.assertIn('WARNING:',output.getvalue())
                    self.assertIn('test_new.py',output.getvalue())
                    self.assertNotIn('  test_api.py',output.getvalue())
                    self.assertNotIn('  test_tracked.py',output.getvalue())
                    self.assertEqual(before,path.read_bytes())
                    write.assert_not_called()


class AtomicInventoryWriterTests(unittest.TestCase):
    def test_serialization_has_one_sorted_test_id_per_line(self):
        from update_test_inventory import format_inventory
        inventory = {'test_z': ['z.b', 'z.a'], 'test_a': ['a.b', 'a.a']}
        rendered = format_inventory(inventory)
        lines = rendered.splitlines()
        for test_id in ('a.a', 'a.b', 'z.a', 'z.b'):
            self.assertEqual(1, sum(json.dumps(test_id) in line for line in lines))
        self.assertFalse(any('"a.a"' in line and '"a.b"' in line for line in lines))
        self.assertLess(rendered.index('a.a'), rendered.index('a.b'))
        self.assertLess(rendered.index('test_a'), rendered.index('test_z'))
        self.assertEqual({key: sorted(value) for key, value in inventory.items()}, json.loads(rendered))

    def test_appending_test_id_or_module_preserves_existing_lines(self):
        from update_test_inventory import format_inventory
        before = format_inventory({'test_a': ['a.a', 'a.b']}).splitlines()
        after = format_inventory({'test_a': ['a.a', 'a.b', 'a.z'], 'test_z': ['z.a']}).splitlines()
        self.assertTrue(all(line in after for line in before))

    def test_open_reader_keeps_prior_json_while_new_reader_gets_complete_inventory(self):
        import tempfile
        from unittest.mock import patch
        import update_test_inventory as updater
        inventory = {"test_z": ["unicode_é"], "test_a": ["first"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "inventory.json")
            prior = b'{"prior": ["retained"]}'
            path.write_bytes(prior)
            with open_prior_reader(path) as old_reader, \
                 patch.object(updater, "get_unit_test_inventory", return_value=inventory):
                try:
                    self.assertEqual(path, updater.write_inventory(path))
                except PermissionError:
                    self.assertEqual("nt", os.name,
                                     "POSIX must replace while a reader holds the file")
                    self.assertEqual(prior, path.read_bytes())
                self.assertEqual(prior, old_reader.read())
            with patch.object(updater, "get_unit_test_inventory", return_value=inventory):
                self.assertEqual(path, updater.write_inventory(path))
                actual = path.read_bytes()
                self.assertEqual(inventory, json.loads(actual))
                self.assertLess(actual.index(b'"test_a"'), actual.index(b'"test_z"'))
                self.assertIn("é".encode(), actual)
                self.assertEqual([], updater.check_inventory(path))
                self.assertEqual(actual, path.read_bytes())
            self.assertEqual([path], list(Path(tmp).iterdir()))

    def test_failed_serialization_or_replace_preserves_prior_inventory_and_cleans_temporary_files(self):
        import tempfile
        from unittest.mock import patch
        import update_test_inventory as updater
        import utils
        for operation, error in (("serialize", ValueError), ("replace", OSError)):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, "inventory.json")
                prior = b'{"prior": ["retained"]}'
                path.write_bytes(prior)
                fault = (patch.object(utils.json, "dumps", side_effect=ValueError("serialization interrupted"))
                         if operation == "serialize" else
                         patch.object(utils.os, "replace", side_effect=OSError("disk failure")))
                with patch.object(updater, "get_unit_test_inventory", return_value={"new": ["complete"]}), fault:
                    with self.assertRaises(error):
                        updater.write_inventory(path)
                self.assertEqual(prior, path.read_bytes())
                self.assertEqual({"prior": ["retained"]}, json.loads(path.read_bytes()))
                self.assertEqual([path], list(Path(tmp).iterdir()))


class CapabilityGateInventoryTests(unittest.TestCase):
    """Native discovery must survive a host without POSIX kernel locks.

    Twenty test modules import fcntl at module scope. Importing them is what
    the inventory does, so one missing capability used to abort the whole
    discovery and read as inventory drift. These controls pin the fix by the
    artifact - the exact inventoried IDs - and by the diagnosis a caller sees
    when discovery genuinely cannot finish.
    """

    MODULES = ("test_app_gpu_lease_inheritance", "test_corpus_owned_summaries",
               "test_enricher_gpu_ownership", "test_everything_reclamation",
               "test_gpu_job", "test_gpu_lock_owner", "test_gpu_owner_death",
               "test_llama_lifecycle_lock", "test_llm_campaign_ownership",
               "test_macos_owner_protocol", "test_macos_probe_lease",
               "test_overnight_cleanup", "test_overnight_llm_campaign",
               "test_owner_disconnect_grace", "test_pdnc_campaign_ownership",
               "test_preparer_restart_lock", "test_reference_spread_reclamation",
               "test_response_log_atomicity", "test_stage_gpu_reclamation",
               "test_voice_library_transactions")

    def gated_classes(self):
        """The reviewed capability rows, read from the registry itself."""
        registry = Path(__file__).with_name("windows_only_skip_baseline.txt")
        gated = {}
        for location, (_digest, declaration) in skip_registry.parse_skip_registry(
                registry.read_text(encoding="utf-8")).items():
            if "predicate=not HAVE_FCNTL" not in declaration:
                continue
            module_file, qualname, _index = location.split(":")
            gated.setdefault(module_file, set()).add(qualname)
        return gated

    def discover_without_fcntl(self, module_name):
        app = Path(__file__).parent.parent
        code = (
            "import importlib,json,sys,unittest\n"
            "sys.modules['fcntl'] = None\n"
            "module = importlib.import_module('tests.' + sys.argv[1])\n"
            "def flatten(suite):\n"
            "    for test in suite:\n"
            "        if isinstance(test, unittest.TestSuite):\n"
            "            yield from flatten(test)\n"
            "        else:\n"
            "            yield test\n"
            "cases = list(flatten(unittest.defaultTestLoader.loadTestsFromModule(module)))\n"
            "print(json.dumps({'have_fcntl': bool(module.HAVE_FCNTL),\n"
            "                  'ids': sorted(case.id() for case in cases),\n"
            "                  'skipped': sorted(case.id() for case in cases\n"
            "                                    if getattr(case.__class__, '__unittest_skip__', False)\n"
            "                                    or getattr(case, '__unittest_skip__', False))}))\n"
        )
        environment = get_isolated_git_environment()
        environment.update(PYTHONPATH=str(app), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-c", code, module_name],
                              cwd=str(app), env=environment, capture_output=True,
                              text=True, timeout=120)

    def test_guarded_modules_keep_every_inventoried_id_without_the_capability(self):
        inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        gated = self.gated_classes()
        self.assertEqual(26, sum(len(names) for names in gated.values()),
                         "the reviewed capability rows changed; re-read them")
        total = 0
        for module_name in self.MODULES:
            with self.subTest(module=module_name):
                result = self.discover_without_fcntl(module_name)
                self.assertEqual(0, result.returncode, result.stderr)
                report = json.loads(result.stdout)
                self.assertFalse(report["have_fcntl"],
                                 "the child imported fcntl despite the simulation")
                self.assertEqual(inventory[module_name], report["ids"],
                                 "discovery lost or gained IDs for this module")
                namespace = "tests." + module_name + "."
                for test_id in report["ids"]:
                    qualname = test_id[len(namespace):].rsplit(".", 1)[0]
                    if qualname in gated.get(module_name + ".py", set()):
                        self.assertIn(test_id, report["skipped"],
                                      "a class that needs POSIX locks was not gated")
                total += len(report["ids"])
        expected_total = sum(len(inventory[module_name]) for module_name in self.MODULES)
        self.assertEqual(expected_total, total,
                         "the fcntl modules must account for every inventoried ID")

    def test_discovery_that_cannot_finish_is_exit_two_and_real_drift_is_exit_one(self):
        import contextlib
        import io
        from unittest.mock import patch
        import tests.test_inventory as inventory_module
        import update_test_inventory as updater
        failure = inventory_module.InventoryUnavailable(
            [("tests.test_gpu_job", "missing module 'fcntl'")])
        with patch.object(updater, "find_untracked_test_modules", return_value=[]), \
             patch.object(updater, "get_unit_test_inventory", side_effect=failure):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = updater.main(["--check"])
        self.assertEqual(2, result)
        text = output.getvalue()
        self.assertIn("tests.test_gpu_job", text)
        self.assertIn("missing module 'fcntl'", text)
        self.assertIn("Nothing was compared", text)
        self.assertNotIn("drift", text)
        with patch.object(updater, "find_untracked_test_modules", return_value=[]), \
             patch.object(updater, "check_inventory",
                          return_value=["Missing from inventory: tests.x.T.test_one"]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = updater.main(["--check"])
        self.assertEqual(1, result)
        self.assertIn("drift", output.getvalue())

    def test_write_refuses_without_publishing_a_partial_artifact(self):
        import tempfile
        from unittest.mock import patch
        import tests.test_inventory as inventory_module
        import update_test_inventory as updater
        prior = b'{"prior": ["retained"]}'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "inventory.json")
            path.write_bytes(prior)
            with patch.object(updater, "get_unit_test_inventory",
                              side_effect=inventory_module.InventoryUnavailable(
                                  [("tests.test_gpu_job", "missing module 'fcntl'")])):
                with self.assertRaises(inventory_module.InventoryUnavailable):
                    updater.write_inventory(path)
            self.assertEqual(prior, path.read_bytes())
            self.assertEqual([path], list(Path(tmp).iterdir()))

    def test_writer_pins_lf_and_the_committed_artifact_holds_no_crlf(self):
        import tempfile
        from unittest.mock import patch
        import update_test_inventory as updater
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "inventory.json")
            with patch.object(updater, "get_unit_test_inventory",
                              return_value={"test_a": ["a"]}), \
                 patch.object(updater, "atomic_json_write") as writer:
                updater.write_inventory(path)
            self.assertEqual("\n", writer.call_args.kwargs["newline"])
        self.assertNotIn(b"\r", INVENTORY_PATH.read_bytes())


class UncollectedTestGuardTests(unittest.TestCase):
    """A module unittest runs zero tests from must fail discovery, not read as [].

    Thirteen pytest-style modules once imported and discovered cleanly while
    every one of their tests was silently skipped. These fixtures pin each
    shape that hides tests: a module whose tests are all module-level
    functions, a module that mixes a TestCase class with bare functions so the
    class hides them, a bare function whose name merely matches a collected
    method, a bare function inside an ``if``/``try``/``with``/loop arm or a
    ``match`` case, a bare function a ``load_tests`` wrapper forgot, a
    ``Test*``-named plain class with its own test methods beside a TestCase, a
    test defined under ``if __name__ == "__main__":``, an ``async`` test method
    on a plain TestCase whose coroutine is never awaited, and two such problems
    in one module both being reported.

    The other side of the guard is pinned too, because a false positive blocks
    every checkout: a ``Test*``-named mixin used as a base, an imported test
    class, a class whose test-named members are inherited rather than its own,
    and non-test classes with ``test*`` attributes (stubs, fakes, dataclasses,
    enums, named tuples, exceptions) are all accepted.
    """

    def run_discovery(self, name, source, extra_modules=None):
        import tests
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / f"{name}.py").write_text(source, encoding="utf-8")
            extras = dict(extra_modules or {})
            for filename, body in extras.items():
                (root / filename).write_text(body, encoding="utf-8")
            original = tests.__path__
            tests.__path__ = [str(root)]
            ceiling = str(root.resolve().parent)
            original_git_env = get_isolated_git_environment
            try:
                with patch.object(
                    sys.modules[__name__],
                    "get_isolated_git_environment",
                    side_effect=lambda extra=None: {
                        **original_git_env(extra),
                        "GIT_CEILING_DIRECTORIES": ceiling,
                    },
                ):
                    return get_unit_test_inventory(root)
            except InventoryUnavailable as error:
                return error
            finally:
                tests.__path__ = original
                sys.modules.pop(f"tests.{name}", None)
                for filename in extras:
                    sys.modules.pop(f"tests.{Path(filename).stem}", None)

    def failure_reason(self, module_name, result):
        self.assertIsInstance(result, InventoryUnavailable,
                              f"{module_name} was not rejected: {result!r}")
        reasons = [reason for name, reason in result.failures
                   if name == "tests." + module_name]
        self.assertTrue(reasons, f"{module_name} was not rejected: {result!r}")
        return "\n".join(reasons)

    def test_module_with_only_bare_test_functions_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_bare_only",
            "def test_alpha():\n    assert True\n\n\ndef test_beta():\n    pass\n")
        reason = self.failure_reason("test_zz_guard_bare_only", result)
        self.assertIn("module-level test functions", reason)
        self.assertIn("test_alpha", reason)
        self.assertIn("test_beta", reason)
        # A helper that is not a test is rejected by naming rule, so the error
        # has to tell the author how to fix it rather than just naming it.
        self.assertIn("rename", reason)

    def test_async_method_on_a_plain_test_case_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_async",
            "import unittest\n\n\n"
            "class NotAsync(unittest.TestCase):\n"
            "    async def test_never_awaited(self):\n        pass\n")
        reason = self.failure_reason("test_zz_guard_async", result)
        self.assertIn("never awaited", reason)
        self.assertIn("test_never_awaited", reason)

    def test_async_method_on_isolated_asyncio_test_case_is_accepted(self):
        result = self.run_discovery(
            "test_zz_guard_isolated",
            "import unittest\n\n\n"
            "class Async(unittest.IsolatedAsyncioTestCase):\n"
            "    async def test_awaited(self):\n        pass\n")
        self.assertEqual(
            {"test_zz_guard_isolated":
             ["tests.test_zz_guard_isolated.Async.test_awaited"]}, result)

    def test_bare_function_hidden_under_main_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_under_main",
            "import unittest\n\n\n"
            "if __name__ == \"__main__\":\n"
            "    def test_hidden():\n        pass\n")
        reason = self.failure_reason("test_zz_guard_under_main", result)
        self.assertIn("test_hidden", reason)

    def test_load_tests_that_forgets_a_bare_function_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_orphan",
            "import unittest\n\n\n"
            "def test_included():\n    pass\n\n\n"
            "def test_orphan():\n    pass\n\n\n"
            "def load_tests(loader, tests, pattern):\n"
            "    suite = unittest.TestSuite()\n"
            "    suite.addTest(unittest.FunctionTestCase(test_included))\n"
            "    return suite\n")
        reason = self.failure_reason("test_zz_guard_orphan", result)
        self.assertIn("test_orphan", reason)
        self.assertNotIn("test_included", reason)

    def test_module_mixing_a_class_and_bare_function_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_mixed",
            "import unittest\n\n\n"
            "class Collected(unittest.TestCase):\n"
            "    def test_inside(self):\n        pass\n\n\n"
            "def test_outside():\n    pass\n")
        reason = self.failure_reason("test_zz_guard_mixed", result)
        self.assertIn("test_outside", reason)
        self.assertNotIn("test_inside", reason)

    def test_class_method_does_not_excuse_a_same_named_bare_function(self):
        # Matching only the last id component let T.test_x vouch for a
        # module-level test_x, so unittest ran one and silently dropped the
        # other. A load_tests returning the ordinary suite changes nothing.
        for label, extra in (
                ("plain", ""),
                ("with_load_tests",
                 "\n\ndef load_tests(loader, tests, pattern):\n"
                 "    return tests\n")):
            with self.subTest(label):
                name = f"test_zz_guard_collision_{label}"
                result = self.run_discovery(
                    name,
                    "import unittest\n\n\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_x(self):\n        pass\n\n\n"
                    "def test_x():\n    assert False\n" + extra)
                reason = self.failure_reason(name, result)
                self.assertIn("module-level test functions", reason)
                self.assertIn("test_x", reason)

    def test_bare_function_hidden_in_compound_statements_is_rejected(self):
        cases = {
            "if_body": "if True:\n    def test_hidden(): pass\n",
            "if_else": "if False:\n    pass\nelse:\n    def test_hidden(): pass\n",
            "try_body": "try:\n    def test_hidden(): pass\nexcept Exception:\n    pass\n",
            "try_except": "try:\n    pass\nexcept Exception:\n    def test_hidden(): pass\n",
            "try_else": "try:\n    pass\nexcept Exception:\n    pass\nelse:\n    def test_hidden(): pass\n",
            "try_finally": "try:\n    pass\nfinally:\n    def test_hidden(): pass\n",
            "with": "with open(__file__):\n    def test_hidden(): pass\n",
            "for_body": "for _ in ():\n    def test_hidden(): pass\n",
            "for_else": "for _ in ():\n    pass\nelse:\n    def test_hidden(): pass\n",
            "while_body": "while False:\n    def test_hidden(): pass\n",
            "while_else": "while False:\n    pass\nelse:\n    def test_hidden(): pass\n",
        }
        for label, body in cases.items():
            with self.subTest(label):
                name = f"test_zz_guard_hidden_{label}"
                result = self.run_discovery(name, body)
                reason = self.failure_reason(name, result)
                self.assertIn("test_hidden", reason)

    def test_bare_function_hidden_in_a_match_case_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_match",
            "import unittest\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n\n\n"
            "match 1:\n"
            "    case 1:\n"
            "        def test_hidden(): pass\n")
        reason = self.failure_reason("test_zz_guard_match", result)
        self.assertIn("test_hidden", reason)
        self.assertNotIn("test_ok", reason)

    def test_pytest_style_class_with_staticmethod_or_classmethod_is_rejected(self):
        cases = (
            ("staticmethod", "    @staticmethod\n    def test_hidden():\n        pass\n"),
            ("classmethod", "    @classmethod\n    def test_hidden(cls):\n        pass\n"),
            ("async_staticmethod", "    @staticmethod\n    async def test_hidden():\n        pass\n"),
        )
        for label, body in cases:
            with self.subTest(label=label):
                name = f"test_zz_guard_{label}"
                result = self.run_discovery(
                    name,
                    "import unittest\n\n\n"
                    f"class TestDecorated:\n{body}\n\n"
                    "class Real(unittest.TestCase):\n"
                    "    def test_ok(self):\n        pass\n")
                reason = self.failure_reason(name, result)
                self.assertIn("TestDecorated (test_hidden)", reason)

    def test_module_level_test_aliases_and_lambdas_are_rejected(self):
        cases = (
            ("alias_top", "def _impl():\n    pass\n\ntest_alias = _impl\n"),
            ("alias_main", "def _impl():\n    pass\n\nif __name__ == '__main__':\n    test_alias = _impl\n"),
            ("lambda_top", "test_alias = lambda: None\n"),
            ("lambda_main", "if __name__ == '__main__':\n    test_alias = lambda: None\n"),
            ("annotated_lambda", "test_alias: object = lambda: None\n"),
        )
        for label, body in cases:
            with self.subTest(label=label):
                name = f"test_zz_guard_{label}"
                result = self.run_discovery(
                    name,
                    f"import unittest\n\n\n{body}\n\n"
                    "class Real(unittest.TestCase):\n"
                    "    def test_ok(self):\n        pass\n")
                reason = self.failure_reason(name, result)
                self.assertIn("module-level test functions", reason)
                self.assertIn("test_alias", reason)

    def test_module_level_test_constants_and_helper_load_tests_are_accepted(self):
        result = self.run_discovery(
            "test_zz_guard_alias_ok",
            "import unittest\n\n\n"
            "test_data = [1, 2]\n"
            "test_results: list = []\n"
            "def _wrapped():\n    pass\n\n\n"
            "def load_tests(loader, tests, pattern):\n"
            "    suite = unittest.TestSuite()\n"
            "    suite.addTest(unittest.FunctionTestCase(_wrapped))\n"
            "    return suite\n")
        self.assertEqual({"test_zz_guard_alias_ok": ["_wrapped"]}, result)

    def test_cross_module_test_mixin_is_accepted_while_unused_class_is_rejected(self):
        import tests as tests_package
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test_zz_xm_a.py").write_text(
                "import unittest\n\n\n"
                "class TestCrossMixin:\n"
                "    def test_shared(self):\n        pass\n\n\n"
                "class LocalA(unittest.TestCase):\n"
                "    def test_a(self):\n        pass\n",
                encoding="utf-8")
            (root / "test_zz_xm_b.py").write_text(
                "import unittest\n"
                "from tests.test_zz_xm_a import TestCrossMixin\n\n\n"
                "class ConsumerB(TestCrossMixin, unittest.TestCase):\n"
                "    def test_b(self):\n        pass\n",
                encoding="utf-8")
            original = tests_package.__path__
            tests_package.__path__ = [str(root)]
            ceiling = str(root.resolve().parent)
            original_git_env = get_isolated_git_environment
            try:
                with patch.object(
                    sys.modules[__name__],
                    "get_isolated_git_environment",
                    side_effect=lambda extra=None: {
                        **original_git_env(extra),
                        "GIT_CEILING_DIRECTORIES": ceiling,
                    },
                ):
                    accepted = get_unit_test_inventory(root)
                    self.assertEqual({
                        "test_zz_xm_a": ["tests.test_zz_xm_a.LocalA.test_a"],
                        "test_zz_xm_b": [
                            "tests.test_zz_xm_b.ConsumerB.test_b",
                            "tests.test_zz_xm_b.ConsumerB.test_shared",
                        ],
                    }, accepted)
                    # An unsubclassed Test* class beside the mixin is still rejected.
                    (root / "test_zz_xm_a.py").write_text(
                        (root / "test_zz_xm_a.py").read_text(encoding="utf-8")
                        + "\n\nclass TestUnused:\n    def test_orphan(self):\n        pass\n",
                        encoding="utf-8")
                    sys.modules.pop("tests.test_zz_xm_a", None)
                    sys.modules.pop("tests.test_zz_xm_b", None)
                    with self.assertRaises(InventoryUnavailable) as ctx:
                        get_unit_test_inventory(root)
                    self.assertIn("TestUnused (test_orphan)", str(ctx.exception))
                    self.assertNotIn("TestCrossMixin", str(ctx.exception))
            finally:
                tests_package.__path__ = original
                sys.modules.pop("tests.test_zz_xm_a", None)
                sys.modules.pop("tests.test_zz_xm_b", None)

    def test_pytest_style_class_beside_a_test_case_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_pytest_class",
            "import unittest\n\n\n"
            "class TestPy:\n"
            "    def test_hidden(self):\n        assert False\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n")
        reason = self.failure_reason("test_zz_guard_pytest_class", result)
        self.assertIn("subclass unittest.TestCase", reason)
        self.assertIn("TestPy", reason)
        self.assertIn("test_hidden", reason)
        self.assertIn("rename", reason)
        self.assertNotIn("test_ok", reason)

    def test_plain_class_not_named_test_is_not_flagged(self):
        # A class with test* helpers is not collectable by unittest or pytest
        # unless it is named Test*, so it is not a silently skipped test class.
        # Fakes and stubs legitimately name a helper ``test_connection``.
        result = self.run_discovery(
            "test_zz_guard_plain_helper",
            "import unittest\n\n\n"
            "class FakeServer:\n"
            "    def test_connection(self):\n        return True\n\n\n"
            "class HiddenCases:\n"
            "    def test_hidden(self):\n        assert False\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n")
        self.assertEqual(
            {"test_zz_guard_plain_helper": ["tests.test_zz_guard_plain_helper.Real.test_ok"]},
            result)

    def test_shared_checks_mixin_used_by_a_test_case_is_not_flagged(self):
        # A Test*-named mixin supplying test methods is exempt because it is a
        # base of a collected TestCase in this module.
        result = self.run_discovery(
            "test_zz_guard_mixin",
            "import unittest\n\n\n"
            "class TestSharedChecks:\n"
            "    def test_round_trip(self):\n        self.assertTrue(True)\n\n\n"
            "class Real(TestSharedChecks, unittest.TestCase):\n"
            "    pass\n")
        self.assertEqual(
            {"test_zz_guard_mixin": ["tests.test_zz_guard_mixin.Real.test_round_trip"]},
            result)

    def test_correct_non_test_classes_are_not_flagged(self):
        # Every shape the guard once rejected but that is correct code: mixins,
        # stubs carrying a switch or a mock, dataclasses, enums, named tuples,
        # exceptions, and prefixes inherited from a base.
        result = self.run_discovery(
            "test_zz_guard_correct_classes",
            "import dataclasses\n"
            "import enum\n"
            "import typing\n"
            "import unittest\n"
            "from unittest.mock import Mock\n\n\n"
            "class SharedChecks:\n"
            "    def test_round_trip(self):\n        pass\n\n\n"
            "class _Shared:\n"
            "    def test_rt(self):\n        pass\n\n\n"
            "class FakeClient:\n"
            "    testing = True\n\n\n"
            "class FakeServer:\n"
            "    test_connection = Mock(return_value=True)\n\n\n"
            "class Fake:\n"
            "    test_data = [1]\n\n\n"
            "@dataclasses.dataclass\n"
            "class TestCaseSpec:\n"
            "    name: str\n\n\n"
            "class TestFailure(Exception):\n"
            "    pass\n\n\n"
            "class TestKind(enum.Enum):\n"
            "    A = 1\n\n\n"
            "class Mode(enum.Enum):\n"
            "    TESTING = 1\n"
            "    test_mode = 2\n\n\n"
            "class Row(typing.NamedTuple):\n"
            "    test_id: str\n\n\n"
            "class Base:\n"
            "    testing = 1\n\n\n"
            "class Child(Base):\n"
            "    pass\n\n\n"
            "class A(SharedChecks, _Shared, unittest.TestCase):\n"
            "    def test_a(self):\n        pass\n")
        self.assertEqual(
            {"test_zz_guard_correct_classes": [
                "tests.test_zz_guard_correct_classes.A.test_a",
                "tests.test_zz_guard_correct_classes.A.test_round_trip",
                "tests.test_zz_guard_correct_classes.A.test_rt"]},
            result)

    def test_test_named_class_without_test_functions_is_not_flagged(self):
        result = self.run_discovery(
            "test_zz_guard_test_named_class",
            "import unittest\n\n\n"
            "class TestHelper:\n    VALUE = 1\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n")
        self.assertEqual(
            {"test_zz_guard_test_named_class": ["tests.test_zz_guard_test_named_class.Real.test_ok"]},
            result)

    def test_test_named_enum_member_is_not_a_test_function(self):
        # An Enum member sharing the prefix is an attribute, not a method.
        result = self.run_discovery(
            "test_zz_guard_enum_member",
            "import enum\n"
            "import unittest\n\n\n"
            "class TestMode(enum.Enum):\n"
            "    A = 1\n"
            "    test_mode = 2\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n")
        self.assertEqual(
            {"test_zz_guard_enum_member": ["tests.test_zz_guard_enum_member.Real.test_ok"]},
            result)

    def test_imported_test_class_belongs_to_its_own_module(self):
        # The defining module owns the class; importing it here must not blame
        # this module, which may legitimately reuse it as a fixture.
        result = self.run_discovery(
            "test_zz_guard_imported",
            "import unittest\n"
            "from tests.zz_guard_helper import TestImported\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n",
            extra_modules={"zz_guard_helper.py":
                           "class TestImported:\n"
                           "    def test_from_elsewhere(self):\n        pass\n"})
        self.assertEqual(
            {"test_zz_guard_imported": ["tests.test_zz_guard_imported.Real.test_ok"]},
            result)

    def test_inherited_test_methods_are_not_attributed_to_the_child(self):
        # ``dir`` sees inherited names; ``vars`` does not. A subclass that
        # merely inherits a test-named helper is not a test class.
        result = self.run_discovery(
            "test_zz_guard_inherited",
            "import unittest\n"
            "from tests.zz_guard_helper import TestHelperBase\n\n\n"
            "class TestChild(TestHelperBase):\n    pass\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n",
            extra_modules={"zz_guard_helper.py":
                           "class TestHelperBase:\n"
                           "    def test_inherited(self):\n        pass\n"})
        self.assertEqual(
            {"test_zz_guard_inherited": ["tests.test_zz_guard_inherited.Real.test_ok"]},
            result)

    def test_plain_class_nested_inside_a_test_case_is_out_of_scope(self):
        # Pinned behaviour: this guard reads module members only, so a class
        # nested in a TestCase is neither seen nor claimed by unittest. Covering
        # it would need an AST walk with no evidence such a class exists.
        result = self.run_discovery(
            "test_zz_guard_nested",
            "import unittest\n\n\n"
            "class A(unittest.TestCase):\n"
            "    class Helper:\n"
            "        def test_x(self):\n            pass\n\n"
            "    def test_a(self):\n        pass\n")
        self.assertEqual(
            {"test_zz_guard_nested": ["tests.test_zz_guard_nested.A.test_a"]},
            result)

    def test_two_problems_in_one_module_are_both_reported(self):
        result = self.run_discovery(
            "test_zz_guard_two_problems",
            "import unittest\n\n\n"
            "def test_bare():\n    pass\n\n\n"
            "class NotAsync(unittest.TestCase):\n"
            "    async def test_never(self):\n        pass\n")
        reason = self.failure_reason("test_zz_guard_two_problems", result)
        self.assertIn("test_bare", reason)
        self.assertIn("test_never", reason)

    def test_module_that_yields_no_tests_is_rejected(self):
        result = self.run_discovery(
            "test_zz_guard_empty", "VALUE = 1\n\n\ndef helper():\n    return VALUE\n")
        reason = self.failure_reason("test_zz_guard_empty", result)
        self.assertIn("module yields no unittest tests", reason)

    def test_load_tests_wrapping_still_collects_and_is_not_flagged(self):
        # The issue allows unittest.FunctionTestCase via load_tests; those
        # functions ARE collected, so the AST scan must not reject them.
        result = self.run_discovery(
            "test_zz_guard_load_tests",
            "import unittest\n\n\n"
            "def test_wrapped():\n    assert True\n\n\n"
            "def load_tests(loader, tests, pattern):\n"
            "    suite = unittest.TestSuite()\n"
            "    suite.addTest(unittest.FunctionTestCase(test_wrapped))\n"
            "    return suite\n")
        self.assertEqual({"test_zz_guard_load_tests": ["test_wrapped"]}, result)

    def test_excluded_module_is_not_scanned_or_inventoried(self):
        import tests.test_inventory as inventory_module
        from unittest.mock import patch
        with patch.object(inventory_module, "EXCLUDED_TEST_MODULES",
                          {"test_zz_guard_excluded"}):
            result = self.run_discovery(
                "test_zz_guard_excluded", "def test_script_style():\n    pass\n")
        self.assertEqual({}, result)

    def _run_multi_discovery(self, files):
        import tests as tests_package
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, body in files.items():
                (root / name).write_text(body, encoding="utf-8")
            original = tests_package.__path__
            tests_package.__path__ = [str(root)]
            ceiling = str(root.resolve().parent)
            original_git_env = get_isolated_git_environment
            try:
                with patch.object(
                    sys.modules[__name__],
                    "get_isolated_git_environment",
                    side_effect=lambda extra=None: {
                        **original_git_env(extra),
                        "GIT_CEILING_DIRECTORIES": ceiling,
                    },
                ):
                    try:
                        return get_unit_test_inventory(root)
                    except InventoryUnavailable as error:
                        return error
            finally:
                tests_package.__path__ = original
                for name in files:
                    sys.modules.pop(f"tests.{Path(name).stem}", None)

    def test_tuple_and_list_unpacked_aliases_in_unexecuted_branch(self):
        result = self.run_discovery(
            "test_zz_guard_unpack_branch",
            "import unittest\n\n\n"
            "def _impl():\n    pass\n\n\n"
            "if __name__ == '__main__':\n"
            "    test_a, test_b = _impl, 1\n"
            "    [test_c, (test_d, test_e)] = [lambda: None, (_impl, 2)]\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n",
        )
        reason = self.failure_reason("test_zz_guard_unpack_branch", result)
        for flagged in ("test_a", "test_c", "test_d"):
            self.assertIn(flagged, reason)
        for ignored in ("test_b", "test_e"):
            self.assertNotIn(ignored, reason)

    def test_tuple_unpacked_non_functions_in_unexecuted_branch_pass(self):
        result = self.run_discovery(
            "test_zz_guard_unpack_data",
            "import unittest\n\n\n"
            "def _impl():\n    pass\n\n\n"
            "def get_pair():\n    return 1, 2\n\n\n"
            "if __name__ == '__main__':\n"
            "    test_x, test_y = 1, 2\n"
            "    test_a, test_b = (1, 2, 3)\n"
            "    test_c, *test_d = [1, 2, 3]\n"
            "    *test_e, test_f = (_impl, 1)\n"
            "    test_g, test_h, *test_i = (*[1, 2], _impl, 3)\n"
            "    test_j, test_k = get_pair()\n\n\n"
            "class Real(unittest.TestCase):\n"
            "    def test_ok(self):\n        pass\n",
        )
        self.assertEqual(
            {"test_zz_guard_unpack_data": ["tests.test_zz_guard_unpack_data.Real.test_ok"]},
            result,
        )

    def test_cross_module_mixin_reexported_via_helper_is_accepted_when_collected(self):
        base_files = {
            "test_zz_guard_mixin_a.py": (
                "import unittest\n\n\n"
                "class TestMixin:\n"
                "    def test_m(self):\n        pass\n\n\n"
                "class RealA(unittest.TestCase):\n"
                "    def test_a(self):\n        pass\n"
            ),
            "zz_guard_mixin_helper.py": (
                "import unittest\n"
                "from tests.test_zz_guard_mixin_a import TestMixin\n\n\n"
                "class Consumer(TestMixin, unittest.TestCase):\n"
                "    pass\n"
            ),
        }
        accepted = self._run_multi_discovery({
            **base_files,
            "test_zz_guard_mixin_b.py": "from tests.zz_guard_mixin_helper import Consumer\n",
        })
        self.assertEqual(
            {
                "test_zz_guard_mixin_a": ["tests.test_zz_guard_mixin_a.RealA.test_a"],
                "test_zz_guard_mixin_b": ["tests.zz_guard_mixin_helper.Consumer.test_m"],
            },
            accepted,
        )
        rejected = self._run_multi_discovery(base_files)
        reason = self.failure_reason("test_zz_guard_mixin_a", rejected)
        self.assertIn("TestMixin (test_m)", reason)

    def test_update_check_fails_on_a_bare_function_readded_to_a_real_module(self):
        """The end-to-end mutation: a real module gaining a bare test fails."""
        import contextlib
        import io
        import tests as tests_package
        import update_test_inventory as updater
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test_zz_guard_real.py").write_text(
                "import unittest\n\n\n"
                "class Real(unittest.TestCase):\n"
                "    def test_kept(self):\n        pass\n\n\n"
                "def test_readded():\n    pass\n",
                encoding="utf-8")
            inventory = root / "unit_test_inventory.json"
            inventory.write_text(
                '{"test_zz_guard_real": ["tests.test_zz_guard_real.Real.test_kept"]}\n',
                encoding="utf-8")
            original = tests_package.__path__
            tests_package.__path__ = [str(root)]
            ceiling = str(root.resolve().parent)
            original_git_env = get_isolated_git_environment
            try:
                def current_differences():
                    with patch.object(
                        sys.modules[__name__],
                        "get_isolated_git_environment",
                        side_effect=lambda extra=None: {
                            **original_git_env(extra),
                            "GIT_CEILING_DIRECTORIES": ceiling,
                        },
                    ):
                        return updater.get_inventory_differences(
                            json.loads(inventory.read_text(encoding="utf-8")),
                            get_unit_test_inventory(root))
                with patch.object(updater, "find_untracked_test_modules",
                                  return_value=[]), \
                     patch.object(updater, "check_inventory",
                                  side_effect=current_differences):
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        result = updater.main(["--check"])
                self.assertIsInstance(result, int)
                self.assertEqual(2, result, output.getvalue())
                text = output.getvalue()
                self.assertIn("tests.test_zz_guard_real", text)
                self.assertIn("test_readded", text)
                self.assertIn("Nothing was compared", text)
            finally:
                tests_package.__path__ = original
                sys.modules.pop("tests.test_zz_guard_real", None)


def _run_llama_cleanup_fault(directory, phase, fault, error_type, failing_debug_log=False):
    """Exercise real atexit ordering in a child with one faulty stream."""
    import tests

    if failing_debug_log:
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.DEBUG)
        log_dir = Path(directory) / "missing_logs"
        log_dir.mkdir(exist_ok=True)
        logger.addHandler(logging.FileHandler(log_dir / "inventory.log", delay=True))
        log_dir.rmdir()

    class FaultyNull(io.FileIO):
        enabled = False

        def __getattribute__(self, name):
            if name == fault and self.enabled:
                raise error_type(name)
            return super().__getattribute__(name)

        def fileno(self):
            if fault == "descriptor" and self.enabled:
                raise error_type("fileno")
            return super().fileno()

        def close(self):
            if fault == "closing" and self.enabled:
                raise error_type("close")
            super().close()

    first = FaultyNull(os.devnull, "w")
    peer = open(os.devnull, "w")

    class Utils:
        errnull_file = peer

        @property
        def outnull_file(self):
            if fault == "attribute" and first.enabled:
                raise error_type("outnull_file")
            return first

    @atexit.register
    def observe():
        first.enabled = False
        print(json.dumps({"peer_closed": peer.closed, "first_closed": first.closed}))
        peer.close()
        try:
            first.close()
        except OSError:
            if fault != "invalidated":
                raise

    tests.__path__ = [directory]
    sys.modules["llama_cpp._utils"] = Utils()
    first.enabled = phase == "import"
    try:
        get_unit_test_inventory(Path(directory), module_names=["test_small"])
    except InventoryUnavailable as error:
        if phase != "import" or error.failures != (("tests.test_small", "ImportError: planned"),):
            raise
    else:
        if phase == "import":
            raise AssertionError("discovery accepted a failed import")
    first.enabled = True
    if fault == "invalidated":
        os.close(first.fileno())


class ResourceHygieneInventoryTests(unittest.TestCase):
    def test_unit_test_inventory_exits_without_resource_warnings(self):
        app = Path(__file__).parent.parent
        code = (
            "import atexit, gc, io, json, os, sys\n"
            "import tests.test_inventory as inventory\n"
            "def _report():\n"
            "    mod = sys.modules.get('llama_cpp._utils')\n"
            "    open_llama = []\n"
            "    if mod is not None:\n"
            "        for attr in ('outnull_file', 'errnull_file'):\n"
            "            handle = getattr(mod, attr, None)\n"
            "            if handle is not None and not getattr(handle, 'closed', True):\n"
            "                open_llama.append(attr)\n"
            "    gc.collect()\n"
            "    null_paths = {'/dev/null', os.devnull}\n"
            "    unclosed = []\n"
            "    for obj in gc.get_objects():\n"
            "        if type(obj) in (io.TextIOWrapper, io.FileIO):\n"
            "            if getattr(obj, 'name', None) in null_paths and not obj.closed:\n"
            "                unclosed.append(repr(obj))\n"
            "    print('INVENTORY_HYGIENE_REPORT=' + json.dumps({\n"
            "        'llama_loaded': mod is not None,\n"
            "        'open_llama_handles': open_llama,\n"
            "        'unclosed_devnull': unclosed,\n"
            "    }))\n"
            "atexit.register(_report)\n"
            "inventory.get_unit_test_inventory()\n"
        )
        environment = get_isolated_git_environment()
        environment.update(PYTHONPATH=str(app), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", code],
            cwd=str(app),
            env=environment,
            input="",
            capture_output=True,
            text=True,
            timeout=3 * HANG_SECONDS,  # 26 s at a load of 47, 84 s on a third of a core
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertNotIn("ResourceWarning", result.stderr)
        self.assertNotIn("Exception ignored", result.stderr)
        lines = [
            line.removeprefix("INVENTORY_HYGIENE_REPORT=")
            for line in result.stdout.splitlines()
            if line.startswith("INVENTORY_HYGIENE_REPORT=")
        ]
        self.assertEqual(1, len(lines), result.stdout + result.stderr)
        report = json.loads(lines[0])
        self.assertEqual([], report["open_llama_handles"])
        self.assertEqual([], report["unclosed_devnull"])

    def _make_fake_llama_utils(self):
        import types
        module = types.ModuleType("llama_cpp._utils")
        outnull = open(os.devnull, "w")
        errnull = open(os.devnull, "w")
        self.addCleanup(outnull.close)
        self.addCleanup(errnull.close)
        module.outnull_file = outnull
        module.errnull_file = errnull
        return module, outnull, errnull

    def test_llama_null_cleanup_closes_handles_on_exception_path_after_exit(self):
        import types
        inventory_module = sys.modules[__name__]
        fake_utils, outnull, errnull = self._make_fake_llama_utils()
        fake_test = types.ModuleType("tests.test_small")
        tracked = []

        def fail_load(_module):
            sys.modules["llama_cpp._utils"] = fake_utils
            raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test_small.py").touch()
            with patch.dict(sys.modules, {}, clear=False), \
                    patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                    patch.object(inventory_module, "_llama_null_cleanup_registered", False), \
                    patch.object(inventory_module.atexit, "register") as register, \
                    patch(__name__ + "._tracked_test_modules", return_value={"test_small"}), \
                    patch("importlib.import_module", return_value=fake_test), \
                    patch.object(unittest.defaultTestLoader, "loadTestsFromModule", side_effect=fail_load):
                sys.modules.pop("llama_cpp._utils", None)
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    get_unit_test_inventory(root, module_names=["test_small"])
                self.assertFalse(outnull.closed)
                self.assertFalse(errnull.closed)
                register.assert_called_once_with(_close_llama_null_handles)
                _close_llama_null_handles()
                self.assertTrue(outnull.closed)
                self.assertTrue(errnull.closed)
                _close_llama_null_handles()
                self.assertEqual([], tracked)

    def test_llama_null_cleanup_skips_active_standard_streams(self):
        inventory_module = sys.modules[__name__]
        for stream_name in ("stdin", "stdout", "stderr", "__stdin__", "__stdout__", "__stderr__"):
            with self.subTest(phase="at_close", stream=stream_name):
                fake_utils, outnull, errnull = self._make_fake_llama_utils()
                tracked = []
                with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                        patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                        patch.object(inventory_module, "_llama_null_cleanup_registered", False), \
                        patch.object(inventory_module.atexit, "register"):
                    _register_llama_null_cleanup()
                    fake_utils.outnull_file = None
                    with patch.object(sys, stream_name, outnull):
                        _close_llama_null_handles()
                        self.assertFalse(outnull.closed)
                        self.assertTrue(errnull.closed)
                    _close_llama_null_handles()
                    self.assertTrue(outnull.closed)
                    self.assertEqual([], tracked)
            with self.subTest(phase="at_collect", stream=stream_name):
                fake_utils, outnull, errnull = self._make_fake_llama_utils()
                tracked = []
                with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                        patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                        patch.object(inventory_module, "_llama_null_cleanup_registered", False), \
                        patch.object(inventory_module.atexit, "register"):
                    with patch.object(sys, stream_name, outnull):
                        _register_llama_null_cleanup()
                        self.assertEqual([errnull], tracked)
                        fake_utils.outnull_file = None
                    _close_llama_null_handles()
                    self.assertFalse(outnull.closed)
                    self.assertTrue(errnull.closed)
                    self.assertEqual([], tracked)

    def test_llama_null_cleanup_protects_shared_standard_descriptors(self):
        with io.FileIO(os.devnull, "w") as handle, \
                io.FileIO(handle.fileno(), "w", closefd=False) as wrapper:
            for name in ("stdin", "stdout", "stderr", "__stdin__", "__stdout__", "__stderr__"):
                with self.subTest(stream=name), patch.object(sys, name, wrapper):
                    self.assertTrue(_is_protected_standard_stream(wrapper))
                    self.assertFalse(_is_llama_null_handle(handle))

            # A missing, closed or unsupported stream must not mask later streams
            # or reserve a descriptor that has since been reused.
            with patch.object(sys, "stdin", None), patch.object(sys, "stdout", io.StringIO()), \
                    patch.object(sys, "stderr", wrapper), patch.object(sys, "__stdin__", None), \
                    patch.object(sys, "__stdout__", None), patch.object(sys, "__stderr__", handle):
                wrapper.close()
                self.assertTrue(_is_protected_standard_stream(wrapper))
                with io.FileIO(handle.fileno(), "w", closefd=False) as other:
                    self.assertTrue(_is_protected_standard_stream(other))
                with patch.object(sys, "__stderr__", None):
                    for fd in (0, 1, 2):
                        self.assertFalse(_is_protected_standard_stream(handle, fd))
            self.assertFalse(_is_protected_standard_stream(wrapper))

    def test_llama_null_cleanup_preserves_redirected_stdout_at_exit(self):
        code = (
            "import atexit, io, os, sys, types\n"
            "from tests import test_inventory as inventory\n"
            "alias = io.FileIO(os.devnull, 'w', opener=lambda *_: 1)\n"
            "peer = io.FileIO(os.devnull, 'w')\n"
            "sys.modules['llama_cpp._utils'] = types.SimpleNamespace(outnull_file=alias, errnull_file=peer)\n"
            "@atexit.register\n"
            "def observe():\n"
            "    sys.stdout.write('still writable')\n"
            "    sys.stdout.flush()\n"
            "    print(alias.closed, peer.closed, file=sys.stderr)\n"
            "    saved = os.dup(1)\n"
            "    alias.close()\n"
            "    os.dup2(saved, 1)\n"
            "    os.close(saved)\n"
            "inventory._register_llama_null_cleanup()\n"
        )
        result = subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", "-c", code],
            cwd=Path(__file__).parent.parent, env=get_isolated_git_environment(),
            input="", stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("False True", result.stderr.strip())

    def test_llama_null_cleanup_deduplicates_atexit_registration_and_skips_closed(self):
        import types

        class CountedNull(io.FileIO):
            def __init__(self):
                super().__init__(os.devnull, "w")
                self.closes = 0

            def close(self):
                self.closes += 1
                super().close()

        class Small(unittest.TestCase):
            def test_example(self):
                pass

        Small.__module__ = "tests.test_small"
        fake_test = types.ModuleType("tests.test_small")
        fake_test.Small = Small

        inventory_module = sys.modules[__name__]
        outnull = CountedNull()
        already_closed = CountedNull()
        closed_before_exit = CountedNull()
        replacement = CountedNull()
        for handle in (outnull, already_closed, closed_before_exit, replacement):
            self.addCleanup(handle.close)
        already_closed.close()
        fake_utils = types.ModuleType("llama_cpp._utils")
        fake_utils.outnull_file = outnull
        fake_utils.errnull_file = already_closed
        tracked = []

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test_small.py").touch()
            with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                    patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                    patch.object(inventory_module, "_llama_null_cleanup_registered", False), \
                    patch.object(inventory_module.atexit, "register") as register, \
                    patch(__name__ + "._tracked_test_modules", return_value={"test_small"}), \
                    patch("importlib.import_module", return_value=fake_test):
                get_unit_test_inventory(root, module_names=["test_small"])
                get_unit_test_inventory(root, module_names=["test_small"])
                register.assert_called_once_with(_close_llama_null_handles)
                self.assertEqual([outnull], tracked)
                fake_utils.outnull_file = replacement
                fake_utils.errnull_file = closed_before_exit
                get_unit_test_inventory(root, module_names=["test_small"])
                register.assert_called_once_with(_close_llama_null_handles)
                closed_before_exit.close()
                _close_llama_null_handles()
                _close_llama_null_handles()
                self.assertTrue(outnull.closed)
                self.assertTrue(replacement.closed)
                self.assertEqual(1, outnull.closes)
                self.assertEqual(1, replacement.closes)
                self.assertEqual(1, already_closed.closes)
                self.assertEqual(1, closed_before_exit.closes)
                self.assertEqual([], tracked)

    def test_llama_null_cleanup_isolates_faults_at_discovery_and_exit(self):
        code = (
            "import sys\n"
            "from tests.test_inventory import _run_llama_cleanup_fault\n"
            "_run_llama_cleanup_fault(*sys.argv[1:4], "
            "OSError if sys.argv[4] == 'os' else RuntimeError)"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = get_isolated_git_environment()
            environment.update(
                PYTHONDONTWRITEBYTECODE="1",
                GIT_CEILING_DIRECTORIES=str(root.resolve().parent),
            )
            for phase in ("import", "exit"):
                source = (
                    "raise ImportError('planned')\n" if phase == "import" else
                    "import unittest\nclass Small(unittest.TestCase):\n    def test_ok(self): pass\n"
                )
                (root / "test_small.py").write_text(source, encoding="utf-8")
                cases = [("attribute", "runtime"), ("name", "runtime"), ("closed", "runtime"),
                         ("descriptor", "runtime"), ("name", "os")]
                if phase == "exit":
                    cases.extend([("closing", "os"), ("closing", "runtime"), ("invalidated", "os")])
                for fault, kind in cases:
                    with self.subTest(phase=phase, fault=fault, kind=kind):
                        result = subprocess.run(
                            [sys.executable, "-W", "error::ResourceWarning", "-c", code,
                             directory, phase, fault, kind],
                            cwd=Path(__file__).parent.parent, env=environment,
                            input="", capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                        self.assertNotIn("ResourceWarning", result.stderr)
                        self.assertNotIn("Exception ignored", result.stderr)
                        self.assertEqual(
                            {"peer_closed": True, "first_closed": fault == "attribute" and phase == "exit"},
                            json.loads(result.stdout),
                        )

    def test_llama_null_cleanup_requires_the_named_device_descriptor(self):
        fake_utils, candidate, peer = self._make_fake_llama_utils()
        fake_utils.errnull_file = None
        tracked = []
        with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                patch.object(sys.modules[__name__], "_tracked_llama_null_handles", tracked):
            for fd in (True, -1, 1.0, "1", None):
                with self.subTest(fd=fd), patch.object(candidate, "fileno", return_value=fd), \
                        patch("os.fstat", return_value=os.fstat(peer.fileno())) as inspect_fd:
                    _collect_llama_null_handles()
                    inspect_fd.assert_not_called()
                    self.assertEqual([], tracked)
        with io.FileIO(os.devnull, "w") as handle:
            with patch("os.path.samestat", return_value=False):
                self.assertFalse(_is_llama_null_handle(handle))
            with patch("stat.S_ISCHR", return_value=False):
                self.assertFalse(_is_llama_null_handle(handle))
            handle.close()
            with patch.object(handle, "fileno") as fileno:
                self.assertFalse(_is_llama_null_handle(handle))
                fileno.assert_not_called()
        with io.FileIO(os.devnull, "w") as handle:
            handle.name = "another name for the same device"
            self.assertFalse(_is_llama_null_handle(handle))

    def test_llama_null_cleanup_rechecks_the_descriptor_before_close(self):
        fake_utils, first, peer = self._make_fake_llama_utils()
        tracked = []
        module = sys.modules[__name__]
        with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                patch.object(module, "_tracked_llama_null_handles", tracked), \
                patch.object(module, "_llama_null_cleanup_registered", False), \
                patch.object(atexit, "register"), tempfile.TemporaryFile() as replacement:
            _register_llama_null_cleanup()
            self.assertEqual([first, peer], tracked)
            os.dup2(replacement.fileno(), first.fileno())
            _close_llama_null_handles()
            self.assertTrue(peer.closed)
            self.assertFalse(first.closed)
            first.write("owner")
            first.flush()
            replacement.seek(0)
            self.assertEqual(b"owner", replacement.read())

    def test_llama_null_cleanup_ignores_foreign_files_and_non_file_objects_on_exit(self):
        import types

        app = Path(__file__).parent.parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_dir = root / "tests"
            fixture_dir.mkdir()
            (fixture_dir / "test_small.py").write_text(
                "import unittest\nclass Small(unittest.TestCase):\n    def test_ok(self):\n        pass\n",
                encoding="utf-8",
            )
            marker_path = root / "foreign_owner_marker.txt"
            code = (
                "import atexit, io, json, os, sys\n"
                "from pathlib import Path\n"
                "from types import ModuleType, SimpleNamespace\n"
                "import tests\n"
                "import tests.test_inventory as inventory\n"
                "mode, fixture_arg, marker_arg = sys.argv[1], sys.argv[2], sys.argv[3]\n"
                "tests.__path__ = [fixture_arg]\n"
                "peer = open(os.devnull, 'w')\n"
                "module = ModuleType('llama_cpp._utils')\n"
                "foreign = None\n"
                "duck = None\n"
                "if mode == 'foreign_file':\n"
                "    foreign = Path(marker_arg).open('w', encoding='utf-8')\n"
                "    candidate = foreign\n"
                "elif mode == 'custom_opener':\n"
                "    def opener(path, flags):\n"
                "        return os.open(marker_arg, flags, 0o600)\n"
                "    foreign = candidate = open(os.devnull, 'w', opener=opener)\n"
                "elif mode == 'wrapper':\n"
                "    class Wrapper(io.IOBase):\n"
                "        name = os.devnull\n"
                "        def fileno(self):\n"
                "            return foreign.fileno()\n"
                "        def close(self):\n"
                "            foreign.close()\n"
                "            super().close()\n"
                "    foreign = Path(marker_arg).open('w', encoding='utf-8')\n"
                "    candidate = Wrapper()\n"
                "elif mode == 'non_file_placeholder':\n"
                "    candidate = SimpleNamespace(name='foreign placeholder')\n"
                "elif mode == 'non_iobase_devnull_no_attrs':\n"
                "    candidate = SimpleNamespace(name=os.devnull)\n"
                "else:\n"
                "    class DuckDevNull:\n"
                "        name = os.devnull\n"
                "        closed = False\n"
                "        def close(self):\n"
                "            self.closed = True\n"
                "        def fileno(self):\n"
                "            return peer.fileno()\n"
                "    duck = DuckDevNull()\n"
                "    candidate = duck\n"
                "module.outnull_file = candidate\n"
                "module.errnull_file = peer\n"
                "sys.modules['llama_cpp._utils'] = module\n"
                "def _owner_exit():\n"
                "    payload = {'peer_closed': peer.closed}\n"
                "    if foreign is not None:\n"
                "        payload['foreign_open'] = not foreign.closed\n"
                "        try:\n"
                "            foreign.write('owner completed shutdown\\n')\n"
                "        finally:\n"
                "            foreign.close()\n"
                "    if duck is not None:\n"
                "        payload['duck_closed'] = duck.closed\n"
                "    peer.close()\n"
                "    print('EXIT_REPORT=' + json.dumps(payload))\n"
                "atexit.register(_owner_exit)\n"
                "found = inventory.get_unit_test_inventory(Path(fixture_arg), module_names=['test_small'])\n"
                "assert list(found) == ['test_small'], found\n"
                "assert not peer.closed\n"
                "assert inventory._tracked_llama_null_handles == [peer]\n"
                "if foreign is not None:\n"
                "    assert not foreign.closed\n"
            )
            environment = get_isolated_git_environment()
            environment.update(
                PYTHONPATH=str(app),
                PYTHONDONTWRITEBYTECODE="1",
                GIT_CEILING_DIRECTORIES=str(root.resolve().parent),
            )
            for mode in (
                "foreign_file",
                "custom_opener",
                "wrapper",
                "non_file_placeholder",
                "non_iobase_devnull_no_attrs",
                "non_iobase_devnull_duck",
            ):
                with self.subTest(mode=mode):
                    if marker_path.exists():
                        marker_path.unlink()
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-W",
                            "error::ResourceWarning",
                            "-c",
                            code,
                            mode,
                            str(fixture_dir),
                            str(marker_path),
                        ],
                        cwd=str(app),
                        env=environment,
                        input="",
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertNotIn("ResourceWarning", result.stderr)
                    self.assertNotIn("Exception ignored", result.stderr)
                    reports = [
                        line.removeprefix("EXIT_REPORT=")
                        for line in result.stdout.splitlines()
                        if line.startswith("EXIT_REPORT=")
                    ]
                    self.assertEqual(1, len(reports), result.stdout + result.stderr)
                    report = json.loads(reports[0])
                    self.assertTrue(report["peer_closed"], report)
                    if mode in ("foreign_file", "custom_opener", "wrapper"):
                        self.assertTrue(report["foreign_open"], report)
                        self.assertEqual(
                            "owner completed shutdown\n",
                            marker_path.read_text(encoding="utf-8"),
                        )
                    elif mode == "non_iobase_devnull_duck":
                        self.assertFalse(report["duck_closed"], report)

            # Defensive check: even pre-tracked foreign/non-IOBase entries cannot
            # be closed or abort closing a valid /dev/null peer in _close_llama_null_handles.
            inventory_module = sys.modules[__name__]

            class DuckDevNull:
                name = os.devnull
                closed = False

                def close(self):
                    self.closed = True

            foreign_path = root / "direct_foreign.txt"
            with foreign_path.open("w", encoding="utf-8") as foreign_file:
                peer = open(os.devnull, "w")
                self.addCleanup(peer.close)
                duck = DuckDevNull()
                tracked = [
                    foreign_file,
                    duck,
                    types.SimpleNamespace(name=os.devnull),
                    peer,
                ]
                with patch.dict(sys.modules, {}, clear=False), \
                        patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                        patch.object(inventory_module, "_llama_null_cleanup_registered", True):
                    sys.modules.pop("llama_cpp._utils", None)
                    try:
                        _close_llama_null_handles()
                    except AttributeError as exc:
                        self.fail(f"_close_llama_null_handles raised AttributeError on non-file entry: {exc}")
                    self.assertFalse(foreign_file.closed)
                    self.assertFalse(duck.closed)
                    self.assertTrue(peer.closed)
                    self.assertEqual([], tracked)

    def test_llama_null_cleanup_isolates_faults_with_failing_debug_log_handler(self):
        code = (
            "import sys\n"
            "from tests.test_inventory import _run_llama_cleanup_fault\n"
            "_run_llama_cleanup_fault(*sys.argv[1:4], "
            "OSError if sys.argv[4] == 'os' else RuntimeError, failing_debug_log=True)"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = get_isolated_git_environment()
            environment.update(
                PYTHONDONTWRITEBYTECODE="1",
                GIT_CEILING_DIRECTORIES=str(root.resolve().parent),
            )
            cases = [
                ("import", "name", "runtime"),
                ("exit", "name", "runtime"),
                ("exit", "closing", "os"),
            ]
            for phase, fault, kind in cases:
                source = (
                    "raise ImportError('planned')\n" if phase == "import" else
                    "import unittest\nclass Small(unittest.TestCase):\n    def test_ok(self): pass\n"
                )
                (root / "test_small.py").write_text(source, encoding="utf-8")
                with self.subTest(phase=phase, fault=fault, kind=kind):
                    result = subprocess.run(
                        [sys.executable, "-W", "error::ResourceWarning", "-c", code,
                         directory, phase, fault, kind],
                        cwd=Path(__file__).parent.parent, env=environment,
                        input="", capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertNotIn("ResourceWarning", result.stderr)
                    self.assertNotIn("Exception ignored", result.stderr)
                    self.assertEqual(
                        {"peer_closed": True, "first_closed": False},
                        json.loads(result.stdout),
                    )
        # BaseException (such as KeyboardInterrupt) must propagate rather than be suppressed.
        inventory_module = sys.modules[__name__]
        fake_utils, outnull, errnull = self._make_fake_llama_utils()
        tracked = []
        with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                patch.object(inventory_module, "_llama_null_cleanup_registered", False), \
                patch.object(outnull, "fileno", side_effect=KeyboardInterrupt("collect")):
            with self.assertRaises(KeyboardInterrupt):
                _collect_llama_null_handles()
        tracked.extend([outnull, errnull])
        with patch.dict(sys.modules, {}, clear=False), \
                patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                patch.object(inventory_module, "_llama_null_cleanup_registered", True), \
                patch.object(outnull, "close", side_effect=KeyboardInterrupt("close")):
            sys.modules.pop("llama_cpp._utils", None)
            with self.assertRaises(KeyboardInterrupt):
                _close_llama_null_handles()

    def test_llama_null_cleanup_rejects_zero_identity_and_rdev_mismatch_metadata(self):
        import types

        module = sys.modules[__name__]
        zero_stat = os.stat_result((stat.S_IFCHR, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        with io.FileIO(os.devnull, "w") as handle:
            with patch.object(module, "_OS_NAME", "posix"), \
                    patch("os.fstat", return_value=zero_stat), \
                    patch("os.stat", return_value=zero_stat) as stat_call, \
                    patch("os.path.samestat", return_value=True) as samestat_call:
                self.assertFalse(_is_llama_null_handle(handle))
                stat_call.assert_not_called()
                samestat_call.assert_not_called()

            for verified in (True, False):
                with self.subTest(windows_verified=verified), \
                        patch("os.fstat", return_value=zero_stat), \
                        patch("os.stat", return_value=zero_stat) as stat_call, \
                        patch("os.path.samestat", return_value=True) as samestat_call, \
                        patch.object(module, "_is_windows_null_device_fd", return_value=verified) as win_check:
                    self.assertEqual(verified, _is_llama_null_handle(handle))
                    win_check.assert_called_once_with(handle.fileno())
                    stat_call.assert_not_called()
                    samestat_call.assert_not_called()

            for st_dev, st_ino in ((0, 4), (6, 0), (6, 4)):
                with self.subTest(st_dev=st_dev, st_ino=st_ino):
                    matching = types.SimpleNamespace(
                        st_mode=stat.S_IFCHR, st_dev=st_dev, st_ino=st_ino, st_rdev=259
                    )
                    with patch("os.fstat", return_value=matching), \
                            patch("os.stat", return_value=matching):
                        self.assertTrue(_is_llama_null_handle(handle))

            actual_other_rdev = types.SimpleNamespace(
                st_mode=stat.S_IFCHR, st_dev=6, st_ino=4, st_rdev=263
            )
            expected_null = types.SimpleNamespace(
                st_mode=stat.S_IFCHR, st_dev=6, st_ino=4, st_rdev=259
            )
            with patch("os.fstat", return_value=actual_other_rdev), \
                    patch("os.stat", return_value=expected_null):
                self.assertFalse(_is_llama_null_handle(handle))

            actual_non_chr = types.SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=6, st_ino=4, st_rdev=259
            )
            with patch("os.fstat", return_value=actual_non_chr), \
                    patch("os.stat", return_value=expected_null) as stat_call:
                self.assertFalse(_is_llama_null_handle(handle))
                stat_call.assert_not_called()

            expected_non_chr = types.SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=6, st_ino=4, st_rdev=259
            )
            with patch("os.fstat", return_value=expected_null), \
                    patch("os.stat", return_value=expected_non_chr):
                self.assertFalse(_is_llama_null_handle(handle))

        # Subprocess proof: simulated zero-(st_dev, st_ino) metadata leaves a
        # foreign character device open on real exit.
        app = Path(__file__).parent.parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_dir = root / "tests"
            fixture_dir.mkdir()
            (fixture_dir / "test_small.py").write_text(
                "import unittest\nclass Small(unittest.TestCase):\n    def test_ok(self):\n        pass\n",
                encoding="utf-8",
            )
            fallback_path = root / "foreign_dev.txt"
            code = (
                "import atexit, json, os, stat, sys\n"
                "from pathlib import Path\n"
                "from types import ModuleType\n"
                "import tests\n"
                "import tests.test_inventory as inventory\n"
                "fixture_arg, fallback_arg = sys.argv[1], sys.argv[2]\n"
                "tests.__path__ = [fixture_arg]\n"
                "target = '/dev/full' if os.name == 'posix' and Path('/dev/full').exists() else fallback_arg\n"
                "flags_override = os.O_WRONLY if target == '/dev/full' else (os.O_WRONLY | os.O_CREAT | os.O_TRUNC)\n"
                "candidate = open(os.devnull, 'w', opener=lambda _p, _f: os.open(target, flags_override, 0o600))\n"
                "peer = open(os.devnull, 'w')\n"
                "cand_fd, peer_fd = candidate.fileno(), peer.fileno()\n"
                "zero_chr = os.stat_result((stat.S_IFCHR, 0, 0, 0, 0, 0, 0, 0, 0, 0))\n"
                "real_stat, real_fstat = os.stat, os.fstat\n"
                "inventory._OS_NAME = 'posix'\n"
                "os.stat = lambda p, *a, **kw: zero_chr if p == os.devnull else real_stat(p, *a, **kw)\n"
                "os.fstat = lambda fd: zero_chr if fd in (cand_fd, peer_fd) else real_fstat(fd)\n"
                "mod = ModuleType('llama_cpp._utils')\n"
                "mod.outnull_file = candidate\n"
                "mod.errnull_file = peer\n"
                "sys.modules['llama_cpp._utils'] = mod\n"
                "def _report():\n"
                "    print('WIN_ZERO_REPORT=' + json.dumps({'candidate_closed': candidate.closed, 'peer_closed': peer.closed}))\n"
                "    candidate.close()\n"
                "    peer.close()\n"
                "atexit.register(_report)\n"
                "inventory.get_unit_test_inventory(Path(fixture_arg), module_names=['test_small'])\n"
            )
            environment = get_isolated_git_environment()
            environment.update(
                PYTHONPATH=str(app),
                PYTHONDONTWRITEBYTECODE="1",
                GIT_CEILING_DIRECTORIES=str(root.resolve().parent),
            )
            result = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", "-c", code,
                 str(fixture_dir), str(fallback_path)],
                cwd=str(app), env=environment, input="",
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertNotIn("ResourceWarning", result.stderr)
            self.assertNotIn("Exception ignored", result.stderr)
            lines = [
                line.removeprefix("WIN_ZERO_REPORT=")
                for line in result.stdout.splitlines()
                if line.startswith("WIN_ZERO_REPORT=")
            ]
            self.assertEqual(1, len(lines), result.stdout + result.stderr)
            report = json.loads(lines[0])
            self.assertFalse(report["candidate_closed"])
            self.assertFalse(report["peer_closed"])

    def test_windows_null_device_fd_verifies_kernel_object_name(self):
        import ctypes
        import types

        class UnicodeString(ctypes.Structure):
            _fields_ = [
                ("Length", ctypes.c_uint16),
                ("MaximumLength", ctypes.c_uint16),
                ("Buffer", ctypes.c_void_p),
            ]

        def run_case(
            *,
            os_name="nt",
            os_handle=0x1234,
            file_type=0x0002,
            query_steps=(),
        ):
            calls = {"get_file_type": [], "nt_query_object": []}

            def fake_get_file_type(handle):
                calls["get_file_type"].append(handle)
                return file_type

            step_iter = iter(query_steps)

            def fake_nt_query_object(handle, info_class, buf, buf_size, needed_ref):
                calls["nt_query_object"].append((handle, info_class, buf_size))
                step = next(step_iter, {"status": 0, "name": "\\Device\\Null"})
                if "needed" in step:
                    needed_ref._obj.value = step["needed"]
                status = step.get("status", 0)
                if status == 0:
                    buf_addr = ctypes.addressof(buf)
                    header_size = ctypes.sizeof(UnicodeString)
                    info = UnicodeString.from_buffer(buf)
                    if "raw_info" in step:
                        length, buffer_ptr = step["raw_info"](buf_addr, buf_size, header_size)
                        info.Length = length
                        info.MaximumLength = length
                        info.Buffer = buffer_ptr
                    else:
                        encoded = step["name"].encode("utf-16-le")
                        info.Length = len(encoded)
                        info.MaximumLength = len(encoded) + 2
                        info.Buffer = buf_addr + header_size
                        ctypes.memmove(buf_addr + header_size, encoded, len(encoded))
                return status

            kernel32 = types.SimpleNamespace(GetFileType=fake_get_file_type)
            ntdll = types.SimpleNamespace(NtQueryObject=fake_nt_query_object)

            def fake_windll(name, **_kwargs):
                if name == "kernel32":
                    return kernel32
                if name == "ntdll":
                    return ntdll
                raise AssertionError(f"unexpected dll {name}")

            fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda _fd: os_handle)
            with patch.object(sys.modules[__name__], "_OS_NAME", os_name), \
                    patch.dict(sys.modules, {"msvcrt": fake_msvcrt}), \
                    patch.object(ctypes, "WinDLL", side_effect=fake_windll, create=True):
                return _is_windows_null_device_fd(7), calls

        ok, calls = run_case(os_name="posix", query_steps=[{"status": 0, "name": "\\Device\\Null"}])
        self.assertFalse(ok)
        self.assertEqual([], calls["get_file_type"])
        self.assertEqual([], calls["nt_query_object"])

        for name in ("\\Device\\Null", "\\DEVICE\\NULL"):
            with self.subTest(accepted_name=name):
                ok, calls = run_case(query_steps=[{"status": 0, "name": name}])
                self.assertTrue(ok)
                self.assertEqual([0x1234], calls["get_file_type"])
                self.assertEqual([(0x1234, 1, 1024)], calls["nt_query_object"])

        for retry_status in (0xC0000004, 0x80000005, 0xC0000023):
            with self.subTest(retry_status=hex(retry_status)):
                ok, calls = run_case(
                    query_steps=[
                        {"status": retry_status, "needed": 2048},
                        {"status": 0, "name": "\\Device\\Null"},
                    ]
                )
                self.assertTrue(ok)
                self.assertEqual(
                    [(0x1234, 1, 1024), (0x1234, 1, 2048)],
                    calls["nt_query_object"],
                )

        # Boundary: needed == 65536 is allowed; needed == 65537 or <= 1024 is rejected.
        ok, calls = run_case(
            query_steps=[
                {"status": 0xC0000004, "needed": 65536},
                {"status": 0, "name": "\\Device\\Null"},
            ]
        )
        self.assertTrue(ok)
        self.assertEqual([(0x1234, 1, 1024), (0x1234, 1, 65536)], calls["nt_query_object"])

        for bad_needed in (0, 1024, 65537):
            with self.subTest(bad_needed=bad_needed):
                ok, calls = run_case(query_steps=[{"status": 0xC0000004, "needed": bad_needed}])
                self.assertFalse(ok)
                self.assertEqual(1, len(calls["nt_query_object"]))

        # Two consecutive buffer-too-small statuses fail closed after the retry budget.
        ok, calls = run_case(
            query_steps=[
                {"status": 0xC0000004, "needed": 2048},
                {"status": 0xC0000004, "needed": 4096},
            ]
        )
        self.assertFalse(ok)
        self.assertEqual(2, len(calls["nt_query_object"]))

        for rejected_name in ("\\Device\\ConDrv\\Output", "\\Device\\Serial0", "\\Device\\Null2"):
            with self.subTest(rejected_name=rejected_name):
                ok, _calls = run_case(query_steps=[{"status": 0, "name": rejected_name}])
                self.assertFalse(ok)

        for bad_handle in (0, -1, ctypes.c_void_p(-1).value):
            with self.subTest(bad_handle=bad_handle):
                ok, calls = run_case(os_handle=bad_handle)
                self.assertFalse(ok)
                self.assertEqual([], calls["get_file_type"])
                self.assertEqual([], calls["nt_query_object"])

        for bad_type in (0x0000, 0x0001, 0x0003):
            with self.subTest(bad_type=bad_type):
                ok, calls = run_case(file_type=bad_type)
                self.assertFalse(ok)
                self.assertEqual([0x1234], calls["get_file_type"])
                self.assertEqual([], calls["nt_query_object"])

        # STATUS_INVALID_HANDLE is terminal even if the buffer could grow.
        for needed in (0, 2048):
            with self.subTest(invalid_handle_needed=needed):
                ok, calls = run_case(query_steps=[{"status": 0xC0000008, "needed": needed}])
                self.assertFalse(ok)
                self.assertEqual([(0x1234, 1, 1024)], calls["nt_query_object"])

        # Exact upper buffer boundary (Buffer + Length == buf_start + size) is accepted.
        def exact_end(addr, size, _hdr):
            encoded = "\\Device\\Null".encode("utf-16-le")
            pos = addr + size - len(encoded)
            ctypes.memmove(pos, encoded, len(encoded))
            return len(encoded), pos

        ok, _calls = run_case(query_steps=[{"status": 0, "raw_info": exact_end}])
        self.assertTrue(ok)

        # Negative wrap-around pointer (before buf_start) must be rejected even
        # when valid UTF-16LE "\\Device\\Null" sits at the wrapped slice offset.
        def before_buffer_wrap(addr, size, hdr):
            encoded = "\\Device\\Null".encode("utf-16-le")
            ctypes.memmove(addr + hdr, encoded, len(encoded))
            return len(encoded), addr - (size - hdr)

        # Past-end slice must be rejected even if the truncated tail holds "\\Device\\Null".
        def past_buffer_end_truncation(addr, size, _hdr):
            encoded = "\\Device\\Null".encode("utf-16-le")
            pos = addr + size - len(encoded)
            ctypes.memmove(pos, encoded, len(encoded))
            return len(encoded) + 2, pos

        malformed_cases = {
            "null_buffer": lambda _addr, _size, _hdr: (24, 0),
            "zero_length": lambda addr, _size, hdr: (0, addr + hdr),
            "odd_length": lambda addr, _size, hdr: (3, addr + hdr),
            "before_buffer": before_buffer_wrap,
            "past_buffer_end": past_buffer_end_truncation,
        }
        for label, builder in malformed_cases.items():
            with self.subTest(malformed=label):
                ok, _calls = run_case(query_steps=[{"status": 0, "raw_info": builder}])
                self.assertFalse(ok)

    def test_llama_null_cleanup_closes_replaced_handles_and_unloaded_module(self):
        inventory_module = sys.modules[__name__]
        for label in ("replaced", "removed"):
            with self.subTest(case=label):
                fake_utils, outnull, errnull = self._make_fake_llama_utils()
                replacement = open(os.devnull, "w")
                self.addCleanup(replacement.close)
                tracked = []
                with patch.dict(sys.modules, {"llama_cpp._utils": fake_utils}), \
                        patch.object(inventory_module, "_tracked_llama_null_handles", tracked), \
                        patch.object(inventory_module, "_llama_null_cleanup_registered", False), \
                        patch.object(inventory_module.atexit, "register"):
                    _register_llama_null_cleanup()
                    if label == "replaced":
                        fake_utils.outnull_file = replacement
                    else:
                        sys.modules.pop("llama_cpp._utils", None)
                    _close_llama_null_handles()
                self.assertTrue(outnull.closed)
                self.assertTrue(errnull.closed)
                self.assertEqual(label == "replaced", replacement.closed)
                self.assertEqual([], tracked)


if __name__ == "__main__":
    unittest.main()
