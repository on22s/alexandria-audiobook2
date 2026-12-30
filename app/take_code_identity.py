"""Identity of the app code that can change a saved take's audio (#3251).

A saved take may be restored only while the code that rendered it is unchanged.
This module finds that code instead of listing it by hand:

1. Start at the methods that render Editor chunks (_ENTRY_POINTS).
2. Follow every name, attribute and import to its definition in the app. When a
   name can mean several definitions, all of them count.
3. Stop only at _BOUNDARIES. Each group there says why it cannot change audio.
4. Hash what was found, without comments, docstrings, log lines and positions.
5. Hash every import line of the files that hold it, used or not. Importing a
   module runs its code, which can change a value or a library for the render.

New code therefore counts as soon as the render path uses it, and an edit
anywhere else keeps older takes restorable. Values are not hashed here: the take
receipt binds the text, voice, settings, seed, model, libraries and device.

tests/test_take_code_identity.py covers what this reading cannot see: names
computed at run time, what other code writes or loads, and what a render executes.
"""
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import importlib
from pathlib import Path
import sys

from loaded_module_code import get_loaded_module_source
from synthesis_recovery_identity import RecoveryIdentityUnavailable, get_recovery_digest

_ENTRY_POINTS = (
    'project.ProjectManager.generate_chunk_audio',
    'project.ProjectManager.generate_chunks_parallel',
    'project.ProjectManager.generate_chunks_batch',
)
# Why each group cannot change the audio of a take that has a restore receipt.
_BOUNDARIES = {
    'Records which code, model and files served the take, or refuses.': (
        '_local_flat_module.ensure_flat_module_alias',
        'loaded_module_code.save_loaded_module_code',
        'synthesis_recovery_identity.RecoveryModelNamespaceGuard',
        'synthesis_recovery_native.capture_native_recovery_load',
        'synthesis_recovery_native.complete_native_recovery_load',
        'synthesis_recovery_native.ensure_native_recovery_model_capture',
        'synthesis_recovery_serving.capture_native_serving_identity',
        'synthesis_recovery_serving.ensure_native_engine',
        'synthesis_recovery_serving.ensure_native_recovery_serving',
        'synthesis_recovery_serving.ensure_native_recovery_serving_current',
        'synthesis_recovery_serving.get_native_lora_merge_sha256',
    ),
    'Renders with another engine. Only takes from the local engine get a receipt.': (
        'external_tts_client.get_external_tts_settings',
        'external_tts_client.get_external_tts_urls',
        'mlx_tts_backend.get_mlx_settings',
        'tts.TTSEngine._external_batch',
        'tts.TTSEngine._external_generate_clone',
        'tts.TTSEngine._external_generate_custom',
        'tts.TTSEngine._external_single',
        'tts.TTSEngine._mlx_batch',
        'tts.TTSEngine._mlx_generate_clone',
        'tts.TTSEngine._mlx_generate_custom',
        'tts.TTSEngine._mlx_generate_lora',
        'tts.TTSEngine._mlx_render',
    ),
    'Supplies a value or a file whose digest the receipt binds.': (
        'adapter_artifacts.validate_adapter_artifacts',
        'adapter_checkpoint_transaction.ensure_adapter_checkpoint',
        'adapter_publication.get_adapter_checkpoint_generation_journal',
        'adapter_publication.get_adapter_publication_owner',
        'adapter_publication.get_adapter_publication_recovery_command',
        'config_settings.load_app_config',
        'hf_utils.download_builtin_adapter',
        'lora_evidence.GENERATION_FILES',
        'lora_evidence.SERVING_IDENTITY_POLICY_VERSION',
        'lora_evidence.get_adapter_generation_sha256',
        'lora_evidence.get_file_sha256',
        'lora_evidence.get_tts_model_settings',
        'project.get_chunk_generation_inputs',
        'speaker_identity.get_main_speaker_identity_key',
        'speaker_identity.get_normalized_speaker_label',
        'speaker_identity.get_speaker_identity_key',
        'tts.get_shared_voice_name',
    ),
    'Reads, locks or saves the book around the render. It never opens the samples.': (
        'audio_generation_owner.ensure_audio_generation_book',
        'audio_generation_owner.ensure_audio_generation_publication',
        'book_state_transaction.get_book_operation_token',
        'chunk_status_journal.get_chunk_state_file_version',
        'chunk_status_journal.get_chunk_status_journal_path',
        'direct_path_admission.get_direct_directory_root',
        'direct_path_admission.is_plain_path',
        'literal_policy.ensure_literal_chunk',
        'project.ProjectManager._ensure_automatic_predecessor',
        'project.ProjectManager._ensure_chunk_generation_publication',
        'project.ProjectManager._get_status_journal_locked',
        'project.ProjectManager._read_chunks',
        'project.ProjectManager._record_batch_failures',
        'project.ProjectManager._reset_captured_generations',
        'project.ProjectManager._restore_cancelled_generation',
        'project.ProjectManager._save_chunks_locked',
        'project.ProjectManager._update_chunk_fields_by_uid',
        'project.ProjectManager._update_generation_fields',
        'project.ProjectManager.ensure_literal_render_inputs',
        'project.ProjectManager.load_chunks',
        'take_retention.admit_take_history_edit',
        'take_retention.get_take_history_policy',
        'utils.file_lock',
        'utils.get_app_storage_path',
        'utils.get_runtime_data_dir',
    ),
    'Checks or describes finished audio. The receipt binds the bytes that pass.': (
        'audio_mastering.get_audio_sha256',
        'project.ProjectManager._capture_speech_verification_admission',
        'project.ProjectManager._capture_synthesis_recovery_parent',
        'project.ProjectManager._capture_take_publication_admission',
        'project.ProjectManager._create_speech_retry_budget',
        'project.ProjectManager._finish_speech_retry_failure',
        'project.ProjectManager._get_speech_retry_mismatch_reason',
        'project.ProjectManager._get_speech_staged_version',
        'project.ProjectManager._verify_generated_chunk_speech',
        'speech_verification_receipt.SpeechContentMismatchError',
        'speech_verification_receipt.get_speech_verification_error_fields',
        'speech_verification_settings.get_enabled_speech_verification_settings',
        'synthesis_input._get_artifact',
        'synthesis_recovery.retire_committed_synthesis_recovery',
        'take_publication.get_take_publication_book_token',
        'take_publication.get_take_publication_receipt',
    ),
    'Runs only for a whole-book export, never for a chunk.': (
        'audio_export.ensure_export_quality_output',
        'audio_mastering.export_mastered_pcm',
    ),
    'Owns child processes, scratch folders and file moves. It never edits samples.': (
        'core.ensure_failed_subprocess_stopped',
        'export_file_io.replace_export_output',
        'export_staging.create_export_staging',
        'media_process.get_media_process_environment',
        'project.ProjectManager._remove_batch_temp_file',
        'project.ProjectManager._remove_temp_file',
        'subprocess_ownership.keep_export_cancellation_primary',
        'subprocess_ownership.start_owned_subprocess',
        'synthesis_workspace.SynthesisWorkspaceRegistry',
        'synthesis_workspace.ensure_synthesis_parent_output',
        'synthesis_workspace.ensure_synthesis_workspace',
    ),
    'Writes logs, failure records and timings.': (
        'diagnostics.redact_text',
        'review_startup.record_failure',
        'tts_diagnostics.record_tts_audio',
        'tts_diagnostics.record_tts_cache',
        'tts_diagnostics.record_tts_failure',
        'tts_diagnostics.record_tts_reference_cache',
    ),
}
# Boundaries that only pass on code from another module. The walk stops at the name that the render
# imports: reading on would count all of `speaker_identity`, which has no proven source.
_MOVED_BOUNDARIES = {
    'speaker_identity.get_main_speaker_identity_key': 'luke_identity_keys.get_main_speaker_identity_key',
    'speaker_identity.get_normalized_speaker_label': 'luke_identity_keys.get_normalized_speaker_label',
    'speaker_identity.get_speaker_identity_key': 'luke_identity_keys.get_speaker_identity_key',
}
# A statement is a log line only if it calls nothing but these for its text.
_LOG_VALUE_CALLS = frozenset((
    'abs', 'float', 'int', 'isinstance', 'len', 'repr', 'round', 'str', 'type',
    'os.path.basename', 'os.path.getsize', 'time.monotonic', 'time.time',
))
_LOG_TEXT_HELPERS = frozenset((
    'render_failure_reason.get_render_failure_reason', 'review_startup.get_exception_evidence',
    'review_startup.get_safe_error', 'review_startup.get_safe_file_name',
))
_LOG_LEVELS = frozenset(('critical', 'debug', 'error', 'exception', 'info', 'warning'))
_APP_ROOT = Path(__file__).resolve().parent
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _get_imports(tree):
    """Yield (bound name, module, attribute or None) for every import below `tree`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.partition('.')[0]
                yield bound, alias.name if alias.asname else bound, None
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1 or not node.module or node.names[0].name == '*':
                raise RecoveryIdentityUnavailable('unsupported_app_import')
            for alias in node.names:
                yield alias.asname or alias.name, node.module, alias.name


def _get_bound_names(node):
    """Names that a plain definition or assignment binds, or None for other statements."""
    if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return []
    if any(isinstance(part, ast.NamedExpr) for part in ast.walk(node)):
        return None  # `:=` binds one more name.
    targets = (node.targets if isinstance(node, ast.Assign)
               else [node.target] if isinstance(node, ast.AnnAssign) else [node])
    names = [item for target in targets
             for item in (target.elts if isinstance(target, (ast.List, ast.Tuple)) else [target])]
    return [item.id for item in names] if all(isinstance(item, ast.Name) for item in names) else None


# A log line with one of these can use up an iterator, bind a name or wait.
_LOG_SIDE_EFFECTS = (ast.Await, ast.DictComp, ast.GeneratorExp, ast.In, ast.ListComp, ast.NamedExpr, ast.NotIn,
                     ast.SetComp, ast.Starred, ast.Yield, ast.YieldFrom)


class _LogRemover(ast.NodeTransformer):
    """Drop docstrings and the statements that only write a log line."""

    def __init__(self, tree):
        rebound = Counter()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                rebound[node.id] += 1
            elif isinstance(node, ast.arg):
                rebound[node.arg] += 1
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.ExceptHandler)):
                rebound[node.name] += 1
        imports = defaultdict(set)
        for name, module, attribute in _get_imports(tree):
            imports[name].add(module if attribute is None else module + '.' + attribute)

        def is_usual(name):
            return not rebound[name] and imports.get(name, {name}) == {name}

        self.has_logging = 'logging' in imports and is_usual('logging')
        self.writers = {'print'} if is_usual('print') else set()
        if self.has_logging:
            loggers = {'logging'} | {
                name for node in tree.body if isinstance(node, ast.Assign) and self._is_new_logger(node.value)
                for name in _get_bound_names(node) or () if rebound[name] == 1}
            self.writers |= {name + '.' + level for name in loggers for level in _LOG_LEVELS}
        self.calls = {name for name in _LOG_VALUE_CALLS if is_usual(name.partition('.')[0])} | {
            name for name, targets in imports.items() if targets <= _LOG_TEXT_HELPERS and not rebound[name]}

    @staticmethod
    def _is_new_logger(node):
        return isinstance(node, ast.Call) and ast.unparse(node.func) == 'logging.getLogger'

    def _is_log_line(self, node):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            return False
        writer, keywords = node.value.func, node.value.keywords
        if ast.unparse(writer) not in self.writers and not (
                self.has_logging and isinstance(writer, ast.Attribute) and writer.attr in _LOG_LEVELS
                and self._is_new_logger(writer.value)):
            return False
        if any(item.arg is None or item.arg == 'file' and ast.unparse(item.value) not in ('sys.stderr', 'sys.stdout')
               for item in keywords):
            return False
        parts = [part for value in (*node.value.args, *keywords) for part in ast.walk(value)]
        return not any(isinstance(part, _LOG_SIDE_EFFECTS)
                       or isinstance(part, ast.Call) and ast.unparse(part.func) not in self.calls for part in parts)

    def generic_visit(self, node):
        super().generic_visit(node)
        if (isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.Module))
                and ast.get_docstring(node, clean=False) is not None):
            del node.body[0]
        for field in ('body', 'orelse', 'finalbody'):
            statements = getattr(node, field, None)
            if isinstance(statements, list):
                statements[:] = [item for item in statements if not self._is_log_line(item)]
                if field == 'body' and not statements:
                    statements.append(ast.Pass())
        return node


class _AppModule:
    """What each module-level name of an app file means, and the code that its import runs."""

    def __init__(self, source):
        tree = ast.parse(source)
        self.definitions = defaultdict(list)
        self.methods = defaultdict(lambda: defaultdict(list))
        self.imports = defaultdict(set)
        self.import_time = []
        self.import_time_names = set()
        self.import_lines = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        imports = list(_get_imports(tree))
        # Nothing here uses these modules, so they are imported for the code that they run.
        self.unused_modules = sorted({module for _, module, _ in imports}
                                     - {module for name, module, _ in imports if name in names})
        for node in _LogRemover(tree).visit(tree).body:
            names = _get_bound_names(node)
            if names is None:
                self.import_time.append(node)
                self.import_time_names.update(name for part in ast.walk(node) for name in (
                    getattr(part, 'id', None), getattr(part, 'name', None)) if name)
            for name in names or ():
                self.definitions[name].append(node)
            if isinstance(node, ast.ClassDef):
                # A class is its own statements. Its methods count when something uses them.
                for item in node.body:
                    if isinstance(item, _FUNCTIONS):
                        self.methods[node.name][item.name].append(item)
                node.body = [item for item in node.body if not isinstance(item, _FUNCTIONS)]
            elif not isinstance(node, _FUNCTIONS):
                for name, module, attribute in _get_imports(node):
                    self.imports[name].add((module, attribute))


class _DefinitionReader(ast.NodeVisitor):
    """Follow each name in one definition. A visit returns the app modules an expression can be."""

    def __init__(self, walk, module, node):
        self.walk = walk
        self.module = module
        self.imports = defaultdict(set)
        for name, target, attribute in _get_imports(node):
            self.imports[name].add((target, attribute))

    def visit_Import(self, node):
        for _, module, attribute in _get_imports(node):
            self.walk.follow_import(module, attribute)

    visit_ImportFrom = visit_Import

    def visit_Name(self, node):
        return self.walk.follow(self.module, node.id, optional=True).union(
            *(self.walk.follow_import(*target) for target in self.imports.get(node.id, ())))

    def visit_Attribute(self, node):
        self.walk.follow_attribute(node.attr)
        return set().union(*(self.walk.follow(owner, node.attr) for owner in self.visit(node.value) or ()))

    def visit_Constant(self, node):
        # getattr(), dispatch tables and globals() look definitions up by name.
        if isinstance(node.value, str) and node.value.isidentifier():
            self.walk.follow_attribute(node.value)
            self.walk.follow(self.module, node.value, optional=True)


class _CodeWalk:
    """Every definition that the entry points can reach without passing a boundary."""

    def __init__(self, get_source, boundaries):
        self.get_source = get_source
        self.boundaries = boundaries
        self.used_boundaries = set()
        self.modules = {}
        self.found = {}                  # definition -> its statements
        self.queue = []
        self.followed = {}               # module.name -> app modules it can be, or None if undefined
        self.attributes = set()
        self.owners = defaultdict(set)   # method name -> the classes that define it

    def read(self, entry_points):
        for entry in entry_points:
            module, owner, method = entry.split('.')
            if not self.get_module(module) or not self.modules[module].methods[owner][method]:
                raise RecoveryIdentityUnavailable('missing_take_entry_point')
            self._add_method(module, owner, method)
        while self.queue:
            key = self.queue.pop()
            for node in self.found[key]:
                _DefinitionReader(self, key.partition('.')[0], node).visit(node)
        return self

    def get_module(self, name):
        if name not in self.modules:
            source = self.get_source(name)
            self.modules[name] = None if source is None else _AppModule(source)
            if source is not None:
                self._add(name + '.<import>', self.modules[name].import_time)
                for module in self.modules[name].unused_modules:
                    self.get_module(module)
                for owner, methods in self.modules[name].methods.items():
                    if name + '.' + owner in self.boundaries:
                        self.used_boundaries.add(name + '.' + owner)
                        continue
                    for method in methods:
                        self.owners[method].add((name, owner))
                        if method in self.attributes:
                            self._add_method(name, owner, method)
        return self.modules[name]

    def _add(self, key, nodes):
        if key in self.boundaries:
            self.used_boundaries.add(key)
        elif key not in self.found:
            self.found[key] = nodes
            self.queue.append(key)

    def _add_method(self, module, owner, method):
        self._add('.'.join((module, owner, method)), self.modules[module].methods[owner][method])
        self.follow(module, owner)

    def follow_attribute(self, name):
        """Count every method that `value.name` can be."""
        if name not in self.attributes:
            self.attributes.add(name)
            for owner in tuple(self.owners[name]):
                self._add_method(*owner, name)

    def follow_import(self, module, attribute):
        if attribute is not None:
            return self.follow(module, attribute)
        return set() if self.get_module(module) is None else {module}

    def follow(self, module, name, optional=False):
        """Count what `module.name` means. Return the app modules that it can be."""
        key = module + '.' + name
        if key not in self.followed:
            self.followed[key] = set()
            self.followed[key] = self._follow_new(key, module, name)
        if self.followed[key] is None and not optional:
            raise RecoveryIdentityUnavailable('unresolved_app_name')
        return self.followed[key] or set()

    def _follow_new(self, key, module, name):
        if key in self.boundaries:
            self.used_boundaries.add(key)
            return set()
        source = self.get_module(module)
        if source is None:
            return set()
        known = name in source.import_time_names or name.startswith('__')
        if name in source.definitions:
            known = True
            self._add(key, source.definitions[name])
            for node in source.definitions[name]:
                # Python calls dunder methods itself. A base class can call any method.
                for method in tuple(source.methods[name]) if isinstance(node, ast.ClassDef) else ():
                    if node.bases or node.keywords or method.startswith('__') and method.endswith('__'):
                        self._add_method(module, name, method)
        if name not in source.imports:
            return set() if known else None
        return set().union(*(self.follow_import(*target) for target in source.imports[name]))

    def get_definitions(self):
        """Map every definition found, and the import lines of every file that holds one, to a digest."""
        nodes = {**self.found, **{name + '.<import lines>': module.import_lines
                                  for name, module in self.modules.items() if module is not None}}
        return {key: hashlib.sha256('\n'.join(map(ast.dump, found)).encode('utf-8', 'surrogatepass')).hexdigest()
                for key, found in nodes.items()}


def _get_loaded_app_source(name):
    """Return the source that an app module is running, or None for a library."""
    folders = (_APP_ROOT, _APP_ROOT.parent)
    if not any((folder / (name + '.py')).is_file() for folder in folders):
        if any((folder / name.partition('.')[0]).is_dir() for folder in folders):
            raise RecoveryIdentityUnavailable('unsupported_app_import')
        return None
    importlib.import_module(name)
    source = get_loaded_module_source(name)
    if source is None:
        raise RecoveryIdentityUnavailable('unproven_loaded_app_code')
    return source


def _read_take_code(get_source):
    boundaries = frozenset(name for names in _BOUNDARIES.values() for name in names)
    return _CodeWalk(get_source, boundaries).read(_ENTRY_POINTS)


@lru_cache(maxsize=1)
def _get_loaded_take_code():
    try:
        return get_recovery_digest({
            'definitions': _read_take_code(_get_loaded_app_source).get_definitions(),
            'optimize': sys.flags.optimize,  # python -O drops every assert
        }), None
    except (ImportError, RecoveryIdentityUnavailable) as error:
        # Loaded code does not change, so neither does the answer.
        return None, str(error)


def get_take_code_sha256():
    """Return the digest of the loaded code that can change a take's audio, or refuse."""
    digest, reason = _get_loaded_take_code()
    if digest is None:
        raise RecoveryIdentityUnavailable(reason)
    return digest
