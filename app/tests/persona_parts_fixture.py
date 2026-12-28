"""A synthetic book for the separate advanced persona parts (#4307), run through the real CLI with a fake LLM and TTS."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch
import uuid
import wave

import elinalise_advanced_personas
import elinalise_persona_llm
import generate_personas
from elinalise_persona_parts import PersonaSteps
from tests.refactor_patch_helpers import patch_family


def get_book_script():
    """ARTHUR settles in two ages. BETH and CARL have no states."""
    rows = []
    for age in ('teen', 'adult'):
        rows.append({'speaker': 'NARRATOR', 'text': f'The {age} part of the story begins here.'})
        for number in range(10):
            rows.append({'speaker': 'ARTHUR', 'text': f'{age} Arthur says line number {number}.',
                         'speaker_gender': 'male', 'speaker_age_group': age})
            rows.append({'speaker': 'BETH', 'text': f'Beth answers in the {age} part, line {number}.'})
    rows.append({'speaker': 'CARL', 'text': 'Carl speaks only once in this book.'})
    return rows


class PersonaBook:
    """One book folder, and the calls that its persona runs made."""

    def __init__(self, root, voices=None, script=None):
        self.root = Path(root)
        self.script = get_book_script() if script is None else script
        self.write_script(self.script)
        self.voices_path = self.root / 'voice_config.json'
        self.voices_path.write_text(json.dumps(voices or {}), encoding='utf-8')
        (self.root / 'state.json').write_text(json.dumps({'active_book_id': 'fixture book'}), encoding='utf-8')
        self.discovery_calls, self.compile_calls, self.voice_calls, self.setup_calls = [], [], [], []

    def write_script(self, script):
        self.script = script
        (self.root / 'annotated_script.json').write_text(json.dumps(script), encoding='utf-8')

    def get_voices(self):
        return json.loads(self.voices_path.read_text(encoding='utf-8'))

    def get_steps_path(self):
        return Path(PersonaSteps(str(self.root), 'fixture book', '').path)

    def get_saved_steps(self):
        return json.loads(self.get_steps_path().read_text(encoding='utf-8'))['characters']

    def get_descriptions(self):
        return {(speaker, key): record.get('description', '') for speaker, records in self.get_saved_steps().items()
                for key, record in records.items()}

    def _discover(self, client, model, system, prompt, params, label='', **_options):
        self.discovery_calls.append((label, system, prompt))
        found = {}
        for index, name, text in re.findall(r'\[(\d+)\] ([A-Z]+): ([^\n]+)', prompt):
            if name != 'NARRATOR':
                found.setdefault(name, []).append((int(index), text))
        return {name: {'evidence': [{'entry_index': index, 'quote': text} for index, text in rows],
                       'sample_lines': [text for _, text in rows], 'personality': [f'{name.lower()} is patient'],
                       'voice_clues': [f'{name.lower()} speaks softly']}
                for name, rows in found.items()}

    def _compile(self, client, model, system, build_prompt, parts, params, label, **_options):
        self.compile_calls.append((label, system, build_prompt(parts)))
        line = next(json.loads(text) for field, text in parts if field == 'sample_lines')
        return {'description': f'A soft voice for "{line}"', 'ref_text': line}

    def _design(self, description, sample_text):
        self.voice_calls.append((description, sample_text))
        path = self.root / 'designed_voices/previews' / f'preview_{uuid.uuid4().hex}.wav'
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
            stream.writeframes(b'\0\0' * 160)
        return str(path), None

    def run(self, stage=None, *options, discover=None, compile_text=None, design=None):
        """-> (exit code, log) of one run. The keyword arguments replace a part of the fake LLM or TTS."""
        def record_setup(name, value):
            def call(*_args, **_options):
                self.setup_calls.append(name)
                return value
            return call
        engine = SimpleNamespace(generate_voice_design=design or self._design)
        arguments = ['generate_personas.py', '--advanced', '--batch-size', '15', *options]
        if stage is not None:
            arguments += ['--stage', stage]
        log, code = io.StringIO(), 0
        llm_modules = (elinalise_persona_llm, elinalise_advanced_personas)
        with ExitStack() as stack:
            for name, value in (('get_runtime_data_dir', str(self.root)), ('load_app_config', {}),
                                ('get_active_llm_config', {'model_name': 'fixture'}),
                                ('ensure_ideal_settings', (False, {'context_length': 4096}, 'LLM is ready')),
                                ('make_run_client', object()), ('TTSEngine', engine)):
                stack.enter_context(patch.object(generate_personas, name, side_effect=record_setup(name, value)))
            stack.enter_context(patch_family(llm_modules, 'call_llm_for_object', side_effect=discover or self._discover))
            stack.enter_context(patch_family(llm_modules, 'request_persona_with_evidence',
                                             side_effect=compile_text or self._compile))
            stack.enter_context(patch('sys.argv', arguments))
            stack.enter_context(redirect_stdout(log))
            try:
                generate_personas.main()
            except SystemExit as stop:
                code = stop.code
            except RuntimeError as error:
                code = 1
                print(error)
        return code, log.getvalue()

    def clear_calls(self):
        for calls in (self.discovery_calls, self.compile_calls, self.voice_calls, self.setup_calls):
            calls.clear()
