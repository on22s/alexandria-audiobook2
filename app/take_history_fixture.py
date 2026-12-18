"""Shared CPU fixture helpers for take-publication tests and E2E scripts.

Lives outside ``tests/`` so ``tools/e2e/`` and ``TakePublicationTests`` share
one implementation without importing the ``tests`` package from E2E wrappers.
"""
from contextlib import contextmanager
from dataclasses import asdict
import threading

import numpy as np
import soundfile as sf
import tts
from audio_generation_owner import AudioGenerationOwner, ensure_audio_generation_owner
from speech_text import get_speech_normalization
from synthesis_input import (
    capture_speech_input,
    ensure_speech_input_capture,
    get_captured_speech_input,
)
from synthesis_recovery import RecoverySession
from synthesis_recovery_identity import get_recovery_digest
from synthesis_recovery_serving import NativeRecoveryServingIdentity
from synthesis_render import render_synthesis_windows
from synthesis_settings import get_synthesis_window_settings


@contextmanager
def use_fixture_owner():
    mutex = threading.Lock()

    @contextmanager
    def admit(**kwargs):
        if not mutex.acquire(timeout=.25):
            raise TimeoutError('fixture owner mutex reentry')
        try:
            yield
        finally:
            mutex.release()

    with ensure_audio_generation_owner(AudioGenerationOwner('a' * 32, admit)):
        yield


def build_fixture_engine(category='custom'):
    engine = tts.TTSEngine.__new__(tts.TTSEngine)
    engine._mode, engine._device, engine._language = 'local', 'cpu', 'English'
    engine._compile_codec_enabled, engine._max_new_tokens = False, 256
    engine._synthesis_windows = get_synthesis_window_settings({
        'enabled': True,
        'budgets': {'local.' + category: {'max_chars': 12}},
    })
    engine._synthesis_recovery = {'enabled': True, 'max_audio_mb': 16}
    engine._speech_verification = None
    return engine


def capture_fixture_admission(manager, engine, chunk, voices=None):
    parent = manager._capture_synthesis_recovery_parent(engine, 0, chunk)
    voices = voices or {'NARRATOR': {'type': 'custom', 'voice': 'Ryan', 'seed': 42}}
    admitted = manager._capture_take_publication_admission(
        engine, parent, 0, chunk, voices, 'NARRATOR')
    if admitted is None:
        raise RuntimeError('fixture did not capture take-publication admission')
    return parent, admitted


def render_fixture_audio(root, engine, parent, chunk, seconds=None, category='custom'):
    preparation = get_speech_normalization(chunk['text'])
    plan = engine._get_synthesis_window_plan(preparation['text'], category)
    if len(plan.windows) < 2:
        raise RuntimeError('fixture requires at least two synthesis windows')
    descriptor = dict(
        version=1,
        parent=parent.get_semantic_identity(),
        plan=asdict(plan),
        policy=engine._synthesis_windows,
        serving_sha256='b' * 64,
        input_proof_version=1,
    )
    session = RecoverySession(
        'eligible',
        engine=engine,
        parent=parent,
        identity=NativeRecoveryServingIdentity('b' * 64, 'c' * 64, 'd' * 64),
        key=get_recovery_digest(descriptor),
        input_plan=plan,
    )
    pcm = root / 'observed.wav'
    frames = 2400 if seconds is None else 24000 * seconds // len(plan.windows)

    def provider(text, path):
        sf.write(path, np.sin(np.arange(frames) * .1) * .2, 24000)
        capture_speech_input(path, text, 'English', 'declared_cpu_fixture')
        return True

    with ensure_speech_input_capture():
        receipt = render_synthesis_windows(
            plan, provider, pcm, engine._synthesis_windows, recovery=session)
        observed = get_captured_speech_input(pcm)
    return pcm, preparation, receipt, observed
