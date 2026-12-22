"""The verified AA2 dispatch contract, not a guess about remote model internals."""
_BACKENDS = {
    'local': {
        'voice_categories': ('custom', 'clone', 'lora', 'design', 'ensemble'),
        'controls': {'server': False, 'external_timeout': False, 'device': True, 'local_options': True},
        'description': 'Local synthesis supports custom, cloned, LoRA, designed and ensemble voices. Ensemble members must each be valid.',
        'description_key': 'setup.tts.cap.local.description',
        'language_note': 'The language setting is passed to the local Qwen3-TTS model.',
        'language_note_key': 'setup.tts.cap.local.note',
    },
    'external': {
        'voice_categories': ('custom', 'clone', 'ensemble'),
        'controls': {'server': True, 'external_timeout': True, 'device': False, 'local_options': False},
        'description': 'External synthesis supports custom and cloned voices, plus ensembles of supported members. LoRA and designed voices require local mode.',
        'description_key': 'setup.tts.cap.external.description',
        'language_note': 'The language setting is sent to the server; its supported languages are not verified here.',
        'language_note_key': 'setup.tts.cap.external.note',
    },
    'mlx': {
        'voice_categories': ('custom', 'clone', 'design', 'lora'),
        'controls': {'server': False, 'external_timeout': False, 'device': False, 'local_options': False},
        'description': 'Apple MLX (experimental, Apple Silicon only) supports custom, cloned, designed and LoRA voices in a separate MLX environment. Ensemble voices require local mode.',
        'description_key': 'setup.tts.cap.mlx.description',
        'language_note': 'The language setting is passed to the MLX Qwen3-TTS model.',
        'language_note_key': 'setup.tts.cap.mlx.note',
    },
}
_VOICE_TYPES = {'custom': 'custom', 'clone': 'clone', 'lora': 'lora',
                'builtin_lora': 'lora', 'design': 'design', 'ensemble': 'ensemble'}


def get_tts_backend_capabilities(mode):
    if mode not in _BACKENDS:
        raise ValueError(f'Unknown TTS mode: {mode}')
    source = _BACKENDS[mode]
    return {
        'voice_categories': list(source['voice_categories']),
        'voice_types': {kind: category in source['voice_categories'] for kind, category in _VOICE_TYPES.items()},
        'controls': dict(source['controls']),
        'description': source['description'],
        'description_key': source['description_key'],
        'language_note': source['language_note'],
        'language_note_key': source['language_note_key'],
        'output_mode': 'buffered',
        'speed_control': False,
    }


def get_tts_capability_modes():
    return {mode: get_tts_backend_capabilities(mode) for mode in _BACKENDS}


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
