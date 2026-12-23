"""Runtime compatibility layer allowing qwen-tts 0.1.1 to run on Transformers 5.x.

On Transformers 4.x (Python 3.10), ensure_qwen_tts_compat() is a no-op.
On Transformers 5.x (Python >= 3.11), it bridges the removed/changed APIs that
qwen-tts 0.1.1 depends on, incorporating upstream PR #360/#400 fixes plus the
Transformers 5.25+ Mimi encoder refactor and nested AutoModel `_from_auto` fix.
"""
import functools
import os
import re
import sys
import threading

_COMPAT_LOCK = threading.Lock()
_APPLIED = False

_MIMI_ENCODER_KEY_MAPPING = {
    r"^encoder\.encoder\.layers\.": "encoder.encoder.encoder_seanet.layers.",
    r"^encoder\.encoder_transformer\.": "encoder.encoder.encoder_transformer.",
    r"^encoder\.downsample\.": "encoder.encoder.downsample.",
}


def get_transformers_major_version():
    """Return the major version integer of the installed transformers package, or 0."""
    try:
        import transformers
    except ImportError:
        return 0
    match = re.match(r"^(\d+)", str(getattr(transformers, "__version__", "")))
    return int(match.group(1)) if match else 0


def is_transformers_v5():
    """Return True when installed transformers is major version 5 or newer."""
    return get_transformers_major_version() >= 5


def _default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
    """Initialize unscaled RoPE removed from the Transformers 5.x ROPE_INIT_FUNCTIONS registry.

    Reads bare config.rope_theta first and falls back to config.rope_parameters
    (dict or object) so other default-RoPE models in the same process keep working.
    """
    del seq_len, layer_type
    import torch

    base = getattr(config, "rope_theta", None)
    if base is None:
        rope_parameters = getattr(config, "rope_parameters", None)
        if isinstance(rope_parameters, dict):
            base = rope_parameters.get("rope_theta")
        else:
            base = getattr(rope_parameters, "rope_theta", None)
    if base is None:
        raise ValueError("RoPE theta requires config.rope_theta or config.rope_parameters['rope_theta'].")
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, 1.0


def patch_transformers_rope_registry():
    """Register the `default` RoPE initializer expected by Qwen3-TTS configs."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope_parameters)


def restore_rope_buffers(model):
    """Rebuild non-persistent RoPE inv_freq buffers after low-memory model loading."""
    import torch

    with torch.no_grad():
        for module in model.modules():
            if not (hasattr(module, "rope_init_fn") and hasattr(module, "config") and hasattr(module, "inv_freq")):
                continue
            inv_freq, attention_scaling = module.rope_init_fn(module.config, module.inv_freq.device)
            module.register_buffer("inv_freq", inv_freq, persistent=False)
            module.original_inv_freq = module.inv_freq
            module.attention_scaling = attention_scaling


def restore_mimi_full_attention(model):
    """Preserve the full causal Mimi attention used by Transformers 4.57.3."""
    for module in model.modules():
        if not module.__class__.__module__.startswith("transformers.models.mimi"):
            continue
        config = getattr(module, "config", None)
        if config is None or not hasattr(config, "sliding_window"):
            continue
        full_window = config.max_position_embeddings
        config.sliding_window = full_window
        if hasattr(module, "sliding_window"):
            module.sliding_window = full_window


def adapt_causal_mask_fn(mask_fn):
    """Wrap a Transformers 5 mask builder to accept qwen-tts 0.1.1's 4.x keyword names."""
    @functools.wraps(mask_fn)
    def _adapted(*args, **kwargs):
        if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
            kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
        kwargs.pop("cache_position", None)
        if "past_key_values" in kwargs and "cache" not in kwargs:
            kwargs["cache"] = kwargs.pop("past_key_values")
        return mask_fn(*args, **kwargs)

    return _adapted


def _get_v4_cache_kwargs(kwargs):
    """Return `kwargs` with the cache under the name that qwen-tts 0.1.1 reads.

    Transformers 5.27 generate() passes `cache`. qwen-tts takes `past_key_values` and
    swallows an unknown `cache` in **kwargs, so each step would forget the ones before it.
    """
    if "cache" not in kwargs:
        return kwargs
    kwargs = dict(kwargs)
    cache = kwargs.pop("cache")
    if cache is not None:
        kwargs["past_key_values"] = cache
    return kwargs


def _wrap_talker_logits_processor(orig_get_logits_processor):
    """Count every generated frame in the repetition penalty again.

    Transformers 5 ignores as many leading `input_ids` as a row has padding. The talker
    starts from embeddings, so its `input_ids` hold generated frames only: a short line
    beside a long one would lose the penalty on its first frames.
    """
    @functools.wraps(orig_get_logits_processor)
    def _get_logits_processor(self, *args, **kwargs):
        from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
        processors = orig_get_logits_processor(self, *args, **kwargs)
        for processor in processors:
            if isinstance(processor, RepetitionPenaltyLogitsProcessor):
                processor.prompt_ignore_length = None
        return processors

    return _get_logits_processor


def ensure_every_weight_loaded(model, folder, key_mapping=None):
    """Raise when the model and its weight files do not name the same tensors.

    Transformers only logs a missing or unexpected weight and leaves the missing one random.
    """
    from pathlib import Path
    from safetensors import safe_open

    single = Path(folder) / "model.safetensors"
    files = [single] if single.is_file() else sorted(Path(folder).glob("model-*-of-*.safetensors"))
    if not files:
        return
    saved = set()
    for file in files:
        with safe_open(str(file), framework="pt") as weights:
            for name in weights.keys():
                for old, new in (key_mapping or {}).items():
                    name = re.sub(old, new, name)
                saved.add(name)
    wrong = sorted(saved ^ set(model.state_dict()))
    if wrong:
        raise RuntimeError(f"{len(wrong)} voice model weights do not match the installed "
                           f"transformers version, for example {wrong[0]}")


def _wrap_predictor_forward(orig_predictor_fwd):
    """Wrap the code predictor's forward, which generate() also calls with `cache`."""
    @functools.wraps(orig_predictor_fwd)
    def _predictor_forward(self, *args, **kwargs):
        return orig_predictor_fwd(self, *args, **_get_v4_cache_kwargs(kwargs))

    return _predictor_forward


def _wrap_talker_forward(orig_talker_fwd):
    """Wrap Qwen3TTSTalkerForConditionalGeneration.forward without closing over modules."""
    @functools.wraps(orig_talker_fwd)
    def _talker_forward(self, *args, **kwargs):
        kwargs = _get_v4_cache_kwargs(kwargs)
        if kwargs.get("cache_position") is None and len(args) < 10:
            import torch
            past_key_values = kwargs.get("past_key_values")
            if past_key_values is None and len(args) >= 4:
                past_key_values = args[3]
            inputs_embeds = kwargs.get("inputs_embeds")
            if inputs_embeds is None and len(args) >= 5:
                inputs_embeds = args[4]
            input_ids = kwargs.get("input_ids")
            if input_ids is None and len(args) >= 1:
                input_ids = args[0]
            ref = inputs_embeds if inputs_embeds is not None else input_ids
            if ref is not None:
                past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
                kwargs["cache_position"] = torch.arange(
                    past_seen, past_seen + ref.shape[1], device=ref.device
                )
        return orig_talker_fwd(self, *args, **kwargs)

    return _talker_forward


def _wrap_model_from_pretrained(orig_model_fp):
    @classmethod
    @functools.wraps(orig_model_fp)
    def _model_from_pretrained(cls, *args, **kwargs):
        model = orig_model_fp(cls, *args, **kwargs)
        # The speech tokenizer is not a submodule: its own wrapper checks it.
        ensure_every_weight_loaded(model, args[0] if args else kwargs["pretrained_model_name_or_path"])
        restore_rope_buffers(model)
        return model

    return _model_from_pretrained


def _wrap_tokenizer_from_pretrained(orig_tok_fp, mimi_refactored):
    @classmethod
    @functools.wraps(orig_tok_fp)
    def _tokenizer_from_pretrained(cls, *args, **kwargs):
        kwargs.pop("_from_auto", None)
        if mimi_refactored and "key_mapping" not in kwargs:
            kwargs["key_mapping"] = dict(_MIMI_ENCODER_KEY_MAPPING)
        inst = orig_tok_fp(cls, *args, **kwargs)
        ensure_every_weight_loaded(inst.model, args[0] if args else kwargs["pretrained_model_name_or_path"],
                                   kwargs.get("key_mapping"))
        restore_rope_buffers(inst.model)
        restore_mimi_full_attention(inst.model)
        return inst

    return _tokenizer_from_pretrained


def _v2_encoder_init_compat(self, config):
    from transformers.models.mimi.modeling_mimi import MimiModel
    MimiModel.__init__(self, config)
    self.config = config
    self.decoder = None
    self.post_init()


def ensure_qwen_tts_compat():
    """Apply Transformers 5.x compatibility shims for qwen-tts 0.1.1 (idempotent).

    Returns True if the Transformers 5.x shims are active, False on Transformers 4.x
    or when transformers is unavailable.
    """
    global _APPLIED
    if _APPLIED:
        return True
    # An imported module has a __spec__. One without it is a stand-in from a test. Look
    # for it first: transformers 5 cannot be imported next to a stand-in for torch.
    if any(name.partition(".")[0] == "qwen_tts" and module is not None and getattr(module, "__spec__", None) is None
           for name, module in list(sys.modules.items())):
        return False
    if not is_transformers_v5():
        return False

    with _COMPAT_LOCK:
        if _APPLIED:
            return True

        # Transformers 5 replaces layers of a model on a GPU with compiled code that it
        # downloads from the Hub, from a branch that can change, and fails offline.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")

        import transformers.utils as tf_utils
        import transformers.utils.generic as tf_generic

        patch_transformers_rope_registry()

        # qwen_tts 0.1.1 decorates Qwen3TTSTokenizerV2DecoderTransformerModel.forward with
        # @check_model_inputs() and @auto_docstring. In Transformers 5.x, check_model_inputs
        # takes `func` directly instead of returning a decorator factory, and auto_docstring
        # logs signature errors on the undocumented qwen-tts parameters.
        orig_check_model_inputs = tf_generic.check_model_inputs
        orig_auto_docstring = getattr(tf_utils, "auto_docstring", None)

        def _compat_check_model_inputs(func=None):
            if func is None:
                return lambda fn: fn
            return orig_check_model_inputs(func)

        def _compat_auto_docstring(obj=None, **kwargs):
            del kwargs
            if obj is None:
                return lambda fn: fn
            return obj

        tf_generic.check_model_inputs = _compat_check_model_inputs
        if orig_auto_docstring is not None:
            tf_utils.auto_docstring = _compat_auto_docstring
        try:
            import qwen_tts.core.models.configuration_qwen3_tts as qcfg
            import qwen_tts.core.models.modeling_qwen3_tts as qmod
            import qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 as qtok2
            import qwen_tts.inference.qwen3_tts_tokenizer as qtok_inf
        finally:
            tf_generic.check_model_inputs = orig_check_model_inputs
            if orig_auto_docstring is not None:
                tf_utils.auto_docstring = orig_auto_docstring

        # 1. Config token-id defaults expected by PreTrainedConfig / modeling in TF 5.x.
        for cfg_cls in (qcfg.Qwen3TTSTalkerConfig, qcfg.Qwen3TTSTalkerCodePredictorConfig):
            if not hasattr(cfg_cls, "pad_token_id"):
                cfg_cls.pad_token_id = None
            if not hasattr(cfg_cls, "bos_token_id"):
                cfg_cls.bos_token_id = None
            if not hasattr(cfg_cls, "eos_token_id"):
                cfg_cls.eos_token_id = None

        # 2. Scope causal-mask argument adaptation strictly to qwen_tts's own modules.
        for mod in (qmod, qtok2):
            mod.create_causal_mask = adapt_causal_mask_fn(mod.create_causal_mask)
            mod.create_sliding_window_causal_mask = adapt_causal_mask_fn(
                mod.create_sliding_window_causal_mask
            )

        # 3. Derive cache_position in Qwen3TTSTalkerForConditionalGeneration.forward when None.
        qmod.Qwen3TTSTalkerForConditionalGeneration.forward = _wrap_talker_forward(
            qmod.Qwen3TTSTalkerForConditionalGeneration.forward
        )
        qmod.Qwen3TTSTalkerForConditionalGeneration._get_logits_processor = _wrap_talker_logits_processor(
            qmod.Qwen3TTSTalkerForConditionalGeneration._get_logits_processor
        )
        qmod.Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.forward = _wrap_predictor_forward(
            qmod.Qwen3TTSTalkerCodePredictorModelForConditionalGeneration.forward
        )

        # 4. Transformers 5.25+ Mimi refactor: MimiModel.upsample and decoder_transformer
        #    became read-only properties, and encoder submodules moved under
        #    encoder.encoder_seanet / encoder.encoder_transformer / encoder.downsample.
        from transformers.models.mimi.modeling_mimi import MimiModel
        mimi_refactored = isinstance(getattr(MimiModel, "upsample", None), property)
        if mimi_refactored:
            qtok2.Qwen3TTSTokenizerV2Encoder.__init__ = _v2_encoder_init_compat

        # 5. Rebuild non-persistent RoPE inv_freq buffers after model loading.
        qmod.Qwen3TTSForConditionalGeneration.from_pretrained = _wrap_model_from_pretrained(
            qmod.Qwen3TTSForConditionalGeneration.from_pretrained.__func__
        )

        # 6. Strip `_from_auto` forwarded from parent AutoModel.from_pretrained, map legacy
        #    Mimi encoder keys, and restore RoPE buffers + full causal Mimi attention.
        qtok_inf.Qwen3TTSTokenizer.from_pretrained = _wrap_tokenizer_from_pretrained(
            qtok_inf.Qwen3TTSTokenizer.from_pretrained.__func__, mimi_refactored
        )

        _APPLIED = True
        return True


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
