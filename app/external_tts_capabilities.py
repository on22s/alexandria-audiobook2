import hashlib
import json
import math
import re
from json_metadata import get_metadata_json_bytes

ADAPTER_VERSION = "external-tts-capabilities-v1"
MAX_METADATA_BYTES = 128 * 1024
MAX_PROTOCOL_RESPONSE_BYTES = 16 * 1024
MAX_REPORT_BYTES = MAX_PROTOCOL_RESPONSE_BYTES - 256
MAX_ENDPOINT_COUNT = 64
MAX_PARAMETER_COUNT = 32
CUSTOM_PARAMETERS = ("text", "language", "speaker", "instruct", "model_size", "seed")
CLONE_PARAMETERS = ("ref_audio", "ref_text", "text", "language", "use_xvector_only", "model_size", "max_chunk_chars", "chunk_gap", "seed", "speaker", "instruct", "character_style")
DESIGN_PARAMETERS = ("description", "sample_text", "language", "seed", "instruct", "model_size")
OPERATION_PARAMETERS = {"custom": CUSTOM_PARAMETERS, "clone": CLONE_PARAMETERS, "design": DESIGN_PARAMETERS}
PARAMETER_ALIASES = {"audio": "ref_audio", "instruct_text": "instruct"}
NEW_CLONE_PARAMETERS = frozenset({"speaker", "instruct", "character_style"})
LEGACY_OPERATION_PARAMETERS = {"custom": CUSTOM_PARAMETERS, "clone": tuple(name for name in CLONE_PARAMETERS if name not in NEW_CLONE_PARAMETERS)}
ENDPOINT_ALIASES = {"custom": ("/generate_custom_voice", "/custom_voice"), "clone": ("/generate_voice_clone", "/voice_clone"), "design": ("/generate_voice_design", "/voice_design")}
ALL_ENDPOINT_ALIASES = {alias for aliases in ENDPOINT_ALIASES.values() for alias in aliases}
MODEL_IDS = {"custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"}
EXPECTED_KINDS = {"text": "str", "language": "str", "speaker": "str", "instruct": "str", "model_size": "str", "model_id": "str", "seed": "int", "ref_audio": "file", "ref_text": "str", "use_xvector_only": "bool", "max_chunk_chars": "int", "chunk_gap": "int", "description": "str", "sample_text": "str", "character_style": "str"}
MANDATORY_SCHEMA_PARAMETERS = {
    "custom": frozenset({"text", "language", "speaker", "instruct", "seed"}),
    "clone": frozenset({"ref_audio", "ref_text", "text", "language", "use_xvector_only", "max_chunk_chars", "chunk_gap", "seed"}),
    "design": frozenset({"description", "sample_text"}),
}
# A remote FileData default must never choose the reference upload.
UPLOAD_REFERENCE_PARAMETERS = frozenset({"ref_audio"})
UNSUPPORTED_OPERATIONS = ["design", "ensemble"]
MALFORMED_ERROR = "External TTS metadata is malformed; check that the server exposes a valid Gradio schema."
LIMIT_ERROR = 'External TTS schema exceeds the inspection limits (128 KiB, 64 endpoints, 32 parameters).'
UNAVAILABLE_ERROR = "External TTS capabilities are unavailable; check that the server is running and exposes a Gradio schema."
_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MISSING = object()
_VALUE_ERROR = 'External TTS submitted value has an incompatible type for a required parameter.'


def _fingerprint(url, metadata_bytes):
    schema_digest = hashlib.sha256(metadata_bytes).hexdigest() if metadata_bytes is not None else None
    payload = {"url": url, "schema_sha256": schema_digest, "adapter_version": ADAPTER_VERSION}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _empty_features(design_preview=False):
    return {"design_preview": bool(design_preview), "per_line_instruct": False, "speaker_name": False}


def _operation_report(status, endpoint, parameters, missing, error, *, optional_parameters=(), features=None, legacy=False, alias_conflict=False):
    report = {"status": status, "endpoint": endpoint, "adapter": ADAPTER_VERSION, "parameters": list(parameters), "missing": list(missing), "error": error}
    if legacy:
        return report
    report["optional_parameters"] = list(optional_parameters)
    report["features"] = dict(features if features is not None else _empty_features())
    if alias_conflict:
        report["alias_conflict"] = True
    return report


def _unknown_report(url, error):
    safe_error = error if error in (MALFORMED_ERROR, UNAVAILABLE_ERROR, LIMIT_ERROR) else UNAVAILABLE_ERROR
    operations = {name: _operation_report("unknown", None, [], [], safe_error) for name in ("custom", "clone", "design")}
    return {"fingerprint": _fingerprint(url, None), "operations": operations, "unsupported_operations": list(UNSUPPORTED_OPERATIONS)}


def make_unknown_capability_report(url, error):
    return _unknown_report(url, error)


def _kind_from_type(type_value):
    if not isinstance(type_value, str) or not type_value.strip():
        raise ValueError(MALFORMED_ERROR)
    kinds = set()
    mapping = {"str": "str", "string": "str", "text": "str", "int": "int", "integer": "int", "float": "number", "number": "number", "double": "number", "bool": "bool", "boolean": "bool", "filedata": "file", "file": "file", "filepath": "file", "dict": "dict"}
    for part in type_value.split("|"):
        token = part.strip().lower()
        if token in ("none", "null", ""):
            continue
        if token not in mapping:
            raise ValueError(MALFORMED_ERROR)
        kinds.add(mapping[token])
    if kinds == {"int", "number"}:
        return "number"
    if len(kinds) != 1:
        raise ValueError(MALFORMED_ERROR)
    return kinds.pop()


def _type_allows_null(declared_python_type, json_type):
    if isinstance(declared_python_type, str):
        if any(part.strip().lower() in ("none", "null") for part in declared_python_type.split("|")):
            return True
    if isinstance(json_type, dict):
        if json_type.get("type") == "null" or json_type.get("nullable") is True:
            return True
        if isinstance(json_type.get("type"), list) and "null" in json_type["type"]:
            return True
        for key in ("anyOf", "oneOf"):
            options = json_type.get(key)
            if isinstance(options, list) and any(isinstance(option, dict) and option.get("type") == "null" for option in options):
                return True
    return False


def _parameter_details(raw):
    if not isinstance(raw, dict):
        raise ValueError(MALFORMED_ERROR)
    name = raw.get("parameter_name")
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise ValueError(MALFORMED_ERROR)
    python_type = raw.get("python_type")
    if not isinstance(python_type, dict):
        raise ValueError(MALFORMED_ERROR)
    json_type = raw.get("type")
    schema_type = json_type.get("type") if isinstance(json_type, dict) else None
    declared_python_type = python_type.get('type')
    type_value = declared_python_type if declared_python_type in ('file', 'filepath', 'FileData') else schema_type if schema_type in ("string", "integer", "number", "boolean") else declared_python_type
    nullable = _type_allows_null(declared_python_type, json_type)
    has_default = raw.get("parameter_has_default", False)
    if not isinstance(has_default, bool):
        raise ValueError(MALFORMED_ERROR)
    if has_default and 'parameter_default' not in raw:
        raise ValueError(MALFORMED_ERROR)
    enum_values = json_type.get("enum") if isinstance(json_type, dict) else None
    if enum_values is None:
        enum_values = raw.get('enum')
    if enum_values is None and raw.get('choices') is not None:
        choices = raw['choices']
        if not isinstance(choices, list):
            raise ValueError(MALFORMED_ERROR)
        enum_values = [choice[1] if isinstance(choice, (list, tuple)) and len(choice) == 2 else choice for choice in choices]
    if enum_values is not None:
        if not isinstance(enum_values, list) or not enum_values:
            raise ValueError(MALFORMED_ERROR)
    default = raw.get("parameter_default", _MISSING) if has_default else _MISSING
    return {"name": name, "type_value": type_value, "nullable": nullable, "enum": list(enum_values) if enum_values is not None else None, "has_default": has_default, "default": default}


def _endpoints(metadata):
    if not isinstance(metadata, dict):
        raise ValueError(MALFORMED_ERROR)
    total = 0
    endpoints = {}
    unnamed = metadata.get("unnamed_endpoints")
    if unnamed is not None:
        if not isinstance(unnamed, dict):
            raise ValueError(MALFORMED_ERROR)
        total += len(unnamed)
        if total > MAX_ENDPOINT_COUNT:
            raise ValueError(LIMIT_ERROR)
    named = metadata.get("named_endpoints")
    if named is None:
        raise ValueError(MALFORMED_ERROR)
    if not isinstance(named, dict):
        raise ValueError(MALFORMED_ERROR)
    for endpoint_name, endpoint_value in named.items():
        total += 1
        if total > MAX_ENDPOINT_COUNT:
            raise ValueError(LIMIT_ERROR)
        if not isinstance(endpoint_name, str) or not endpoint_name.strip():
            raise ValueError(MALFORMED_ERROR)
        normalized = endpoint_name.strip()
        if not normalized.startswith("/"):
            normalized = "/" + normalized
        if normalized not in ALL_ENDPOINT_ALIASES:
            continue
        if not isinstance(endpoint_value, dict):
            # An invalid body is one unknown alias; a valid sibling can still
            # satisfy the operation, and other operations stay inspectable.
            endpoints[normalized] = None
            continue
        raw_parameters = endpoint_value.get("parameters")
        if not isinstance(raw_parameters, list):
            endpoints[normalized] = None
            continue
        if len(raw_parameters) > MAX_PARAMETER_COUNT:
            raise ValueError(LIMIT_ERROR)
        try:
            parameters = [_parameter_details(item) for item in raw_parameters]
        except ValueError:
            endpoints[normalized] = None
            continue
        names = [item["name"] for item in parameters]
        if len(set(names)) != len(names):
            endpoints[normalized] = None
            continue
        if normalized in endpoints and endpoints[normalized] != parameters:
            endpoints[normalized] = None
            continue
        endpoints[normalized] = parameters
    return endpoints


def _required_parameters(operation):
    return [item for item in OPERATION_PARAMETERS[operation] if item in MANDATORY_SCHEMA_PARAMETERS[operation]]


def _operation_parameter_policy(operation, mapping, model_id_detail):
    """One per-operation parameter classification for reports and calls.

    Declared canonical parameters with a schema-valid server default are
    optional and their default is forwarded when omitted. `_parameter_default`
    is the single default contract: a default that violates its own declared
    schema type or choices is not usable. The design operation surfaces that
    incompatibility in its report; for custom and clone, whose callers supply
    the canonical fields explicitly, an unusable default only leaves the field
    required. Other declared canonical parameters are required, including new
    clone fields declared without a default (the issue contract requires such
    declarations to carry defaults). Mandatory legacy schema fields must be
    declared; the operation's optional fields and undeclared model_size may be
    absent and are then omitted. ref_audio is always required so a remote
    FileData default cannot choose an upload.
    """
    policy = {}
    for name in OPERATION_PARAMETERS[operation]:
        if name == "model_size":
            detail = mapping.get("model_size")
            if detail is None:
                detail = model_id_detail
        else:
            detail = mapping.get(name)
        if detail is None:
            required = name in MANDATORY_SCHEMA_PARAMETERS[operation]
            policy[name] = {"declared": False, "required": required, "optional": False, "missing": required, "default": _MISSING, "invalid_default": False}
            continue
        default_state, default_value = _parameter_default(detail)
        deliverable_default = name not in UPLOAD_REFERENCE_PARAMETERS
        has_default = default_state == "valid" and deliverable_default
        policy[name] = {
            "declared": True,
            "required": not has_default,
            "optional": has_default,
            "missing": False,
            "default": default_value if has_default else _MISSING,
            "invalid_default": default_state == "invalid" and deliverable_default,
        }
    return policy


def _design_preview_model(operation, size_parameter, model_id_parameter, policy_model):
    """One rule for the model a design preview submits without an explicit choice.

    Returns (mode, value): "none" when no model parameter is declared,
    "default" when a schema-valid declared default is used, "legacy" when a
    required model without a default accepts a compatible legacy value, and
    "unavailable" when this route cannot run that schema.
    """
    if not policy_model["declared"]:
        return "none", _MISSING
    if policy_model["optional"]:
        return "default", policy_model["default"]
    if model_id_parameter is not None:
        enum_values = model_id_parameter["enum"]
        if enum_values is None or MODEL_IDS[operation] in enum_values:
            return "legacy", MODEL_IDS[operation]
        if "1.7B" in enum_values:
            return "legacy", "1.7B"
        return "unavailable", _MISSING
    enum_values = size_parameter["enum"] if size_parameter is not None else None
    if enum_values is None or "1.7B" in enum_values:
        return "legacy", "1.7B"
    return "unavailable", _MISSING


def _analyze_single(operation, endpoint, parameters, *, legacy=False):
    if parameters is None:
        return _operation_report('unknown', endpoint, [], [], MALFORMED_ERROR, legacy=legacy), None
    canonical_parameters = OPERATION_PARAMETERS[operation]
    mapping = {}
    extras = []
    model_id_detail = None
    ordered = []
    ambiguous = False
    for parameter in parameters:
        name = parameter["name"]
        if name == "model_id":
            try:
                model_id_detail = dict(parameter, kind=_kind_from_type(parameter.get("type_value")))
            except ValueError:
                return _operation_report("unknown", endpoint, [], [], MALFORMED_ERROR, legacy=legacy), None
            ordered.append((name, "model_id"))
            continue
        canonical = name if name in canonical_parameters else PARAMETER_ALIASES.get(name)
        if canonical not in canonical_parameters:
            extras.append(parameter)
            ordered.append((name, None))
            continue
        try:
            parsed = dict(parameter, kind=_kind_from_type(parameter.get("type_value")))
        except ValueError:
            return _operation_report("unknown", endpoint, [], [], MALFORMED_ERROR, legacy=legacy), None
        if canonical in mapping:
            ambiguous = True
            continue
        mapping[canonical] = parsed
        ordered.append((name, canonical))
    if model_id_detail is not None and "model_size" in mapping:
        ambiguous = True
    present = [item for item in canonical_parameters if item in mapping or (item == "model_size" and model_id_detail is not None)]
    policy = _operation_parameter_policy(operation, mapping, model_id_detail)
    if legacy:
        # A legacy-only report keeps main's exact operation shape and missing list.
        # An undeclared model_size is optional in both report shapes.
        missing = [item for item in LEGACY_OPERATION_PARAMETERS[operation] if item not in present and item != "model_size"]
    else:
        missing = [item for item in canonical_parameters if policy[item]["missing"]]
    missing.extend(item["name"] for item in extras if not item["has_default"])
    if ambiguous:
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint has an ambiguous parameter alias.", legacy=legacy), None
    for canonical, parameter in mapping.items():
        expected = EXPECTED_KINDS[canonical]
        if canonical == "ref_audio":
            if parameter["kind"] not in ("file", "dict"):
                return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares an incompatible type for a required parameter.", legacy=legacy), None
        elif parameter["kind"] != expected and not (expected == "int" and parameter["kind"] == "number"):
            return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares an incompatible type for a required parameter.", legacy=legacy), None
    if model_id_detail is not None and model_id_detail["kind"] != "str":
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares an incompatible type for a required parameter.", legacy=legacy), None
    invalid_defaults = [item for item in canonical_parameters if policy[item]["declared"] and policy[item]["invalid_default"]]
    if operation == "design" and invalid_defaults:
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares a default value incompatible with its declared parameter schema.", legacy=legacy), None
    model_parameter = model_id_detail or mapping.get('model_size')
    if operation == "design":
        preview_mode, _preview_value = _design_preview_model(
            operation, mapping.get("model_size"), model_id_detail, policy["model_size"])
        if preview_mode == "unavailable":
            return _operation_report('unsupported', endpoint, present, missing, 'This AA2 adapter requires a declared 1.7B model option.', legacy=legacy), None
    elif model_parameter is not None and model_parameter['enum'] is not None:
        accepted = ('1.7B', MODEL_IDS[operation]) if model_id_detail is not None else ('1.7B',)
        if not any(value in model_parameter['enum'] for value in accepted):
            return _operation_report('unsupported', endpoint, present, missing, 'This AA2 adapter requires a declared 1.7B model option.', legacy=legacy), None
    if missing:
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint is missing required parameters or has required unknown parameters.", legacy=legacy), None
    if operation == "clone":
        undelivered = [name for name in canonical_parameters if name in NEW_CLONE_PARAMETERS and policy[name]["declared"] and policy[name]["required"]]
        if undelivered:
            limitation_missing = list(missing)
            limitation_missing.extend(name for name in undelivered if name not in limitation_missing)
            error = "This build cannot supply required clone parameters declared without defaults: " + ", ".join(undelivered) + "."
            internal = {"endpoint": endpoint, "mapping": mapping, "model_id_detail": model_id_detail, "ordered": ordered, "canonical": canonical_parameters, "policy": policy}
            return _operation_report("unsupported", endpoint, present, limitation_missing, error, legacy=legacy), internal
    optional_parameters = [item for item in canonical_parameters if policy[item]["optional"]]
    features = _empty_features()
    # Clone delivery dispatch is not wired in this build, so the effective
    # clone features stay false whatever the server declares.
    features["per_line_instruct"] = operation != "clone" and "instruct" in mapping
    features["speaker_name"] = operation != "clone" and "speaker" in mapping
    internal = {"endpoint": endpoint, "mapping": mapping, "model_id_detail": model_id_detail, "ordered": ordered, "canonical": canonical_parameters, "policy": policy}
    return _operation_report("supported", endpoint, present, [], None, optional_parameters=optional_parameters, features=features, legacy=legacy), internal


def _declares_new_clone_parameters(endpoints):
    for alias in ENDPOINT_ALIASES["clone"]:
        parameters = endpoints.get(alias)
        if not parameters:
            continue
        for parameter in parameters:
            name = parameter["name"]
            canonical = name if name in CLONE_PARAMETERS else PARAMETER_ALIASES.get(name)
            if canonical in NEW_CLONE_PARAMETERS:
                return True
    return False


def _analyze_operation(operation, endpoints, *, legacy=False):
    candidates = [alias for alias in ENDPOINT_ALIASES[operation] if alias in endpoints]
    if not candidates:
        missing = list(LEGACY_OPERATION_PARAMETERS[operation]) if legacy else _required_parameters(operation)
        return _operation_report("unsupported", None, [], missing, "External TTS endpoint is not available for this operation.", legacy=legacy), None
    if len(candidates) == 1:
        return _analyze_single(operation, candidates[0], endpoints[candidates[0]], legacy=legacy)
    results = [_analyze_single(operation, alias, endpoints[alias], legacy=legacy) for alias in candidates]
    supported = [result for result in results if result[0]["status"] == "supported"]
    if len(supported) == 1:
        return supported[0]
    present = list(dict.fromkeys(value for result, _internal in results for value in result['parameters']))
    missing = list(dict.fromkeys(value for result, _internal in results for value in result['missing']))
    optional_parameters = [] if legacy else list(dict.fromkeys(value for result, _internal in results for value in result['optional_parameters']))
    details = '; '.join(alias + ': ' + (result['error'] or 'schema supported') for alias, (result, _internal) in zip(candidates, results))
    statuses = {result['status'] for result, _internal in results}
    if 'unknown' in statuses:
        return _operation_report('unknown', None, present, missing, 'External TTS server could not establish compatible known endpoint aliases. ' + details, optional_parameters=optional_parameters, legacy=legacy), None
    return _operation_report('unsupported', None, present, missing, 'External TTS server exposes ambiguous known endpoint aliases. ' + details, optional_parameters=optional_parameters, legacy=legacy, alias_conflict=True), None


def _analyze_metadata(url, metadata, include_fingerprint=True):
    try:
        encoded = get_metadata_json_bytes(metadata, MAX_METADATA_BYTES, 'External TTS metadata')
    except ValueError as error:
        if str(error) == 'External TTS metadata exceeds its byte limit':
            raise ValueError(LIMIT_ERROR) from error
        raise ValueError(MALFORMED_ERROR) from error
    except (TypeError, RecursionError):
        raise ValueError(MALFORMED_ERROR)
    endpoints = _endpoints(metadata)
    design_declared = any(alias in endpoints for alias in ENDPOINT_ALIASES["design"])
    legacy_shape = not design_declared and not _declares_new_clone_parameters(endpoints)
    operations = {}
    internals = {}
    for operation in ("custom", "clone"):
        operations[operation], internals[operation] = _analyze_operation(operation, endpoints, legacy=legacy_shape)
    if not legacy_shape:
        operations["design"], internals["design"] = _analyze_operation("design", endpoints)
        design_preview = operations["design"]["status"] == "supported"
        for operation in operations.values():
            operation["features"]["design_preview"] = design_preview
    else:
        design_preview = False
    unsupported = [name for name in UNSUPPORTED_OPERATIONS if not (name == "design" and design_preview)]
    report = {"fingerprint": _fingerprint(url, encoded) if include_fingerprint else None, "operations": operations, "unsupported_operations": unsupported}
    return report, internals


def is_legacy_capability_report(report):
    """True for an old-shaped v1 report with only custom and clone operations."""
    if not isinstance(report, dict) or not isinstance(report.get("fingerprint"), str):
        return False
    operations = report.get("operations")
    if not isinstance(operations, dict) or set(operations) != {"custom", "clone"}:
        return False
    for operation in operations.values():
        if not isinstance(operation, dict) or operation.get("status") not in ("supported", "unsupported", "unknown"):
            return False
        if not isinstance(operation.get("parameters"), list) or not isinstance(operation.get("missing"), list):
            return False
    return True


def build_capability_report(url, metadata):
    try:
        report, _internals = _analyze_metadata(url, metadata)
    except ValueError as error:
        return _unknown_report(url, str(error))
    if len(json.dumps(report, ensure_ascii=True).encode("utf-8")) > MAX_REPORT_BYTES:
        return _unknown_report(url, LIMIT_ERROR)
    return report


def _validate_value(value, parameter):
    if value is None:
        if not parameter.get("nullable"):
            raise ValueError(_VALUE_ERROR)
        if parameter["enum"] is not None and None not in parameter["enum"]:
            raise ValueError('External TTS parameter ' + parameter['name'] + ' is not an allowed value for the declared schema.')
        return
    kind = parameter["kind"]
    if kind == "str" and not isinstance(value, str):
        raise ValueError(_VALUE_ERROR)
    if kind == "int" and (not isinstance(value, int) or isinstance(value, bool)):
        raise ValueError(_VALUE_ERROR)
    if kind == "bool" and not isinstance(value, bool):
        raise ValueError(_VALUE_ERROR)
    if kind == "number" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
        raise ValueError(_VALUE_ERROR)
    if kind in ('file', 'dict'):
        if not isinstance(value, dict) or not isinstance(value.get('path'), str) or not value['path'] or value['path'].lower().startswith(('http://', 'https://')) or not isinstance(value.get('meta'), dict) or value['meta'].get('_type') != 'gradio.FileData':
            raise ValueError(_VALUE_ERROR)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(_VALUE_ERROR)
    if parameter["enum"] is not None and value not in parameter["enum"]:
        raise ValueError('External TTS parameter ' + parameter['name'] + ' is not an allowed value for the declared schema.')


def _parameter_default(parameter):
    """One default contract for schema inspection and call construction.

    Returns (state, value): "none" when no default is declared, "invalid" when
    the declared default violates the parameter's own schema, and "valid" with
    the value otherwise.
    """
    if not parameter.get("has_default"):
        return "none", _MISSING
    try:
        _validate_value(parameter["default"], parameter)
    except ValueError:
        return "invalid", _MISSING
    return "valid", parameter["default"]


def _model_token(value, operation):
    return "1.7B" if value in ("1.7B", MODEL_IDS[operation]) else value


def build_compatible_call(url, metadata, args, kwargs):
    if not isinstance(args, (list, tuple)) or not isinstance(kwargs, dict):
        raise ValueError("External TTS submitted arguments are invalid.")
    api_name = kwargs.get("api_name")
    operation = None
    if api_name is not None:
        if not isinstance(api_name, str):
            raise ValueError("External TTS endpoint is not a known compatible endpoint.")
        for candidate, aliases in ENDPOINT_ALIASES.items():
            if api_name in aliases:
                operation = candidate
                break
        if operation is None:
            raise ValueError("External TTS endpoint is not a known compatible endpoint.")
    try:
        report, internals = _analyze_metadata(url, metadata, include_fingerprint=False)
    except ValueError as error:
        raise ValueError(str(error)) from error
    if operation is None:
        has_design = any(key in kwargs for key in ("description", "sample_text"))
        has_clone = any(key in kwargs for key in ("ref_audio", "audio", "ref_text")) or bool(args and isinstance(args[0], dict))
        if has_design and has_clone:
            raise ValueError("External TTS endpoint is not a known compatible endpoint.")
        if has_design:
            operation = "design"
        elif has_clone:
            operation = "clone"
        elif any(key in kwargs for key in ("speaker", "instruct", "instruct_text")):
            operation = "custom"
        else:
            supported = [name for name in ("custom", "clone", "design") if report["operations"].get(name, {}).get("status") == "supported"]
            if len(supported) != 1:
                raise ValueError("External TTS endpoint is not a known compatible endpoint.")
            operation = supported[0]
    operation_report = report["operations"].get(operation)
    if operation_report is None:
        raise ValueError("External TTS endpoint is not available for this operation.")
    internal = internals.get(operation)
    if internal is None:
        raise ValueError(operation_report["error"] or "External TTS operation is not supported by the server schema.")
    canonical_parameters = internal["canonical"]
    if len(args) > len(canonical_parameters):
        raise ValueError("External TTS submitted arguments contain an unexpected positional parameter.")
    submitted = {}
    for canonical, value in zip(canonical_parameters, args):
        submitted[canonical] = value
    submitted_model_id = _MISSING
    for key, value in kwargs.items():
        if key == "api_name":
            continue
        if key == "model_id":
            submitted_model_id = value
            continue
        canonical = key if key in canonical_parameters else PARAMETER_ALIASES.get(key)
        if canonical not in canonical_parameters:
            raise ValueError("External TTS submitted parameters contain an unknown parameter.")
        if canonical in submitted:
            raise ValueError("External TTS submitted parameters are ambiguous.")
        submitted[canonical] = value
    policy = internal["policy"]
    values = {}
    for canonical in canonical_parameters:
        if canonical == "model_size":
            continue
        if canonical in submitted:
            values[canonical] = submitted[canonical]
        elif policy[canonical]["optional"]:
            values[canonical] = policy[canonical]["default"]
        elif policy[canonical]["required"]:
            raise ValueError('External TTS submitted parameters are missing: ' + canonical)
    size_parameter = internal["mapping"].get("model_size")
    model_id_parameter = internal["model_id_detail"]
    size_value = submitted.get("model_size", _MISSING)
    model_id_value = submitted_model_id
    policy_model = policy["model_size"]
    if size_value is not _MISSING and model_id_value is not _MISSING and _model_token(size_value, operation) != _model_token(model_id_value, operation):
        raise ValueError("External TTS submitted model identifier and model size conflict.")
    if size_parameter is not None:
        if size_value is _MISSING:
            if model_id_value == MODEL_IDS[operation]:
                size_value = "1.7B"
            elif model_id_value is not _MISSING and size_parameter["enum"] is not None and model_id_value in size_parameter["enum"]:
                size_value = model_id_value
            elif model_id_value is _MISSING and policy_model["optional"]:
                size_value = policy_model["default"]
            elif model_id_value is _MISSING and operation == "design":
                preview_mode, preview_value = _design_preview_model(operation, size_parameter, model_id_parameter, policy_model)
                if preview_mode != "legacy":
                    raise ValueError("External TTS submitted parameters are missing: model_size")
                size_value = preview_value
            else:
                raise ValueError("External TTS submitted parameters are missing: model_size")
        values["model_size"] = size_value
    elif model_id_parameter is not None:
        if model_id_value is _MISSING:
            if size_value is _MISSING:
                if policy_model["optional"]:
                    model_id_value = policy_model["default"]
                elif operation == "design":
                    preview_mode, preview_value = _design_preview_model(operation, size_parameter, model_id_parameter, policy_model)
                    if preview_mode != "legacy":
                        raise ValueError("External TTS submitted parameters are missing: model_size")
                    model_id_value = preview_value
                else:
                    raise ValueError("External TTS submitted parameters are missing: model_size")
            elif model_id_parameter["enum"] is not None and size_value in model_id_parameter["enum"]:
                model_id_value = size_value
            elif size_value == "1.7B":
                model_id_value = MODEL_IDS[operation]
            elif size_value == MODEL_IDS[operation]:
                model_id_value = size_value
            else:
                raise ValueError("External TTS model size is not supported for the server model identifier.")
    for canonical, value in values.items():
        parameter = internal["mapping"].get(canonical)
        if parameter is not None:
            _validate_value(value, parameter)
    if model_id_parameter is not None and model_id_value is not _MISSING:
        _validate_value(model_id_value, model_id_parameter)
    endpoint = internal["endpoint"]
    call_kwargs = {}
    call_args = []
    has_extras = any(marker is None for _name, marker in internal["ordered"])
    for schema_name, marker in internal["ordered"]:
        if marker is None:
            continue
        forwarded = model_id_value if marker == "model_id" else values[marker]
        call_kwargs[schema_name] = forwarded
        call_args.append(forwarded)
    call_kwargs["api_name"] = endpoint
    if operation == "clone" and not has_extras:
        return tuple(call_args), {"api_name": endpoint}
    return (), call_kwargs
