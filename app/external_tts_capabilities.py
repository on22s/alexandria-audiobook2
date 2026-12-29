import hashlib
import json
import math
import os
import re
from json_metadata import get_metadata_json_bytes

ADAPTER_VERSION = "external-tts-capabilities-v1"
MAX_METADATA_BYTES = 128 * 1024
MAX_PROTOCOL_RESPONSE_BYTES = 16 * 1024
MAX_REPORT_BYTES = MAX_PROTOCOL_RESPONSE_BYTES - 256
PROTOCOL_VERSION = 1
_PROTOCOL_ID_PLACEHOLDER = "0" * 32  # Request IDs are always 32 hex digits.
MAX_ENDPOINT_COUNT = 64
MAX_PARAMETER_COUNT = 32
CUSTOM_PARAMETERS = ("text", "language", "speaker", "instruct", "model_size", "seed")
CLONE_PARAMETERS = ("ref_audio", "ref_text", "text", "language", "use_xvector_only", "model_size", "max_chunk_chars", "chunk_gap", "seed")
PARAMETER_ALIASES = {"audio": "ref_audio", "instruct_text": "instruct"}
ENDPOINT_ALIASES = {"custom": ("/generate_custom_voice", "/custom_voice"), "clone": ("/generate_voice_clone", "/voice_clone")}
ALL_ENDPOINT_ALIASES = {alias for aliases in ENDPOINT_ALIASES.values() for alias in aliases}
MODEL_IDS = {"custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}
EXPECTED_KINDS = {"text": "str", "language": "str", "speaker": "str", "instruct": "str", "model_size": "str", "model_id": "str", "seed": "int", "ref_audio": "file", "ref_text": "str", "use_xvector_only": "bool", "max_chunk_chars": "int", "chunk_gap": "int"}
UNSUPPORTED_OPERATIONS = ["design", "ensemble"]
MALFORMED_ERROR = "External TTS metadata is malformed; check that the server exposes a valid Gradio schema."
LIMIT_ERROR = 'External TTS schema exceeds the inspection limits (128 KiB, 64 endpoints, 32 parameters).'
UNAVAILABLE_ERROR = "External TTS capabilities are unavailable; check that the server is running and exposes a Gradio schema."
_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FILE_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+:")
_MISSING = object()
_VALUE_ERROR = 'External TTS submitted value has an incompatible type for a required parameter.'


def _enum_contains(enum_values, value):
    if isinstance(value, bool):
        return any(isinstance(option, bool) and option is value for option in enum_values)
    return any(not isinstance(option, bool) and option == value for option in enum_values)


def _fingerprint(url, metadata_bytes):
    schema_digest = hashlib.sha256(metadata_bytes).hexdigest() if metadata_bytes is not None else None
    payload = {"url": url, "schema_sha256": schema_digest, "adapter_version": ADAPTER_VERSION}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _operation_report(status, endpoint, parameters, missing, error):
    return {"status": status, "endpoint": endpoint, "adapter": ADAPTER_VERSION, "parameters": list(parameters), "missing": list(missing), "error": error}


def _unknown_report(url, error):
    safe_error = error if error in (MALFORMED_ERROR, UNAVAILABLE_ERROR, LIMIT_ERROR) else UNAVAILABLE_ERROR
    operations = {name: _operation_report("unknown", None, [], [], safe_error) for name in ("custom", "clone")}
    # An unknown envelope is main's report exactly: no design row. The
    # preview reads its own design row (build_design_dispatch_report).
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
    canonical_names = set(CUSTOM_PARAMETERS + CLONE_PARAMETERS) | set(PARAMETER_ALIASES) | {'model_id'}
    kind = _kind_from_type(type_value) if name in canonical_names else None
    if name in NEW_CLONE_PARAMETERS and kind is None:
        # Read for delivery only; an odd type here never rejects the endpoint.
        try:
            kind = _kind_from_type(type_value)
        except ValueError:
            kind = None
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
    return {"name": name, "kind": kind, "enum": list(enum_values) if enum_values is not None else None, "has_default": has_default}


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
            raise ValueError(MALFORMED_ERROR)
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


def _analyze_single(operation, endpoint, parameters):
    if parameters is None:
        return _operation_report('unknown', endpoint, [], [], MALFORMED_ERROR), None
    canonical_parameters = CUSTOM_PARAMETERS if operation == "custom" else CLONE_PARAMETERS
    mapping = {}
    extras = []
    model_id_detail = None
    ordered = []
    ambiguous = False
    for parameter in parameters:
        name = parameter["name"]
        if name == "model_id":
            model_id_detail = parameter
            ordered.append((name, "model_id"))
            continue
        canonical = name if name in canonical_parameters else PARAMETER_ALIASES.get(name)
        if canonical not in canonical_parameters:
            extras.append(parameter)
            ordered.append((name, None))
            continue
        if canonical in mapping:
            ambiguous = True
            continue
        mapping[canonical] = parameter
        ordered.append((name, canonical))
    if model_id_detail is not None and "model_size" in mapping:
        ambiguous = True
    present = [item for item in canonical_parameters if item in mapping or (item == "model_size" and model_id_detail is not None)]
    missing = [item for item in canonical_parameters if item not in present]
    accepted_delivery = get_clone_delivery_parameters({"extras": extras}) if operation == "clone" else {}
    missing.extend(item["name"] for item in extras if not item["has_default"] and item["name"] not in accepted_delivery)
    if ambiguous:
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint has an ambiguous parameter alias."), None
    for canonical, parameter in mapping.items():
        expected = EXPECTED_KINDS[canonical]
        if canonical == "ref_audio":
            if parameter["kind"] not in ("file", "dict"):
                return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares an incompatible type for a required parameter."), None
        elif parameter["kind"] != expected and not (expected == "int" and parameter["kind"] == "number"):
            return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares an incompatible type for a required parameter."), None
    if model_id_detail is not None and model_id_detail["kind"] != "str":
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint declares an incompatible type for a required parameter."), None
    model_parameter = model_id_detail or mapping.get('model_size')
    if model_parameter is not None and model_parameter['enum'] is not None:
        accepted = ('1.7B', MODEL_IDS[operation]) if model_id_detail is not None else ('1.7B',)
        if not any(value in model_parameter['enum'] for value in accepted):
            return _operation_report('unsupported', endpoint, present, missing, 'This AA2 adapter requires a declared 1.7B model option.'), None
    if missing:
        return _operation_report("unsupported", endpoint, present, missing, "External TTS endpoint is missing required parameters or has required unknown parameters."), None
    internal = {"endpoint": endpoint, "mapping": mapping, "model_id_detail": model_id_detail, "ordered": ordered, "canonical": canonical_parameters, "extras": extras}
    return _operation_report("supported", endpoint, present, [], None), internal


def _analyze_operation(operation, endpoints):
    canonical_parameters = CUSTOM_PARAMETERS if operation == "custom" else CLONE_PARAMETERS
    candidates = [alias for alias in ENDPOINT_ALIASES[operation] if alias in endpoints]
    if not candidates:
        return _operation_report("unsupported", None, [], list(canonical_parameters), "External TTS endpoint is not available for this operation."), None
    if len(candidates) == 1:
        return _analyze_single(operation, candidates[0], endpoints[candidates[0]])
    results = [_analyze_single(operation, alias, endpoints[alias]) for alias in candidates]
    supported = [result for result in results if result[0]["status"] == "supported"]
    if len(supported) == 1:
        return supported[0]
    present = list(dict.fromkeys(value for result, _internal in results for value in result['parameters']))
    missing = list(dict.fromkeys(value for result, _internal in results for value in result['missing']))
    details = '; '.join(alias + ': ' + (result['error'] or 'schema supported') for alias, (result, _internal) in zip(candidates, results))
    return _operation_report('unsupported', None, present, missing, 'External TTS server exposes ambiguous known endpoint aliases. ' + details), None


def _analyze_metadata(url, metadata, include_fingerprint=True):
    try:
        encoded = get_metadata_json_bytes(metadata, MAX_METADATA_BYTES, 'External TTS metadata')
    except ValueError as error:
        if str(error) == 'External TTS metadata exceeds its byte limit':
            raise ValueError(LIMIT_ERROR) from error
        raise ValueError(MALFORMED_ERROR) from error
    except (TypeError, RecursionError) as error:
        raise ValueError(MALFORMED_ERROR) from error
    endpoints = _endpoints(metadata)
    operations = {}
    internals = {}
    for operation in ("custom", "clone"):
        operations[operation], internals[operation] = _analyze_operation(operation, endpoints)
    report = {"fingerprint": _fingerprint(url, encoded) if include_fingerprint else None, "operations": operations, "unsupported_operations": list(UNSUPPORTED_OPERATIONS)}
    return report, internals


def _build_main_capability_report(url, metadata):
    """Main's capability report for custom and clone, unchanged in behaviour."""
    try:
        report, _internals = _analyze_metadata(url, metadata)
    except ValueError as error:
        return _unknown_report(url, str(error)), None
    if len(json.dumps(report, ensure_ascii=True).encode("utf-8")) > MAX_REPORT_BYTES:
        return _unknown_report(url, LIMIT_ERROR), None
    return report, _internals


def _validate_value(value, parameter):
    if value is None:
        raise ValueError(_VALUE_ERROR)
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
        path = value.get('path') if isinstance(value, dict) else None
        if (not isinstance(value, dict) or not isinstance(path, str)
                or not path.strip() or "\x00" in path
                or _FILE_URL_SCHEME_RE.match(path.strip()) is not None
                or not isinstance(value.get('meta'), dict)
                or value['meta'].get('_type') != 'gradio.FileData'):
            raise ValueError(_VALUE_ERROR)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(_VALUE_ERROR)
    if parameter["enum"] is not None and not _enum_contains(parameter["enum"], value):
        raise ValueError('External TTS parameter ' + parameter['name'] + ' is not an allowed value for the declared schema.')


def _model_token(value, operation):
    return "1.7B" if value in ("1.7B", MODEL_IDS[operation]) else value


def _build_main_compatible_call(url, metadata, args, kwargs):
    """Main's custom and clone call builder. A clone call also carries each
    accepted #3029 delivery field (get_clone_delivery_parameters): its non-empty
    value, or "" when empty and declared without a default."""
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
        if any(key in kwargs for key in ("speaker", "instruct", "instruct_text")):
            operation = "custom"
        elif any(key in kwargs for key in ("ref_audio", "audio", "ref_text")):
            operation = "clone"
        elif args and isinstance(args[0], dict):
            operation = "clone"
        else:
            supported = [name for name in ("custom", "clone") if report["operations"][name]["status"] == "supported"]
            if len(supported) != 1:
                raise ValueError("External TTS endpoint is not a known compatible endpoint.")
            operation = supported[0]
    operation_report = report["operations"][operation]
    if operation_report["status"] != "supported" or internals[operation] is None:
        raise ValueError(operation_report["error"] or "External TTS operation is not supported by the server schema.")
    internal = internals[operation]
    canonical_parameters = internal["canonical"]
    if len(args) > len(canonical_parameters):
        raise ValueError("External TTS submitted arguments contain an unexpected positional parameter.")
    submitted = {}
    for canonical, value in zip(canonical_parameters, args):
        submitted[canonical] = value
    submitted_model_id = _MISSING
    delivery = {}
    for key, value in kwargs.items():
        if key == "api_name":
            continue
        if key == "model_id":
            submitted_model_id = value
            continue
        if operation == "clone" and key in NEW_CLONE_PARAMETERS:
            if not isinstance(value, str):
                raise ValueError(_VALUE_ERROR)
            delivery[key] = value
            continue
        canonical = key if key in canonical_parameters else PARAMETER_ALIASES.get(key)
        if canonical not in canonical_parameters:
            raise ValueError("External TTS submitted parameters contain an unknown parameter.")
        if canonical in submitted:
            raise ValueError("External TTS submitted parameters are ambiguous.")
        submitted[canonical] = value
    values = {}
    for canonical in canonical_parameters:
        if canonical == "model_size":
            continue
        if canonical in submitted:
            values[canonical] = submitted[canonical]
        else:
            raise ValueError('External TTS submitted parameters are missing: ' + canonical)
    size_parameter = internal["mapping"].get("model_size")
    model_id_parameter = internal["model_id_detail"]
    size_value = submitted.get("model_size", _MISSING)
    model_id_value = submitted_model_id
    if size_value is not _MISSING and model_id_value is not _MISSING and _model_token(size_value, operation) != _model_token(model_id_value, operation):
        raise ValueError("External TTS submitted model identifier and model size conflict.")
    if size_parameter is not None:
        if size_value is _MISSING:
            if model_id_value == MODEL_IDS[operation]:
                size_value = "1.7B"
            elif model_id_value is not _MISSING and size_parameter["enum"] is not None and model_id_value in size_parameter["enum"]:
                size_value = model_id_value
            else:
                raise ValueError("External TTS submitted parameters are missing: model_size")
    elif model_id_value is _MISSING:
        if size_value is _MISSING:
            raise ValueError("External TTS submitted parameters are missing: model_size")
        if model_id_parameter["enum"] is not None and size_value in model_id_parameter["enum"]:
            model_id_value = size_value
        elif size_value == "1.7B":
            model_id_value = MODEL_IDS[operation]
        else:
            raise ValueError("External TTS model size is not supported for the server model identifier.")
    values["model_size"] = size_value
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
    accepted_delivery = get_clone_delivery_parameters(internal) if operation == "clone" else {}
    extras_by_name = {item["name"]: item for item in internal["extras"]}
    for schema_name, marker in internal["ordered"]:
        if marker is None:
            # An accepted delivery field gets the line's non-empty value; when
            # empty, a field with a declared default is omitted so that default
            # applies, while one without a default receives "" so gradio_client
            # accepts the call (matching DESIGN_UNSET_VALUES on the design path).
            # Every other extra is omitted to keep the server's default.
            delivery_field = accepted_delivery.get(schema_name)
            if delivery_field is not None:
                value = delivery.get(delivery_field, "")
                if value != "":
                    call_kwargs[schema_name] = value
                elif not extras_by_name[schema_name]["has_default"]:
                    call_kwargs[schema_name] = ""
            continue
        forwarded = model_id_value if marker == "model_id" else values[marker]
        call_kwargs[schema_name] = forwarded
        call_args.append(forwarded)
    call_kwargs["api_name"] = endpoint
    if operation == "clone" and not has_extras:
        return tuple(call_args), {"api_name": endpoint}
    return (), call_kwargs


# ---------------------------------------------------------------------------
# Design preview (#3029). Everything below is design-only, apart from the clone
# delivery helpers. Custom and clone are inspected, selected and admitted by
# main's functions above, which also build their calls (a clone call adds the
# accepted delivery fields); a design alias, however broken, never changes their
# rows or their calls. The
# report only gains additive keys (`optional_parameters`, `features`) on the
# custom and clone rows when the server declares design or new clone fields.
# ---------------------------------------------------------------------------
DESIGN_ENDPOINT_ALIASES = ("/generate_voice_design", "/voice_design")
DESIGN_PARAMETERS = ("description", "sample_text", "language", "seed", "instruct", "model_size")
DESIGN_MANDATORY_PARAMETERS = frozenset({"description", "sample_text"})
DESIGN_PARAMETER_ALIASES = {"instruct_text": "instruct"}
DESIGN_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
DESIGN_EXPECTED_KINDS = {"description": "str", "sample_text": "str", "language": "str", "seed": "int", "instruct": "str", "model_size": "str", "model_id": "str"}
# The preview submission rule: an unset optional field is omitted, so the
# server's declared default applies; a field the server requires without a
# default receives this unset value. Inspection and call building share it.
DESIGN_UNSET_VALUES = {"language": "", "instruct": ""}
# Fields the Designer never supplies: inspection checks they can be filled.
DESIGN_UNSUPPLIED_PARAMETERS = ("instruct",)
# Clone delivery fields from the #3029 contract. get_clone_delivery_parameters
# decides which ones a server accepts, for Setup's report and for dispatch.
NEW_CLONE_PARAMETERS = ("speaker", "instruct", "character_style")
DESIGN_LIMIT_ERROR = "External TTS design endpoint exceeds the inspection limit (32 parameters)."
DESIGN_REPORT_SIZE_ERROR = "External TTS design endpoint details exceed the capability report size limit."
# Structured reason on the compact design row, so Setup can translate it.
DESIGN_REPORT_SIZE_REASON = "report_size_limited"
DESIGN_CONFLICT_ERROR = "External TTS server exposes ambiguous known endpoint aliases. "
DESIGN_UNAVAILABLE_ERROR = "External TTS design endpoint is not available."
_DESIGN_LIMITED = object()


def _empty_features(design_preview=False):
    return {"design_preview": bool(design_preview), "per_line_instruct": False, "speaker_name": False}


def _design_report(status, endpoint, parameters, missing, error, *, optional_parameters=(), features=None, alias_conflict=False):
    report = _operation_report(status, endpoint, parameters, missing, error)
    report["optional_parameters"] = list(optional_parameters)
    report["features"] = dict(features if features is not None else _empty_features())
    if alias_conflict:
        report["alias_conflict"] = True
    return report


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


def _design_parameter_details(raw):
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
    canonical_names = set(DESIGN_PARAMETERS) | set(DESIGN_PARAMETER_ALIASES) | {"model_id"}
    kind = _kind_from_type(type_value) if name in canonical_names else None
    default = raw.get("parameter_default", _MISSING) if has_default else _MISSING
    # An optional field whose declared default is null is left out of the
    # call, whatever its component: the SDK fills in the declared default.
    omit_null_default = has_default and default is None
    return {"name": name, "kind": kind, "nullable": _type_allows_null(declared_python_type, json_type), "enum": list(enum_values) if enum_values is not None else None, "has_default": has_default, "default": default, "omit_null_default": omit_null_default}


def _design_endpoints(metadata):
    """Parse only the design aliases. Call after main's `_endpoints` accepted the envelope.

    Each alias maps to its parameter list, None when its body cannot be read,
    or `_DESIGN_LIMITED` when it exceeds the per-endpoint parameter limit.
    Nothing here raises: a design alias never changes custom or clone.
    """
    endpoints = {}
    named = metadata.get("named_endpoints") if isinstance(metadata, dict) else None
    if not isinstance(named, dict):
        return endpoints
    for endpoint_name, endpoint_value in named.items():
        if not isinstance(endpoint_name, str):
            continue
        normalized = endpoint_name.strip()
        if not normalized.startswith("/"):
            normalized = "/" + normalized
        if normalized not in DESIGN_ENDPOINT_ALIASES:
            continue
        raw_parameters = endpoint_value.get("parameters") if isinstance(endpoint_value, dict) else None
        if not isinstance(raw_parameters, list):
            parameters = None
        elif len(raw_parameters) > MAX_PARAMETER_COUNT:
            parameters = _DESIGN_LIMITED
        else:
            try:
                parameters = [_design_parameter_details(item) for item in raw_parameters]
            except (ValueError, TypeError):
                parameters = None
            if parameters is not None:
                names = [item["name"] for item in parameters]
                if len(set(names)) != len(names):
                    parameters = None
        if normalized in endpoints and endpoints[normalized] != parameters:
            parameters = None
        endpoints[normalized] = parameters
    return endpoints


def _design_validate_value(value, parameter):
    if value is None:
        if not parameter.get("nullable"):
            raise ValueError(_VALUE_ERROR)
        if parameter["enum"] is not None and not _enum_contains(parameter["enum"], None):
            raise ValueError('External TTS parameter ' + parameter['name'] + ' is not an allowed value for the declared schema.')
        return
    _validate_value(value, parameter)


def _design_parameter_default(parameter):
    """Return ("none"|"invalid"|"valid", value) for a declared default."""
    if not parameter.get("has_default"):
        return "none", _MISSING
    if parameter.get("omit_null_default"):
        return "omitted", None
    try:
        _design_validate_value(parameter["default"], parameter)
    except ValueError:
        return "invalid", _MISSING
    return "valid", parameter["default"]


def _design_parameter_policy(mapping, model_id_detail):
    policy = {}
    for name in DESIGN_PARAMETERS:
        detail = mapping.get(name)
        if name == "model_size" and detail is None:
            detail = model_id_detail
        if detail is None:
            required = name in DESIGN_MANDATORY_PARAMETERS
            policy[name] = {"declared": False, "required": required, "optional": False, "missing": required, "default": _MISSING, "invalid_default": False, "detail": None}
            continue
        state, value = _design_parameter_default(detail)
        optional = state in ("valid", "omitted")
        policy[name] = {"declared": True, "required": not optional, "optional": optional, "missing": False,
                        "default": value, "omit_default": state == "omitted", "invalid_default": state == "invalid", "detail": detail}
    return policy


def _design_unsubmitted_value(name, entry):
    """The one submission rule for a design field the caller did not send.

    Returns (state, value): "omit" (undeclared, or a null default the SDK
    fills in), "default" (declared valid default, sent explicitly),
    "unset" (required without default and has an unset value that the schema
    accepts), or "missing".
    """
    if not entry["declared"]:
        return ("missing", _MISSING) if entry["required"] else ("omit", _MISSING)
    if entry.get("omit_default"):
        return "omit", _MISSING
    if entry["optional"]:
        return "default", entry["default"]
    if name in DESIGN_UNSET_VALUES:
        value = DESIGN_UNSET_VALUES[name]
        try:
            _design_validate_value(value, entry["detail"])
        except ValueError:
            return "missing", _MISSING
        return "unset", value
    return "missing", _MISSING


def _design_preview_model(size_parameter, model_id_parameter, policy_model):
    """The model a preview submits without an explicit choice: (mode, value)."""
    if not policy_model["declared"]:
        return "none", _MISSING
    if policy_model.get("omit_default"):
        return "omit", _MISSING
    if policy_model["optional"]:
        return "default", policy_model["default"]
    if model_id_parameter is not None:
        enum_values = model_id_parameter["enum"]
        if enum_values is None or DESIGN_MODEL_ID in enum_values:
            return "legacy", DESIGN_MODEL_ID
        if "1.7B" in enum_values:
            return "legacy", "1.7B"
        return "unavailable", _MISSING
    enum_values = size_parameter["enum"] if size_parameter is not None else None
    if enum_values is None or "1.7B" in enum_values:
        return "legacy", "1.7B"
    return "unavailable", _MISSING


def _design_analyze_single(endpoint, parameters):
    if parameters is _DESIGN_LIMITED:
        return _design_report("unsupported", endpoint, [], [], DESIGN_LIMIT_ERROR), None
    if parameters is None:
        return _design_report("unknown", endpoint, [], [], MALFORMED_ERROR), None
    mapping = {}
    extras = []
    model_id_detail = None
    ordered = []
    ambiguous = False
    for parameter in parameters:
        name = parameter["name"]
        if name == "model_id":
            model_id_detail = parameter
            ordered.append((name, "model_id"))
            continue
        canonical = name if name in DESIGN_PARAMETERS else DESIGN_PARAMETER_ALIASES.get(name)
        if canonical not in DESIGN_PARAMETERS:
            extras.append(parameter)
            ordered.append((name, None))
            continue
        if canonical in mapping:
            ambiguous = True
            continue
        mapping[canonical] = parameter
        ordered.append((name, canonical))
    if model_id_detail is not None and "model_size" in mapping:
        ambiguous = True
    present = [item for item in DESIGN_PARAMETERS if item in mapping or (item == "model_size" and model_id_detail is not None)]
    policy = _design_parameter_policy(mapping, model_id_detail)
    missing = [item for item in DESIGN_PARAMETERS if policy[item]["missing"]]
    missing.extend(item["name"] for item in extras if not item["has_default"])
    optional_parameters = [item for item in DESIGN_PARAMETERS if policy[item]["optional"]]

    def unsupported(missing_fields, error):
        # Diagnostic rows keep optional fields out of the required list.
        return _design_report("unsupported", endpoint, present, missing_fields, error, optional_parameters=optional_parameters), None
    if ambiguous:
        return unsupported(missing, "External TTS endpoint has an ambiguous parameter alias.")
    for canonical, parameter in mapping.items():
        expected = DESIGN_EXPECTED_KINDS[canonical]
        if parameter["kind"] != expected and not (expected == "int" and parameter["kind"] == "number"):
            return unsupported(missing, "External TTS endpoint declares an incompatible type for a required parameter.")
    if model_id_detail is not None and model_id_detail["kind"] != "str":
        return unsupported(missing, "External TTS endpoint declares an incompatible type for a required parameter.")
    if any(policy[item]["invalid_default"] for item in DESIGN_PARAMETERS):
        return unsupported(missing, "External TTS endpoint declares a default value incompatible with its declared parameter schema.")
    preview_mode, _value = _design_preview_model(mapping.get("model_size"), model_id_detail, policy["model_size"])
    if preview_mode == "unavailable":
        return unsupported(missing, 'This AA2 adapter requires a declared 1.7B model option.')
    if missing:
        return unsupported(missing, "External TTS endpoint is missing required parameters or has required unknown parameters.")
    unfillable = [name for name in DESIGN_UNSUPPLIED_PARAMETERS if _design_unsubmitted_value(name, policy[name])[0] == "missing"]
    if unfillable:
        return unsupported(unfillable, "External TTS design endpoint requires a value the Designer does not supply: " + ", ".join(unfillable) + ".")
    # Design only authors previews: instruct stays a listed parameter, but
    # per-line instruct is reserved for actual line dispatch.
    features = _empty_features(design_preview=True)
    internal = {"endpoint": endpoint, "mapping": mapping, "model_id_detail": model_id_detail, "ordered": ordered, "policy": policy}
    report = _design_report("supported", endpoint, present, [], None, optional_parameters=optional_parameters, features=features)
    return report, internal


def _design_analyze_operation(endpoints):
    candidates = [alias for alias in DESIGN_ENDPOINT_ALIASES if alias in endpoints]
    if not candidates:
        missing = [item for item in DESIGN_PARAMETERS if item in DESIGN_MANDATORY_PARAMETERS]
        return _design_report("unsupported", None, [], missing, "External TTS endpoint is not available for this operation."), None
    results = [_design_analyze_single(alias, endpoints[alias]) for alias in candidates]
    supported = [result for result in results if result[0]["status"] == "supported"]
    if len(supported) == 1:
        return supported[0]
    if len(results) == 1:
        return results[0]
    present = list(dict.fromkeys(value for result, _internal in results for value in result['parameters']))
    missing = list(dict.fromkeys(value for result, _internal in results for value in result['missing']))
    details = '; '.join(alias + ': ' + (result['error'] or 'schema supported') for alias, (result, _internal) in zip(candidates, results, strict=True))
    if len(supported) > 1:
        optional_parameters = list(dict.fromkeys(value for result, _internal in results for value in result['optional_parameters']))
        return _design_report('unsupported', None, present, missing, DESIGN_CONFLICT_ERROR + details, optional_parameters=optional_parameters, alias_conflict=True), None
    # No usable alias: report each alias's own diagnostic, not a conflict.
    status = 'unknown' if any(result['status'] == 'unknown' for result, _internal in results) else 'unsupported'
    # A field is optional here only when every alias declaring it has it optional.
    optional_parameters = [name for name in present
                           if all(name not in result['parameters'] or name in result['optional_parameters'] for result, _internal in results)]
    report = _design_report(status, None, present, missing, DESIGN_UNAVAILABLE_ERROR + ' ' + details, optional_parameters=optional_parameters)
    # Declared aliases with no eligible one, unlike an absent design operation.
    report["declared_aliases"] = list(candidates)
    return report, None


def _design_language_descriptor(entry):
    """The language facts of one dispatch schema that the preview language rule needs."""
    if not entry["declared"]:
        return {"declared": False}
    detail = entry["detail"]
    state, value = _design_unsubmitted_value("language", entry)
    return {"declared": True, "choices": list(detail["enum"]) if detail["enum"] is not None else None,
            "fallback": state, "fallback_value": value if state in ("default", "unset") else None}


class DesignLanguageError(ValueError):
    """The design endpoint cannot take any language the preview could send."""

    def __init__(self, message, *, language, choices, declared=True, truncated=False):
        super().__init__(message)
        self.language = language
        self.choices = choices
        self.declared = declared
        # True when `choices` is only part of the server's list.
        self.truncated = truncated


class DesignLanguageSizeError(ValueError):
    """The language the preview would submit cannot be recorded in the worker response."""


def resolve_design_preview_language(descriptor, requested, hint):
    """Choose the language value to submit for one dispatch schema, or None to submit none.

    An explicit request language must be accepted by the server, and the
    endpoint must still take a language. Without one, the saved engine
    language is only a hint: it is sent when the server accepts it, and
    otherwise the server's declared default is sent explicitly (or a null
    default or unset value applies). Call only with the schema that dispatches.
    """
    requested = requested or None
    hint = hint or None
    if descriptor.get("declared") is not True:
        if requested is not None:
            raise DesignLanguageError("External TTS design endpoint takes no language.",
                                      language=requested, choices=[], declared=False)
        return None
    choices = descriptor.get("choices")

    def accepted(value):
        return isinstance(value, str) and (choices is None or value in choices)
    listed = [str(choice) for choice in choices if isinstance(choice, str) and choice] if isinstance(choices, list) else []
    if requested is not None:
        if accepted(requested):
            return requested
        raise DesignLanguageError("External TTS design endpoint does not accept the requested language.",
                                  language=requested, choices=listed)
    if hint is not None and accepted(hint):
        return hint
    fallback = descriptor.get("fallback")
    if fallback == "default":
        value = descriptor.get("fallback_value")
        return value if isinstance(value, str) and value else None
    if fallback in ("omit", "unset"):
        return None
    raise DesignLanguageError("External TTS design endpoint requires a language the preview cannot supply.",
                              language=hint, choices=listed)


def get_clone_delivery_parameters(clone_internal):
    """Schema name -> #3029 delivery field, for each field main's selected clone endpoint accepts.

    The one answer shared by the capability report (and so the editor's
    delivery box) and the clone call builder. A field counts only when the
    server declares it as free text: a string type and no choice list. (It
    either has a default or is accepted without one under the #3029 contract.)
    An alias repeating a field already accepted is left alone.
    """
    if clone_internal is None:
        return {}
    accepted = {}
    for parameter in clone_internal["extras"]:
        name = parameter["name"]
        canonical = name if name in NEW_CLONE_PARAMETERS else PARAMETER_ALIASES.get(name)
        if canonical not in NEW_CLONE_PARAMETERS or canonical in accepted.values():
            continue
        if parameter["kind"] == "str" and parameter["enum"] is None:
            accepted[name] = canonical
    return accepted


def _declared_new_clone_fields(clone_internal):
    """The accepted clone delivery fields, in contract order."""
    accepted = set(get_clone_delivery_parameters(clone_internal).values())
    return [name for name in NEW_CLONE_PARAMETERS if name in accepted]


def _get_unusable_clone_fields(clone_internal):
    """Delivery fields the clone endpoint declares but AA2 cannot fill (a choice
    list or a non-text type), in contract order, for the Setup report."""
    if clone_internal is None:
        return []
    declared = set()
    for parameter in clone_internal["extras"]:
        name = parameter["name"]
        canonical = name if name in NEW_CLONE_PARAMETERS else PARAMETER_ALIASES.get(name)
        if canonical in NEW_CLONE_PARAMETERS:
            declared.add(canonical)
    accepted = set(_declared_new_clone_fields(clone_internal))
    return [name for name in NEW_CLONE_PARAMETERS if name in declared and name not in accepted]


def get_clone_delivery_fields(url, metadata):
    """The delivery fields a clone call to this schema sends when non-empty, in
    contract order; [] when the clone endpoint is unusable. Raises ValueError
    for a schema that cannot be read. The record behind the editor's delivery
    box (external_tts_client) stores this value from every live check."""
    report, internals = _analyze_metadata(url, metadata, include_fingerprint=False)
    if report["operations"]["clone"]["status"] != "supported":
        return []
    return _declared_new_clone_fields(internals["clone"])


def get_protocol_document_bytes(document):
    """The byte size of `document` as the worker's atomic_json_write writes it.

    utils.atomic_json_write uses indent=2, ensure_ascii=False and the
    platform's line ending, so this counts the same encoding.
    """
    text = json.dumps(document, indent=2, ensure_ascii=False)
    return len(text.encode("utf-8")) + text.count("\n") * (len(os.linesep) - 1)


def get_protocol_response_bytes(fields):
    """The bytes of a worker response carrying `fields` inside the protocol envelope."""
    return get_protocol_document_bytes({"version": PROTOCOL_VERSION, "id": _PROTOCOL_ID_PLACEHOLDER, **fields})


def _get_capability_response_bytes(report):
    return get_protocol_response_bytes({"capabilities": report})


def _design_size_limited_report(design_endpoints):
    """The compact design row used when design details do not fit the worker response."""
    declared_aliases = [alias for alias in DESIGN_ENDPOINT_ALIASES if alias in design_endpoints]
    if not declared_aliases:
        return _design_analyze_operation({})[0]
    return {
        "status": "unsupported",
        "endpoint": None,
        "parameters": [],
        "missing": [],
        "error": DESIGN_REPORT_SIZE_ERROR,
        "declared_aliases": declared_aliases,
        "reason": DESIGN_REPORT_SIZE_REASON,
    }


def build_capability_report(url, metadata):
    report, internals = _build_main_capability_report(url, metadata)
    if internals is None:
        return report
    design_endpoints = _design_endpoints(metadata)
    clone_fields = _declared_new_clone_fields(internals.get("clone"))
    unusable_clone_fields = _get_unusable_clone_fields(internals.get("clone"))
    if not design_endpoints and not clone_fields and not unusable_clone_fields:
        # A v1 server keeps main's report exactly.
        return report
    design_row, _design_internal = _design_analyze_operation(design_endpoints)
    design_preview = design_row["status"] == "supported"
    extended = {"fingerprint": report["fingerprint"], "operations": {}, "unsupported_operations": [name for name in UNSUPPORTED_OPERATIONS if not (name == "design" and design_preview)]}
    for operation in ("custom", "clone"):
        row = dict(report["operations"][operation])
        supported = row["status"] == "supported"
        row["optional_parameters"] = list(clone_fields) if operation == "clone" else []
        if operation == "clone" and unusable_clone_fields:
            row["unusable_parameters"] = list(unusable_clone_fields)
        features = _empty_features(design_preview)
        delivery_fields = clone_fields if operation == "clone" else ("instruct", "speaker")
        features["per_line_instruct"] = supported and "instruct" in delivery_fields
        features["speaker_name"] = supported and "speaker" in delivery_fields
        row["features"] = features
        extended["operations"][operation] = row
    extended["operations"]["design"] = design_row
    # The budget is the response the worker actually writes. Design detail
    # never costs custom and clone their main result: it shrinks to a compact
    # counted row, and if even that does not fit, main's report goes out as is.
    if _get_capability_response_bytes(extended) > MAX_PROTOCOL_RESPONSE_BYTES:
        extended["operations"]["design"] = _design_size_limited_report(design_endpoints)
        for operation in ("custom", "clone"):
            extended["operations"][operation]["features"]["design_preview"] = False
        extended["unsupported_operations"] = list(UNSUPPORTED_OPERATIONS)
        if _get_capability_response_bytes(extended) > MAX_PROTOCOL_RESPONSE_BYTES:
            return report
    return extended


def build_design_dispatch_report(url, metadata):
    """The design row that gates a preview, read from the schema alone.

    Preview dispatch does not depend on the Setup display report, so the size
    of unrelated custom and clone diagnostics cannot hide a usable design
    endpoint. The row is compacted only when it alone exceeds the worker
    response limit, which is the one case where size prevents a preview.
    """
    try:
        _analyze_metadata(url, metadata, include_fingerprint=False)
    except ValueError as error:
        return _design_report("unknown", None, [], [], str(error))
    design_endpoints = _design_endpoints(metadata)
    row = _design_analyze_operation(design_endpoints)[0]
    if get_protocol_response_bytes({"design": row}) > MAX_PROTOCOL_RESPONSE_BYTES:
        row = _design_size_limited_report(design_endpoints)
    return row


def is_design_report_size_limited(design_row):
    """True for the compact design row that replaced details over the report size limit."""
    if not isinstance(design_row, dict):
        return False
    error = design_row.get("error")
    return (design_row.get("status") == "unsupported" and bool(design_row.get("declared_aliases"))
            and design_row.get("reason") == DESIGN_REPORT_SIZE_REASON
            and isinstance(error, str) and error.startswith(DESIGN_REPORT_SIZE_ERROR))


def design_preview_kwargs(description, sample_text, language=None, seed=-1, instruct=None, model_size=None):
    """The Designer's submission: unset optional fields are omitted (see DESIGN_UNSET_VALUES)."""
    kwargs = {"api_name": DESIGN_ENDPOINT_ALIASES[0], "description": description, "sample_text": sample_text, "seed": seed}
    for name, value in (("language", language), ("instruct", instruct), ("model_size", model_size)):
        if value is not None and value != "":
            kwargs[name] = value
    return kwargs


def _build_design_call(url, metadata, args, kwargs):
    try:
        _analyze_metadata(url, metadata, include_fingerprint=False)
    except ValueError as error:
        raise ValueError(str(error)) from error
    design_row, internal = _design_analyze_operation(_design_endpoints(metadata))
    if internal is None:
        raise ValueError(design_row["error"] or "External TTS operation is not supported by the server schema.")
    if len(args) > len(DESIGN_PARAMETERS):
        raise ValueError("External TTS submitted arguments contain an unexpected positional parameter.")
    submitted = dict(zip(DESIGN_PARAMETERS, args, strict=False))  # args may be shorter
    submitted_model_id = _MISSING
    for key, value in kwargs.items():
        if key == "api_name":
            continue
        if key == "model_id":
            submitted_model_id = value
            continue
        canonical = key if key in DESIGN_PARAMETERS else DESIGN_PARAMETER_ALIASES.get(key)
        if canonical not in DESIGN_PARAMETERS:
            raise ValueError("External TTS submitted parameters contain an unknown parameter.")
        if canonical in submitted:
            raise ValueError("External TTS submitted parameters are ambiguous.")
        submitted[canonical] = value
    policy = internal["policy"]
    values = {}
    for canonical in DESIGN_PARAMETERS:
        if canonical == "model_size":
            continue
        if canonical in submitted:
            values[canonical] = submitted[canonical]
            continue
        state, value = _design_unsubmitted_value(canonical, policy[canonical])
        if state == "missing":
            raise ValueError('External TTS submitted parameters are missing: ' + canonical)
        if state != "omit":
            values[canonical] = value
    size_parameter = internal["mapping"].get("model_size")
    model_id_parameter = internal["model_id_detail"]
    size_value = submitted.get("model_size", _MISSING)
    model_id_value = submitted_model_id
    policy_model = policy["model_size"]

    def token(value):
        return "1.7B" if value in ("1.7B", DESIGN_MODEL_ID) else value
    if size_value is not _MISSING and model_id_value is not _MISSING and token(size_value) != token(model_id_value):
        raise ValueError("External TTS submitted model identifier and model size conflict.")
    if size_parameter is not None:
        if size_value is _MISSING:
            if model_id_value == DESIGN_MODEL_ID:
                size_value = "1.7B"
            elif model_id_value is not _MISSING and size_parameter["enum"] is not None and model_id_value in size_parameter["enum"]:
                size_value = model_id_value
            elif model_id_value is _MISSING:
                mode, preview_value = _design_preview_model(size_parameter, model_id_parameter, policy_model)
                if mode not in ("default", "legacy", "omit"):
                    raise ValueError("External TTS submitted parameters are missing: model_size")
                size_value = preview_value
            else:
                raise ValueError("External TTS submitted parameters are missing: model_size")
        if size_value is not _MISSING:
            values["model_size"] = size_value
    elif model_id_parameter is not None:
        if model_id_value is _MISSING:
            if size_value is _MISSING:
                mode, preview_value = _design_preview_model(size_parameter, model_id_parameter, policy_model)
                if mode not in ("default", "legacy", "omit"):
                    raise ValueError("External TTS submitted parameters are missing: model_size")
                model_id_value = preview_value
            elif model_id_parameter["enum"] is not None and size_value in model_id_parameter["enum"]:
                model_id_value = size_value
            elif size_value in ("1.7B", DESIGN_MODEL_ID):
                model_id_value = DESIGN_MODEL_ID
            else:
                raise ValueError("External TTS model size is not supported for the server model identifier.")
    for canonical, value in values.items():
        parameter = internal["mapping"].get(canonical)
        if parameter is not None:
            _design_validate_value(value, parameter)
    if model_id_parameter is not None and model_id_value is not _MISSING:
        _design_validate_value(model_id_value, model_id_parameter)
    call_kwargs = {}
    for schema_name, marker in internal["ordered"]:
        if marker is None:
            continue
        if marker == "model_id":
            if model_id_value is not _MISSING:
                call_kwargs[schema_name] = model_id_value
            continue
        if marker in values:
            call_kwargs[schema_name] = values[marker]
    call_kwargs["api_name"] = internal["endpoint"]
    return (), call_kwargs


def build_design_preview_call(url, metadata, kwargs, *, language=None, language_hint=None):
    """Build a design preview call from the schema that dispatches it.

    Returns (args, kwargs, effective language). The language is resolved
    against this schema only, and the effective language is the value the
    call submits; None records that none is submitted (the field is absent,
    or omitted so the SDK fills its null default, or sent unset).
    Raises DesignLanguageError before any prediction when no language rule fits.
    """
    try:
        _analyze_metadata(url, metadata, include_fingerprint=False)
    except ValueError as error:
        raise ValueError(str(error)) from error
    design_row, internal = _design_analyze_operation(_design_endpoints(metadata))
    if internal is None:
        raise ValueError(design_row["error"] or "External TTS operation is not supported by the server schema.")
    send = resolve_design_preview_language(_design_language_descriptor(internal["policy"]["language"]),
                                           language, language_hint)
    submitted = {key: value for key, value in kwargs.items() if key != "language"}
    if send is not None:
        submitted["language"] = send
    call_args, call_kwargs = _build_design_call(url, metadata, (), submitted)
    detail = internal["mapping"].get("language")
    effective = None
    if detail is not None:
        # A declared non-null default is always sent explicitly; the only
        # omitted declared field has a null default, which records as None.
        sent = call_kwargs.get(detail["name"], _MISSING)
        if isinstance(sent, str) and sent:
            effective = sent
    return call_args, call_kwargs, effective


def build_compatible_call(url, metadata, args, kwargs):
    """Design calls take the design path; custom and clone calls use
    _build_main_compatible_call, which also forwards accepted #3029 clone
    delivery fields when non-empty."""
    if isinstance(args, (list, tuple)) and isinstance(kwargs, dict):
        api_name = kwargs.get("api_name")
        explicit_design = isinstance(api_name, str) and api_name in DESIGN_ENDPOINT_ALIASES
        # Without an alias only design-specific inputs select design; main
        # refuses those keys, so no call main accepts is redirected.
        inferred_design = api_name is None and any(key in kwargs for key in ("description", "sample_text"))
        if explicit_design or inferred_design:
            return _build_design_call(url, metadata, args, kwargs)
    return _build_main_compatible_call(url, metadata, args, kwargs)
