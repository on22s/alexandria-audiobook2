"""Read native LM Studio inventory without assuming CLI or SSH ownership."""
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _NoNativeRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def parse_http_probe_url(url):
    """Return split HTTP(S) probe URL parts, or None for unsafe or invalid URLs."""
    if not isinstance(url, str) or not url:
        return None
    if any(ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in url):
        return None
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in ('http', 'https'):
            return None
        if (not parsed.hostname or '\\' in parsed.netloc
                or '@' in parsed.netloc or '%' in parsed.netloc):
            return None
        port = parsed.port
    except ValueError:
        return None
    if port is not None and port == 0:
        return None
    return parsed


def get_http_probe_root(base_url):
    """Return normalized HTTP(S) probe root without trailing /v1, query, or fragment."""
    parsed = parse_http_probe_url(base_url)
    if parsed is None:
        return None
    path = parsed.path.rstrip('/')
    if path.endswith('/v1'):
        path = path[:-3].rstrip('/')
    return urlunsplit((parsed.scheme.lower(), parsed.netloc, path, '', ''))


def open_no_redirect(request, timeout=5):
    """Open a probe request without following redirects.

    A redirect must never carry an Authorization header to another origin, so
    native and llama.cpp probes share this opener rather than each deciding.
    """
    target_url = request.full_url if isinstance(request, Request) else request
    if parse_http_probe_url(target_url) is None:
        raise ValueError('probe URL must use http or https with a valid host')
    return build_opener(_NoNativeRedirects()).open(request, timeout=timeout)


def get_native_model_status(document, model_name, version):
    if not isinstance(document, dict):
        return None
    models = document.get('models' if version == 1 else 'data')
    if not isinstance(models, list) or not models:
        return None
    loaded = []
    for model in models:
        if not isinstance(model, dict):
            return None
        if version == 1:
            if (model.get('type') not in ('llm', 'embedding')
                    or not isinstance(model.get('key'), str)
                    or not isinstance(model.get('publisher'), str)
                    or not isinstance(model.get('loaded_instances'), list)):
                return None
            instances = model['loaded_instances']
            for instance in instances:
                if (not isinstance(instance, dict) or not isinstance(instance.get('id'), str)
                        or not isinstance(instance.get('config'), dict)):
                    return None
                config = instance['config']
                context, parallel = config.get('context_length'), config.get('parallel')
                if (type(context) is not int or context <= 0
                        or parallel is not None and (type(parallel) is not int or parallel <= 0)):
                    return None
                if (model['type'] == 'llm' and (instance['id'] == model_name
                        or model['key'] == model_name and len(instances) == 1)):
                    loaded.append((context, parallel))
        else:
            if (model.get('object') != 'model'
                    or model.get('type') not in ('llm', 'vlm', 'embeddings')
                    or not isinstance(model.get('id'), str)
                    or not isinstance(model.get('publisher'), str)
                    or model.get('compatibility_type') not in ('gguf', 'mlx')
                    or model.get('state') not in ('loaded', 'not-loaded')):
                return None
            if model['id'] == model_name and model['state'] == 'loaded':
                # max_context_length is capacity, not the actual loaded context.
                loaded.append((None, None))
    context, parallel = loaded[0] if len(loaded) == 1 else (None, None)
    return {'runtime': 'lmstudio', 'native_api_version': version,
            'available': True, 'loaded': len(loaded) == 1,
            'context_length': context, 'parallel': parallel, 'optimized': False}


def get_lmstudio_endpoint_status(base_url, model_name, api_key=None, timeout=5, authorization=None):
    """Return positively identified native status, or None on unknown/failure.

    An explicit `authorization` is sent verbatim (it may be a non-Bearer scheme
    configured on the profile); only when absent is a bearer built from api_key.
    """
    try:
        root = get_http_probe_root(base_url)
        if root is None:
            return None
        headers = {'Accept': 'application/json'}
        if authorization:
            headers['Authorization'] = authorization
        elif api_key:
            headers['Authorization'] = 'Bearer ' + api_key
        for version in (1, 0):
            endpoint = '%s/api/v%d/models' % (root, version)
            try:
                with open_no_redirect(Request(endpoint, headers=headers),
                                      timeout=timeout) as response:
                    document = json.loads(response.read())
            except HTTPError as exc:
                if version == 1 and exc.code in (404, 405):
                    continue
                return None
            return get_native_model_status(document, model_name, version)
    except (OSError, URLError, ValueError, TypeError):
        return None
    return None
