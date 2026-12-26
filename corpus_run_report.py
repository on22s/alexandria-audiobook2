"""Run and report only the preparer attempts owned by one corpus output directory."""
import argparse
import datetime
import errno
import json
import math
import os
from pathlib import Path
import re
import reprlib
import stat
import subprocess
import sys
import tempfile

from alexandria_run_manifest import (CorpusPairError, get_file_identity,
                                     validate_corpus_pair, write_json_atomic)
from alexandria_file_lock import acquire_exclusive_file_lock, check_lock_directory, open_lock_file
from alexandria_zip_publication import ensure_zip_family_readable

MAX_JSON_DEPTH = 100
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_METRIC_INT = 10**18
MAX_DATASET_SECONDS = 1e100
_CELL_LINEBREAKS = str.maketrans({ch: ' ' for ch in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029'})
_JSON_STRUCTURAL_TOKEN = re.compile(r'["\[\]{}]')


def _utf8_safe_text(text):
    """Escape lone surrogates so UTF-8 reports and stderr writes never fail."""
    try:
        text.encode('utf-8')
        return text
    except UnicodeEncodeError:
        return text.encode('utf-8', errors='backslashreplace').decode('utf-8')


def _is_nonempty_path_str(value):
    if not isinstance(value, str) or not value or '\x00' in value:
        return False
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def _is_finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_bounded_count(value):
    return type(value) is int and 0 <= value <= MAX_METRIC_INT


# AFTER-PY310: use Path(path).resolve(strict=strict) directly (3.13)
def _resolve_path(path, *, strict=False):
    """Normalize Python 3.10 symlink-loop RuntimeError to OSError(ELOOP)."""
    try:
        return Path(path).resolve(strict=strict)
    except RuntimeError as error:
        if 'Symlink loop' in str(error):
            raise OSError(errno.ELOOP, 'Too many levels of symbolic links', str(path)) from error
        raise


def _has_invalid_option_value(value):
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, float):
            if not math.isfinite(current):
                return True
        elif isinstance(current, dict):
            for key, item in current.items():
                if not isinstance(key, str):
                    return True
                stack.append(item)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return False


def _options_equal(actual, expected):
    stack = [(actual, expected)]
    while stack:
        left, right = stack.pop()
        if isinstance(left, bool) != isinstance(right, bool):
            return False
        if isinstance(left, dict) and isinstance(right, dict):
            if left.keys() != right.keys():
                return False
            stack.extend((left[key], right[key]) for key in left)
        elif isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                return False
            stack.extend(zip(left, right, strict=True))
        elif left != right:
            return False
    return True


def _reject_nonfinite_constant(token):
    raise ValueError(f'non-finite JSON constant: {token}')


def _parse_finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f'non-finite JSON number: {token}')
    return value


def _json_text_nesting_exceeds(text, limit):
    """Return in O(n) time and O(1) extra memory whether JSON text exceeds container nesting limit."""
    depth = 0
    in_string = False
    pos = 0
    quote = -1
    while True:
        if in_string:
            if quote < pos:
                quote = text.find('"', pos)
                if quote == -1:
                    return False
            slash = text.find('\\', pos, quote)
            if slash != -1:
                pos = slash + 2
                continue
            in_string = False
            pos = quote + 1
            continue
        match = _JSON_STRUCTURAL_TOKEN.search(text, pos)
        if match is None:
            return False
        token = match.group(0)
        pos = match.end()
        if token == '"':
            in_string = True
            quote = -1
        elif token == '{' or token == '[':
            depth += 1
            if depth > limit:
                return True
        elif depth > 0:
            depth -= 1


def _json_nesting_exceeds(value, limit):
    """Return iteratively whether container nesting in value exceeds limit."""
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            depth += 1
            if depth > limit:
                return True
            stack.extend((item, depth) for item in current.values() if isinstance(item, (dict, list)))
        elif isinstance(current, list):
            depth += 1
            if depth > limit:
                return True
            stack.extend((item, depth) for item in current if isinstance(item, (dict, list)))
    return False


def _check_regular_json_stat(info, label):
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
            or not stat.S_ISREG(info.st_mode)):
        raise ValueError(f'JSON input must be a regular file: {label}')
    if info.st_size > MAX_JSON_BYTES:
        raise ValueError(f'JSON input exceeds maximum size: {label}')


def _ensure_regular_json_path(path):
    _check_regular_json_stat(os.lstat(path), path)


def _read_regular_json_bytes(path):
    path = Path(path)
    _check_regular_json_stat(os.lstat(path), path)
    flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    fd = os.open(path, flags)
    try:
        _check_regular_json_stat(os.fstat(fd), path)
        chunks = []
        total = 0
        with os.fdopen(fd, 'rb') as stream:
            fd = -1
            while total <= MAX_JSON_BYTES:
                chunk = stream.read(min(65536, MAX_JSON_BYTES + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    finally:
        if fd >= 0:
            os.close(fd)
    if total > MAX_JSON_BYTES:
        raise ValueError(f'JSON input exceeds maximum size: {path}')
    return b''.join(chunks)


def _load_json_file(path):
    """Decode a bounded regular UTF-8 JSON file with bounded nesting and finite numbers."""
    text = _read_regular_json_bytes(path).decode('utf-8')
    if _json_text_nesting_exceeds(text, MAX_JSON_DEPTH):
        raise ValueError('JSON nesting exceeds maximum depth')
    try:
        document = json.loads(
            text,
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
        )
    except RecursionError as error:
        raise ValueError('JSON nesting exceeds maximum depth') from error
    if _json_nesting_exceeds(document, MAX_JSON_DEPTH):
        raise ValueError('JSON nesting exceeds maximum depth')
    return document


def _format_failed_target(row):
    """Render a bounded row identifier for stderr without raising on malformed rows."""
    if isinstance(row, dict) and 'audio' in row:
        audio = row['audio']
        if audio is None:
            return None
        if isinstance(audio, str):
            return _utf8_safe_text(audio)
        try:
            return _utf8_safe_text(reprlib.repr(audio))
        except ValueError:
            return '<unprintable>'
    try:
        return _utf8_safe_text(reprlib.repr(row))
    except ValueError:
        return '<unprintable>'


def get_dataset_identity(output):
    """Hash the exact exported volume set, retaining support for legacy single ZIPs."""
    with ensure_zip_family_readable(output):
        return _get_dataset_identity_locked(output)


def _get_dataset_identity_locked(output):
    output = Path(output)
    manifest = Path(str(output) + '.volumes.json')
    if not os.path.lexists(manifest):
        return get_file_identity(_resolve_path(output, strict=True))
    _ensure_regular_json_path(manifest)
    before = get_file_identity(manifest)
    document = _load_json_file(manifest)
    if not isinstance(document, dict):
        raise ValueError('invalid dataset volume manifest')
    names = document.get('volumes')
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name or '/' in name or '\\' in name or '\x00' in name
                   or not name.endswith(output.suffix)
                   or not (name == output.name or name.startswith(output.stem + '_'))
                   for name in names)
            or len(set(names)) != len(names)):
        raise ValueError('invalid dataset volume manifest')
    identities = {}
    for name in names:
        path = output.parent / name
        if _resolve_path(path, strict=True).parent != _resolve_path(output.parent, strict=True):
            raise ValueError('dataset volume is outside the output directory')
        identities[name] = get_file_identity(path)
    if get_file_identity(manifest) != before:
        raise ValueError('dataset volume manifest changed while reading')
    return {'manifest': before, 'volumes': identities}


def get_annotation_metrics(row):
    if not isinstance(row, dict):
        raise ValueError('corpus attempt row must be an object')
    summary_path = row.get('summary_path')
    if not _is_nonempty_path_str(summary_path):
        raise ValueError('invalid summary path')
    output_path = row.get('output')
    if not _is_nonempty_path_str(output_path):
        raise ValueError('invalid dataset output path')
    summary_identity = row.get('summary_identity')
    path = Path(summary_path)
    if not isinstance(summary_identity, dict):
        raise ValueError('annotation summary changed')
    _ensure_regular_json_path(path)
    if get_file_identity(path) != summary_identity:
        raise ValueError('annotation summary changed')
    dataset_identity = row.get('dataset_identity')
    if not isinstance(dataset_identity, dict) or get_dataset_identity(output_path) != dataset_identity:
        raise ValueError('dataset changed')
    document = _load_json_file(path)
    if (not isinstance(document, dict)
            or type(document.get('version')) is not int or document['version'] != 1
            or document.get('phase') != 'annotation_complete'
            or document.get('counter_scope') != 'current_attempt'):
        raise ValueError('unsupported annotation summary')
    identity = document.get('identity')
    if not isinstance(identity, dict):
        raise ValueError('unsupported annotation summary')
    for name in ('audio', 'source'):
        row_input = row.get(name)
        row_identity = row.get(name + '_identity')
        summary_input = identity.get(name)
        if (not _is_nonempty_path_str(row_input)
                or not isinstance(row_identity, dict)
                or not isinstance(summary_input, dict)
                or summary_input != row_identity
                or get_file_identity(_resolve_path(row_input, strict=True)) != summary_input):
            raise ValueError('annotation summary inputs changed or belong to another pair')
    options = identity.get('options')
    if not isinstance(options, dict):
        raise ValueError('unsupported annotation summary')
    row_options = row.get('options')
    if not isinstance(row_options, dict) or not row_options:
        raise ValueError('invalid attempt options')
    for key, value in row_options.items():
        if not isinstance(key, str) or _has_invalid_option_value(value):
            raise ValueError('invalid attempt options')
        if key not in options or not _options_equal(options[key], value):
            raise ValueError('annotation summary belongs to another invocation')
    totals = document.get('totals')
    if not isinstance(totals, dict):
        raise ValueError('invalid segment counts')
    for key in ('segments_total', 'segments_this_run', 'resumed_segments'):
        if not _is_bounded_count(totals.get(key)):
            raise ValueError('invalid segment counts')
    if totals['segments_total'] != totals['segments_this_run'] + totals['resumed_segments']:
        raise ValueError('inconsistent resumed segment counts')
    seconds = totals.get('dataset_seconds')
    if not _is_finite_number(seconds) or seconds < 0 or seconds > MAX_DATASET_SECONDS:
        raise ValueError('invalid dataset duration')
    counters = document.get('counters')
    if not isinstance(counters, dict):
        raise ValueError('invalid annotation counter')
    for key in ('llm_success', 'llm_fail', 'sanitize_changed', 'realign_events', 'reanchor_events'):
        if not _is_bounded_count(counters.get(key)):
            raise ValueError('invalid annotation counter')
    for key in ('cut_strategy', 'source_action'):
        histogram = counters.get(key)
        if not isinstance(histogram, dict) or any(not isinstance(k, str) or not _is_bounded_count(v)
                                                 for k, v in histogram.items()):
            raise ValueError('invalid annotation histogram')
    if 'source_cursor' not in document:
        raise ValueError('invalid source cursor')
    cursor = document['source_cursor']
    if cursor is not None:
        if (not isinstance(cursor, dict)
                or any(not _is_bounded_count(cursor.get(k))
                       for k in ('word', 'total_words'))):
            raise ValueError('invalid source cursor')
    return document


def save_corpus_report(index, output_dir):
    """Validate owned artifacts and replace the report, retaining every failed row."""
    if (not isinstance(index, dict)
            or type(index.get('version')) is not int or index['version'] != 1
            or not isinstance(index.get('rows'), list)):
        raise ValueError('unsupported corpus attempt index')
    run_id = index.get('run_id')
    raw_run_dir = index.get('run_dir')
    if not _is_nonempty_path_str(run_id) or not _is_nonempty_path_str(raw_run_dir):
        raise ValueError('unsupported corpus attempt index')
    output_dir = Path(output_dir)
    run_dir = _resolve_path(raw_run_dir, strict=True)
    if not run_dir.is_dir() or run_dir.parent != _resolve_path(output_dir / 'annotation_reports') or run_dir.name != run_id:
        raise ValueError('attempt index belongs to another corpus')
    def cell(value):
        return _utf8_safe_text(str(value)).replace('|', r'\|').translate(_CELL_LINEBREAKS).replace('\x00', ' ')
    lines = ['# Aggregated preparer-run report', '',
        'Corpus run: ' + cell(run_id), '',
        'Only this corpus attempt index is read. Counters describe the final successful annotation attempt; '
        'segment and audio totals include resumed checkpoint entries. Earlier failed retry counters are not included.', '',
        '| run | audio | status | segs | new/resumed | replace% | drop% | realign | re-anchor | LLM ok/fail | sanitised | dataset sec | cursor end |',
        '|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|']
    metrics, rates, warnings, failures, attempted = [], [], [], 0, 0
    for row in index['rows']:
        values = [run_id, '-', '-'] + ['-'] * 10
        try:
            if not isinstance(row, dict):
                raise ValueError('corpus attempt row must be an object')
            raw_audio = row.get('audio')
            audio_name = raw_audio if _is_nonempty_path_str(raw_audio) else None
            audio_label = Path(audio_name).name if audio_name else ''
            if audio_label in ('.', '..') or not audio_label.strip():
                audio_label = ''
            if audio_label:
                values[1] = audio_label
            if 'status' not in row:
                raise ValueError('missing row status')
            status = row['status']
            if not isinstance(status, str) or not status.strip():
                raise ValueError('invalid row status')
            values[2] = status
            if 'attempted' in row and type(row['attempted']) is not bool:
                raise ValueError('invalid row attempted flag')
            if status == 'no source match':
                if not audio_label:
                    raise ValueError('row audio must be a nonempty path string')
            else:
                attempted_flag = row.get('attempted', True)
                if attempted_flag:
                    attempted += 1
                if status != 'completed':
                    raise ValueError(status)
                if not attempted_flag:
                    raise ValueError('completed row must be attempted')
                if not audio_label:
                    raise ValueError('row audio must be a nonempty path string')
                summary_path = row.get('summary_path')
                if not _is_nonempty_path_str(summary_path):
                    raise ValueError('invalid summary path')
                if os.path.islink(summary_path):
                    raise ValueError(f'JSON input must be a regular file: {summary_path}')
                if _resolve_path(summary_path).parent != run_dir:
                    raise ValueError('summary is outside the owned run directory')
                data = get_annotation_metrics(row)
                totals, counters = data['totals'], data['counters']
                actions = counters['source_action']
                count = sum(actions.values())
                replace = 100 * actions.get('replace', 0) / count if count else 0
                dropped = 100 * sum(v for k, v in actions.items() if k.startswith('dropped')) / count if count else 0
                cursor = data['source_cursor']
                values[3:] = [totals['segments_total'], f"{totals['segments_this_run']}/{totals['resumed_segments']}",
                    f'{replace:.1f}', f'{dropped:.1f}', counters['realign_events'], counters['reanchor_events'],
                    f"{counters['llm_success']}/{counters['llm_fail']}", counters['sanitize_changed'],
                    totals['dataset_seconds'], f"{cursor['word']}/{cursor['total_words']}" if cursor else '-']
                metrics.append(data)
                rates.append((replace, dropped))
                label = cell(audio_label)
                if dropped > 20:
                    warnings.append(f'{label}: drop rate {dropped:.1f}%; inspect source/audio pairing.')
                if counters['llm_fail'] > 5:
                    warnings.append(f"{label}: {counters['llm_fail']} LLM failures.")
                if counters['realign_events'] > 10:
                    warnings.append(f"{label}: {counters['realign_events']} realign events; inspect cursor recovery.")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
            failures += 1
            message = str(error)
            if not message.startswith('failed: '):
                message = 'failed: ' + message
            values[2] = message
            print(f"FAILED: {_format_failed_target(row)}: {_utf8_safe_text(message)}", file=sys.stderr, flush=True)
        lines.append('| ' + ' | '.join(cell(v) for v in values) + ' |')
    lines += ['', '## Aggregate stats across completed pairs', '',
        f"- Total segments emitted: **{sum(d['totals']['segments_total'] for d in metrics)}**",
        f"- Total dataset audio:    **{sum(float(d['totals']['dataset_seconds']) for d in metrics):.0f}s**"]
    for offset, label in ((0, 'replace'), (1, 'drop')):
        average = sum(rate[offset] for rate in rates) / len(rates) if rates else 0
        lines.append(f'- Avg {label} rate: **{average:.1f}%**')
    for key, label in (('realign_events', 'Realign events'), ('reanchor_events', 'Re-anchor events'),
                       ('llm_fail', 'LLM failures'), ('sanitize_changed', 'LLM sanitised')):
        lines.append(f"- {label} total: **{sum(d['counters'][key] for d in metrics)}**")
    lines.append(f"- LLM ok responses: **{sum(d['counters']['llm_success'] for d in metrics)}**")
    if warnings:
        lines += ['', '## Anomalies to inspect', ''] + ['- ' + warning for warning in warnings]
    lines += ['', f'{failures} pair(s) failed; {len(metrics)} completed; {attempted} attempted.', '']
    path = output_dir / 'aggregated_report.md'
    fd, temporary = tempfile.mkstemp(prefix='.corpus-report-', dir=output_dir)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write('\n'.join(lines))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if failures:
        print(f'{failures} pair(s) failed; report: {path}', file=sys.stderr)
    return 1 if failures or not attempted else 0


def get_worker_command(repo, audio, source, output, summary, model, fallback):
    command = [str(repo / 'run_with_restart.sh'), '--audio', str(audio), '--source', str(source),
        '--model', model, '--output', str(output),
        '--summary-output', str(summary), '--chunk-size', '10.0', '--lang', 'en']
    if fallback:
        command += ['--fallback-model', fallback]
    if sys.platform == 'win32':
        app_dir = str(Path(__file__).resolve().parent / 'app')
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        from experiments.manifest import _source_probe_shell
        shell, detail = _source_probe_shell()
        if shell is None:
            raise ValueError(f'Bash is required to launch the corpus worker on Windows: {detail}')
        command[0] = (repo / 'run_with_restart.sh').as_posix()
        for option, path in (('--audio', audio), ('--source', source),
                             ('--output', output), ('--summary-output', summary)):
            command[command.index(option) + 1] = path.as_posix()
        command.insert(0, shell)
    return command


def run_corpus(repo, pairs_path, output_dir, model, fallback):
    if not isinstance(model, str) or not model.strip():
        raise ValueError('--model is required when running --pairs')
    if not _is_nonempty_path_str(model):
        raise ValueError('invalid --model value')
    fallback = fallback or None
    if fallback is not None and not _is_nonempty_path_str(fallback):
        raise ValueError('invalid --fallback value')
    pairs = _load_json_file(pairs_path)
    if not isinstance(pairs, list):
        raise ValueError('pairs must be a JSON array')
    reports = output_dir / 'annotation_reports'
    reports.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(tempfile.mkdtemp(prefix=stamp + '-', dir=reports))
    index = {'version': 1, 'run_id': run_dir.name, 'run_dir': str(run_dir), 'rows': []}
    def save_index():
        write_json_atomic(index, run_dir / 'attempts.json')
        write_json_atomic(index, output_dir / 'corpus_attempts.json')
    save_index()
    for pair in pairs:
        try:
            row_audio, source_value = validate_corpus_pair(pair)
            if not _is_nonempty_path_str(row_audio):
                raise CorpusPairError('pair audio must be a nonempty path string',
                                      _utf8_safe_text(row_audio))
            if source_value is not None and source_value != '' and not _is_nonempty_path_str(source_value):
                raise CorpusPairError('pair source must be a path string or null', row_audio)
        except CorpusPairError as error:
            safe_audio = _utf8_safe_text(error.audio) if isinstance(error.audio, str) else error.audio
            safe_error = _utf8_safe_text(str(error))
            index['rows'].append({'audio': safe_audio, 'source': None,
                                  'status': 'failed: ' + safe_error, 'attempted': False})
            print(f"FAILED: {pair!r}: {safe_error}", file=sys.stderr, flush=True)
            save_index()
            continue
        row = {'audio': row_audio, 'source': source_value, 'status': 'no source match'}
        index['rows'].append(row)
        if not source_value:
            save_index()
            continue
        row['status'] = 'pending'
        save_index()
        try:
            audio, source = _resolve_path(row_audio, strict=True), _resolve_path(source_value, strict=True)
            name = pair['output_name']
            if (not _is_nonempty_path_str(name) or '/' in name or '\\' in name
                    or Path(name).name != name or name in ('.', '..')):
                raise ValueError('unsafe pair output name')
            output, summary = output_dir / name, run_dir / (name + '.summary.json')
            row.update(audio=str(audio), source=str(source), output=str(output), summary_path=str(summary),
                audio_identity=get_file_identity(audio), source_identity=get_file_identity(source),
                options={'summary_output': str(summary), 'output': str(output), 'model': model,
                         'fallback_model': fallback, 'chunk_size': 10.0, 'lang': 'en'})
            save_index()
            command = get_worker_command(repo, audio, source, output, summary, model, fallback)
            result = subprocess.run(command, cwd=repo)
            row['worker_exit'] = result.returncode
            if result.returncode:
                raise ValueError(f'worker exit {result.returncode}')
            _ensure_regular_json_path(summary)
            row['summary_identity'] = get_file_identity(summary)
            row['dataset_identity'] = get_dataset_identity(output)
            get_annotation_metrics(row)
            row['status'] = 'completed'
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
            row['status'] = 'failed: ' + _utf8_safe_text(str(error))
        save_index()
    return save_corpus_report(index, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pairs', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--fallback')
    args = parser.parse_args()
    try:
        check_lock_directory(args.output_dir)
        output_dir = _resolve_path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fd = open_lock_file(output_dir / '.corpus.lock', 0o666, append=True)
        try:
            acquire_exclusive_file_lock(fd)
            if args.pairs:
                return run_corpus(_resolve_path(args.repo), args.pairs, output_dir, args.model, args.fallback)
            path = output_dir / 'corpus_attempts.json'
            if not os.path.lexists(path):
                raise ValueError('No owned corpus attempt index; run with --pairs and --model first')
            return save_corpus_report(_load_json_file(path), output_dir)
        finally:
            os.close(fd)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        print(f'Corpus report failed: {_utf8_safe_text(str(error))}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
