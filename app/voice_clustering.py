"""Deterministic complete-link clustering for Voice Lab speaker identities."""

from json_depth import JSONDepthError, loads_bounded
import errno
import math
import os
from pathlib import Path
import stat

import numpy as np


OVERRIDE_VERSION = 1
MAX_CLUSTER_OVERRIDES_BYTES = 4 * 1024 * 1024


def _read_cluster_overrides_bytes(path: Path | str) -> bytes | None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("cluster overrides path must not be a symlink")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("cluster overrides path must be a regular file")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as error:
        if error.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ValueError("cluster overrides path must not be a symlink") from error
        raise
    try:
        opened_info = os.fstat(descriptor)
        if not stat.S_ISREG(opened_info.st_mode):
            raise ValueError("cluster overrides path must be a regular file")
        if opened_info.st_size > MAX_CLUSTER_OVERRIDES_BYTES:
            raise ValueError(
                f"cluster overrides file exceeds {MAX_CLUSTER_OVERRIDES_BYTES} bytes"
            )
        stream = os.fdopen(descriptor, "rb")
        descriptor = None
    finally:
        if descriptor is not None:
            os.close(descriptor)
    with stream:
        raw = stream.read(MAX_CLUSTER_OVERRIDES_BYTES + 1)
    if len(raw) > MAX_CLUSTER_OVERRIDES_BYTES:
        raise ValueError(
            f"cluster overrides file exceeds {MAX_CLUSTER_OVERRIDES_BYTES} bytes"
        )
    return raw


def _reject_nonfinite_json_constant(value: str):
    raise ValueError(f"cluster overrides JSON must not contain non-finite constant: {value}")


def _parse_finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"cluster overrides JSON must not contain non-finite number: {value}")
    return number


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"cluster overrides JSON contains duplicate key: {key}")
        result[key] = value
    return result


def _validate_override_entries(merge, split):
    for group in merge:
        if not isinstance(group, list) or len(group) < 2:
            raise ValueError("each merge override must contain at least two labels")
        if not all(isinstance(label, str) for label in group):
            raise ValueError("merge override labels must be strings")
    for pair in split:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("each split override must contain exactly two labels")
        if not all(isinstance(label, str) for label in pair):
            raise ValueError("split override labels must be strings")


def load_cluster_overrides(path: Path | str, narrator: str) -> dict:
    raw = _read_cluster_overrides_bytes(path)
    if raw is None:
        return {"merge": [], "split": []}
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("cluster overrides file is not valid UTF-8") from error
    try:
        data = loads_bounded(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
            parse_float=_parse_finite_json_float,
        )
    except (JSONDepthError, RecursionError) as error:
        raise ValueError("cluster overrides JSON is too deeply nested") from error
    if not isinstance(data, dict):
        raise ValueError("cluster overrides must be a JSON object")
    version = data.get("version")
    if type(version) is not int or version != OVERRIDE_VERSION:
        raise ValueError(f"unsupported cluster override version: {version}")
    narrators = data.get("narrators")
    if not isinstance(narrators, dict):
        raise ValueError("cluster overrides must contain a narrators object")
    override = narrators.get(narrator, {})
    if not isinstance(override, dict):
        raise ValueError(f"cluster overrides for {narrator} must be an object")
    merge = override.get("merge", [])
    split = override.get("split", [])
    if not isinstance(merge, list) or not isinstance(split, list):
        raise ValueError(f"cluster overrides for {narrator} must use merge/split lists")
    _validate_override_entries(merge, split)
    return {"merge": merge, "split": split}


def get_valid_override_labels(group, label_to_index, kind):
    """Return distinct known identities without modifying the override."""
    if not all(isinstance(label, str) for label in group):
        raise ValueError(f"{kind} override labels must be strings")
    group_set = set(group)
    if len(group_set) != len(group):
        raise ValueError(f"{kind} override labels must be distinct")
    unknown = [label for label in group if label not in label_to_index]
    if unknown:
        raise ValueError(f"unknown {kind} override label(s): {', '.join(unknown)}")
    return group_set


def cluster_voices(labels: list[str], similarities, threshold: float,
                   overrides: dict | None = None) -> tuple[list[list[int]], list[dict]]:
    """Return order-independent complete-link clusters and decision evidence."""
    if isinstance(labels, (str, bytes)) or not all(isinstance(label, str) for label in labels):
        raise ValueError("cluster labels must be strings")
    if len(set(labels)) != len(labels):
        raise ValueError("cluster labels must be unique")
    matrix = np.asarray(similarities, dtype=float)
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError("similarity matrix shape does not match labels")
    if not np.isfinite(matrix).all():
        raise ValueError("similarity matrix must contain finite values")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("similarity matrix must be symmetric")
    if (isinstance(threshold, bool)
            or not isinstance(threshold, (int, float, np.floating, np.integer))):
        raise ValueError("clustering threshold must be a finite number")
    try:
        threshold_is_finite = math.isfinite(float(threshold))
    except OverflowError as error:
        raise ValueError("clustering threshold must be a finite number") from error
    if not threshold_is_finite:
        raise ValueError("clustering threshold must be a finite number")
    label_to_index = {label: index for index, label in enumerate(labels)}
    if overrides is None:
        overrides = {"merge": [], "split": []}
    elif not isinstance(overrides, dict):
        raise ValueError("cluster overrides must be an object")
    split_overrides = overrides.get("split", [])
    merge_overrides = overrides.get("merge", [])
    if not isinstance(merge_overrides, list) or not isinstance(split_overrides, list):
        raise ValueError("cluster overrides must use merge/split lists")

    split_pairs = set()
    for pair in split_overrides:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("each split override must contain exactly two labels")
        split_pairs.add(frozenset(get_valid_override_labels(pair, label_to_index, "split")))

    clusters = [{label} for label in sorted(labels)]
    decisions = []
    for group in merge_overrides:
        if not isinstance(group, list) or len(group) < 2:
            raise ValueError("each merge override must contain at least two labels")
        group_set = get_valid_override_labels(group, label_to_index, "merge")
        if any(pair <= group_set for pair in split_pairs):
            raise ValueError("merge and split overrides conflict")
        matched = [cluster for cluster in clusters if cluster & group_set]
        merged = set().union(*matched)
        if any(pair <= merged for pair in split_pairs):
            raise ValueError("merge and split overrides conflict")
        clusters = [cluster for cluster in clusters if cluster not in matched] + [merged]
        decisions.append({"type": "manual_merge", "labels": sorted(merged)})

    # Retain the simple path for small groups and signed-zero evidence:
    # NumPy minima can select a different zero sign than Python min.
    if len(labels) <= 16 or np.any((matrix == 0) & np.signbit(matrix)):
        def blocked(left, right):
            return any(frozenset((a, b)) in split_pairs for a in left for b in right)

        while True:
            candidates = []
            for left_index in range(len(clusters)):
                for right_index in range(left_index + 1, len(clusters)):
                    left, right = clusters[left_index], clusters[right_index]
                    if blocked(left, right):
                        continue
                    cross = [matrix[label_to_index[a], label_to_index[b]]
                             for a in left for b in right]
                    minimum = float(min(cross))
                    if minimum > threshold:
                        combined = tuple(sorted(left | right))
                        candidates.append((-minimum, combined, left_index, right_index, minimum))
            if not candidates:
                break
            _negative, combined, left_index, right_index, minimum = min(candidates)
            left, right = clusters[left_index], clusters[right_index]
            decisions.append({"type": "threshold_merge", "labels": list(combined),
                              "minimum_cross_similarity": minimum, "threshold": threshold})
            clusters = [cluster for index, cluster in enumerate(clusters)
                        if index not in (left_index, right_index)] + [left | right]
            clusters.sort(key=lambda cluster: tuple(sorted(cluster)))

    else:
        # Cache complete-link minima; -inf represents inactive or forbidden pairs.
        members = {index: cluster for index, cluster in enumerate(clusters)}
        if not members:
            return [], decisions
        groups = [[label_to_index[label] for label in sorted(cluster)] for cluster in clusters]
        order = [index for group in groups for index in group]
        starts = np.cumsum([0] + [len(group) for group in groups[:-1]])
        scores = matrix[np.ix_(order, order)]
        if len(groups) != len(labels):
            scores = np.minimum.reduceat(np.minimum.reduceat(scores, starts, axis=0), starts, axis=1)
        np.fill_diagonal(scores, -np.inf)
        owner = {label: index for index, cluster in members.items() for label in cluster}
        for pair in split_pairs:
            a, b = (owner[label] for label in pair)
            scores[a, b] = scores[b, a] = -np.inf
        while len(members) > 1:
            minimum = float(scores.max())
            if not minimum > threshold:
                break
            rows, columns = np.where(np.triu(scores == minimum, k=1))
            left_index, right_index = min(zip(rows, columns),
                key=lambda pair: tuple(sorted(members[pair[0]] | members[pair[1]])))
            combined = members[left_index] | members.pop(right_index)
            members[left_index] = combined
            decisions.append({'type': 'threshold_merge', 'labels': sorted(combined),
                              'minimum_cross_similarity': minimum, 'threshold': threshold})
            scores[left_index, :] = np.minimum(scores[left_index, :], scores[right_index, :])
            scores[:, left_index] = scores[left_index, :]
            scores[right_index, :] = scores[:, right_index] = -np.inf
            scores[left_index, left_index] = -np.inf
        clusters = list(members.values())

    ordered = sorted((sorted(cluster) for cluster in clusters), key=lambda cluster: tuple(cluster))
    return [[label_to_index[label] for label in cluster] for cluster in ordered], decisions
