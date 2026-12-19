#!/usr/bin/env python3
"""Label Graphify communities using an OpenCode model with frequency/degree-weighted summaries.

Why this exists:
- OpenCode's free models (e.g. `opencode/deepseek-v4.1-flash-free`) must be invoked
  through the `opencode` CLI rather than raw external OpenAI clients.
- Summarizing each community by dominant file counts and highest-degree symbols
  (skipping docstring nodes) avoids alphabetical sampling bias on large multi-file
  communities.

Graphify itself regenerates GRAPH_REPORT.md and graph.json afterwards
(`graphify cluster-only`), so its edge-direction, label-reuse and membership
signature rules stay the single source of truth.

Usage:
    graphify update .
    python3 -c "import json,os;p='graphify-out/graph.json';g=json.load(open(p));g['directed']=True;json.dump(g,open(p+'.tmp','w'));os.replace(p+'.tmp',p)"
    rm graphify-out/.graphify_build_state.json
    graphify update . --force
    graphify cluster-only .
    python3 tools/label_graphify_opencode.py

Note: Graph output is a first list of callers. Confirm with grep before
relying on completeness, especially in tests that import inside functions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "opencode/deepseek-v4.1-flash-free"
DEFAULT_BATCH_SIZE = 90
DEFAULT_TIMEOUT_SECONDS = 180
_PLACEHOLDER_RE = re.compile(r"^community\s+\d+$", re.IGNORECASE)


_DIRECTED_BUILD_GUIDE = (
    "graphify update . && "
    "python3 -c \"import json,os;p='graphify-out/graph.json';g=json.load(open(p));"
    "g['directed']=True;json.dump(g,open(p+'.tmp','w'));os.replace(p+'.tmp',p)\" && "
    "rm graphify-out/.graphify_build_state.json && "
    "graphify update . --force && "
    "graphify cluster-only ."
)


def is_placeholder_label(label: str | None) -> bool:
    if not label or not label.strip():
        return True
    return bool(_PLACEHOLDER_RE.match(label.strip()))


def compute_node_degrees(graph_data: dict[str, Any]) -> Counter[str]:
    degrees: Counter[str] = Counter()
    links = graph_data.get("links")
    if links is None:
        links = graph_data.get("edges", [])
    for edge in links:
        src = edge.get("source")
        dst = edge.get("target")
        if src is not None:
            degrees[str(src)] += 1
        if dst is not None:
            degrees[str(dst)] += 1
    return degrees


def build_community_summaries(
    graph_data: dict[str, Any],
    analysis_data: dict[str, Any],
    *,
    max_files: int = 5,
    max_hubs: int = 12,
) -> list[tuple[str, str]]:
    nodes = {str(n["id"]): n for n in graph_data.get("nodes", []) if "id" in n}
    degrees = compute_node_degrees(graph_data)
    communities = analysis_data.get("communities", {})

    def _is_symbol_node(nid: str, *, require_source: bool) -> bool:
        node = nodes.get(nid)
        if not node:
            return False
        label = str(node.get("label", "")).strip()
        # Docstring nodes are sentences; symbols never contain spaces.
        if not label or " " in label:
            return False
        return not require_source or bool(node.get("source_file"))

    summaries: list[tuple[str, str]] = []
    for cid, node_ids in sorted(communities.items(), key=lambda kv: int(kv[0])):
        str_nids = [str(nid) for nid in node_ids]

        file_counts: Counter[str] = Counter()
        for nid in str_nids:
            node = nodes.get(nid)
            if node and node.get("source_file"):
                file_counts[str(node["source_file"])] += 1
        ranked_files = sorted(file_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_files]
        top_files = [f"{path}({count})" for path, count in ranked_files]

        symbol_nids = [nid for nid in str_nids if _is_symbol_node(nid, require_source=True)]
        if not symbol_nids:
            symbol_nids = [nid for nid in str_nids if _is_symbol_node(nid, require_source=False)]
        symbol_nids.sort(key=lambda nid: (-degrees.get(nid, 0), str(nodes[nid].get("label", nid)), nid))
        top_hubs = [str(nodes[nid].get("label", nid)) for nid in symbol_nids[:max_hubs]]

        summaries.append((str(cid), f"{cid} ({len(str_nids)} nodes) top_files={top_files} top_hubs={top_hubs}"))
    return summaries


def build_labeling_prompt(batch: list[tuple[str, str]]) -> str:
    return (
        "You are naming codebase graph communities for Alexandria Audiobook2 "
        "(a FastAPI + Qwen3-TTS audiobook generator).\n"
        "For EVERY community ID listed below, `top_files` are sorted by node count "
        "(most dominant files first) and `top_hubs` are sorted by graph degree "
        "(most connected symbols first).\n"
        "Name each community based on its DOMINANT files and hubs: a 2-5 word, "
        "Title Case, plain-language subsystem name, unique across all communities.\n"
        "Output ONLY valid raw JSON mapping string community ID -> name "
        "(no markdown fences, no commentary).\n\n"
        + "\n".join(line for _, line in batch)
    )


def parse_label_response(raw_stdout: str, expected_ids: list[str]) -> dict[str, str]:
    text = raw_stdout.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Model output did not contain a JSON object: {text[:300]!r}")
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model output JSON was invalid: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON must be an object mapping community IDs to names")

    normalized: dict[str, str] = {}
    for key, value in parsed.items():
        if not isinstance(value, str):
            raise ValueError(f"Community {key!r} label must be a string, got {type(value).__name__}")
        cleaned = " ".join(value.split())
        if is_placeholder_label(cleaned):
            raise ValueError(f"Community {key!r} received empty or placeholder label: {value!r}")
        normalized[str(key)] = cleaned

    missing = [cid for cid in expected_ids if cid not in normalized]
    if missing:
        raise ValueError(f"Model omitted {len(missing)} community ID(s): {missing[:10]}")
    return {cid: normalized[cid] for cid in expected_ids}


def find_duplicate_labels(labels: dict[str, str]) -> dict[str, list[str]]:
    by_name: dict[str, list[str]] = {}
    for cid, name in sorted(labels.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0]):
        by_name.setdefault(name, []).append(cid)
    return {name: cids for name, cids in by_name.items() if len(cids) > 1}


def write_labels_atomic(labels_path: Path, labels: dict[str, str]) -> None:
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(labels, indent=2, ensure_ascii=False) + "\n"
    # mkstemp creates 0600; keep the existing file's mode (or a normal 0644).
    try:
        mode = stat.S_IMODE(labels_path.stat().st_mode)
    except FileNotFoundError:
        mode = 0o644
    fd, tmp_name = tempfile.mkstemp(prefix=".graphify_labels.", suffix=".tmp", dir=str(labels_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, labels_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_opencode_batch(prompt: str, *, model: str, cwd: Path, timeout: int) -> str:
    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        raise FileNotFoundError("`opencode` CLI not found on PATH")
    # The prompt goes over stdin: a 90-community batch is ~40 KB, past the
    # Windows command-line limit, and stdin keeps it out of the process list.
    proc = subprocess.run(
        [opencode_bin, "run", "-m", model],
        input=prompt,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        raise RuntimeError(f"opencode run exited with status {proc.returncode}: {detail}")
    return proc.stdout


def _run_graphify_cluster_only(repo_root: Path) -> None:
    graphify_bin = shutil.which("graphify")
    if not graphify_bin:
        raise FileNotFoundError("`graphify` CLI not found on PATH")
    proc = subprocess.run(
        [graphify_bin, "cluster-only", str(repo_root), "--no-viz"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:500]
        raise RuntimeError(f"graphify cluster-only exited with status {proc.returncode}: {detail}")


def refresh_graphify_outputs(
    repo_root: Path,
    labels: dict[str, str],
    *,
    cluster_only_runner: Callable[[Path], None] | None = None,
) -> None:
    """Have Graphify regenerate its outputs around the new labels, then verify they survived.

    `.graphify_labels.json.sig` records which members each label was written
    for. A sig left over from an earlier clustering makes `cluster-only` treat
    the new labels as stale and replace them with hub names. Removing it puts
    Graphify on its "equal community count keeps every label" path, and
    `cluster-only` then writes a fresh sig for the current membership.
    """
    out_dir = repo_root / "graphify-out"
    labels_path = out_dir / ".graphify_labels.json"
    (out_dir / ".graphify_labels.json.sig").unlink(missing_ok=True)

    (cluster_only_runner or _run_graphify_cluster_only)(repo_root)

    kept = json.loads(labels_path.read_text(encoding="utf-8"))
    replaced = sorted(
        (cid for cid, name in labels.items() if kept.get(cid) != name),
        key=lambda cid: int(cid) if cid.isdigit() else cid,
    )
    if replaced:
        raise RuntimeError(
            f"graphify cluster-only replaced {len(replaced)} of {len(labels)} label(s) "
            f"(communities changed during re-clustering): {replaced[:10]}. Re-run this script."
        )


def run_labeling(
    repo_root: Path,
    *,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    skip_report: bool = False,
    dry_run: bool = False,
    batch_runner: Callable[[str], str] | None = None,
    cluster_only_runner: Callable[[Path], None] | None = None,
) -> dict[str, str]:
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if timeout < 1:
        raise ValueError("--timeout must be at least 1")

    out_dir = repo_root / "graphify-out"
    graph_path = out_dir / "graph.json"
    analysis_path = out_dir / ".graphify_analysis.json"
    labels_path = out_dir / ".graphify_labels.json"
    if not graph_path.is_file() or not analysis_path.is_file():
        raise FileNotFoundError(
            f"Missing graphify outputs under {out_dir}; build a directed graph first with: "
            f"`{_DIRECTED_BUILD_GUIDE}`"
        )

    graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
    analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))
    summaries = build_community_summaries(graph_data, analysis_data)

    if dry_run:
        for _, line in summaries:
            print(line)
        print(f"Dry run: {len(summaries)} community summary line(s) prepared.", file=sys.stderr)
        return {}

    runner = batch_runner or (lambda prompt: _run_opencode_batch(prompt, model=model, cwd=repo_root, timeout=timeout))
    labels: dict[str, str] = {}
    total_batches = (len(summaries) + batch_size - 1) // batch_size
    for idx in range(0, len(summaries), batch_size):
        batch = summaries[idx : idx + batch_size]
        batch_labels = parse_label_response(runner(build_labeling_prompt(batch)), [cid for cid, _ in batch])
        labels.update(batch_labels)
        print(
            f"Batch {idx // batch_size + 1}/{total_batches}: labeled {len(batch_labels)} communities "
            f"(total {len(labels)}/{len(summaries)})",
            flush=True,
        )

    # Nothing is written until every batch succeeded, so a failed run leaves
    # the previous labels in place.
    write_labels_atomic(labels_path, labels)

    duplicates = find_duplicate_labels(labels)
    if duplicates:
        print(f"Warning: {len(duplicates)} duplicate community label(s) found:", file=sys.stderr)
        for name, cids in duplicates.items():
            print(f"  {name!r}: communities {cids}", file=sys.stderr)

    if not skip_report:
        refresh_graphify_outputs(repo_root, labels, cluster_only_runner=cluster_only_runner)
        print(f"Updated {out_dir / 'GRAPH_REPORT.md'} and {graph_path}.")
    return labels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label Graphify communities via OpenCode using file-frequency and degree-weighted summaries."
    )
    parser.add_argument("repo", nargs="?", default=".", help="Repository root containing graphify-out/ (default: .)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenCode model ID (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Communities per OpenCode call (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-batch OpenCode timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Write .graphify_labels.json only; skip `graphify cluster-only` regeneration",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print weighted community summaries without calling OpenCode or writing files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_labeling(
            Path(args.repo).resolve(),
            model=args.model,
            batch_size=args.batch_size,
            timeout=args.timeout,
            skip_report=args.skip_report,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"label_graphify_opencode: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
