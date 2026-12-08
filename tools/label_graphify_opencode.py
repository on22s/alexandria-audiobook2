#!/usr/bin/env python3
"""Label Graphify communities using an OpenCode model with frequency/degree-weighted summaries.

Why this exists:
- OpenCode's free models (e.g. `opencode/deepseek-v4.1-flash-free`) must be invoked
  through the `opencode` CLI rather than raw external OpenAI clients.
- Summarizing each community by dominant file counts and highest-degree symbols
  (skipping docstring nodes) avoids alphabetical sampling bias on large multi-file
  communities.

Usage:
    graphify extract . --code-only
    python3 tools/label_graphify_opencode.py
    python3 tools/label_graphify_opencode.py --missing-only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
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

_REGENERATE_SNIPPET = """
import json
import sys
from pathlib import Path
from networkx.readwrite import json_graph
from graphify.analyze import god_nodes, surprising_connections, suggest_questions
from graphify.export import to_json
from graphify.report import generate

repo_root = Path(sys.argv[1]).resolve()
out_dir = repo_root / "graphify-out"
data = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
edges_key = "links" if "links" in data else "edges"
G = json_graph.node_link_graph(data, edges=edges_key)
analysis = json.loads((out_dir / ".graphify_analysis.json").read_text(encoding="utf-8"))
raw_labels = json.loads((out_dir / ".graphify_labels.json").read_text(encoding="utf-8"))

communities = {int(k): v for k, v in analysis["communities"].items()}
cohesion = {int(k): v for k, v in analysis["cohesion"].items()}
labels = {int(k): str(v) for k, v in raw_labels.items()}
gods = analysis.get("gods") or god_nodes(G)
surprises = analysis.get("surprises") or surprising_connections(G, communities)
questions = suggest_questions(G, communities, labels)
detection = {"files": {"code": [], "document": [], "paper": [], "image": []}, "total_words": 0}
tokens = {"input": 0, "output": 0}

report = generate(
    G,
    communities,
    cohesion,
    labels,
    gods,
    surprises,
    detection,
    tokens,
    str(repo_root),
    suggested_questions=questions,
)
(out_dir / "GRAPH_REPORT.md").write_text(report, encoding="utf-8")
wrote = to_json(G, communities, str(out_dir / "graph.json"), community_labels=labels, force=True)
if not wrote:
    raise SystemExit("graphify export.to_json refused to write graph.json")
"""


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
    existing_labels: dict[str, str] | None = None,
    missing_only: bool = False,
    max_files: int = 5,
    max_hubs: int = 12,
) -> list[tuple[str, str]]:
    nodes = {str(n["id"]): n for n in graph_data.get("nodes", []) if "id" in n}
    degrees = compute_node_degrees(graph_data)
    communities = analysis_data.get("communities", {})
    existing = existing_labels or {}

    summaries: list[tuple[str, str]] = []
    for cid, node_ids in sorted(communities.items(), key=lambda kv: int(kv[0])):
        cid_str = str(cid)
        if missing_only and not is_placeholder_label(existing.get(cid_str)):
            continue

        file_counts: Counter[str] = Counter()
        for nid in node_ids:
            node = nodes.get(str(nid))
            if node and node.get("source_file"):
                file_counts[str(node["source_file"])] += 1

        ranked_files = sorted(file_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_files]
        top_files = [f"{path}({count})" for path, count in ranked_files]

        def _is_symbol_node(nid: str, *, require_source: bool) -> bool:
            node = nodes.get(nid)
            if not node:
                return False
            label = str(node.get("label", "")).strip()
            if not label or " " in label:
                return False
            if require_source and not node.get("source_file"):
                return False
            return True

        str_nids = [str(nid) for nid in node_ids]
        symbol_nids = [nid for nid in str_nids if _is_symbol_node(nid, require_source=True)]
        if not symbol_nids:
            symbol_nids = [nid for nid in str_nids if _is_symbol_node(nid, require_source=False)]

        symbol_nids.sort(key=lambda nid: (-degrees.get(nid, 0), str(nodes[nid].get("label", nid)), nid))
        top_hubs = [str(nodes[nid].get("label", nid)) for nid in symbol_nids[:max_hubs]]

        line = f"{cid_str} ({len(node_ids)} nodes) top_files={top_files} top_hubs={top_hubs}"
        summaries.append((cid_str, line))
    return summaries


def build_labeling_prompt(batch: list[tuple[str, str]]) -> str:
    return (
        "You are naming codebase graph communities for Alexandria Audiobook2 "
        "(a FastAPI + Qwen3-TTS audiobook generator).\n"
        "For EVERY community ID listed below, `top_files` are sorted by node count "
        "(most dominant files first) and `top_hubs` are sorted by graph degree "
        "(most connected symbols first).\n"
        "Name each community based on its DOMINANT files and hubs "
        "(2-5 words, plain-language subsystem name, unique across all communities).\n"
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
    fd, tmp_name = tempfile.mkstemp(prefix=".graphify_labels.", suffix=".tmp", dir=str(labels_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, labels_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_graphify_python(
    explicit_python: str | None = None,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> Path:
    if explicit_python:
        candidate = Path(explicit_python)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise FileNotFoundError(f"--graphify-python is not an executable file: {candidate}")
        return candidate

    graphify_bin = which_fn("graphify")
    if not graphify_bin:
        raise FileNotFoundError("`graphify` executable not found on PATH; pass --graphify-python explicitly")

    bin_path = Path(graphify_bin)
    first_line = bin_path.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
    if first_line and first_line[0].startswith("#!"):
        shebang_parts = shlex.split(first_line[0][2:].strip())
        if shebang_parts:
            if Path(shebang_parts[0]).name == "env" and len(shebang_parts) >= 2:
                resolved = which_fn(shebang_parts[1])
                if resolved:
                    return Path(resolved)
            else:
                shebang_path = Path(shebang_parts[0])
                if shebang_path.is_file() and os.access(shebang_path, os.X_OK):
                    return shebang_path

    raise FileNotFoundError(
        f"Could not determine Graphify Python interpreter from {bin_path}; pass --graphify-python explicitly"
    )


def _run_opencode_batch(prompt: str, *, model: str, cwd: Path, timeout: int) -> str:
    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        raise FileNotFoundError("`opencode` CLI not found on PATH")
    proc = subprocess.run(
        [opencode_bin, "run", "-m", model, prompt],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        raise RuntimeError(f"opencode run exited with status {proc.returncode}: {detail}")
    return proc.stdout


def regenerate_graphify_outputs(repo_root: Path, graphify_python: Path) -> None:
    proc = subprocess.run(
        [str(graphify_python), "-c", _REGENERATE_SNIPPET, str(repo_root)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:500]
        raise RuntimeError(f"Failed to regenerate GRAPH_REPORT.md / graph.json: {detail}")


def run_labeling(
    repo_root: Path,
    *,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    missing_only: bool = False,
    skip_report: bool = False,
    graphify_python: str | None = None,
    dry_run: bool = False,
    batch_runner: Callable[[str], str] | None = None,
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
            f"Missing graphify outputs under {out_dir}; run `graphify extract . --code-only` first."
        )

    graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
    analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))
    existing_labels: dict[str, str] = {}
    if labels_path.is_file():
        raw_existing = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(raw_existing, dict):
            existing_labels = {str(k): str(v) for k, v in raw_existing.items()}

    summaries = build_community_summaries(
        graph_data,
        analysis_data,
        existing_labels=existing_labels,
        missing_only=missing_only,
    )

    if dry_run:
        for _, line in summaries:
            print(line)
        print(f"Dry run: {len(summaries)} community summary line(s) prepared.", file=sys.stderr)
        return existing_labels

    merged_labels = dict(existing_labels) if missing_only else {}
    runner = batch_runner or (lambda prompt: _run_opencode_batch(prompt, model=model, cwd=repo_root, timeout=timeout))

    total_batches = (len(summaries) + batch_size - 1) // batch_size if summaries else 0
    for idx in range(0, len(summaries), batch_size):
        batch = summaries[idx : idx + batch_size]
        batch_num = idx // batch_size + 1
        expected_ids = [cid for cid, _ in batch]
        prompt = build_labeling_prompt(batch)
        raw_output = runner(prompt)
        batch_labels = parse_label_response(raw_output, expected_ids)
        merged_labels.update(batch_labels)
        print(
            f"Batch {batch_num}/{total_batches}: labeled {len(batch_labels)} communities "
            f"(total {len(merged_labels)}/{len(analysis_data.get('communities', {}))})",
            flush=True,
        )

    write_labels_atomic(labels_path, merged_labels)

    duplicates = find_duplicate_labels(merged_labels)
    if duplicates:
        print(f"Warning: {len(duplicates)} duplicate community label(s) found:", file=sys.stderr)
        for name, cids in duplicates.items():
            print(f"  {name!r}: communities {cids}", file=sys.stderr)

    if not skip_report:
        python_path = resolve_graphify_python(graphify_python)
        regenerate_graphify_outputs(repo_root, python_path)
        print(f"Updated {out_dir / 'GRAPH_REPORT.md'} and {graph_path}.")

    return merged_labels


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
        "--missing-only",
        action="store_true",
        help="Keep existing curated labels and only label missing or placeholder communities",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Write .graphify_labels.json only; skip regenerating GRAPH_REPORT.md and graph.json",
    )
    parser.add_argument(
        "--graphify-python",
        default=None,
        help="Explicit path to Graphify's Python interpreter (auto-detected from `graphify` on PATH)",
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
            missing_only=args.missing_only,
            skip_report=args.skip_report,
            graphify_python=args.graphify_python,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"label_graphify_opencode: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
