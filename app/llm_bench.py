"""Benchmark an OpenAI-compatible LLM endpoint to find the concurrency level
(simultaneous in-flight requests) where throughput stops improving.

Single-request decoding leaves most GPUs mostly idle - the fix is sending
multiple requests at once, not making one request faster. This module finds
how many is "at once" for a given endpoint/model/hardware combination, so
review_script.py and find_nicknames.py can use real concurrency instead of
sending batches one at a time.

Standalone use: `python llm_bench.py --model <name> [--base-url ...]`
"""
import argparse
import platform
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_provider import get_effective_authorization, make_llm_client
from core import llm_timeout_seconds

import lmstudio_settings
from config_settings import load_app_config
from llm_request_budget import get_usage_count, get_usage_value
from utils import atomic_json_write, file_lock

_BENCH_SYSTEM_PROMPT = "You are a creative writing assistant."

# A few hundred words of representative dialogue-shaped text, repeated to land
# around ~4000 prompt tokens - matching the real review-batch prompt size
# measured in production (~3900-4200 prompt tokens).
_BENCH_PASSAGE = (
    "The room had gone quiet. Elena stood by the window, arms folded, "
    "watching the last light drain from the sky. \"Tell me the truth,\" she "
    "said, her voice low and controlled. Marcus could not meet her gaze. "
    "He had always been a poor liar, and they both knew it. \"There is "
    "nothing to tell,\" he said, forcing a calm he did not feel.\n"
)
_BENCH_USER_PROMPT = (
    "Continue this scene for several more paragraphs, in the same style:\n\n"
    + _BENCH_PASSAGE * 40
)

# Production review batches generate ~1500-2000 completion tokens (measured:
# "tokens: prompt=3939 completion=1564" and similar in review_responses.log).
# A short benchmark completion under-counts the GPU's decode-phase cost - a
# server limited to one generation slot at a time can look like it benefits
# from concurrency on a SHORT completion (prefill of the next request can
# overlap the current one's brief decode) while actually being neutral-to-worse
# on the LONG completions production actually sends, once decode dominates.
# Confirmed by a real regression: a 600-token benchmark wrongly picked
# concurrency=2 for a parallel=1 local server, which then ran ~2x slower
# per-batch in production than concurrency=1 - this default fixes that.
_BENCH_MAX_TOKENS = 1600


# Version 1 entries are ambiguous: a persisted concurrency==1 may be a genuine
# measurement or an unmeasured fallback that pre-fix code saved as if measured.
# Bumping the environment version invalidates every v1 entry once, so the next
# non-single-slot run re-benchmarks under v2 instead of trusting the ambiguous
# value forever. The cost is one re-measurement per
# profile; genuine v1 measurements are simply re-measured, not misused.
_CONCURRENCY_ENVIRONMENT_VERSION = 2


def _one_call(client, model, max_tokens, timeout):
    t0 = time.time()
    resp = client.with_options(timeout=timeout).chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _BENCH_SYSTEM_PROMPT},
            {"role": "user", "content": _BENCH_USER_PROMPT},
        ],
        max_tokens=max_tokens,
        temperature=0.7,
    )
    usage = getattr(resp, "usage", None)
    completion = get_usage_count(usage, "completion_tokens")
    content = (resp.choices[0].message.content or "") if getattr(resp, "choices", None) else ""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("benchmark response has no completion text")
    if get_usage_value(usage, "completion_tokens") is not None:
        if not completion:
            raise ValueError("benchmark completion_tokens must be a positive integer")
        return completion, time.time() - t0
    # Some OpenAI-compatible servers omit `usage`; estimate from the reply length
    # so the benchmark doesn't silently settle on concurrency=1 with no signal.
    return max(1, len(content) // 4), time.time() - t0


def measure_throughput(client, model, concurrency, max_tokens=_BENCH_MAX_TOKENS, timeout=180):
    """Fire `concurrency` simultaneous requests against `client`/`model`.

    Returns aggregate completion tokens/sec across the whole concurrent
    group, or None if any request failed or timed out (the caller treats
    that as "this concurrency level isn't safe here").
    """
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_one_call, client, model, max_tokens, timeout)
                   for _ in range(concurrency)]
        t_start = time.time()
        results = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                print(f"  [bench] request failed at concurrency={concurrency}: {type(e).__name__}: {e}")
                return None
        wall = time.time() - t_start
    if wall <= 0:
        return None
    total_tokens = sum(tokens for tokens, _ in results)
    return total_tokens / wall


def _measure_robust(client, model, concurrency, trials=3):
    """Median of `trials` measurements at this concurrency level.

    A single sample is too noisy to base a concurrency decision on - it's
    what let a 2x-slower-in-production setting through in testing. Returns
    None if any trial fails (same "not safe at this level" meaning as
    `measure_throughput`).
    """
    results = []
    for _ in range(trials):
        throughput = measure_throughput(client, model, concurrency)
        if throughput is None:
            return None
        results.append(throughput)
    results.sort()
    return results[len(results) // 2]


def find_optimal_concurrency(client, model, max_concurrency=16, trials=3,
                              server_parallel_limit=None, on_measurement=None):
    """Sweep concurrency 1, 2, 4, 8, 16... and return the level just before
    throughput improvement drops below 10% over the previous level, or before
    a level fails outright. Always returns at least 1.

    `server_parallel_limit`, when known (from get_lmstudio_status /
    get_remote_lmstudio_status), caps how far the sweep goes - a server can't
    truly run more concurrent generations than it's configured for, so
    benchmarking past that just measures queueing noise. If it's <= 1, the
    sweep is skipped entirely and 1 is returned immediately: this is exactly
    what would have caught the parallel=1-server regression instead of
    measuring a noisy "improvement" that didn't hold up in production.
    `on_measurement`, when supplied, reports each completed robust level
    without issuing extra requests.
    """
    if server_parallel_limit is not None and server_parallel_limit <= 1:
        return 1
    if server_parallel_limit is not None:
        max_concurrency = min(max_concurrency, server_parallel_limit)

    def measure_level(level):
        started = time.time()
        throughput = _measure_robust(client, model, level, trials)
        if on_measurement is not None:
            on_measurement(level, throughput, time.time() - started)
        return throughput

    best_level = 1
    best_throughput = measure_level(1)
    if best_throughput is None or best_throughput <= 0:
        return 1

    level = 2
    while level <= max_concurrency:
        throughput = measure_level(level)
        if throughput is None or throughput <= 0 or throughput < best_throughput * 1.10:
            break
        best_level, best_throughput = level, throughput
        level *= 2
    return best_level


def get_concurrency_environment(base_url, model_name, is_remote, ssh_alias,
                                hostname, gpu_name, backend, status):
    """Return the observed environment that a concurrency measurement belongs to."""
    return {
        "version": _CONCURRENCY_ENVIRONMENT_VERSION, "base_url": base_url, "model_name": model_name,
        "remote": is_remote, "host": ssh_alias if is_remote else hostname,
        "gpu_name": gpu_name, "backend": backend,
        "runtime": status.get("runtime", "lmstudio"),
        "loaded": status.get("loaded"), "parallel": status.get("parallel"),
        "context_length": status.get("context_length"),
        "model_path": status.get("model_path"), "model_ftype": status.get("model_ftype"),
        "build": status.get("build"), "server_alias": status.get("server_alias"),
        "reasoning_format": status.get("reasoning_format"),
    }


def _concurrency_cache_state(profile):
    return {key: profile.get(key) for key in (
        'concurrency', 'concurrency_for', 'concurrency_environment', 'concurrency_revision')}


def _invalidate_concurrency_cache(config_path, profile_key, cache_key, observed_state):
    """Retire matching qualification only on unchanged observed authority.

    A fresh revision fences older in-flight publishers even without a cached
    measurement. Unrelated qualification and numeric diagnostic data remain
    intact. The revision orders this profile's single cache slot under the
    config lock, not unobserved external server changes or config rollbacks.
    """
    try:
        with file_lock(config_path):
            config = load_app_config(config_path, for_update=True)
            profile = dict(config.get(profile_key) or {})
            if _concurrency_cache_state(profile) != observed_state:
                return
            if profile.get("concurrency_for") == cache_key:
                profile.pop("concurrency_environment", None)
            profile["concurrency_revision"] = uuid.uuid4().hex
            config[profile_key] = profile
            atomic_json_write(config, config_path, allow_nonatomic_fallback=False)
    except (OSError, TimeoutError, TypeError, ValueError):
        pass


def ensure_cached_or_benchmarked_concurrency(config_path, llm_mode, base_url, model_name,
                                              client, ssh_alias=None, max_concurrency=16,
                                              status=None, llm_config=None):
    """Return a concurrency level for (base_url, model_name).

    Reuses the cached value from config.json's llm_local/llm_remote section
    (whichever `llm_mode` selects) if it was measured against this exact
    observed environment, bounded by the caller's cap and current server limit.
    Cached measurements are retained when a temporary limit reduces usage.
    Only a valid measured sweep persists a new qualified entry. A failed
    sweep returns an unmeasured fallback 1 without writing; manual transport
    and an unavailable server likewise return without writing; a known
    single-slot server returns 1 without benchmarking or GPU probing and
    performs only the targeted qualification invalidation above, never
    saving the policy value as a measurement.

    On a cache miss, logs an environment fingerprint (hostname, GPU
    name/backend, LM Studio's actual loaded parallel/context) *before*
    benchmarking, so the decision that follows is traceable instead of a bare
    number with no explanation - this is what would have made the
    parallel=1-server regression obvious immediately instead of requiring a
    manual investigation. The server's reported `parallel` value caps the
    benchmark sweep (see find_optimal_concurrency); persists the result back
    to config.json under `file_lock`, since review_script.py/find_nicknames.py
    run as separate subprocesses that could race the main app or each other.
    Publication and policy retirement compare the initially observed cache
    state under that lock. Each successful write replaces a revision, so
    delayed work cannot overwrite or retire newer locally published evidence,
    even when the measured value/environment repeats. A superseded benchmark
    still returns its genuine measurement for its own run, without caching it.
    Ordering is best-effort when configuration persistence fails; no marker
    is claimed durable after a failed write. Failed measurements write nothing.

    `status`: an already-fetched get_lmstudio_status/get_remote_lmstudio_status
    result, if the caller already has one (e.g. from a just-run self-heal
    check via ensure_ideal_settings) - avoids a redundant SSH/subprocess
    round-trip, including when a cached measurement is reused.

    `llm_config`: the caller's bound run profile, when already selected. Manual
    transport is always serial and never measures human response latency or
    overwrites a machine concurrency measurement.
    """
    config = None
    if llm_config is None:
        config = load_app_config(config_path)
        llm_config = lmstudio_settings.get_active_llm_config({**config, "llm_mode": llm_mode})
    if llm_config.get("transport") == "manual":
        print("  Manual transport: using concurrency=1 without a machine benchmark.")
        return 1
    is_remote = lmstudio_settings.is_remote_llm(llm_mode, base_url)
    profile_key = "llm_remote" if is_remote else "llm_local"
    cache_key = f"{base_url}::{model_name}"

    if config is None:
        config = load_app_config(config_path)
    profile = config.get(profile_key) or {}
    observed_state = _concurrency_cache_state(profile)
    observed_identity = lmstudio_settings.get_benchmark_identity_key(config, profile_key)
    # The client was built from this run profile before this function was
    # called. Identity must describe the requests that client actually sends,
    # not a config edit that landed after binding (Rule 15: one answer).
    bound_identity = lmstudio_settings.get_benchmark_identity_key(
        config, profile_key, profile=llm_config, ssh_alias=ssh_alias, llm_mode=llm_mode)
    if status is None:
        # The probe must use the credentials of the profile bound to this
        # client/endpoint, not a different profile that happens to be in the
        # config file (the caller may have selected a failover endpoint).
        credentials = llm_config or profile
        status = lmstudio_settings.get_current_status(
            llm_mode, base_url, model_name, ssh_alias=ssh_alias,
            api_key=credentials.get("api_key"),
            authorization=get_effective_authorization(credentials), llm_config=credentials)
    server_parallel = status.get("parallel") if status.get("available") else None
    effective_max = max(1, min(max_concurrency, server_parallel)) if server_parallel else max(1, max_concurrency)
    if not status.get("available"):
        print("  Server status unknown (unreachable or no SSH alias configured) - "
              "defaulting to concurrency=1 rather than guessing at a safe limit.")
        return 1
    if server_parallel is not None and server_parallel <= 1:
        # Deliberate single-slot policy, not a benchmark measurement: return
        # the safe value without probing the GPU or consulting the cache as
        # evidence. Invalidate only this bound key's prior qualification so
        # a later unknown-parallel status cannot reuse it as stale evidence;
        # the policy value itself is never saved as a measurement.
        print(f"  Server reports parallel={server_parallel} for {base_url}::{model_name} - "
              f"concurrency can't help here (this is the local VRAM-safe default "
              f"unless changed), skipping benchmark.")
        _invalidate_concurrency_cache(config_path, profile_key, cache_key, observed_state)
        return 1

    hostname = platform.node()
    if is_remote:
        gpu_name, backend = lmstudio_settings.get_remote_gpu_name_and_backend(ssh_alias)
        where = f"remote via '{ssh_alias}'" if ssh_alias else "remote (no SSH alias configured)"
    else:
        gpu_name, backend = lmstudio_settings.get_gpu_name_and_backend()
        where = f"local ({hostname})"
    environment = get_concurrency_environment(
        base_url, model_name, is_remote, ssh_alias, hostname, gpu_name, backend, status)
    cached_concurrency = profile.get("concurrency")
    cached_identity = profile.get(lmstudio_settings.BENCHMARK_IDENTITY_KEY)
    if cached_identity is None and lmstudio_settings.has_valid_benchmark_environment(profile):
        # Legacy entries predate the persisted identity; their own qualified
        # section is the only identity evidence they carry.
        cached_identity = lmstudio_settings.get_benchmark_identity_key(config, profile_key)
    if (profile.get("concurrency_for") == cache_key
            and profile.get("concurrency_environment") == environment
            and (cached_identity is None or cached_identity == bound_identity)
            and isinstance(cached_concurrency, int) and not isinstance(cached_concurrency, bool)
            and cached_concurrency > 0):
        concurrency = min(cached_concurrency, effective_max)
        print(f"  Using cached concurrency={concurrency} (measured={cached_concurrency}, cap={effective_max}) "
              f"for {base_url}::{model_name}")
        return concurrency
    print(f"  Environment: {where} | GPU: {gpu_name or 'unknown'} ({backend or 'unknown backend'}) "
          f"| LM Studio: available={status.get('available')} loaded={status.get('loaded')} "
          f"parallel={status.get('parallel')} context={status.get('context_length')}")

    print(f"  Benchmarking {model_name} at {base_url} to find optimal concurrency "
          f"(cap={effective_max})...")
    level_one_throughput = []

    def _record_measurement(level, throughput, _elapsed):
        if level == 1:
            level_one_throughput.append(throughput)

    concurrency = find_optimal_concurrency(client, model_name, effective_max,
                                            server_parallel_limit=server_parallel,
                                            on_measurement=_record_measurement)
    if not level_one_throughput or level_one_throughput[0] is None or level_one_throughput[0] <= 0:
        # Success-qualified caching (cf. functools.cache): a failed
        # initial measurement is a safe fallback for this run only, never
        # a measured cache entry. Returning here skips the persistence
        # block below, so the old/unrelated profile bytes are untouched
        # and a later healthy run benchmarks again. Interruptions
        # (KeyboardInterrupt etc.) propagate out of find_optimal_concurrency
        # before this point and likewise never reach the write.
        print("  Benchmark measurement failed - using unmeasured fallback "
              "concurrency=1 for this run (not cached).")
        return 1
    print(f"  Optimal concurrency: {concurrency}")

    try:
        with file_lock(config_path):
            config = load_app_config(config_path, for_update=True)
            profile = dict(config.get(profile_key) or {})
            if (_concurrency_cache_state(profile) != observed_state
                    or lmstudio_settings.get_benchmark_identity_key(config, profile_key) != observed_identity):
                return concurrency
            profile["concurrency"] = concurrency
            profile["concurrency_for"] = cache_key
            profile["concurrency_environment"] = environment
            profile["concurrency_revision"] = uuid.uuid4().hex
            profile[lmstudio_settings.BENCHMARK_IDENTITY_KEY] = bound_identity
            config[profile_key] = profile
            atomic_json_write(config, config_path, allow_nonatomic_fallback=False)
    except (OSError, TimeoutError, TypeError, ValueError):
        # Best-effort really means best-effort. This used to catch only OSError
        # and TimeoutError, so a config the sanitizer had validated into
        # objects raised TypeError here and killed the whole run - a cache
        # write, which the next line says is optional, aborting a book.
        pass

    return concurrency


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:1234/v1")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-concurrency", type=int, default=16)
    args = parser.parse_args()

    client = make_llm_client(
        {"base_url": args.base_url, "api_key": args.api_key, "model_name": args.model},
        llm_timeout_seconds())
    print(f"Benchmarking {args.model} at {args.base_url}\n")

    def report_measurement(level, throughput, elapsed):
        status = f"{throughput:.1f} tok/s median" if throughput is not None else "FAILED"
        print(f"  concurrency={level:3d}  {status:>19s}  ({elapsed:.1f}s)")

    optimal = find_optimal_concurrency(client, args.model, args.max_concurrency,
                                       on_measurement=report_measurement)
    print(f"\nOptimal concurrency: {optimal}")


if __name__ == "__main__":
    _main()
