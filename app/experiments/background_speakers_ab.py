"""Issue #653 A/B: does the name gate cause UNKNOWN for unnamed speakers?

Phase 0 found that pass 2 never emits a descriptive speaker label in any of
six three-pass books, while the models proposed them (THE MARINER, rejected
30 times). Both gates that judge a speaker - the output check
`speaker_not_in_source` in pass_quality.validate_attribution and the roster
admission in three_pass_generate.attested_new_speakers - ask
`get_name_attestation_verdict`, which requires the label to be written
capitalised in the book. "the mariner" never is.

ARMS, everything else identical:
  base               the gates as shipped.
  admit_descriptive  the verdict additionally says "attested" for a label that is
                     descriptive in form (background_speakers.is_descriptive_label)
                     and whose description occurs in the book, e.g. THE MARINER
                     when the text says "the mariner". Invented names (FUTURE_ME,
                     SILAS DURGAN) are not descriptive in form and still fail.

  admit_described    (replaces admit_descriptive after book 1) the same, but the
                     label need not open with an article: it passes when the
                     book writes the phrase as a common noun (see
                     is_common_phrase_in_source).

THE PRODUCT GATE IS NOT CHANGED. The admit arm patches the function in this
process only (Rule 9: a guard is not relaxed in the product to measure it).

SHARED PASS 1. Both arms start from a copy of the same segmentation
checkpoint, so only pass 2 differs. That checkpoint was written under older
prompts, so its fingerprint no longer matches; the copy is re-stamped with
today's fingerprint after checking the source hash and model match and pass 1
is complete, and the original fingerprint is recorded beside the output. If
any of that fails the run stops before its first request.
"""
import argparse
from contextlib import nullcontext
import json
import os
import re
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import pass_quality                                           # noqa: E402
import roxy_alias_identity                                    # noqa: E402
import sylphiette_cast_context                                # noqa: E402
import three_pass_generate                                    # noqa: E402
from experiments.background_speakers import (                # noqa: E402
    _NUMBERED, get_loose_form, is_descriptive_label)
from experiments.provenance import provenance                 # noqa: E402
from experiments.trait_usage import get_checkpoint_usage_digest, get_usage_path, save_usage_file  # noqa: E402
from utils import file_lock                                    # noqa: E402

ARMS = ("base", "admit_descriptive", "admit_described")
_PRONOUNS = frozenset("i me my mine you your he him his she her it its we us our "
                      "they them their myself yourself himself herself".split())


def is_described_in_source(name, source_text):
    """A descriptive label whose description the book actually writes."""
    if not source_text or not is_descriptive_label(name):
        return False
    form = _NUMBERED.sub("", get_loose_form(name)).strip()
    return bool(form) and re.search(
        r"(?<!\w)" + re.escape(form) + r"(?!\w)", source_text,
        re.IGNORECASE) is not None


def is_common_phrase_in_source(name, source_text):
    """A label the book uses as a COMMON noun phrase: written lowercase at
    least once and no more often capitalised than not. EDITOR, OLD MILITARY
    MAN, PROPRIETOR - DeepSeek drops the article that is_descriptive_label
    looks for, so admit_descriptive rejected all three on the first book.
    A pronoun anywhere rules it out (FUTURE ME); a name is capitalised in the
    text and stays with get_name_attestation_verdict."""
    form = _NUMBERED.sub("", get_loose_form(name)).strip()
    words = re.findall(r"[A-Za-z']+", form)
    if not words or any(w.lower() in _PRONOUNS for w in words):
        return False
    found = re.findall(r"(?<!\w)" + r"[\s_-]+".join(map(re.escape, words))
                       + r"(?!\w)", source_text or "", re.IGNORECASE)
    lower = sum(1 for f in found if f[:1].islower())
    return lower >= 1 and lower >= len(found) - lower


def get_admitting_gate(original, admits=is_described_in_source):
    def gate(name, source_text, *args, **kwargs):
        verdict = original(name, source_text, *args, **kwargs)
        if verdict == pass_quality.NAME_ATTESTATION_ATTESTED:
            return verdict
        if admits(name, source_text):
            return pass_quality.NAME_ATTESTATION_ATTESTED
        return verdict
    return gate


def install_arm(arm):
    if arm in ("admit_descriptive", "admit_described"):
        # Patch the function the gates actually call (#2330 review F2). Both
        # gates resolve a module global: pass_quality's own name is used by
        # validate_attribution and is_attested_name, and three_pass_generate
        # imported the name for attested_new_speakers. Patching is_attested_name
        # alone (as this did before) reached neither.
        gate = get_admitting_gate(
            pass_quality.get_name_attestation_verdict,
            is_described_in_source if arm == "admit_descriptive"
            else is_common_phrase_in_source)
        pass_quality.get_name_attestation_verdict = gate
        roxy_alias_identity.get_name_attestation_verdict = gate
        three_pass_generate.get_name_attestation_verdict = gate
        sylphiette_cast_context.get_name_attestation_verdict = gate


def install_restamp(record_path):
    """Re-stamp the copied pass-1 checkpoint once, or refuse to start."""
    original_load = three_pass_generate._load_three_pass_checkpoint

    def load(output_path, fingerprint, chunk_count=None, **kwargs):
        path = three_pass_generate.three_pass_checkpoint_path(output_path)
        data = three_pass_generate.load_generation_delta_checkpoint(path)
        stored = data.get("fingerprint") or {}
        if stored.get("settings_sha256") != fingerprint.get("settings_sha256"):
            problems = [k for k in ("source_sha256", "model_name", "pipeline")
                        if stored.get(k) != fingerprint.get(k)]
            if problems or data.get("stage") != "segment" or data.get("named"):
                raise SystemExit(f"refusing to re-stamp {path}: mismatch "
                                 f"{problems}, stage={data.get('stage')}")
            with open(record_path, "w", encoding="utf-8") as handle:
                json.dump({"original_fingerprint": stored,
                           "restamped_to": fingerprint}, handle, indent=1)
            data["fingerprint"] = fingerprint
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False)
        loaded = original_load(output_path, fingerprint, chunk_count, **kwargs)
        if loaded is None:
            raise SystemExit(f"{path}: did not resume; refusing to re-segment")
        return loaded

    three_pass_generate._load_three_pass_checkpoint = load


def main(argv=None, *, capture_usage=False):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--pass1-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--capture-usage", action="store_true",
                        help="Write Pass 2 provider usage beside a fresh experiment output")
    args, passthrough = parser.parse_known_args(argv)

    capture_usage = capture_usage or args.capture_usage
    checkpoint = three_pass_generate.three_pass_checkpoint_path(args.output)
    if capture_usage:
        if not args.output.endswith(".json"):
            parser.error("usage capture requires a .json output")
        usage_path = get_usage_path(os.path.dirname(os.path.realpath(args.output)), checkpoint)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with file_lock(usage_path) if capture_usage else nullcontext():
        if capture_usage and any(os.path.lexists(path) for path in (
                args.output, checkpoint, usage_path, three_pass_generate.three_pass_manifest_path(args.output))):
            raise SystemExit("Usage capture requires a fresh output. Start with an unused output name.")
        if not os.path.exists(checkpoint):
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            # Resolve indexed deltas before copying. Their shards belong to the original path.
            data = three_pass_generate.load_generation_delta_checkpoint(args.pass1_checkpoint)
            with open(checkpoint, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False)
        with open(args.output + ".ab_provenance.json", "w", encoding="utf-8") as handle:
            json.dump(provenance(__file__, args, passthrough=passthrough), handle, indent=1)
        install_arm(args.arm)
        install_restamp(args.output + ".restamp.json")
        previous_argv = sys.argv
        sys.argv = ["three_pass_generate.py", args.source, "--output", args.output, *passthrough]
        try:
            if capture_usage:
                attempts = []
                checkpoint_digest = None

                def capture_checkpoint(document):
                    nonlocal checkpoint_digest
                    checkpoint_digest = get_checkpoint_usage_digest(checkpoint, document)

                three_pass_generate.main(attribution_attempt_sink=attempts,
                                         on_completed_checkpoint=capture_checkpoint)
                save_usage_file(usage_path, checkpoint_digest, attempts)
            else:
                three_pass_generate.main()
        finally:
            sys.argv = previous_argv


if __name__ == "__main__":
    main()
