"""A synthetic book and a scripted model for the bracket-role tests (#2808).

Kept free of `bracket_roles` imports so the same harness runs on a commit from
before the feature: tests/fixtures/bracket_roles_default_golden.json was
written by running `get_golden()` on 8afe4e2c8. Synthetic text only (Rule 27).
"""
import json
from types import SimpleNamespace

import three_pass_generate as tp
from generate_script import LLMGenParams
from pass_quality import analyze_outer_quote_regions

# Every shape as a whole paragraph, and the shapes that must stay narration:
# a span inside a quotation, mid-sentence, at a paragraph start, two shapes in
# one paragraph, and a whole-bracket paragraph inside a multi-paragraph quote.
SOURCE = (
    "The goblin tilted its head.\n\n"
    "[Hello?]\n\n"
    "It was the only word it knew.\n\n"
    "“Stay back,” Mara said.\n\n"
    "<Over here.>\n\n"
    "Tomas looked around. “Who said that?” he asked.\n\n"
    "《Who goes?》\n\n"
    "“Only us,” Mara said. “Did it just say [Appraisal]?”\n\n"
    "【Level up】\n\n"
    "The System chimed. The System glowed. The System went dark.\n\n"
    "<Can you hear me?> the voice asked.\n\n"
    "He used [Appraisal] on it.\n\n"
    "[Hello?] <Hi.>\n\n"
    "“Wait.\n\n"
    "[Halt!]\n\n"
    "Go,” Tomas said.\n\n"
    "“Fine,” Mara said.")
CHUNK_SIZE = 6000
ATTRIBUTE_BATCH_SIZE = 5


def get_marks_rows(chunk):
    """A model reply that types every row as the quote marks do."""
    return [{"type": region["type"], "text": region["text"]}
            for region in analyze_outer_quote_regions(chunk)["regions"]]


def get_speaker(entry):
    return "MARA" if entry.get("type") == "SPOKEN" else "NARRATOR"


def make_client(segment_reply=None):
    """-> (client, requests): Step 1 answers `segment_reply` (default: the marks'
    rows of the request's chunk), Step 2 names every SPOKEN row MARA and Step 3
    writes one note. Each request's last message is kept in `requests`."""
    requests = []

    def create(**kwargs):
        message = kwargs["messages"][-1]["content"]
        requests.append(message)
        if "Assign a speaker" in message:
            batch = json.loads(message[message.rindex("\n["):])
            answer = [{"n": entry["n"], "speaker": get_speaker(entry)} for entry in batch]
        elif "Add an \"instruct\"" in message:
            batch = json.loads(message[message.rindex("\n["):])
            answer = [{"n": entry["n"], "instruct": "Calm."} for entry in batch]
        else:
            answer = segment_reply if segment_reply is not None else get_marks_rows(SOURCE)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(answer, ensure_ascii=False)),
            finish_reason="stop")], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, requests


def get_params(segmentation, **fields):
    return LLMGenParams(max_tokens=2000, temperature=0.1, segmentation=segmentation, **fields)


def run_book(segmentation, source=SOURCE, segment_reply=None, **fields):
    """-> (entries, requests) for one whole synthetic run."""
    client, requests = make_client(segment_reply)
    entries = tp.run_three_pass(client, "m", source, get_params(segmentation, **fields), CHUNK_SIZE,
                                attribute_batch_size=ATTRIBUTE_BATCH_SIZE)
    return entries, requests


def get_golden():
    """What tests/fixtures/bracket_roles_default_golden.json holds."""
    return {
        "auto": run_book("auto")[0],
        "llm": run_book("llm")[0],
        "settings_sha256": tp.three_pass_fingerprint(
            SOURCE, "m", CHUNK_SIZE, get_params("auto"))["settings_sha256"],
    }


if __name__ == "__main__":
    print(json.dumps(get_golden(), ensure_ascii=False, indent=1, sort_keys=True))
