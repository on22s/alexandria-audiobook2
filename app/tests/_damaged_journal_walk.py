"""Send every way to change the active book to a real app on a data folder of its own (#3884).

test_issue_3884_book_write_walk.py runs this file in a second process, because
the app reads its data folder when it is imported. Each row of WRITERS is one
way to change a file of the active book. The walk copies a small book, sends the
row and prints which files changed.

    ALEXANDRIA_DATA_DIR=<empty folder> python -m tests._damaged_journal_walk [journal as hex] [--files NAME ...]
    ... --readers sends every GET route instead (#3958)
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import wave

# A row that needs a model, an adapter, a program or a proof of an open page: the
# walk sends it to the damaged book only, where it must be refused before that.
NEEDS_MORE = None


def get_writers(token, voice_page, uids):
    """-> (name, method, url, body or files, files that change on a healthy book)."""
    revision, book = voice_page["revision"], {"book_token": voice_page["book_token"]}
    editor = {"expected_book_token": token}
    row = f"expected_book_token={token}&expected_uid={uids[1]}"
    digest = "a" * 64
    voices = {"Anna": {"type": "custom", "voice": "Ryan", "seed": "5"}}
    suggestion = {"type": "custom", "voice": "Vivian", "book_id": "demo"}
    return (
        ("edit a line", "POST", f"/api/chunks/1?{row}", {"text": "We should leave now."}, {"chunks.json"}),
        ("add a line", "POST", f"/api/chunks/1/insert?{row}", None, {"chunks.json"}),
        ("delete a line", "DELETE", f"/api/chunks/1?{row}", None, {"chunks.json"}),
        ("bring back a deleted line", "POST", "/api/chunks/restore",
         {**editor, "chunk": {"uid": uids[1], "text": "x"}, "at_index": 1, "delete_receipt": "a" * 32}, NEEDS_MORE),
        ("render a line", "POST", f"/api/chunks/1/generate?{row}", None, NEEDS_MORE),
        ("render all lines", "POST", "/api/generate_batch", {"indices": [0, 1]}, NEEDS_MORE),
        ("render all lines, fast", "POST", "/api/generate_batch_fast", {"indices": [0, 1]}, NEEDS_MORE),
        ("cancel a render that is not running", "POST", "/api/cancel_audio", None, set()),
        ("check for voice drift", "POST", "/api/chunks/drift_check", {}, NEEDS_MORE),
        ("check for outliers", "POST", "/api/chunks/outlier_check", editor, NEEDS_MORE),
        ("keep old takes", "POST", "/api/take_history_policy",
         {**editor, "expected_revision": digest, "enabled": True}, NEEDS_MORE),
        ("date order", "POST", "/api/pronunciation/date_order", {**editor, "choice": "mdy"}, {"state.json"}),
        ("pronunciation of one place", "POST", "/api/pronunciation/occurrences/save",
         {**editor, "index": 1, "expected_uid": uids[1], "revision": digest, "rules": []}, NEEDS_MORE),
        ("save the voices", "POST", "/api/voice_config/save", {**book, "revision": revision, "voices": voices},
         {"voice_config.json"}),
        ("save the voices, old page", "POST", f"/api/save_voice_config?revision={revision}&book_token={voice_page['book_token']}",
         voices, {"voice_config.json"}),
        ("fixed seeds", "POST", "/api/voice_config/seed_unseeded", {**book, "revision": revision}, NEEDS_MORE),
        ("suggested voice", "POST", "/api/suggest_voices/apply",
         {"character": "Anna", "suggestion": suggestion}, NEEDS_MORE),
        ("suggested voices", "POST", "/api/suggest_voices/apply_bulk",
         {"suggestions": {"Anna": suggestion}}, NEEDS_MORE),
        ("suggest voices", "POST", "/api/suggest_voices", {}, NEEDS_MORE),
        ("write personas", "POST", "/api/generate_personas", book, NEEDS_MORE),
        ("voice version", "POST", "/api/voices/Anna/versions",
         {**book, "version_id": "older", "config": {"type": "custom", "voice": "Ryan"}}, {"voice_config.json"}),
        ("voice candidate", "POST", "/api/voices/Anna/candidates",
         {**book, "candidate_id": "one", "config": {"type": "custom", "voice": "Ryan"}}, {"voice_config.json"}),
        ("approve a voice", "POST", "/api/voices/Anna/approval", {**book, "voice_status": "approved"},
         {"voice_config.json"}),
        ("narrator strategy", "POST", "/api/narrator/strategy", {**book, "strategy": "character"},
         {"voice_config.json"}),
        ("style from a line on", "POST", "/api/voices/Anna/style_timeline",
         {"from_index": 1, "character_style": "tired"}, {"voice_config.json"}),
        ("voice version from a line on", "POST", "/api/voices/Anna/version_timeline",
         {**book, "points": [{"from_index": 1, "version_id": "older"}]}, NEEDS_MORE),
        ("clear the voice versions", "DELETE",
         f"/api/voices/Anna/version_timeline?book_token={voice_page['book_token']}&expected_timeline_revision={digest}",
         None, NEEDS_MORE),
        ("cast of the library", "POST", "/api/voice_library/apply",
         {**book, "cast": "team", "mapping": {"Anna": "Anna"}}, {"voice_config.json"}),
        ("nicknames", "POST", "/api/character_aliases", {"Annie": "Anna"}, {"character_aliases.json"}),
        ("find nicknames", "POST", "/api/find_nicknames", None, NEEDS_MORE),
        ("build a cast list", "POST", "/api/cast_list/build", {}, NEEDS_MORE),
        ("generate the script", "POST", "/api/generate_script", {}, NEEDS_MORE),
        ("review the script", "POST", "/api/review_script", book, NEEDS_MORE),
        ("open a saved book", "POST", "/api/scripts/load", {"name": "other"},
         {"annotated_script.json", "chunks.json", "state.json"}),
        ("save the book", "POST", "/api/scripts/save", {"name": "new"}, {"scripts/new.json"}),
        ("choose an uploaded file", "POST", "/api/uploads/select", {"filename": "other.txt"}, {"state.json"}),
        ("upload a file", "POST", "/api/upload", {"files": {"file": ("new.txt", b"A new book.", "text/plain")}},
         {"state.json", "uploads/new.txt"}),
        ("roster change", "POST", "/api/character_roster/undo", {"expected_revision": digest}, NEEDS_MORE),
        ("start at a chapter", "POST", "/api/project/scope/undo", {"expected_revision": digest}, NEEDS_MORE),
        ("audiobook", "POST", "/api/merge", {}, NEEDS_MORE),
        ("audiobook with chapters", "POST", "/api/merge_m4b", {}, NEEDS_MORE),
        ("one file per chapter", "POST", "/api/export_chapters", {}, NEEDS_MORE),
        ("Audacity project", "POST", "/api/export_audacity", {}, NEEDS_MORE),
        ("read-along file", "POST", "/api/readalong/sidecar", {}, NEEDS_MORE),
        ("read-aloud EPUB", "POST", "/api/readaloud_epub", {}, NEEDS_MORE),
    )


def write_book(root):
    """A saved book in `root`: three finished lines with a recording each."""
    script = [{"speaker": "NARRATOR", "text": "The rain stopped before noon.", "instruct": "calm"},
              {"speaker": "Anna", "text": "We should go now.", "instruct": "urgent"},
              {"speaker": "NARRATOR", "text": "Nobody answered her.", "instruct": "calm"}]
    voices = {name: {"type": "custom", "voice": "Ryan", "seed": "7"} for name in ("NARRATOR", "Anna")}
    for folder in ("scripts", "uploads", "voicelines"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for name in ("demo", "other"):
        text = " ".join(entry["text"] for entry in script) + f" {name}"
        (root / "uploads" / f"{name}.txt").write_text(text, encoding="utf-8")
        (root / "scripts" / f"{name}.json").write_text(json.dumps(script[:2 if name == "other" else 3]), encoding="utf-8")
        (root / "scripts" / f"{name}.voice_config.json").write_text(json.dumps(voices), encoding="utf-8")
    rows = [{"id": i, "uid": f"{i + 1:032x}", **entry, "status": "done", "audio_path": f"voicelines/{i}.wav"}
            for i, entry in enumerate(script)]
    for row in rows:
        with wave.open(str(root / row["audio_path"]), "wb") as sound:
            sound.setparams((1, 2, 8000, 0, "NONE", None))
            sound.writeframes(b"\x00\x20\x00\xe0" * 4000)
    documents = {
        "annotated_script.json": script, "voice_config.json": voices, "chunks.json": rows,
        "state.json": {"input_file_path": str(root / "uploads" / "demo.txt"), "active_book_id": "demo",
                       "book_generation": "g1"},
        "voice_library.json": {"casts": {"team": {"members": {"Anna": {"type": "custom", "voice": "Ryan"}}}}},
        "config.json": {"llm_mode": "local", "tts": {"mode": "external", "url": "http://127.0.0.1:9"},
                        "llm_local": {"base_url": "http://127.0.0.1:9/v1", "api_key": "x", "model_name": "none"}},
    }
    for name, document in documents.items():
        (root / name).write_text(json.dumps(document), encoding="utf-8")
    return [row["uid"] for row in rows]


def get_files(root):
    """-> {path: content} of every file that says something about the book."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*"))
            if path.is_file() and not path.name.endswith(".lock")
            and path.relative_to(root).parts[0] not in ("logs", "reports", "run_history")}


def get_readers(client):
    """-> (name, url) of every GET route that stays on this computer, with a value for each part of its path."""
    values = {"index": "1", "filename": "demo.txt", "task_name": "audio", "path": "voicelines/0.wav",
              "file_path": "voicelines/0.wav", "character": "Anna", "speaker": "Anna"}
    names = [path for path, methods in client.get("/openapi.json").json()["paths"].items() if "get" in methods]
    readers = {name: re.sub(r"\{(\w+)(:\w+)?\}", lambda part: values.get(part[1], "demo"), name) for name in names
               if "thunder" not in name and "pinokio" not in name}
    return sorted({**readers, "a recording": "/voicelines/0.wav"}.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("journal", nargs="?", type=bytes.fromhex)
    parser.add_argument("--files", nargs="+")
    parser.add_argument("--readers", action="store_true")
    options = parser.parse_args()
    root = Path(os.environ["ALEXANDRIA_DATA_DIR"]).resolve()
    journal = options.journal
    template = root.with_name(root.name + "-template")
    uids = write_book(template)
    if journal is not None:
        # The next change of a healthy book deletes this copy, left by a stopped book switch (#3913).
        left = template / "retired_take_history" / f".pending-{'c' * 32}"
        left.mkdir(parents=True)
        shutil.copyfile(template / "voicelines" / "0.wav", left / "0.wav")
    shutil.copytree(template, root, dirs_exist_ok=True)

    from fastapi.testclient import TestClient
    import app
    import core
    import book_state_transaction as books
    from project_scope_exports import record_export_publication

    damaged_files = options.files or [books.JOURNAL]
    assert Path(core.DATA_DIR).resolve() == root, "the app uses another data folder"

    client = TestClient(app.app, raise_server_exceptions=False)

    def send(name, method, url, changes=(), **body):
        """Break the records, send one request and print what it did."""
        for record in damaged_files if journal is not None else ():
            (root / record).write_bytes(journal)
        before = get_files(root)
        answer = client.request(method, url, **body)
        after = get_files(root)
        print(json.dumps({"name": name, "status": answer.status_code,
                          "text": answer.text[:400] if answer.status_code != 200 or method != "GET" else "",
                          "export_record": answer.json().get("export_record") if url == "/api/workspace" else None,
                          "expected": sorted(changes or ()),
                          "changed": sorted(path for path in {*before, *after}
                                            if before.get(path) != after.get(path))}), flush=True)

    if options.readers:
        (root / "cloned_audiobook.mp3").write_bytes(b"ID3 a finished export")
        record_export_publication(root, root / "cloned_audiobook.mp3")
        for name, url in get_readers(client):
            send(name, "GET", url)
        return

    def get_fresh_writers():
        for path in get_files(root):
            (root / path).unlink()
        shutil.copytree(template, root, dirs_exist_ok=True)
        return get_writers(books.get_book_operation_token(str(root)),
                           client.get("/api/voice_config/snapshot").json(), uids)

    for index in range(len(get_fresh_writers())):
        name, method, url, body, changes = get_fresh_writers()[index]
        if changes is NEEDS_MORE and journal is None:
            continue
        send(name, method, url, changes, **(body if body and "files" in body else {"json": body}))


if __name__ == "__main__":
    main()
