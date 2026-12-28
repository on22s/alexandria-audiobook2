"""Three UI defects from the 2026-09-14 review: designed-voice edits
duplicated the voice, dataset deletion ignored HTTP errors, and a
storage-blocked browser aborted theme initialisation."""
import asyncio
import json
import os
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from routers import voice_design as vd

STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")


class DesignedVoiceUpdate(unittest.TestCase):
    def test_failed_update_preserves_audio_and_success_keeps_assigned_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, manifest = self._save(tmp)
            filename = manifest[0]["filename"]
            audio_path = os.path.join(tmp, filename)
            preview_path = os.path.join(tmp, "previews", "p.wav")
            with open(preview_path, "wb") as fh:
                fh.write(b"new audio")
            req = vd.VoiceDesignSaveRequest(
                name="Alto", description="changed", sample_text="s",
                preview_file="p.wav", voice_id=first["voice_id"])
            with patch.object(vd, "DESIGNED_VOICES_DIR", tmp), \
                 patch.object(vd, "DESIGNED_VOICES_MANIFEST", os.path.join(tmp, "manifest.json")):
                with patch.object(vd, "_save_manifest", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        asyncio.run(vd.voice_design_save(req))
                with open(audio_path, "rb") as fh:
                    self.assertEqual(b"RIFF", fh.read())
                asyncio.run(vd.voice_design_save(req))
            with open(os.path.join(tmp, "manifest.json")) as fh:
                updated = json.load(fh)
            self.assertEqual(filename, updated[0]["filename"])
            with open(audio_path, "rb") as fh:
                self.assertEqual(b"new audio", fh.read())

    def test_failed_delete_preserves_manifest_and_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, manifest = self._save(tmp)
            path = os.path.join(tmp, manifest[0]["filename"])
            with patch.object(vd, "DESIGNED_VOICES_DIR", tmp), \
                 patch.object(vd, "DESIGNED_VOICES_MANIFEST", os.path.join(tmp, "manifest.json")), \
                 patch.object(vd, "_save_manifest", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    asyncio.run(vd.voice_design_delete(first["voice_id"]))
            self.assertTrue(os.path.exists(path))
            with open(os.path.join(tmp, "manifest.json")) as fh:
                self.assertEqual(first["voice_id"], json.load(fh)[0]["id"])

    def _save(self, tmp, **over):
        previews = os.path.join(tmp, "previews")
        os.makedirs(previews, exist_ok=True)
        with open(os.path.join(previews, "p.wav"), "wb") as fh:
            fh.write(b"RIFF")
        fields = {"name": "Alto", "description": "d", "sample_text": "s", "preview_file": "p.wav", **over}
        req = vd.VoiceDesignSaveRequest(**fields)
        with patch.object(vd, "DESIGNED_VOICES_DIR", tmp), \
             patch.object(vd, "DESIGNED_VOICES_MANIFEST", os.path.join(tmp, "manifest.json")):
            result = asyncio.run(vd.voice_design_save(req))
            with open(os.path.join(tmp, "manifest.json")) as handle:
                manifest = json.load(handle)
            return result, manifest

    def test_editing_replaces_the_entry_instead_of_appending(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, manifest = self._save(tmp)
            self.assertEqual(1, len(manifest))
            second, manifest = self._save(tmp, description="changed", voice_id=first["voice_id"])
            self.assertEqual("updated", second["status"])
            self.assertEqual(first["voice_id"], second["voice_id"])
            self.assertEqual(1, len(manifest))
            self.assertEqual("changed", manifest[0]["description"])
            # a save WITHOUT an id is still a new voice
            _, manifest = self._save(tmp)
            self.assertEqual(2, len(manifest))

    def test_unknown_id_is_refused_not_silently_appended(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(HTTPException) as ctx:
                self._save(tmp, voice_id="nope")
            self.assertEqual(404, ctx.exception.status_code)


class FrontendGuards(unittest.TestCase):
    def test_every_localstorage_access_is_wrapped(self):
        """A storage-blocked browser throws on the first bare call, and the
        theme snippet runs before anything else - so one bare call kills the
        page. Every access must sit inside a try."""
        from tests.frontend_source import build_frontend_js_dir
        joined_js = build_frontend_js_dir()
        offenders = []
        for name in ("index.html", os.path.join("js", "app-core.js"), os.path.join("js", "app-scripts.js"),
                     os.path.join("js", "app-kishirika-dataset.js"),
                     os.path.join("js", "app-kishirika-system-stats.js"),
                     os.path.join("js", "app-kishirika-preparer.js"),
                     os.path.join("js", "app-workbench.js"), os.path.join("js", "app-training.js"),
                     os.path.join("js", "app-reports.js"), os.path.join("js", "app-voicelab.js"),
                     os.path.join("js", "app-settings.js")):
            if name == os.path.join("js", "app-core.js"):
                path = str(joined_js / "app-core.js")
            else:
                path = os.path.join(STATIC, name)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            protected = set()
            if name == os.path.join("js", "app-core.js"):
                start = text.index('        function saveVoiceDraftRecord(')
                end = text.index('        function enqueueVoiceDraft(', start)
                protected.update(range(text[:start].count('\n') + 1,
                                       text[:end].count('\n') + 1))
                self.assert_voice_draft_storage_failures_are_caught(text[start:end])
            for i, line in enumerate(text.splitlines(), 1):
                if "localStorage." in line and "try" not in line and i not in protected:
                    offenders.append(f"{name}:{i}")
        self.assertEqual([], offenders)

    def assert_voice_draft_storage_failures_are_caught(self, source):
        code = r"""
const vm=require('vm'),assert=require('assert');
const source=process.argv[1],record={key:'fixture'};
for(const operation of ['saveVoiceDraftRecord','removeVoiceDraftRecord']){
 for(const failure of operation==='saveVoiceDraftRecord'?['lookup','setItem','getItem']:['lookup','getItem','removeItem']){
  const error=Error(failure),storage={setItem(){if(failure==='setItem'){throw error;}},getItem(){if(failure==='getItem'){throw error;}return JSON.stringify(record);},removeItem(){if(failure==='removeItem'){throw error;}}};
  const window={};Object.defineProperty(window,'localStorage',{get(){if(failure==='lookup'){throw error;}return storage;}});
  const ctx={window,record,error};vm.createContext(ctx);vm.runInContext('let _voiceDraftStorageError=null;'+source,ctx);
  const result=ctx[operation](record);if(operation==='saveVoiceDraftRecord'){assert.strictEqual(result,false);}
  assert(vm.runInContext('_voiceDraftStorageError===error',ctx));
 }
}
"""
        result = subprocess.run(['node', '-e', code, source], capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_dataset_delete_checks_the_response(self):
        with open(os.path.join(STATIC, "js", "app-kishirika-dataset.js"), encoding="utf-8") as handle:
            src = handle.read()
        body = src[src.index("window.dsbDeleteProject"):src.index("const dsbRowSaveStates", src.index("window.dsbDeleteProject"))]
        self.assertIn("API._handleError(res)", body)


if __name__ == "__main__":
    unittest.main()
