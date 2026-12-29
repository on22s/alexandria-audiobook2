"""The pinned gradio_client against a real local Gradio server (#2710).

gradio pins one exact gradio_client per release. The app installs the client and
only these tests need the server, so requirements.txt and
requirements-test-gradio.txt pin one each. These tests hold the pair to what the
installed gradio itself declares, then drive a real server through the app's own
external TTS path.
"""
import importlib.metadata
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from packaging.requirements import Requirement

from external_tts_client import ExternalTTSClient
import tts
from tests.xplat_native import SUITES

APP = Path(__file__).parent.parent
RATE = 24000


def get_exact_pins(text, python=None):
    python = python or f"{sys.version_info.major}.{sys.version_info.minor}"
    env = {"python_version": python, "python_full_version": f"{python}.0", "sys_platform": "linux",
           "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix"}
    pins = {}
    for line in text.splitlines():
        body = line.partition(" #")[0].strip()
        if not body or body.startswith(("#", "-")):
            continue
        req = Requirement(body)
        if req.marker and not req.marker.evaluate(env):
            continue
        specifiers = list(req.specifier)
        if len(specifiers) == 1 and specifiers[0].operator == "==":
            pins[req.name.lower().replace("_", "-")] = specifiers[0].version
    return pins


def get_declared_client_pin(requirements):
    """The exact gradio-client a gradio distribution requires, or None."""
    for requirement in requirements or ():
        match = re.fullmatch(r"gradio[-_]client\s*==\s*([^\s;]+)", requirement.strip(), re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def write_tone(path, frames, frequency):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * frequency * index / RATE)))
            for index in range(frames)))


def read_frames(path):
    with wave.open(str(path), "rb") as audio:
        return audio.getframerate(), audio.readframes(audio.getnframes())


class GradioPinPairTests(unittest.TestCase):
    def test_requirements_pin_the_client_the_pinned_gradio_declares(self):
        pins = get_exact_pins((APP / "requirements.txt").read_text(encoding="utf-8"))
        server = get_exact_pins((APP / "requirements-test-gradio.txt").read_text(encoding="utf-8"))
        self.assertNotIn("gradio", pins, "gradio keeps Pillow below 13, so the app must not install it")
        self.assertIn("gradio-client", pins)
        self.assertEqual(server["gradio"], importlib.metadata.version("gradio"))
        declared = get_declared_client_pin(importlib.metadata.requires("gradio"))
        self.assertEqual(declared, pins["gradio-client"])

    def test_workflow_client_pins_match_requirements(self):
        expected = get_exact_pins((APP / "requirements.txt").read_text(encoding="utf-8"), python="3.14")["gradio-client"]
        for name in ("external-tts-lifetime", "qwen-readalong"):
            text = "\n".join(step["run"] for step in SUITES[name]["steps"])
            with self.subTest(workflow=name):
                self.assertEqual([expected], re.findall(r"gradio_client==([^\s'\"]+)", text))

    def test_declared_client_pin_reader_rejects_other_requirements(self):
        self.assertEqual("2.5.0", get_declared_client_pin(["fastapi<1.0", "gradio-client==2.5.0"]))
        self.assertEqual("2.5.0", get_declared_client_pin(["gradio_client == 2.5.0"]))
        self.assertIsNone(get_declared_client_pin(["gradio-client>=2.0", "hf-gradio==0.4.1"]))
        self.assertIsNone(get_declared_client_pin(None))


class RealGradioServerTests(unittest.TestCase):
    """One real gradio server; the app's own subprocess SDK worker calls it."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        # gradio caches every served file under GRADIO_TEMP_DIR; keep it in
        # this class's directory so a run leaves nothing in the shared temp dir.
        cls.environment = patch.dict(os.environ, GRADIO_ANALYTICS_ENABLED="False",
                                     HF_HUB_OFFLINE="1", GRADIO_SERVER_NAME="127.0.0.1",
                                     GRADIO_TEMP_DIR=str(cls.root / "gradio-cache"))
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.calls = []
        import gradio as gr

        def generate_voice_clone(ref_audio, ref_text, text, language, use_xvector_only,
                                 model_size, max_chunk_chars, chunk_gap, seed):
            cls.calls.append(("clone", ref_text, text, language, use_xvector_only,
                              model_size, max_chunk_chars, chunk_gap, seed))
            _rate, frames = read_frames(ref_audio)
            output = cls.root / f"clone-{len(cls.calls)}.wav"
            with wave.open(str(output), "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                audio.writeframes(frames)
            return str(output), "ok"

        def generate_custom_voice(text, language, speaker, instruct, model_size, seed):
            cls.calls.append(("custom", text, language, speaker, instruct, model_size, seed))
            output = cls.root / f"custom-{len(cls.calls)}.wav"
            write_tone(output, RATE // 2, 330)
            return str(output), "ok"

        with gr.Blocks() as demo:
            audio = gr.Audio(type="filepath")
            words = [gr.Textbox() for _ in range(4)]
            flag = gr.Checkbox()
            size = gr.Dropdown(choices=["1.7B"], value="1.7B")
            numbers = [gr.Number(precision=0) for _ in range(3)]
            out_audio, status = gr.Audio(type="filepath"), gr.Textbox()
            gr.Button("clone").click(
                generate_voice_clone,
                [audio, words[0], words[1], words[2], flag, size, numbers[0], numbers[1], numbers[2]],
                [out_audio, status], api_name="generate_voice_clone")
            gr.Button("custom").click(
                generate_custom_voice, [words[0], words[1], words[2], words[3], size, numbers[0]],
                [out_audio, status], api_name="generate_custom_voice")
        cls.demo = demo
        demo.launch(prevent_thread_lock=True, quiet=True, allowed_paths=[str(cls.root)])
        cls.addClassCleanup(demo.close)
        cls.url = demo.local_url

    def setUp(self):
        self.calls.clear()
        self.engine = tts.TTSEngine({"tts": {"mode": "external", "url": self.url,
                                             "parallel_workers": 1, "external_timeout_seconds": 60}})
        self.addCleanup(self.engine.close_external)

    def test_capability_report_reads_the_real_schema(self):
        client = ExternalTTSClient(self.url, timeout=60)
        self.addCleanup(client.close)
        operations = client.get_capabilities()["operations"]
        self.assertEqual(("supported", "/generate_voice_clone"),
                         (operations["clone"]["status"], operations["clone"]["endpoint"]), operations)
        self.assertEqual(("supported", "/generate_custom_voice"),
                         (operations["custom"]["status"], operations["custom"]["endpoint"]), operations)

    def test_clone_uploads_the_reference_and_downloads_the_result(self):
        reference = self.root / "reference.wav"
        write_tone(reference, RATE // 2, 220)
        output = self.root / "clone-out.wav"
        config = {"A": {"ref_audio": str(reference), "ref_text": "Reference words.", "seed": 7}}
        self.assertTrue(self.engine.generate_clone_voice("Hello there.", "A", config, str(output)))
        self.assertEqual(1, len(self.calls))
        kind, ref_text, text, _language, xvector, model_size, chunk_chars, gap, seed = self.calls[0]
        self.assertEqual(("clone", "Reference words.", False, "1.7B", 200, 0, 7),
                         (kind, ref_text, xvector, model_size, chunk_chars, gap, seed))
        self.assertIn("Hello there", text)
        self.assertEqual(read_frames(reference), read_frames(output))

    def test_custom_voice_round_trip_publishes_the_server_audio(self):
        output = self.root / "custom-out.wav"
        config = {"A": {"voice": "Ryan", "seed": 11}}
        self.assertTrue(self.engine.generate_custom_voice("Hello there.", "", "A", config, str(output)))
        self.assertEqual(1, len(self.calls))
        self.assertEqual(("custom", "Ryan", "1.7B", 11),
                         (self.calls[0][0], self.calls[0][3], self.calls[0][5], self.calls[0][6]))
        expected = self.root / "expected.wav"
        write_tone(expected, RATE // 2, 330)
        self.assertEqual(read_frames(expected), read_frames(output))


if __name__ == "__main__":
    unittest.main()
