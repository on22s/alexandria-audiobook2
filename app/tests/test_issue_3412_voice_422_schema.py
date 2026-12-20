"""Voice refusals and FastAPI request errors share HTTP 422 (#3412)."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import voices


class VoiceErrorContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = FastAPI()
        cls.api.include_router(voices.router)

    def test_only_routes_with_voice_refusals_publish_both_detail_shapes(self):
        schema = self.api.openapi()
        validation = schema["components"]["schemas"]["HTTPValidationError"]
        errors = validation["properties"]["detail"]
        self.assertEqual(errors["type"], "array")
        self.assertEqual(errors["items"], {"$ref": "#/components/schemas/ValidationError"})
        request_only = {
            "/api/voice_config/seed_unseeded", "/api/suggest_voices",
            "/api/suggest_voices/apply", "/api/suggest_voices/apply_bulk",
        }
        no_validation = {"/api/voices", "/api/voice_config/snapshot", "/api/cancel_persona"}
        for path, methods in schema["paths"].items():
            for method, operation in methods.items():
                with self.subTest(path=path, method=method):
                    responses = operation["responses"]
                    if path in no_validation:
                        self.assertNotIn("422", responses)
                        continue
                    self.assertIn("422", responses)
                    response = responses["422"]
                    self.assertEqual(response["description"], "Validation Error")
                    body = response["content"]["application/json"]["schema"]
                    if path in request_only:
                        self.assertEqual(body, {"$ref": "#/components/schemas/HTTPValidationError"})
                        continue
                    self.assertEqual(body, {
                        "type": "object",
                        "required": ["detail"],
                        "properties": {"detail": {"anyOf": [
                            {"type": "string"},
                            {"type": "array", "items": errors["items"]},
                        ]}},
                    })

    def test_missing_script_and_bad_request_keep_distinct_422_bodies(self):
        with tempfile.TemporaryDirectory() as root, TestClient(self.api) as client, \
                patch.object(voices, "SCRIPT_PATH", str(Path(root) / "annotated_script.json")), \
                patch.object(voices, "VOICE_CONFIG_PATH", str(Path(root) / "voice_config.json")):
            for response in (
                client.post("/api/narrator/strategy", json={"strategy": "global"}),
                client.get("/api/voices/Ada/state_timeline"),
                client.delete("/api/voices/Ada/candidates/demo"),
            ):
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json(), {"detail": "Generate or open an active script first"})

            for response, location in (
                (client.post("/api/narrator/strategy", json={}), ["body", "strategy"]),
                (client.delete("/api/voices/Ada/style_timeline/bad"), ["path", "from_index"]),
            ):
                self.assertEqual(response.status_code, 422, response.text)
                errors = response.json()["detail"]
                self.assertIsInstance(errors, list)
                self.assertEqual(errors[0]["loc"], location)
                self.assertIsInstance(errors[0]["msg"], str)
                self.assertIsInstance(errors[0]["type"], str)
