import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from fastapi import HTTPException
from adapter_checkpoint_transaction import save_lora_preview_signature
from lora_evidence import get_lora_preview_generation
from routers import lora
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_review
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
import evaluation_reviews
from voice_manifest import validate_adapter_name
from tests.test_support import can_symlink, skip_unless_symlink


class LoraAdapterLocationTests(unittest.TestCase):
    def test_review_storage_uses_same_adapter_component_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            for identity in ('voice#one&two%three', 'Voice One', '声'):
                validate_adapter_name(identity)
                self.assertEqual([], evaluation_reviews.list_reviews(tmp, identity))
                self.assertEqual(Path(tmp) / (identity + '.json'),
                                 Path(evaluation_reviews._store_path(tmp, identity)))
            foreign_identity = 'voice#one?two%three'
            validate_adapter_name(foreign_identity)
            self.assertEqual(Path(tmp) / (foreign_identity + '.json'),
                             Path(evaluation_reviews._store_path(tmp, foreign_identity)))
            for identity in ('', '.', '..', '../voice', 'voice/other', 'voice\\other', 'voice\0other'):
                with self.subTest(identity=identity):
                    with self.assertRaises(ValueError):
                        validate_adapter_name(identity)
                    with self.assertRaises(evaluation_reviews.ReviewError):
                        evaluation_reviews._store_path(tmp, identity)

    def test_list_and_cached_preview_encode_user_and_builtin_adapter_identity(self):
        for builtin in (False,True):
            with self.subTest(builtin=builtin),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);models=root/'models';models.mkdir();builtins=root/'builtin';builtins.mkdir()
                identity='voice#one&two%three'
                folder=(builtins if builtin else models)/identity;folder.mkdir()
                sf.write(folder/'preview_sample.wav',np.full(2400,.1),24000)
                row={'id':identity,'builtin':builtin}
                manifest=models/'manifest.json';manifest.write_text(json.dumps([] if builtin else [row]))
                for name,value in (('LORA_MODELS_DIR',str(models)),('LORA_MODELS_MANIFEST',str(manifest)),
                                   ('BUILTIN_LORA_DIR',str(builtins)),('EVALUATION_REVIEWS_DIR',str(root/'reviews'))):
                    stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_promotion, pursena_lora_review, pursena_lora_serving),name,value))
                stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_serving),'_load_builtin_lora_manifest',return_value=[row] if builtin else []))
                stack.enter_context(patch.object(pursena_lora_serving,'_load_voice_library',return_value={'favorites':[]}))
                self.assertIsNone(asyncio.run(lora.lora_list_models())[0]['preview_audio_url'])
                save_lora_preview_signature(folder / 'preview_sample.wav', get_lora_preview_generation(folder))
                listed=asyncio.run(lora.lora_list_models());cached=asyncio.run(lora.lora_preview(identity))
                self.assertEqual('cached', cached['status'])
                prefix='/builtin_lora/' if builtin else '/lora_models/'
                expected=prefix+'voice%23one%26two%25three/preview_sample.wav'
                self.assertEqual(expected,listed[0]['preview_audio_url'])
                self.assertEqual(expected,cached['audio_url'])
                if can_symlink():
                    preview = folder / 'preview_sample.wav'
                    outside = preview.rename(root / 'outside.wav')
                    preview.symlink_to(outside)
                    self.assertIsNone(asyncio.run(lora.lora_list_models())[0]['preview_audio_url'])
                    with patch.object(pursena_lora_serving, 'check_global_gpu_lock',
                                      side_effect=RuntimeError('cache miss')):
                        with self.assertRaisesRegex(RuntimeError, 'cache miss'):
                            asyncio.run(lora.lora_preview(identity))

    @skip_unless_symlink
    def test_listing_cannot_inspect_symlinked_adapter_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp,tempfile.TemporaryDirectory() as outside,ExitStack() as stack:
            root=Path(tmp);other=Path(outside)
            manifest=root/'manifest.json';manifest.write_text('[{"id":"voice"}]')
            (root/'voice').symlink_to(other,target_is_directory=True)
            sf.write(other/'preview_sample.wav',np.full(2400,.1),24000)
            (other/'.checkpoint_swap.json').write_text('{"operation":"outside"}')
            before={p.name:p.read_bytes() for p in other.iterdir()}
            for name,value in (('LORA_MODELS_DIR',tmp),('LORA_MODELS_MANIFEST',str(manifest)),
                               ('EVALUATION_REVIEWS_DIR',str(root/'reviews'))):
                stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_promotion, pursena_lora_review, pursena_lora_serving),name,value))
            stack.enter_context(patch_family((lora, pursena_lora_catalog, pursena_lora_serving),'_load_builtin_lora_manifest',return_value=[]))
            stack.enter_context(patch.object(pursena_lora_serving,'_load_voice_library',return_value={'favorites':[]}))
            journal=stack.enter_context(patch_family((lora, pursena_lora_promotion, pursena_lora_serving),'_get_checkpoint_swap_journal',wraps=lora._get_checkpoint_swap_journal))
            with self.assertRaises(HTTPException) as raised:asyncio.run(lora.lora_list_models())
            self.assertEqual(400,raised.exception.status_code);journal.assert_not_called()
            self.assertEqual(before,{p.name:p.read_bytes() for p in other.iterdir()})
