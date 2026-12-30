"""Source spelling and normalized word indices stay parallel through real alignment."""
import json
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import alexandria_alignment as alignment
import alexandria_compare as compare
from tests.test_preparer_run_state import preparer
from alexandria_run_manifest import get_run_identity
from tests.refactor_patch_helpers import patch_family
import zanoba_preparer_annotation
import zanoba_preparer_runtime


class SourceWordListTests(unittest.TestCase):
    def test_expanded_source_tokens_keep_individual_indices_and_original_spelling(self):
        cases = [('Carrigdon&Rudge, waited.', ['Carrigdon','&','Rudge,','waited.'],['carrigdon','and','rudge','waited']),
                 ('Mr.Smith', ['Mr.','Smith'],['mr','smith']),
                 ('FACTS...WERE...THEY', ['FACTS...','WERE...','THEY'],['facts','were','they']),
                 ('*word*and&word', ['*word*and','&','word'],['wordand','and','word']),
                 ('“I’m” twenty-minute Dr. & Bob', ['“I’m”','twenty','minute','Dr.','&','Bob'],["i'm",'twenty','minute','doctor','and','bob'])]
        for source, expected_display, expected_match in cases:
            with self.subTest(source=source):
                self.assertEqual((expected_display,expected_match),alignment.get_source_word_lists(source))
        self.assertEqual(([],[]),alignment.get_source_word_lists('... --- !'))

    def test_curly_quoted_honorifics_followed_by_punctuation_and_words_map_cleanly(self):
        # #4555: honorific expansion consumes the abbreviation period before
        # a closing curly quote; get_source_word_lists must map every piece 1:1.
        cases = (
            ('\u2018Mr.\u2019\u2026then', ['\u2018Mr.\u2019\u2026', 'then'], ["'mister'", 'then']),
            ('\u2018Dr.\u2019/\u2018Mr.\u2019', ['\u2018Dr.\u2019/', '\u2018Mr.\u2019'], ["'doctor'", "'mister'"]),
            ('\u2018Mr.\u2019s\u2026then', ['\u2018Mr.\u2019s\u2026', 'then'], ["'mister's", 'then']),
            ('\u2018Mr.\u2019...then', ['\u2018Mr.\u2019...', 'then'], ["'mister'", 'then']),
            ('...Mr.\u2019...then', ['...Mr.\u2019...', 'then'], ["mister'", 'then']),
            ('\u2018Mrs.\u2019!hello', ['\u2018Mrs.\u2019!', 'hello'], ["'missus'", 'hello']),
            ('\u2018*Mr.*\u2019\u2026then', ['\u2018*Mr.*\u2019\u2026', 'then'], ["'mister'", 'then']),
            ('\u2018Ms.\u2019&\u2018Jr.\u2019', ['\u2018Ms.\u2019', '&', '\u2018Jr.\u2019'], ["'miss'", 'and', "'junior'"]),
            ('\u2018M\u00adr.\u2019\u2026then', ['\u2018M\u00adr.\u2019\u2026', 'then'], ["'mister'", 'then']),
            ('A\u0130B', ['A\u0130', 'B'], ['ai', 'b']),
        )
        for source, expected_display, expected_match in cases:
            with self.subTest(source=source):
                self.assertEqual((expected_display, expected_match), alignment.get_source_word_lists(source))

    def test_actual_compare_writes_the_complete_source_passage_on_accept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'book.txt';source.write_text('Carrigdon&Rudge, waited beside the river.')
            script=root/'book.jsonl';output=root/'corrected.jsonl'
            script.write_text(json.dumps({'text':'Carrigdon and Rudge waited beside the river',
                                          'audio_filepath':'sample.wav','start':0,'end':3.5})+'\n')
            with patch.object(sys,'argv',['compare','--jsonl',str(script),'--source',str(source),
                                         '--output',str(output),'--no-auto-anchor','--review-all']), \
                 patch('builtins.input',side_effect=['a','q']) as answer,redirect_stdout(io.StringIO()):
                compare.main()
            self.assertEqual(1,answer.call_count)
            self.assertEqual('Carrigdon & Rudge, waited beside the river.',json.loads(output.read_text())['text'])

    def test_guided_chunking_exits_with_the_named_source_refusal(self):
        # L4 rev1: load_epub now raises the named refusal, so guided chunking
        # must report it and exit non-zero instead of a traceback (#2448).
        # Use the module and class the preparer itself imported.
        refusal = preparer.alignment.EpubMarkupRefusal(
            "EPUB resource is UTF-32 encoded, which EPUB 3.3 does not allow: "
            "'ch1.xhtml'")
        with patch.object(preparer.alignment, 'load_source', side_effect=refusal), \
             self.assertRaises(SystemExit) as caught:
            preparer._build_source_state('book.epub', no_auto_anchor=True)
        self.assertIn('UTF-32', str(caught.exception))
        self.assertNotEqual(0, caught.exception.code)

    def test_source_state_matches_whole_normalized_passage_without_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'book.txt'
            source.write_text('Carrigdon&Rudge, waited beside the river.')
            state=preparer._build_source_state(str(source),no_auto_anchor=True)
            words=alignment.to_words('Carrigdon and Rudge waited beside the river')
            self.assertEqual(words,state['orig_match'])
            start,end,ratio=alignment.find_best_match(words,state['orig_match'],0)
            self.assertEqual((0,len(words),1.0),(start,end,ratio))
            self.assertEqual('Carrigdon & Rudge, waited beside the river.',' '.join(state['orig_display'][start:end]))

    def test_actual_chunker_keeps_the_aligned_audio_and_source_spelling_in_checkpoint(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'book.txt';source.write_text('Carrigdon&Rudge, waited beside the river.')
            audio=root/'audio.wav';samples=np.sin(np.arange(96000)*.05).astype('float32')*.1
            sf.write(audio,samples,24000)
            identity=get_run_identity(SimpleNamespace(audio=str(audio),source=str(source)))
            words=[{'word':word,'start':i*.5,'end':(i+1)*.5,'confidence':1,'speaker':'ONLY'}
                   for i,word in enumerate(('Carrigdon','and','Rudge','waited','beside','the','river.'))]
            state=preparer._build_source_state(str(source),no_auto_anchor=True)
            llm=SimpleNamespace(create_chat_completion=Mock(side_effect=lambda **kw:{'choices':[{'message':{'content':kw['messages'][1]['content'].split('Annotate this segment:\n',1)[1]}}]}))
            previous=Path.cwd();os.chdir(root)
            try:
                with patch_family((zanoba_preparer_annotation, preparer),'ensure_run_manifest'),patch.object(zanoba_preparer_annotation,'_load_llm',return_value=llm),patch.object(zanoba_preparer_runtime,'log_gpu_stats'),patch.object(zanoba_preparer_annotation,'_calculate_chunk_snr',return_value=80):
                    rows=preparer.annotate_chunks(words,'CPU fixture.gguf',3,samples,source_state=state,
                        source_threshold=1,min_chunk_duration=1,run_identity=identity)
                self.assertEqual(1,len(rows))
                self.assertEqual('Carrigdon & Rudge, waited beside the river.',rows[0]['text'])
                self.assertEqual(7,state['cursor'])
                checkpoint=json.loads(Path('dataset_temp/metadata.jsonl').read_text())
                self.assertEqual(rows[0]['text'],checkpoint['text'])
                waveform,rate=sf.read(Path('dataset_temp')/checkpoint['audio_filepath'])
                self.assertEqual(24000,rate);self.assertAlmostEqual(3.5,len(waveform)/rate)
            finally:os.chdir(previous)
