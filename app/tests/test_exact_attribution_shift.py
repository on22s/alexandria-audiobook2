"""Synthetic exact source shifts through actual request, provider and salvage gates."""
import contextlib
import copy
import datetime
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import attribution_prompt_variants as apv
import generate_script as gs
import pass_quality as pq
import three_pass_generate as tp
from response_codecs import get_codec
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import badigadi_artifacts
import badigadi_llm
import generate_script

SOURCE = '“Yes,” said Alice.'
FROZEN = [{'type': 'SPOKEN', 'text': 'Yes,', 'uid': 'quote'},
          {'type': 'NARRATOR', 'text': 'said Alice.', 'uid': 'tag'}]
SHIFT = [{'n': 0, 'speaker': 'NARRATOR'}, {'n': 1, 'speaker': 'ALICE'}]
GOOD = [{'n': 0, 'speaker': 'ALICE'}, {'n': 1, 'speaker': 'NARRATOR'}]

class Client:
    def __init__(self, replies, finish='stop'):
        self.replies, self.finish, self.calls = iter(replies), finish, []
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=NS(content=json.dumps(reply)), finish_reason=self.finish)], usage=None)

class ExactShiftTests(unittest.TestCase):
    def setUp(self):
        # The memo outlives a test, so an earlier run would answer for this one.
        pq._get_tag_attestation_memo.cache_clear()
        self.addCleanup(pq._get_tag_attestation_memo.cache_clear)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda n: str(self.path/n)))
        stack.enter_context(patch.object(gs.time, 'sleep'))
        stack.enter_context(patch.dict(os.environ, {'JUDGE_WHY_PATH': str(self.path/'why.jsonl')}))
    def batch(self, replies=None, **kw):
        client = kw.pop('client', None) or Client(replies or [SHIFT])
        attempts = kw.pop('attempts', [])
        roster = kw.pop('roster', ['ALICE'])
        result = tp.attribute_batch(client, 'synthetic', kw.pop('frozen', copy.deepcopy(FROZEN)),
            gs.LLMGenParams(structured_output='off', temperature=0.1), roster,
            source_text=kw.pop('source', SOURCE), max_retries=kw.pop('max_retries', 0),
            repair_exact_shift=kw.pop('repair_exact_shift', True), attempt_observer=attempts.append, **kw)
        return result, attempts, client
    def repair(self, frozen=None, answer=None, source=SOURCE, names=('ALICE',), aliases=None):
        frozen = copy.deepcopy(FROZEN) if frozen is None else frozen
        answer = copy.deepcopy(SHIFT) if answer is None else answer
        aliases = aliases or {}
        proofs, _continuations = pq.get_attribution_tag_proofs(
            frozen, source, names, aliases)
        evidence = {i: p['speaker'] for i,p in proofs.items()}
        snapshot = pq.get_attribution_snapshot_digest([frozen, sorted(names), [], aliases])
        return pq.get_exact_attribution_shift_repair(frozen, answer, source, proofs, evidence,
            snapshot, established_names=names, speaker_aliases=aliases)
    def test_raw_log_is_distinct_from_returned_accepted_copies(self):
        original = copy.deepcopy(SHIFT)
        result, attempts, _ = self.batch([original])
        self.assertEqual(['ALICE','NARRATOR'], [r['speaker'] for r in result])
        self.assertEqual(SHIFT, original)
        self.assertEqual(['quote','tag'], [r['uid'] for r in result])
        self.assertIn(json.dumps(SHIFT), (self.path/'llm_responses.log').read_text())
        self.assertEqual('accepted', attempts[-1]['outcome'])
        proof=attempts[-1]['accepted_entry_transform']['repairs'][0]
        self.assertEqual([0,1],proof['indexes'])
        self.assertEqual(' said Alice',SOURCE[slice(*proof['reporting_tag_bounds'])])
        self.assertEqual('”',SOURCE[proof['closing_offset']])
        self.assertEqual(64,len(proof['resolver_context_sha256']))
    def test_once_per_batch_producer_and_same_gate_projection_object(self):
        maps = []
        native = pq.validate_attribution
        def record(*args, **kwargs):
            maps.append(kwargs['tag_evidence'])
            return native(*args, **kwargs)
        with patch.object(pq,'get_attribution_tag_proofs',wraps=pq.get_attribution_tag_proofs) as proof, \
             patch_family(THREE_PASS_FAMILY,'validate_attribution',side_effect=record), \
             patch.object(pq,'validate_attribution',side_effect=record):
            self.batch()
        self.assertEqual(1,proof.call_count)
        self.assertGreaterEqual(len(maps),3)
        self.assertTrue(all(m is maps[0] for m in maps))
    def test_legacy_opaque_metadata_evidence_and_repair_abstention(self):
        for value in (object(),datetime.datetime(2020,1,1)):
            frozen = [{**FROZEN[0],'uid':value,'custom':value},FROZEN[1]]
            self.assertEqual({0:'ALICE'},pq.get_attribution_tag_evidence(frozen,SOURCE,(n for n in ['ALICE'])))
            self.assertNotIn('accepted_metadata',self.repair(frozen=frozen))
    def test_native_delimiters_and_exact_narration(self):
        for delimiter in ',.!?:;':
            text = 'Alice said'+delimiter
            frozen = [FROZEN[0],{**FROZEN[1],'text':text}]
            source = '“Yes,” '+text
            result = self.repair(frozen=frozen,source=source)
            bounds = result['accepted_metadata']['repairs'][0]['narration_bounds']
            self.assertEqual(text,source[slice(*bounds)])
    def test_tag_split_by_one_hard_wrap_keeps_raw_offsets(self):
        # #2387: the direct read folds one hard wrap, and every proof offset
        # still indexes the raw source, so the repair slices the wrapped tag
        # itself. A narration row that spells the wrap as a space is not the
        # source text, so the repair abstains on it.
        for wrapped in ('said\nAlice.', 'said\r\nAlice.', 'Alice\nsaid.'):
            source = '“Yes,” ' + wrapped
            frozen = [FROZEN[0], {**FROZEN[1], 'text': wrapped}]
            with self.subTest(source=source):
                result = self.repair(frozen=frozen, source=source)
                # The repair must run; without the wrapped read it abstains.
                self.assertIn('accepted_metadata', result)
                repair = result['accepted_metadata']['repairs'][0]
                self.assertEqual(wrapped, source[slice(*repair['narration_bounds'])])
                self.assertEqual('Alice', source[slice(*repair['name_bounds'])])
                self.assertEqual(' ' + wrapped[:-1],
                                 source[slice(*repair['reporting_tag_bounds'])])
                spaced = [FROZEN[0], {**FROZEN[1], 'text': ' '.join(wrapped.split())}]
                self.assertNotIn('accepted_metadata',
                                 self.repair(frozen=spaced, source=source))
    def test_alias_and_ambiguous_identity(self):
        self.assertIn('accepted_metadata',self.repair(answer=[SHIFT[0],{**SHIFT[1],'speaker':'ALLY'}],aliases={'ALLY':'ALICE'}))
        self.assertNotIn('accepted_metadata',self.repair(names=('ALICE JONES','ALICE SMITH')))

    def test_fold_only_alias_never_pulls_an_exact_cast_canonical(self):
        # r6 B1: JOSE is an exact cast canonical, so the fold-only alias edge
        # {"JOSÉ": "ANNA"} is not followed. ANNA is refused for "said Jose."
        # and the exact-shift repair writes JOSE, exactly as on main; before
        # this fix the gate accepted ANNA and wrote it on JOSE's line.
        cast = tp.get_cast_from_data([{"name": "ANNA", "aliases": ["JOSÉ"]},
                                      {"name": "JOSE"}])
        frozen = [{'type': 'SPOKEN', 'text': 'Yes,', 'uid': 'quote'},
                  {'type': 'NARRATOR', 'text': 'said Jose.', 'uid': 'tag'}]
        source = '“Yes,” said Jose.'
        with self.assertRaises(tp.PassExhausted):
            self.batch([[{'n': 0, 'speaker': 'ANNA'},
                         {'n': 1, 'speaker': 'NARRATOR'}]],
                       frozen=frozen, source=source,
                       roster=['ANNA', 'JOSE'], cast=cast)
        result, _, _ = self.batch(
            [[{'n': 0, 'speaker': 'NARRATOR'},
              {'n': 1, 'speaker': 'JOSE'}]],
            frozen=frozen, source=source,
            roster=['ANNA', 'JOSE'], cast=cast)
        self.assertEqual(['JOSE', 'NARRATOR'],
                         [row['speaker'] for row in result])
        with self.assertRaises(tp.PassExhausted):
            self.batch([[{'n': 0, 'speaker': 'NARRATOR'},
                         {'n': 1, 'speaker': 'ANNA'}]],
                       frozen=frozen, source=source,
                       roster=['ANNA', 'JOSE'], cast=cast)
    def test_exact_accent_tag_evidence_rejects_the_other_cast_identity(self):
        # #2464 A2 (Sol gate 4, high): two cast rows establish JOSE and JOSÉ as
        # different characters and the source writes the exact accent. A reply
        # naming the other row must contradict the tag and exhaust the retry
        # budget, in the native gate and in the exact-shift path alike. With
        # only JOSE in scope, the accent variant is one identity through the
        # fold fallback, so the accepted control keeps working.
        cast = tp.get_cast_from_data([{'name': 'JOSE'}, {'name': 'JOSÉ'}])
        source = '“Yes,” said José.'
        frozen = [{'type': 'SPOKEN', 'text': 'Yes,', 'uid': 'quote'},
                  {'type': 'NARRATOR', 'text': 'said José.', 'uid': 'tag'}]
        wrong = [{'n': 0, 'speaker': 'JOSE'}, {'n': 1, 'speaker': 'NARRATOR'}]
        right = [{'n': 0, 'speaker': 'JOSÉ'}, {'n': 1, 'speaker': 'NARRATOR'}]
        for exact_shift in (False, True):
            with self.subTest(repair_exact_shift=exact_shift):
                attempts = []
                with self.assertRaises(tp.PassExhausted):
                    self.batch([wrong], frozen=frozen, source=source,
                               roster=list(cast['names']), cast=cast,
                               repair_exact_shift=exact_shift,
                               attempts=attempts)
                self.assertEqual(['speaker_contradicts_source_tag'],
                                 attempts[0]['failure_codes'])
                result, _, _ = self.batch(
                    [right], frozen=frozen, source=source,
                    roster=list(cast['names']), cast=cast,
                    repair_exact_shift=exact_shift)
                self.assertEqual(['JOSÉ', 'NARRATOR'],
                                 [row['speaker'] for row in result])
        # The unique fallback, through the same batch: only JOSE is
        # established, so the accented answer is the fold's spelling of it.
        for exact_shift in (False, True):
            with self.subTest(repair_exact_shift=exact_shift, fallback=True):
                result, _, _ = self.batch(
                    [right], frozen=frozen, source=source, roster=['JOSE'],
                    repair_exact_shift=exact_shift)
                self.assertEqual(['JOSÉ', 'NARRATOR'],
                                 [row['speaker'] for row in result])

    def test_dotted_tag_spelling_precedes_folded_cast_matches(self):
        cases = (
            ('Mr. Jose', [{'name': 'JOSE'}, {'name': 'JOSÉ'}], 'JOSE', 'JOSÉ'),
            ('Mrs. José', [{'name': 'JOSE'}, {'name': 'JOSÉ'}], 'JOSÉ', 'JOSE'),
            ('Dr. Jose', [{'name': 'JOSE'}, {'name': 'DR. JOSÉ'}], 'JOSE', 'DR. JOSÉ'),
            ('Ms. Jose', [{'name': 'JOSE'}, {'name': 'ANNA', 'aliases': ['MS. JOSÉ']}],
             'JOSE', 'ANNA'),
            ('Ms. Jose', [{'name': 'JOSE'}, {'name': 'ANNA', 'aliases': ['MS. JOSE']}],
             'ANNA', 'JOSE'),
            ('Dr. Jose', [{'name': 'DR. JOSÉ'}, {'name': 'ANNA'}], 'DR. JOSÉ', 'ANNA'),
            ('Dr. Jose', [{'name': 'JOSÉ'}, {'name': 'ANNA'}], 'JOSÉ', 'ANNA'),
        )
        for tag, cast_rows, expected, other in cases:
            cast = tp.get_cast_from_data(cast_rows)
            source = f'“Yes,” said {tag}.'
            frozen = [FROZEN[0], {**FROZEN[1], 'text': f'said {tag}.'}]
            for exact_shift in (False, True):
                with self.subTest(tag=tag, expected=expected, other=other,
                                  repair_exact_shift=exact_shift):
                    attempts = []
                    with self.assertRaises(tp.PassExhausted):
                        self.batch(
                            [[{'n': 0, 'speaker': other},
                              {'n': 1, 'speaker': 'NARRATOR'}]],
                            frozen=frozen, source=source, roster=list(cast['names']),
                            cast=cast, repair_exact_shift=exact_shift, attempts=attempts)
                    self.assertEqual(['speaker_contradicts_source_tag'],
                                     attempts[0]['failure_codes'])
                    result, _, _ = self.batch(
                        [[{'n': 0, 'speaker': expected},
                          {'n': 1, 'speaker': 'NARRATOR'}]],
                        frozen=frozen, source=source, roster=list(cast['names']),
                        cast=cast, repair_exact_shift=exact_shift)
                    self.assertEqual([expected, 'NARRATOR'],
                                     [row['speaker'] for row in result])

    def test_ambiguous_accent_fold_keeps_source_attested_spelling(self):
        cases = (
            ([{'name': 'JOSE'}, {'name': 'ANNA', 'aliases': ['MR. JOSE']}, {'name': 'BOB'}],
             'BOB'),
            ([{'name': 'JOSE'}, {'name': 'JO-SE'}, {'name': 'ANNA'}], 'ANNA'),
        )
        for cast_rows, unrelated in cases:
            cast = tp.get_cast_from_data(cast_rows)
            frozen = [FROZEN[0], {**FROZEN[1], 'text': 'said José.'}]
            source = '“Yes,” said José. José waited.'
            reply = [{'n': 0, 'speaker': unrelated}, {'n': 1, 'speaker': 'NARRATOR'}]
            with self.subTest(cast=cast_rows):
                self.assertEqual({0: 'JOSÉ'}, pq.get_attribution_tag_evidence(
                    frozen, source, cast['known_names'], cast['alias_to_name']))
                for exact_shift in (False, True):
                    with self.subTest(repair_exact_shift=exact_shift):
                        attempts = []
                        with self.assertRaises(tp.PassExhausted):
                            self.batch([reply], frozen=frozen, source=source,
                                       roster=list(cast['names']), cast=cast,
                                       repair_exact_shift=exact_shift, attempts=attempts)
                        self.assertEqual(['speaker_contradicts_source_tag'],
                                         attempts[0]['failure_codes'])
                self.assertEqual({}, pq.get_attribution_tag_evidence(
                    frozen, '“Yes,” said Jose.', cast['known_names'], cast['alias_to_name']))

    def test_a_tag_name_is_scanned_once_per_source(self):
        """Batches that pass one source reuse a tag name's attestation (#2511).

        The attribution pass sends the whole book with every batch, so a tag
        name with no established identity rescanned the book once per tag. The
        verdict is kept per source digest: another source gets its own
        verdict, and a source with no digest keeps it for one call only.
        """
        def batch(*quotes):
            rows = []
            for quote in quotes:
                rows += [{'type': 'SPOKEN', 'text': quote},
                         {'type': 'NARRATOR', 'text': 'said Nina.'}]
            return rows

        def speakers(rows, source):
            proofs = pq.get_attribution_tag_proofs(rows, source)[0]
            return {index: proof['speaker'] for index, proof in proofs.items()}

        attested = 'Nina waited. “Yes,” said Nina. “No,” said Nina. “Go,” said Nina.'
        unattested = 'Nina waited. “Yes,” said Nina. nina nina nina nina.'
        for suffix in ('', '\ud800'):
            with self.subTest(unencodable=bool(suffix)), patch.object(
                    pq, 'is_attested_name', wraps=pq.is_attested_name) as scan:
                # The other source first, so no earlier call left a verdict.
                self.assertEqual({}, speakers(batch('Yes,'), unattested + suffix))
                self.assertEqual({0: 'NINA', 2: 'NINA'},
                                 speakers(batch('Yes,', 'No,'), attested + suffix))
                self.assertEqual({0: 'NINA'}, speakers(batch('Go,'), attested + suffix))
                # Only the latest source is kept, so the return scans again.
                self.assertEqual({}, speakers(batch('Yes,'), unattested + suffix))
                self.assertEqual(4 if suffix else 3, scan.call_count)

    def test_the_scan_count_is_the_same_on_a_second_run(self):
        # The direct call runs no cleanup, so it leaves its last source in the memo.
        self.test_a_tag_name_is_scanned_once_per_source()
        self.assertEqual(1, pq._get_tag_attestation_memo.cache_info().currsize)
        result = unittest.TestResult()
        type(self)('test_a_tag_name_is_scanned_once_per_source').run(result)
        self.assertEqual((1, [], []), (result.testsRun, result.failures, result.errors))
        self.assertEqual(0, pq._get_tag_attestation_memo.cache_info().currsize)

    def test_folded_dotted_alias_checks_canonical_title_before_shift(self):
        cases = (
            ('Mr. Jose', 'MRS. ANNA', False),
            ('Mr. José', 'MRS. ANNA', True),
            ('Mr. Jose', 'MR. ANNA', True),
        )
        for tag, canonical, repairs in cases:
            with self.subTest(tag=tag, canonical=canonical):
                cast = tp.get_cast_from_data(
                    [{'name': canonical, 'aliases': ['MR. JOSÉ']}, {'name': 'BOB'}])
                frozen = [FROZEN[0], {**FROZEN[1], 'text': f'said {tag}.'}]
                source = f'“Yes,” said {tag}.'
                shift = [{'n': 0, 'speaker': 'NARRATOR'}, {'n': 1, 'speaker': canonical}]
                if repairs:
                    result, _, _ = self.batch(
                        [shift], frozen=frozen, source=source,
                        roster=list(cast['names']), cast=cast)
                    self.assertEqual([canonical, 'NARRATOR'],
                                     [row['speaker'] for row in result])
                else:
                    with self.assertRaises(tp.PassExhausted):
                        self.batch([shift], frozen=frozen, source=source,
                                   roster=list(cast['names']), cast=cast)
                    reply = [{'n': 0, 'speaker': 'BOB'}, {'n': 1, 'speaker': 'NARRATOR'}]
                    result, _, _ = self.batch(
                        [reply], frozen=frozen, source=source,
                        roster=list(cast['names']), cast=cast, repair_exact_shift=False)
                    self.assertEqual(['BOB', 'NARRATOR'],
                                     [row['speaker'] for row in result])

    def test_silent_only_tag_speaker_abstains_through_the_shared_rule(self):
        # N1: the response-side emptiness check is the shared speaker rule,
        # not a local .strip(). Every silent-only label reaches it and abstains.
        import speaker_identity
        for label in ('\u00ad', '\u200b', '\u200d', '\u2060', '\u200c'):
            with self.subTest(label=repr(label)):
                with patch.object(speaker_identity, 'get_normalized_speaker_label',
                                  wraps=speaker_identity.get_normalized_speaker_label) as norm:
                    answer=[SHIFT[0], {**SHIFT[1], 'speaker': label}]
                    self.assertNotIn('accepted_metadata', self.repair(answer=answer))
                self.assertIn(label, [call.args[0] for call in norm.call_args_list])
    def test_repair_canonicalises_both_sides_through_aliases(self):
        # The proof carries the canonical label while the response names the
        # tag by its alias spelling. The repair writes the canonical speaker,
        # so the alias on the response side must be resolved too.
        aliases={'Miss Vale':'Mary Vale'}
        source='“Yes,” said Mary Vale.'
        frozen=[FROZEN[0],{**FROZEN[1],'text':'said Mary Vale.'}]
        answer=[{**SHIFT[0],'speaker':'NARRATOR'},
                {**SHIFT[1],'speaker':'MISS VALE'}]
        result=self.repair(frozen=frozen,answer=answer,source=source,
                           names=('MARY VALE',),aliases=aliases)
        self.assertEqual(['MARY VALE','NARRATOR'],[r['speaker'] for r in result['entries']])
        self.assertIn('accepted_metadata',result)
        # A response spelling a different identity must still refuse.
        other=[{**SHIFT[0],'speaker':'NARRATOR'},
               {**SHIFT[1],'speaker':'MARY SMITH'}]
        self.assertNotIn('accepted_metadata',self.repair(
            frozen=frozen,answer=other,source=source,
            names=('MARY VALE',),aliases=aliases))
    def test_repeated_quote_narration_and_wrong_or_partial_narration(self):
        for source,text in [(SOURCE+' “Yes,” said Bob.','said Alice.'),
                            (SOURCE+' Later said Alice.','said Alice.'),
                            (SOURCE,'Alice arrived.'),(SOURCE,'said Alice')]:
            self.assertNotIn('accepted_metadata',self.repair(frozen=[FROZEN[0],{**FROZEN[1],'text':text}],source=source))
    def test_traits_and_why_never_transfer(self):
        for field in pq._ATTRIBUTION_REPAIR_UNSAFE_FIELDS:
            for index in (0,1):
                answer = copy.deepcopy(SHIFT)
                answer[index][field]='synthetic'
                self.assertNotIn('accepted_metadata',self.repair(answer=answer))
        with self.assertRaises(tp.PassExhausted):
            self.batch(speaker_traits=True)
    def test_native_reorder_coercion_and_nested_metadata_copy(self):
        answer=[{**SHIFT[1],'n':1.0},{**SHIFT[0],'n':'00','custom':{'items':[1]}}]
        before=copy.deepcopy(answer)
        result=self.repair(answer=answer)
        self.assertEqual(['00',1.0],[r['n'] for r in result['entries']])
        result['entries'][0]['custom']['items'].append(2)
        self.assertEqual(before,answer)
        for n in (True,-1,'bad',0.5):
            self.assertNotIn('accepted_metadata',self.repair(answer=[{**SHIFT[0],'n':n},SHIFT[1]]))
    def test_two_pairs_or_whole_answer_rejection(self):
        source=SOURCE+' “No,” Bob said.'
        frozen=FROZEN+[{'type':'SPOKEN','text':'No,'},{'type':'NARRATOR','text':'Bob said.'}]
        answer=SHIFT+[{'n':2,'speaker':'NARRATOR'},{'n':3,'speaker':'BOB'}]
        self.assertEqual(2,len(self.repair(frozen,answer,source,('ALICE','BOB'))['accepted_metadata']['repairs']))
        frozen += [{'type':'SPOKEN','text':'Other.'}]
        answer += [{'n':4,'speaker':'NARRATOR'}]
        self.assertNotIn('accepted_metadata',self.repair(frozen,answer,source,('ALICE','BOB')))
    def test_changed_source_uid_or_alias_snapshot_refuses_stale_proof(self):
        proofs=pq.get_attribution_tag_proofs(FROZEN,SOURCE,['ALICE'])[0]
        snapshot=pq.get_attribution_snapshot_digest([FROZEN,['ALICE'],[],{}])
        for frozen,source,aliases in [([{**FROZEN[0],'uid':'changed'},FROZEN[1]],SOURCE,{}),
                                     (FROZEN,'Earlier. '+SOURCE,{}),(FROZEN,SOURCE,{'ALLY':'ALICE'})]:
            result=pq.get_exact_attribution_shift_repair(frozen,SHIFT,source,proofs,{0:'ALICE'},snapshot,
                established_names=['ALICE'],speaker_aliases=aliases)
            self.assertNotIn('accepted_metadata',result)
    def test_native_valid_candidate_judge_failure_never_commits(self):
        provider=apv.make_provider('judge')
        before=provider.build_request(FROZEN,gs.LLMGenParams(),['ALICE'])
        attempts=[]
        with self.assertRaises(tp.PassExhausted) as failure:
            self.batch(entries_provider=provider,attempts=attempts)
        self.assertEqual(SHIFT,failure.exception.last_entries)
        self.assertEqual(['missing_judge_reason'],attempts[-1]['failure_codes'])
        self.assertIn('quality_findings',attempts[-1])
        self.assertEqual({'spoken_not_named','narrator_renamed'}, {f['code'] for f in attempts[-1]['raw_native_report']['findings']})
        self.assertEqual(['missing_judge_reason'], [f['code'] for f in attempts[-1]['full_provider_report']['findings']])
        self.assertNotIn('accepted_entry_transform',attempts[-1])
        self.assertFalse((self.path/'why.jsonl').exists())
        self.assertEqual(before,provider.build_request(FROZEN,gs.LLMGenParams(),['ALICE']))
    def test_judge_retry_accepts_only_later_raw_reason(self):
        good=[{**GOOD[0],'why':'Alice is named in the tag.'},GOOD[1]]
        result,attempts,_=self.batch([SHIFT,good],max_retries=1,entries_provider=apv.make_provider('judge'))
        self.assertEqual('ALICE',result[0]['speaker'])
        self.assertEqual(['quality_rejected','accepted'],[a['outcome'] for a in attempts])
        self.assertTrue(all('accepted_entry_transform' not in a for a in attempts))
        rows=[json.loads(line) for line in (self.path/'why.jsonl').read_text().splitlines()]
        self.assertEqual([good[0]['why']],[r['why'] for r in rows])
    def test_all_eleven_builtin_provider_paths(self):
        surround={'entries':[{**r,'n':i} for i,r in enumerate(FROZEN)],'before':'','after':''}
        for variant in apv.VARIANTS:
            with self.subTest(variant=variant),patch.object(apv,'rolling_summary',return_value='summary'):
                reply=([{**GOOD[0],'why':'Alice said it.'},GOOD[1]] if variant=='judge'
                       else [GOOD[0]] if variant=='michel2_spoken' else SHIFT)
                result,attempts,_=self.batch([reply],entries_provider=apv.make_provider(variant),surround=surround)
                self.assertEqual(['ALICE','NARRATOR'],[r['speaker'] for r in result])
                self.assertEqual(variant not in ('judge','michel2_spoken'),'accepted_entry_transform' in attempts[-1])
    def test_previous_and_tail_read_the_accepted_copied_labels(self):
        for variant in ('incremental','michel','continuity','michel2'):
            provider=apv.make_provider(variant)
            with patch.object(apv,'rolling_summary',return_value='summary'):
                self.batch(entries_provider=provider)
            _,user=provider.build_request(FROZEN,gs.LLMGenParams(),['ALICE'])
            self.assertNotIn('0: NARRATOR',user)
            self.assertIn('0: ALICE' if variant in ('incremental','michel') else 'ALICE: "Yes,"',user)
    def test_disabled_continuity_failure_summary_behavior_preserved(self):
        for enabled in (False,True):
            with patch.object(apv,'rolling_summary',return_value='source summary') as summary:
                with self.assertRaises(tp.PassExhausted):
                    self.batch(entries_provider=apv.make_provider('continuity'),repair_exact_shift=enabled,
                               source=SOURCE+' “Yes,” said Bob.')
                self.assertEqual(0 if enabled else 1,summary.call_count)
    def test_spoken_only_no_manufactured_shift_and_no_spoken_early_return(self):
        provider=apv.make_provider('michel2_spoken')
        surround={'entries':[{**r,'n':i} for i,r in enumerate(FROZEN)],'before':'','after':''}
        with self.assertRaises(tp.PassExhausted):
            self.batch(entries_provider=provider,surround=surround)
        surround['entries']=[{**FROZEN[1],'n':0}]
        result,attempts,client=self.batch(frozen=[FROZEN[1]],client=Client([]),entries_provider=provider,surround=surround)
        self.assertEqual('NARRATOR',result[0]['speaker'])
        self.assertEqual([],attempts)
        self.assertEqual([],client.calls)
    def test_provider_failure_keep_and_fallback_retain_raw_refusal(self):
        for mode in ('fail','keep','fallback'):
            if mode!='fallback':
                with self.assertRaises(tp.PassExhausted) as failure:
                    self.batch(entries_provider=apv.make_provider('judge'),on_exhaustion=mode,keep_scope='batch')
                self.assertEqual(SHIFT,failure.exception.last_entries)
            else:
                result,attempts,_=self.batch(entries_provider=apv.make_provider('judge'),on_exhaustion=mode)
                self.assertEqual('UNKNOWN',result[0]['speaker'])
                self.assertNotIn('accepted_entry_transform',attempts[-1])
    def test_votes_receive_only_accepted_copied_ballots(self):
        attempts=[]
        result,confidence=tp.attribute_batch_voted(Client([SHIFT]*3),'synthetic',FROZEN,
            gs.LLMGenParams(structured_output='off'),['ALICE'],votes=3,max_retries=0,
            source_text=SOURCE,repair_exact_shift=True,attempt_observer=attempts.append)
        self.assertEqual(['ALICE','NARRATOR'],[r['speaker'] for r in result])
        self.assertEqual([1.0,1.0],confidence)
        self.assertEqual(3,len(attempts))
        self.assertTrue(all(a['outcome']=='accepted' for a in attempts))
    def test_legacy_provider_no_extra_kwargs_until_explicit_opt_in(self):
        def provider(*args,**kwargs):
            self.assertNotIn('transform_entries',kwargs)
            self.assertTrue(kwargs['validate_entries'](GOOD)['passed'])
            return GOOD
        result,_,_=self.batch(entries_provider=provider,repair_exact_shift=False)
        self.assertEqual('ALICE',result[0]['speaker'])
        client=Client([])
        with self.assertRaisesRegex(ValueError,'does not support'):
            self.batch(client=client,entries_provider=provider)
        self.assertEqual([],client.calls)
    def test_length_refusal_does_not_publish_native_valid_proposal(self):
        attempts=[]
        with self.assertRaises(tp.PassExhausted):
            self.batch(client=Client([SHIFT],finish='length'),attempts=attempts)
        self.assertNotIn('accepted_entry_transform',attempts[-1])
        self.assertEqual('response_rejected',attempts[-1]['outcome'])
    def test_generic_salvage_accept_and_full_judge_rejection(self):
        codec=get_codec('json')
        salvage=NS(name=codec.name,extract=codec.extract,parse=lambda text:None,
                   salvage=codec.salvage,raw_fallback=codec.raw_fallback)
        original=gs.call_llm_for_entries
        def call(*args,**kw):
            return original(*args,**kw,codec=salvage)
        with patch_family(THREE_PASS_FAMILY,'call_llm_for_entries',side_effect=call):
            result,attempts,_=self.batch()
        self.assertEqual('ALICE',result[0]['speaker'])
        self.assertIn('accepted_entry_transform',attempts[-1])
        self.assertFalse(attempts[-1]['raw_native_report']['passed'])
        self.assertTrue(attempts[-1]['full_provider_report']['passed'])
        with patch.object(apv,'call_llm_for_entries',side_effect=call):
            attempts=[]
            with self.assertRaises(tp.PassExhausted):
                self.batch(entries_provider=apv.make_provider('judge'),attempts=attempts)
        self.assertEqual('quality_rejected',attempts[-1]['outcome'])
        self.assertEqual(['missing_judge_reason'],attempts[-1]['failure_codes'])
        self.assertFalse(attempts[-1]['raw_native_report']['passed'])
        self.assertEqual(['missing_judge_reason'], [f['code'] for f in attempts[-1]['full_provider_report']['findings']])
        self.assertNotIn('accepted_entry_transform',attempts[-1])
    def test_bounded_plain_json_metadata_copies_only_at_commit(self):
        transformed={'accepted_metadata':{'repairs':[{'indexes':[0,1]}]}}
        metadata=gs.get_transform_metadata(transformed)
        transformed['accepted_metadata']['repairs'][0]['indexes'].append(2)
        self.assertEqual([0,1],metadata['repairs'][0]['indexes'])
        for bad in ({'bad':float('nan')},{'bad':object()},{'large':'x'*65537}):
            with self.assertRaises((ValueError,TypeError)):
                gs.get_transform_metadata({'accepted_metadata':bad})

    def test_api_retry_keeps_transform_and_only_accepts_final_attempt(self):
        import httpx
        from openai import APIConnectionError
        failure = APIConnectionError(request=httpx.Request('POST','http://127.0.0.1:1/v1/chat/completions'))
        result, attempts, client = self.batch([failure,SHIFT], max_retries=1)
        self.assertEqual('ALICE', result[0]['speaker'])
        self.assertEqual(2, len(client.calls))
        self.assertEqual('api_error', attempts[0]['outcome'])
        self.assertNotIn('accepted_entry_transform', attempts[0])
        self.assertNotIn('raw_native_report', attempts[0])
        self.assertNotIn('full_provider_report', attempts[0])
        self.assertEqual('accepted', attempts[1]['outcome'])
        self.assertIn('accepted_entry_transform', attempts[1])

    def test_runtime_split_forwards_opt_in_without_stale_parent_proposal(self):
        client = Client([[SHIFT[0]], [{'n':0,'speaker':'ALICE'}], [{'n':0,'speaker':'NARRATOR'}]])
        original = tp.attribute_batch
        with patch_family(THREE_PASS_FAMILY,'get_exhausted_runtime_batch_ranges',return_value=[(0,1),(1,2)]), \
             patch_family(THREE_PASS_FAMILY,'attribute_batch',wraps=original) as call:
            result, attempts, _ = self.batch(client=client)
        self.assertEqual(['ALICE','NARRATOR'], [r['speaker'] for r in result])
        self.assertEqual(3, call.call_count)
        self.assertTrue(all(c.kwargs['repair_exact_shift'] for c in call.call_args_list))
        self.assertTrue(all('accepted_entry_transform' not in a for a in attempts))

    def test_rejected_judge_ballot_cannot_become_vote_or_accepted_provenance(self):
        good=[{**GOOD[0],'why':'Alice is named.'},GOOD[1]]
        attempts=[]
        result,confidence=tp.attribute_batch_voted(Client([SHIFT,good,good]),'synthetic',FROZEN,
            gs.LLMGenParams(structured_output='off'),['ALICE'],votes=3,max_retries=0,
            source_text=SOURCE,repair_exact_shift=True,entries_provider=apv.make_provider('judge'),
            on_exhaustion='fallback',attempt_observer=attempts.append)
        self.assertEqual('ALICE',result[0]['speaker'])
        self.assertEqual([1.0,1.0],confidence)
        self.assertEqual('quality_rejected',attempts[0]['outcome'])
        self.assertTrue(all('accepted_entry_transform' not in a for a in attempts))

    def test_false_default_still_rejects_the_shift_without_new_metadata(self):
        attempts=[]
        with self.assertRaises(tp.PassExhausted) as failure:
            self.batch(repair_exact_shift=False,attempts=attempts)
        self.assertEqual(SHIFT,failure.exception.last_entries)
        self.assertNotIn('accepted_entry_transform',attempts[0])

    def test_unencodable_source_keeps_legacy_evidence_but_refuses_repair(self):
        source=SOURCE+' \ud800'
        self.assertEqual({0:'ALICE'},pq.get_attribution_tag_evidence(FROZEN,source,['ALICE']))
        self.assertNotIn('accepted_metadata',self.repair(source=source))

    def test_strict_snapshot_rejects_json_coercion_collisions_and_subclasses(self):
        class ListSubclass(list):
            pass
        class IntSubclass(int):
            pass
        class StringSubclass(str):
            pass
        for value in ({'uid':(1,2)}, {'uid':{1:'x'}}, ListSubclass([1]),
                      {'uid':IntSubclass(1)}, {StringSubclass('uid'):1},
                      {'uid':StringSubclass('x')}, {'uid':float('inf')}):
            self.assertIsNone(pq.get_attribution_snapshot_digest(value))
        self.assertIsNotNone(pq.get_attribution_snapshot_digest({'uid':[1,2]}))
        self.assertIsNotNone(pq.get_attribution_snapshot_digest({'uid':{'1':'x'}}))
        for uid in ((1,2),{1:'x'}):
            frozen=[{**FROZEN[0],'uid':uid},FROZEN[1]]
            self.assertEqual({0:'ALICE'},pq.get_attribution_tag_evidence(frozen,SOURCE,['ALICE']))
            self.assertNotIn('accepted_metadata',self.repair(frozen=frozen))

    def test_strict_snapshot_rejects_cycles_and_excessive_depth(self):
        cycle=[]
        cycle.append(cycle)
        self.assertIsNone(pq.get_attribution_snapshot_digest(cycle))
        deep=[]
        for _ in range(65):
            deep=[deep]
        self.assertIsNone(pq.get_attribution_snapshot_digest(deep))
        self.assertIsNotNone(pq.get_attribution_snapshot_digest([None,True,1,1.5,'x',{},[]]))

    def test_default_requests_match_opt_in_prompts_schema_and_budgets(self):
        ordinary=Client([GOOD])
        enabled=Client([SHIFT])
        self.batch(client=ordinary,repair_exact_shift=False)
        self.batch(client=enabled)
        self.assertEqual(ordinary.calls,enabled.calls)

    def test_generic_lad_tag_is_explicitly_outside_the_proper_name_mechanism(self):
        source='“Yes,” said the lad.'
        frozen=[FROZEN[0],{**FROZEN[1],'text':'said the lad.'}]
        self.assertEqual({},pq.get_attribution_tag_evidence(frozen,source,['THE LAD']))
        self.assertNotIn('accepted_metadata',self.repair(frozen=frozen,source=source,names=['THE LAD']))

    def test_observer_reports_are_detached_and_do_not_cross_mutate(self):
        result,attempts,_=self.batch()
        raw=copy.deepcopy(attempts[-1]['raw_native_report'])
        attempts[-1]['full_provider_report']['findings'].append({'code':'caller_change'})
        self.assertEqual(raw,attempts[-1]['raw_native_report'])
        self.assertFalse(raw['passed'])
        self.assertEqual('ALICE',result[0]['speaker'])

    def test_both_frozen_pair_rows_abstain_for_every_known_attribution_field(self):
        for field in pq._ATTRIBUTION_REPAIR_UNSAFE_FIELDS:
            for index in (0,1):
                with self.subTest(field=field,index=index):
                    frozen=copy.deepcopy(FROZEN)
                    frozen[index][field]='old attribution metadata'
                    self.assertEqual({0:'ALICE'},pq.get_attribution_tag_evidence(frozen,SOURCE,['ALICE']))
                    self.assertNotIn('accepted_metadata',self.repair(frozen=frozen))

    def test_frozen_explanations_and_traits_cannot_return_under_a_repaired_label(self):
        for field in ('why','gender','traits','reason'):
            for index in (0,1):
                frozen=copy.deepcopy(FROZEN)
                frozen[index][field]='old attribution metadata'
                attempts=[]
                with self.assertRaises(tp.PassExhausted) as failure:
                    self.batch(frozen=frozen,attempts=attempts)
                self.assertEqual(SHIFT,failure.exception.last_entries)
                self.assertNotIn('accepted_entry_transform',attempts[-1])
                result,_,_=self.batch([GOOD],frozen=frozen)
                self.assertEqual('old attribution metadata',result[index][field])
                self.assertEqual(['ALICE','NARRATOR'],[row['speaker'] for row in result])

    def test_continuation_evidence_is_validation_only_and_not_fed_to_exact_shift_repair(self):
        source = '“Go,” Alice said. “Now.” Alice waited.'
        frozen = [
            {'type': 'SPOKEN', 'text': 'Go,'},
            {'type': 'NARRATOR', 'text': 'Alice said.'},
            {'type': 'SPOKEN', 'text': 'Now.'},
            {'type': 'NARRATOR', 'text': 'Alice waited.'},
        ]
        names = ('ALICE', 'BOB')
        proofs, continuations = pq.get_attribution_tag_proofs(
            frozen, source, names)
        self.assertEqual({0}, set(proofs))
        self.assertEqual(
            {'speaker', 'source_sha256', 'entry_identity_sha256', 'quote_bounds',
             'opener_offset', 'closing_offset', 'reporting_tag_bounds',
             'name_bounds', 'resolver_context_sha256'},
            set(proofs[0]))
        # Pin: a continuation is a bare speaker name, never a full proof, and
        # is kept out of `proofs` so the exact-shift repair cannot consume it.
        self.assertEqual({2: 'ALICE'}, continuations)
        self.assertTrue(all(isinstance(value, str) for value in continuations.values()))
        evidence = pq.get_attribution_tag_evidence(frozen, source, names)
        self.assertEqual({0: 'ALICE', 2: 'ALICE'}, evidence)
        self.assertTrue(all(isinstance(value, str) for value in evidence.values()))

        cont_shift = [
            {'n': 0, 'speaker': 'ALICE'},
            {'n': 1, 'speaker': 'NARRATOR'},
            {'n': 2, 'speaker': 'NARRATOR'},
            {'n': 3, 'speaker': 'ALICE'},
        ]
        self.assertNotIn('accepted_metadata',
                         self.repair(frozen=frozen, answer=cont_shift, source=source, names=names))

        # With repair_exact_shift enabled, a repaired first pair still fails
        # validation when the continuation line carries the wrong speaker.
        first_shift_bad_cont = [
            {'n': 0, 'speaker': 'NARRATOR'},
            {'n': 1, 'speaker': 'ALICE'},
            {'n': 2, 'speaker': 'BOB'},
            {'n': 3, 'speaker': 'NARRATOR'},
        ]
        with self.assertRaises(tp.PassExhausted):
            self.batch([first_shift_bad_cont], frozen=frozen, source=source,
                       cast={'known_names': set(names)})

        first_shift_good_cont = [
            {'n': 0, 'speaker': 'NARRATOR'},
            {'n': 1, 'speaker': 'ALICE'},
            {'n': 2, 'speaker': 'ALICE'},
            {'n': 3, 'speaker': 'NARRATOR'},
        ]
        result, attempts, _ = self.batch([first_shift_good_cont], frozen=frozen, source=source,
                                         cast={'known_names': set(names)})
        self.assertEqual(['ALICE', 'NARRATOR', 'ALICE', 'NARRATOR'], [r['speaker'] for r in result])
        self.assertEqual([[0, 1]], [r['indexes'] for r in attempts[-1]['accepted_entry_transform']['repairs']])

    def test_dotted_answer_keeps_exact_personal_evidence_over_folded_alias(self):
        # #2509 N1: the source tag `Mr. Jose` proves the exact cast spelling
        # JOSE, but the same spelling as an answer followed the fold-only alias
        # `MR. JOSÉ -> ANNA` and exhausted. Main accepted it. Both native
        # validation and the exact-shift path must now agree with the tag, and
        # the wrong alias target is still refused.
        cast = tp.get_cast_from_data([{'name': 'JOSE'},
                                      {'name': 'ANNA', 'aliases': ['MR. JOSÉ']}])
        source = '“Yes,” said Mr. Jose.'
        frozen = [FROZEN[0], {**FROZEN[1], 'text': 'said Mr. Jose.'}]
        self.assertEqual({0: 'JOSE'}, pq.get_attribution_tag_evidence(
            frozen, source, cast['known_names'], cast['alias_to_name']))
        for exact_shift in (False, True):
            with self.subTest(repair_exact_shift=exact_shift):
                result, _, _ = self.batch(
                    [[{'n': 0, 'speaker': 'MR. JOSE'},
                      {'n': 1, 'speaker': 'NARRATOR'}]],
                    frozen=frozen, source=source, roster=list(cast['names']),
                    cast=cast, repair_exact_shift=exact_shift)
                self.assertEqual(['MR. JOSE', 'NARRATOR'],
                                 [row['speaker'] for row in result])
                attempts = []
                with self.assertRaises(tp.PassExhausted):
                    self.batch(
                        [[{'n': 0, 'speaker': 'ANNA'},
                          {'n': 1, 'speaker': 'NARRATOR'}]],
                        frozen=frozen, source=source, roster=list(cast['names']),
                        cast=cast, repair_exact_shift=exact_shift,
                        attempts=attempts)
                self.assertEqual(['speaker_contradicts_source_tag'],
                                 attempts[0]['failure_codes'])
        # The misplaced same spelling can now shift to the tag's exact speaker
        # instead of expiring as two separate unkeepable labels.
        result, _, _ = self.batch(
            [[{'n': 0, 'speaker': 'NARRATOR'},
              {'n': 1, 'speaker': 'MR. JOSE'}]],
            frozen=frozen, source=source, roster=list(cast['names']), cast=cast)
        self.assertEqual(['JOSE', 'NARRATOR'], [row['speaker'] for row in result])

    def test_single_folded_alias_does_not_supply_undotted_tag_evidence(self):
        # #2509 N2: with only ANNA and the alias `MR. JOSE -> ANNA`, the
        # undotted tag `José` took the alias target because the fold reached
        # the alias's bare form. Main kept the source-attested `JOSÉ`. The
        # exact unaccented spelling still follows the saved alias, and a
        # cast-established fold still supplies its unique speaker.
        copied = tp.get_cast_from_data([{'name': 'ANNA', 'aliases': ['MR. JOSE']}])
        # Give each spelling an undotted occurrence so this tests alias
        # resolution independently of the abbreviation guard (#2918).
        source = '“Yes,” said José. José waited.'
        accented = [FROZEN[0], {**FROZEN[1], 'text': 'said José.'}]
        self.assertEqual({0: 'JOSÉ'}, pq.get_attribution_tag_evidence(
            accented, source, copied['known_names'], copied['alias_to_name']))
        for exact_shift in (False, True):
            with self.subTest(repair_exact_shift=exact_shift):
                attempts = []
                with self.assertRaises(tp.PassExhausted):
                    self.batch(
                        [[{'n': 0, 'speaker': 'ANNA'},
                          {'n': 1, 'speaker': 'NARRATOR'}]],
                        frozen=accented, source=source, roster=list(copied['names']),
                        cast=copied, repair_exact_shift=exact_shift,
                        attempts=attempts)
                self.assertEqual(['speaker_contradicts_source_tag'],
                                 attempts[0]['failure_codes'])
                result, _, _ = self.batch(
                    [[{'n': 0, 'speaker': 'JOSÉ'},
                      {'n': 1, 'speaker': 'NARRATOR'}]],
                    frozen=accented, source=source, roster=list(copied['names']),
                    cast=copied, repair_exact_shift=exact_shift)
                self.assertEqual(['JOSÉ', 'NARRATOR'],
                                 [row['speaker'] for row in result])
        # The unaccented control is main's exact alias binding, not a fold.
        plain_source = '“Yes,” said Jose. Jose waited.'
        plain = [FROZEN[0], {**FROZEN[1], 'text': 'said Jose.'}]
        self.assertEqual({0: 'ANNA'}, pq.get_attribution_tag_evidence(
            plain, plain_source, copied['known_names'], copied['alias_to_name']))
        result, _, _ = self.batch(
            [[{'n': 0, 'speaker': 'ANNA'},
              {'n': 1, 'speaker': 'NARRATOR'}]],
            frozen=plain, source=plain_source, roster=list(copied['names']),
            cast=copied)
        self.assertEqual(['ANNA', 'NARRATOR'], [row['speaker'] for row in result])
        # The #2464 unique cast fallback is unchanged: one established JOSE
        # still answers the accent spelling, and JOSÉ remains acceptable.
        cast = tp.get_cast_from_data([{'name': 'JOSE'}])
        self.assertEqual({0: 'JOSE'}, pq.get_attribution_tag_evidence(
            accented, source, cast['known_names'], cast['alias_to_name']))
        result, _, _ = self.batch(
            [[{'n': 0, 'speaker': 'JOSÉ'},
              {'n': 1, 'speaker': 'NARRATOR'}]],
            frozen=accented, source=source, roster=list(cast['names']), cast=cast)
        self.assertEqual(['JOSÉ', 'NARRATOR'], [row['speaker'] for row in result])
