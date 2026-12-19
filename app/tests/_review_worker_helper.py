"""In-process worker runner for native three-pass recovery regression tests.

Runs ``three_pass_generate.main`` in the current interpreter with isolated
``ALEXANDRIA_DATA_DIR``, ``sys.argv``, stdout/stderr capture, and simulated
abrupt checkpoint-boundary exits, avoiding repeated cold subprocess imports
without changing any production code or test assertions.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import inspect
import io
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import llm_provider
import three_pass_generate as worker
from tests import test_recovery_validation_matrix as fixtures
from tests import test_review15_regressions as review15


class _SimulatedWorkerExit(BaseException):
    """Unwind worker.main immediately after a checkpoint write, like os._exit(87)."""

    def __init__(self, code=87):
        super().__init__(code)
        self.code = code


_LEGACY_FACTORY_CACHE = None


def _get_legacy_factory():
    global _LEGACY_FACTORY_CACHE
    if _LEGACY_FACTORY_CACHE is None:
        source = inspect.getsource(fixtures._factory).replace(
            "if P3_MARK in text or",
            "if 'SOURCE TEXT:' in messages[-1]['content']:\n"
            "            tag = 'segment'\n"
            "        elif P3_MARK in text or",
        ).replace("_pick(", "fixtures._pick(")
        namespace = dict(vars(fixtures))
        namespace['fixtures'] = fixtures
        exec(source, namespace)
        _LEGACY_FACTORY_CACHE = namespace['_factory']
    return _LEGACY_FACTORY_CACHE


def run_worker_in_process(
    h,
    command_args,
    *,
    failure='',
    boundary='settled',
    stage=None,
    exit_on=None,
    ensure_ideal_settings_rv=(None, {}, 'offline'),
    pick_override=None,
    fail_second_pred=None,
    failed_passes=None,
    run_three_pass_wrapper=None,
    sdk_wire=False,
    sdk_mode=None,
    legacy_transport=False,
):
    """Run ``three_pass_generate.main`` in-process and return ``(returncode, stdout, stderr)``."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    orig_save = worker._save_three_pass_checkpoint
    orig_pick = fixtures._pick

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(h.root)}))
        stack.enter_context(patch.object(worker, 'get_runtime_data_dir', return_value=str(h.root)))
        stack.enter_context(patch.object(sys, 'argv', ['three_pass_generate.py', *command_args]))
        stack.enter_context(
            patch.object(worker, 'ensure_ideal_settings', return_value=ensure_ideal_settings_rv)
        )
        stack.enter_context(redirect_stdout(out_buf))
        stack.enter_context(redirect_stderr(err_buf))

        if sdk_wire:
            if sdk_mode in ('segment', 'segment_failed'):
                def _sdk_save_then_exit(*args, **kwargs):
                    orig_save(*args, **kwargs)
                    if args[2] == sdk_mode:
                        raise _SimulatedWorkerExit(87)

                stack.enter_context(
                    patch.object(worker, '_save_three_pass_checkpoint', side_effect=_sdk_save_then_exit)
                )
            if sdk_mode == 'segment_failed':
                factory = fixtures._factory(fixtures._payloads(), fail=('segment',))
            elif sdk_mode == 'offline':
                factory = fixtures._factory(fixtures._payloads())
            else:
                sdk = llm_provider.OpenAI
                stack.enter_context(
                    patch.object(llm_provider, 'OpenAI', side_effect=lambda **kw: sdk(**kw, max_retries=0))
                )
                factory = llm_provider.make_run_client
        else:
            if exit_on is not None or boundary != 'settled':
                target_stage = stage if stage is not None else failure + '_failed'

                def _save_then_exit(*args, **kwargs):
                    orig_save(*args, **kwargs)
                    should_exit = exit_on(*args, **kwargs) if exit_on is not None else (args[2] == target_stage)
                    if should_exit:
                        raise _SimulatedWorkerExit(87)

                stack.enter_context(
                    patch.object(worker, '_save_three_pass_checkpoint', side_effect=_save_then_exit)
                )

            if pick_override is not None:
                stack.enter_context(patch.object(fixtures, '_pick', side_effect=pick_override(orig_pick)))
            elif boundary == 'after-prefix':
                pred = fail_second_pred or (lambda text: 'DANA walked' in text.split('SOURCE TEXT:')[-1])

                def _fail_second(tag, payloads, fail, calls, text=''):
                    if tag == 'segment' and pred(text):
                        raise RuntimeError('synthetic second chunk failure')
                    return orig_pick(tag, payloads, fail, calls, text)

                stack.enter_context(patch.object(fixtures, '_pick', side_effect=_fail_second))

            if failed_passes is None:
                failed_passes = (failure,) if failure and boundary != 'after-prefix' else ()
            factory_fn = _get_legacy_factory() if legacy_transport else fixtures._factory
            factory = factory_fn(fixtures._payloads(), fail=failed_passes)

        if run_three_pass_wrapper is not None:
            orig_run = worker.run_three_pass
            stack.enter_context(
                patch.object(worker, 'run_three_pass', side_effect=run_three_pass_wrapper(orig_run))
            )

        try:
            worker.main(client_factory=factory)
        except _SimulatedWorkerExit as exc:
            code = exc.code
        except SystemExit as exc:
            if isinstance(exc.code, int):
                code = exc.code
            elif exc.code is None:
                code = 0
            else:
                err_buf.write(f'{exc.code}\n')
                code = 1
        else:
            code = 0

    return SimpleNamespace(returncode=code, stdout=out_buf.getvalue(), stderr=err_buf.getvalue())


def make_fast_review15_case(source=review15.gap.fixtures.SOURCE):
    """Return a Review15Regressions case whose ``_worker`` and ``_fresh_control`` run in-process."""
    class _FastReview15Case(review15.Review15Regressions):
        def _harness(self, src=review15.gap.fixtures.SOURCE):
            super()._harness(src)
            self.native._fresh_control = self._fresh_control

        def _worker(self, command, *, failure='', boundary='settled', stage=None, exit_code=0):
            child = run_worker_in_process(
                self.h,
                command[3:],
                failure=failure,
                boundary=boundary,
                stage=stage,
            )
            self.assertEqual(exit_code, child.returncode, child.stderr + child.stdout)
            return child.stdout

        def _fresh_control(self):
            control = fixtures._Harness(
                {'case': 'undamaged-control'},
                config=copy.deepcopy(self.h.config),
                source_text=review15.gap.MULTI_SOURCE,
            )
            try:
                command, *_ = control.admit()
                proc = run_worker_in_process(control, command[3:])
                self.assertEqual(0, proc.returncode, proc.stderr + proc.stdout)
                rows = control.rows()
                self.assertEqual(20, len(rows))
                return rows
            finally:
                control.close()

    case = _FastReview15Case()
    case._harness(source)
    return case
