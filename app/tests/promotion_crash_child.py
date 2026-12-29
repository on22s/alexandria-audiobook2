"""Spawn targets for promotion transactions, independent of the HTTP tests."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import promote_adapters as promotion
from adapter_publication import CLI_PUBLICATION_JOURNAL

# An isolated saved source can reproduce the old defect without editing the tree.
if os.environ.get("PROMOTION_BASELINE_FILE"):
    spec = importlib.util.spec_from_file_location("promotion_baseline", os.environ["PROMOTION_BASELINE_FILE"])
    promotion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promotion)


def _configure_child(fixture):
    for name, path in zip(("MODELS", "SOURCE", "GATES", "BACKUPS"), fixture, strict=False):
        setattr(promotion, name, str(path))
    promotion.GATE_PREFIX = "gate_promote__"


def _run_crash(operation, point, fixture):
    _configure_child(fixture)
    replace = os.replace
    def crash_after_replace(source, target):
        result = replace(source, target)
        src, dst = Path(source), Path(target)
        reached = ((point == "original" and dst.parent.name == "originals" and dst.name == "a")
                   or (point == "first" and dst == Path(promotion.MODELS, "a"))
                   or (point == "second" and dst == Path(promotion.MODELS, "b"))
                   or (point == "manifest" and dst == Path(promotion.MODELS, "manifest.json"))
                   or (point == "receipt" and dst == Path(promotion.BACKUPS, "stamp.json")))
        if point == "committed" and dst.name == CLI_PUBLICATION_JOURNAL:
            reached = json.loads(dst.read_text())["status"] == "committed"
        if reached:
            os._exit(73)
        return result
    with patch.object(promotion.os, "replace", side_effect=crash_after_replace):
        if operation == "promotion":
            promotion.promote(["a", "b"], "stamp", False)
        else:
            promotion.rollback("stamp")


def _run_observed_scores(fixture, ready, entered):
    _configure_child(fixture)
    scores = promotion.shipped_scores
    lock = promotion.file_lock
    @contextlib.contextmanager
    def observed_lock(path, *args, **kwargs):
        if not ready.is_set():
            try:
                with lock(path, timeout=0):
                    raise AssertionError('parent manifest lock did not exclude child')
            except TimeoutError:
                ready.set()
        with lock(path, *args, **kwargs):
            yield
    def observed_scores():
        entered.set()
        return scores()
    with patch.object(promotion, "shipped_scores", side_effect=observed_scores), \
         patch.object(promotion, "file_lock", side_effect=observed_lock):
        os._exit(promotion.promote(["a", "b"], "stamp", False))


def _run_recovery_crash(fixture, point):
    _configure_child(fixture)
    models, _source, _gates, backups = fixture
    replace, remove, rmtree = os.replace, os.remove, promotion.shutil.rmtree
    def replaced(source, target):
        result = replace(source, target)
        dst = Path(target)
        reached = ((point == "adapter" and dst == models / "a")
                   or (point == "manifest" and dst == models / "manifest.json"))
        if point == "terminal" and dst.name == CLI_PUBLICATION_JOURNAL:
            reached = json.loads(dst.read_text())["status"] == "recovered"
        if reached:
            os._exit(74)
        return result
    def removed(target, *args, **kwargs):
        result = remove(target, *args, **kwargs)
        if point == "receipt" and Path(target) == backups / "stamp.json":
            os._exit(74)
        return result
    def cleaned(target, *args, **kwargs):
        result = rmtree(target, *args, **kwargs)
        if point == "cleanup" and Path(target).name.startswith(".promotion-"):
            os._exit(74)
        return result
    with patch.object(promotion.os, "replace", side_effect=replaced), \
         patch.object(promotion.os, "remove", side_effect=removed), \
         patch.object(promotion.shutil, "rmtree", side_effect=cleaned):
        promotion.recover_publication()
