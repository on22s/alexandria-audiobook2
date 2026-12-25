"""Hypothesis property tests for /proc stat parsing and worker group validation (#4059, #4005)."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import subprocess_ownership as ownership


_PROC_STATES = st.sampled_from([b"R", b"S", b"D", b"T", b"t", b"Z", b"X", b"I"])
_PIDS = st.integers(min_value=1, max_value=4_194_304)
_STARTTIMES = st.integers(min_value=0, max_value=2**63 - 1).map(str)


class _FakeStatPath:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read_bytes(self) -> bytes:
        return self._payload

    def read_text(self, encoding=None, errors="strict") -> str:
        return self._payload.decode(encoding or "utf-8", errors=errors)


def _build_stat_line(pid: int, comm: bytes, state: bytes, ppid: int, pgrp: int, starttime: str) -> bytes:
    fields = [
        state,
        str(ppid).encode("ascii"),
        str(pgrp).encode("ascii"),
        str(pgrp).encode("ascii"),
        b"0", b"-1", b"4194304",
        b"0", b"0", b"0", b"0",
        b"0", b"0", b"0", b"0",
        b"20", b"0", b"1", b"0",
        starttime.encode("ascii"),
        b"0", b"0",
    ]
    return f"{pid} (".encode("ascii") + comm + b") " + b" ".join(fields) + b"\n"


class SubprocessOwnershipPropertyTests(unittest.TestCase):
    def test_properties_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured, "expected at least one @given property in this module")
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        pid=_PIDS,
        comm=st.binary(min_size=0, max_size=64),
        state=_PROC_STATES,
        ppid=_PIDS,
        pgrp=_PIDS,
        starttime=_STARTTIMES,
    )
    @example(pid=1234, comm=b"bad\xffname", state=b"S", ppid=42, pgrp=1234, starttime="987654")
    @example(pid=1234, comm=b"a) (b) \xff\x80\n\t)", state=b"R", ppid=99, pgrp=99, starttime="0")
    def test_any_comm_bytes_preserve_ppid_and_starttime(
        self, pid, comm, state, ppid, pgrp, starttime
    ):
        payload = _build_stat_line(pid, comm, state, ppid, pgrp, starttime)
        with patch.object(ownership, "Path", return_value=_FakeStatPath(payload)):
            got_ppid, got_birth = ownership.get_process_record(pid)
        self.assertEqual(ppid, got_ppid)
        self.assertEqual(starttime, got_birth)

    @given(
        raw=st.one_of(
            st.none(),
            st.booleans(),
            st.integers(),
            st.text(max_size=16),
            st.tuples(st.one_of(st.integers(max_value=0), st.booleans(), st.text(max_size=8)),
                      st.text(max_size=16)),
            st.tuples(st.integers(min_value=1, max_value=4_194_304),
                      st.one_of(st.just(""), st.none(), st.integers(), st.binary(max_size=8))),
        )
    )
    def test_invalid_worker_group_metadata_is_always_rejected(self, raw):
        proc = SimpleNamespace(_alexandria_worker_group=raw)
        self.assertIsNone(ownership._get_tracked_worker_group(proc))


if __name__ == "__main__":
    unittest.main()
