"""Displayed and remote-shell commands carry values as literal arguments."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import lmstudio_settings as settings
from tests.lmstudio_settings_family import LMSTUDIO_SETTINGS_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_support import run_bash_fixture, write_bash_fixture
from script_preflight import replacement_repair_hint


class CommandBoundaryTests(unittest.TestCase):
    def test_windows_repair_hint_uses_current_interpreter_and_powershell_literals(self):
        executable = r'C:\App Root\app\env\Scripts\python.exe'
        for source in (r'C:\Books\A B.txt', r"C:\Books\reader's book.txt", r'C:\Books\book;$(touch bad).txt'):
            with self.subTest(source=source), patch.object(sys, 'platform', 'win32'), patch.object(sys, 'executable', executable):
                hint = replacement_repair_hint(source)
                self.assertIn('PowerShell', hint)
                self.assertNotIn('env/bin/python', hint)
                self.assertIn("& '" + executable + "' repair_source_encoding.py --apply -- '" + source.replace("'", "''") + "'", hint)

    def test_repair_hint_executes_literal_filename_not_extra_shell_statements(self):
        """The emitted POSIX command must carry the name as one literal argument.

        This executes the POSIX form, so the emitting branch is forced here: on
        Windows the hint correctly renders a PowerShell command instead, which
        is a different command language and is pinned as text by
        test_windows_repair_hint_uses_current_interpreter_and_powershell_literals.
        The names never become files, only argv, so no illegal native name is built.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);binary=root/'app/env/bin';binary.mkdir(parents=True)
            recorder=binary/'python'
            write_bash_fixture(recorder,'#!'+sys.executable+'\nimport json,pathlib,sys\npathlib.Path("argv.json").write_text(json.dumps(sys.argv[1:]))\n')
            sentinel=root/'injected'
            names=['ordinary name.txt',"quote'book.txt",'line\nbreak.txt','-book.txt',f'book; touch {sentinel}; #',f'book$(touch {sentinel}).txt',f'book`touch {sentinel}`.txt']
            for name in names:
                with self.subTest(name=name):
                    with patch.object(sys,'platform','linux'):
                        hint=replacement_repair_hint(name)
                    command=hint.split('it with\n',1)[1].split('\nwhich writes',1)[0].strip()
                    result=run_bash_fixture(['-c',command],cwd=root,capture_output=True,text=True,timeout=3)
                    self.assertEqual(0,result.returncode,result.stdout+result.stderr)
                    argv=json.loads((root/'app/argv.json').read_text())
                    self.assertEqual(['repair_source_encoding.py','--apply','--',name],argv)
                    self.assertFalse(sentinel.exists())

    def test_invalid_ports_reject_before_transport(self):
        for port in ('1234; touch injected','$(touch injected)','-1','0','65536','1.5',True,1.5,None,{},'１２３４','9'*5000):
            with self.subTest(port=port), patch_family(LMSTUDIO_SETTINGS_FAMILY,'_ssh_run') as transport:
                ok,message=settings.ensure_remote_server_running('fixture',port)
                self.assertFalse(ok)
                self.assertIn('port',message.lower())
                transport.assert_not_called()

    def test_decimal_ports_form_exact_safe_start_command(self):
        for port in (1,65535,1234,'1234',' 1234 ','0'*5000+'1234'):
            with self.subTest(port=port),patch_family(LMSTUDIO_SETTINGS_FAMILY,'_remote_server_bound',return_value=False),patch_family(LMSTUDIO_SETTINGS_FAMILY,'_ssh_run',return_value=subprocess.CompletedProcess([],0,'','')) as run:
                ok,_=settings.ensure_remote_server_running('fixture',port)
                self.assertTrue(ok)
                self.assertEqual(['lms','server','start','--port',str(int(port.strip().lstrip('0') or '0') if isinstance(port,str) else port),'--bind','0.0.0.0'],shlex.split(run.call_args.args[1]))
