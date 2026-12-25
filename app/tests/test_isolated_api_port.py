"""Assigned port receipt comes from the socket the disposable server retains."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch
import run_isolated_api_tests as runner
from tests.test_support import HANG_SECONDS


class IsolatedApiPortTests(unittest.TestCase):
    def test_native_bound_socket_is_retained_for_server_run(self):
        probe = '''
import errno,json,os,socket
from pathlib import Path
from unittest.mock import patch
import uvicorn
import run_isolated_api_tests as runner
observed=[]
def run(server,sockets=None):
 assert len(sockets)==1
 listener=sockets[0]
 port=runner.get_isolated_server_port(Path(os.environ['ALEXANDRIA_DATA_DIR']))
 assert listener.getsockname()==('127.0.0.1',port)
 assert listener.fileno()>=0
 with socket.socket() as competitor:
  try:competitor.bind(('127.0.0.1',port))
  except OSError as e:assert e.errno==errno.EADDRINUSE,e
  else:raise AssertionError('competitor acquired live server port')
 observed.append(listener)
with patch.object(uvicorn.Server,'run',run):runner.run_isolated_server()
assert len(observed)==1 and observed[0].fileno()==-1
print('PORT_OWNERSHIP='+json.dumps({'port':runner.get_isolated_server_port(Path(os.environ['ALEXANDRIA_DATA_DIR'])),'same_bound_socket':True,'competitor_rejected':True,'closed_after_server_return':True}))
'''
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable,'-c',probe], cwd=Path(runner.__file__).parent,
                                    env=dict(os.environ,ALEXANDRIA_DATA_DIR=tmp),
                                    capture_output=True,text=True,timeout=HANG_SECONDS)
            self.assertEqual(0,result.returncode,result.stderr)
            line=next(line for line in result.stdout.splitlines() if line.startswith('PORT_OWNERSHIP='))
            self.port_artifact=json.loads(line.split('=',1)[1])

    def test_metadata_missing_invalid_and_valid_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=root/'server_port.json'
            self.assertIsNone(runner.get_isolated_server_port(root))
            for value in (None,True,False,0,-1,65536,123.0,'123',[],{}):
                receipt.write_text(json.dumps({'port':value}))
                with self.subTest(value=value),self.assertRaises(ValueError):
                    runner.get_isolated_server_port(root)
            for value in (1,65535):
                receipt.write_text(json.dumps({'port':value}))
                self.assertEqual(value,runner.get_isolated_server_port(root))
            receipt.write_text('{invalid')
            with self.assertRaises(json.JSONDecodeError):runner.get_isolated_server_port(root)

    def test_windows_receipt_open_denial_retries_until_readable_or_deadline(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                server = MagicMock()
                server.poll.return_value = None

                def launch(command, **kwargs):
                    receipt = Path(kwargs['env']['ALEXANDRIA_DATA_DIR']) / 'server_port.json'
                    receipt.write_text('{"port": 18765}', encoding='utf-8')
                    return server

                attempts = []

                def open_receipt(path, **kwargs):
                    attempts.append(path)
                    if persistent or len(attempts) == 1:
                        raise PermissionError(errno.EACCES, 'Permission denied', str(path))
                    return path.open(**kwargs)

                with patch.object(runner.sys, 'platform', 'win32'), \
                     patch.object(runner, 'start_owned_subprocess', side_effect=launch), \
                     patch.object(runner, 'open', side_effect=open_receipt, create=True), \
                     patch.object(runner.time, 'monotonic', side_effect=[0, 0, 0.1, 20]), \
                     patch.object(runner.time, 'sleep') as sleep, \
                     patch.object(runner, 'urlopen') as ready, \
                     patch.object(runner.subprocess, 'run') as suite, \
                     patch.object(runner, 'stop_owned_subprocess') as stop:
                    if persistent:
                        with self.assertRaisesRegex(RuntimeError, 'within 20 seconds'):
                            runner.main([])
                        ready.assert_not_called()
                        suite.assert_not_called()
                    else:
                        suite.return_value.returncode = 0
                        self.assertEqual(0, runner.main([]))
                        ready.assert_called_once()
                        self.assertIn('http://127.0.0.1:18765', suite.call_args.args[0])
                    self.assertEqual(2, len(attempts))
                    self.assertEqual(2, server.poll.call_count)
                    self.assertEqual([call(0.1)] * (2 if persistent else 1), sleep.call_args_list)
                    self.assertFalse(attempts[0].parent.exists())
                    stop.assert_called_once_with(server, timeout=10, force_after_grace=True)

    def test_parent_failure_and_timeout_stop_only_owned_child_and_remove_state(self):
        for mode in ('timeout','invalid','exited'):
            with self.subTest(mode=mode):
                server=MagicMock();server.pid=12345678;server.poll.return_value=1 if mode=='exited' else None
                observed={}
                def launch(command,**kwargs):
                    observed['root']=Path(kwargs['env']['ALEXANDRIA_DATA_DIR'])
                    self.assertEqual('0',kwargs['env']['ALEXANDRIA_PORT'])
                    self.assertEqual('127.0.0.1',kwargs['env']['ALEXANDRIA_HOST'])
                    return server
                def port(path):
                    if mode=='invalid':raise ValueError('invalid port receipt')
                    return None
                expected=ValueError if mode=='invalid' else RuntimeError
                with patch.object(runner,'start_owned_subprocess',side_effect=launch), \
                     patch.object(runner,'get_isolated_server_port',side_effect=port), \
                     patch.object(runner.time,'monotonic',side_effect=[0,0,21]), \
                     patch.object(runner.time,'sleep'),patch.object(runner,'stop_owned_subprocess') as stop, \
                     patch.object(runner,'urlopen',side_effect=AssertionError('unpublished port reached readiness')), \
                     patch.object(runner.subprocess,'run',side_effect=AssertionError('failed startup reached suite')):
                    with self.assertRaises(expected):runner.main([])
                self.assertFalse(observed['root'].exists())
                stop.assert_called_once_with(server,timeout=10,force_after_grace=runner.sys.platform == 'win32')


class IsolatedApiCleanupTests(unittest.TestCase):
    def test_readiness_error_preserved_without_unix_killpg_and_owner_is_reaped(self):
        from types import SimpleNamespace
        import subprocess_ownership as ownership
        server=MagicMock();server.poll.return_value=None;server.pid=12345678
        server._alexandria_control=None
        job=SimpleNamespace(handle=object(),active=1)
        job.get_active_process_count=lambda:job.active
        control=MagicMock();control.job=job
        server._alexandria_windows_owner=control
        server._alexandria_control=control
        control.sendall.side_effect=lambda message:setattr(job,'active',0)
        control.terminate.side_effect=lambda:setattr(job,'active',0)
        original=RuntimeError('readiness refused')
        with patch.object(runner.subprocess,'Popen',return_value=server), \
             patch.object(runner,'start_owned_subprocess',return_value=server,create=True), \
             patch.object(runner,'get_isolated_server_port',return_value=18765), \
             patch.object(runner,'urlopen',side_effect=original), \
             patch.object(ownership.sys,'platform','win32'), \
             patch.object(runner.os,'killpg',side_effect=AttributeError('killpg unavailable'),create=True) as killpg:
            with self.assertRaises(RuntimeError) as caught:runner.main([])
        self.assertIs(original,caught.exception)
        server.wait.assert_called_once_with()
        control.sendall.assert_called_once_with(b'15\n')
        control.terminate.assert_called_once_with()
        self.assertEqual(0,job.get_active_process_count())
        killpg.assert_not_called()
        control.close.assert_called_once_with()
