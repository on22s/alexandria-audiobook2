"""Launcher descriptors execute their real prerequisite expressions in Node."""
from tests.test_support import (get_isolated_git_environment, isolate_git_environment,
                               run_bash_fixture, write_bash_fixture)
import json
import hashlib
import importlib.util
import os
import re
import shlex
import shutil
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def get_descriptor(path):
    result=subprocess.run(['node','-e','process.stdout.write(JSON.stringify(require(process.argv[1])))',str(path)],capture_output=True,text=True,check=True)
    return json.loads(result.stdout)


class LauncherLlamaAssetTests(unittest.TestCase):
    def test_fresh_app_install_provisions_the_same_backend_setup_as_preparer(self):
        install=get_descriptor(ROOT/'install.js')
        calls=[step for step in install['run'] if step['method']=='script.start' and step['params']['uri']=='llama_cpp.js']
        self.assertEqual(2,len(calls),'app and AMD preparer must share one llama_cpp installer')
        app,prep=calls
        self.assertEqual('{{local.venv}}',app['params']['params']['venv']);self.assertNotIn('when',app)
        self.assertEqual('{{local.venv}}',prep['params']['params']['venv']);self.assertIn("gpu === 'amd'",prep['when'])
        child=get_descriptor(ROOT/'llama_cpp.js')
        for platform,gpu in (('linux','amd'),('linux','nvidia'),('win32','nvidia'),('darwin','apple'),('linux','cpu'),('win32','amd')):
            script="""const d=require(process.argv[1]);const platform=process.argv[2],gpu=process.argv[3],input={};const out=d.run.filter(s=>!s.when||eval(s.when.slice(2,-2)));process.stdout.write(JSON.stringify(out));"""
            run=subprocess.run(['node','-e',script,str(ROOT/'llama_cpp.js'),platform,gpu],capture_output=True,text=True,check=True)
            active=json.loads(run.stdout);self.assertEqual(1,len(active),(platform,gpu))
            self.assertIn('llama-cpp-python[server]==0.3.38',active[0]['params']['message'])
            self.assertIn('--no-binary llama-cpp-python',active[0]['params']['message'])
            intended='HIP' if (platform,gpu)==('linux','amd') else 'CUDA' if gpu=='nvidia' else 'METAL' if platform=='darwin' else None
            flags=str(active[0]['params'].get('env',{}))+active[0]['params']['message']
            if intended:self.assertIn('GGML_'+intended+'=ON',flags)

    def test_normal_install_without_sibling_passes_and_missing_prerequisites_still_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'app/env').mkdir(parents=True);(root/'model.gguf').write_bytes(b'fixture')
            script="""const fs=require('fs'),path=require('path'),d=require(process.argv[1]);const root=process.argv[2],args={model:process.argv[3]},local={};const exists=p=>fs.existsSync(path.resolve(root,p));const out=d.run.filter(s=>s.method==='script.return').map(s=>eval(s.when.slice(2,-2)));process.stdout.write(JSON.stringify(out));"""
            def abort(model):
                result=subprocess.run(['node','-e',script,str(ROOT/'start_llm.js'),str(root),model],capture_output=True,text=True,check=True)
                return json.loads(result.stdout)[0]
            self.assertFalse(abort('model.gguf'));self.assertTrue(abort('missing.gguf'))
            (root/'app/env').rmdir();self.assertTrue(abort('model.gguf'))
        shell=next(step for step in get_descriptor(ROOT/'start_llm.js')['run'] if step['method']=='shell.run')
        self.assertEqual('app/env',shell['params']['venv'])

    def test_model_value_is_an_argument_in_the_documented_structured_command(self):
        shell=next(step for step in get_descriptor(ROOT/'start_llm.js')['run'] if step['method']=='shell.run')
        command=shell['params']['message'];self.assertIsInstance(command,dict)
        self.assertEqual(['python','-m','llama_cpp.server'],command['_'][:3])
        self.assertIn('--model={{args.model}}',command['_'])
        self.assertIn('--port',command['_']);self.assertIn('{{local.port}}',command['_'])
        self.assertNotIn('args.model',str(shell['params'].get('env',{})))

    def test_whisper_pins_are_shared_and_checked_before_any_build_or_success_notice(self):
        self.assertTrue((ROOT/'whisper_assets.json').is_file(),'source and model require immutable pins')
        assets=json.loads((ROOT/'whisper_assets.json').read_text())
        self.assertEqual(40,len(assets['source_commit']));self.assertEqual(40,len(assets['model_revision']));self.assertEqual(64,len(assets['model_sha256']))
        steps=get_descriptor(ROOT/'install.js')['run']
        download=next(step for step in steps if step['method']=='fs.download')
        self.assertIn('/resolve/'+assets['model_revision']+'/',download['params']['url']);self.assertNotIn('/main/',download['params']['url'])
        verify=next(i for i,s in enumerate(steps) if 'verify_whisper_assets.py' in str(s.get('params',{})))
        builds=[i for i,s in enumerate(steps) if 'cmake' in str(s.get('params',{}))]
        self.assertTrue(builds);self.assertTrue(all(verify<i for i in builds))
        self.assertLess(verify,next(i for i,s in enumerate(steps) if s['method']=='notify'))

    def test_selected_build_commands_reach_uv_with_backend_and_constraints_in_native_bash(self):
        for platform,gpu,flag in (('linux','amd','HIP'),('linux','nvidia','CUDA'),('darwin','apple','METAL'),('linux','cpu',None)):
            with self.subTest(platform=platform,gpu=gpu),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);binary=root/'bin';binary.mkdir()
                uv=binary/'uv';write_bash_fixture(uv,'#!'+sys.executable+'\nimport json,os,sys;print(json.dumps({"args":sys.argv[1:],"cmake":os.environ.get("CMAKE_ARGS"),"ldflags":os.environ.get("LDFLAGS"),"uv_constraint":os.environ.get("UV_CONSTRAINT"),"pip_constraint":os.environ.get("PIP_CONSTRAINT")}))\n')
                rocminfo=binary/'rocminfo';write_bash_fixture(rocminfo,'#!/bin/sh\nprintf "Name: gfx1201\\nName: gfx1100\\n"\n')
                # The Python that runs the tests can have a llama_cpp. The environment here has none.
                write_bash_fixture(binary/'python','#!/bin/sh\nexit 1\n')
                script="const d=require(process.argv[1]),platform=process.argv[2],gpu=process.argv[3];process.stdout.write(JSON.stringify(d.run.find(s=>eval(s.when.slice(2,-2))).params));"
                selected=json.loads(subprocess.check_output(['node','-e',script,str(ROOT/'llama_cpp.js'),platform,gpu],text=True))
                env=dict(os.environ,PATH=str(binary)+os.pathsep+os.environ['PATH'])
                env.update({k:v.replace('{{args.constraints}}','retained-constraints.txt') for k,v in selected['env'].items()})
                result=run_bash_fixture(['-c',selected['message']],cwd=root,env=env,capture_output=True,text=True,check=True)
                captured=json.loads(result.stdout.splitlines()[0])
                self.assertEqual(['pip','install','llama-cpp-python[server]==0.3.38','--no-binary','llama-cpp-python'],captured['args'])
                self.assertEqual('retained-constraints.txt',captured['uv_constraint']);self.assertEqual(captured['uv_constraint'],captured['pip_constraint'])
                if flag:self.assertIn('GGML_'+flag+'=ON',captured['cmake'])
                else:self.assertEqual('-DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF',captured['cmake'])
                if flag=='HIP':self.assertIn('AMDGPU_TARGETS=gfx1201',captured['cmake']);self.assertNotIn('gfx1100',captured['cmake'])

    # What users without an AMD card get, word for word (#3805 must not change it).
    COMMAND='uv pip install llama-cpp-python[server]==0.3.38 --no-binary llama-cpp-python'
    OTHER_BACKENDS={('linux','nvidia'):'-DGGML_CUDA=ON',('win32','nvidia'):'-DGGML_CUDA=ON',('darwin','apple'):'-DGGML_METAL=ON',
                    ('linux','cpu'):'-DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF',('win32','amd'):'-DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF'}

    # Pinokio 8.4.1's rules for "when", "next" and "on" (kernel/api/index.js, kernel/shells.js).
    RUN_CHILD="""const d=require(process.argv[1]),[,,platform,gpu,printed,venv]=process.argv;const args={path:'app',venv,constraints:'c.txt'};
const regex=e=>{const m=/^\\/(.+)\\/([a-z]*)$/s.exec(e);return new RegExp(m[1],m[2]+'g')};const ran=[],notices=[];let i=0,input=null,stopped=false;
while(i!==null&&i<d.run.length){const s=d.run[i];let next=i+1<d.run.length?i+1:null;
 if('when' in s&&!eval(s.when.slice(2,-2))){i=next;input=null;continue}
 if('next' in s)next=s.next;
 if(s.method==='shell.run'){ran.push(s.params);let on=(s.params.on||[]).concat([{event:'/error:/i',break:true},{event:'/errno /i',break:true}]),text=printed;
  for(const h of on)if(h.break===false)text=text.replaceAll(regex(h.event),'');
  if(on.some(h=>h.break===true&&regex(h.event).test(text))){stopped=true;break}
  const seen=on.filter(h=>!('break' in h)).map(h=>[...printed.matchAll(regex(h.event))][0]).filter(Boolean);input={event:seen[0]}}
 else if(s.method==='notify')notices.push(s.params.html.replace(/{{(.*?)}}/g,(_,c)=>eval(c)));
 i=next}
process.stdout.write(JSON.stringify({ran,notices,stopped}))"""

    def run_child(self,platform,gpu,printed='',venv='.env-next'):
        # "node -e script a b" puts "a" at argv[1], so the script file comes first.
        return json.loads(subprocess.check_output(['node','-e',self.RUN_CHILD,str(ROOT/'llama_cpp.js'),platform,gpu,printed,venv],text=True))

    def run_amd_command(self,ldflags=None,build=0,load=0,old='',own=False):
        """Run the AMD command in Bash with stand-ins for uv, rocminfo and the environment's Python."""
        command=self.run_child('linux','amd')['ran'][0]['message']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=root/'calls'
            write_bash_fixture(root/'uv','#!/bin/bash\necho "uv $* | ${LDFLAGS-unset}" >> "$CALLS"\n[ "$2" != install ] || { [ "$BUILD" = 0 ] || echo "collect2: error: ld returned 1 exit status [Errno 2]"; exit "$BUILD"; }\n')
            write_bash_fixture(root/'python','#!/bin/bash\ncase "$2" in *dir_info*) exit "$OWN";; *__version__*) echo "$OLD"; exit;; esac\n'
                '[ -z "$PYTHONPATH" ] || { [ -d "$PYTHONPATH" ] && echo "$PYTHONPATH" >> "$CALLS.trial"; }\necho "python $* | ${LDFLAGS-unset}" >> "$CALLS"\n[ "$LOAD" = 0 ] || echo "RuntimeError: Failed to load shared library"\nexit "$LOAD"\n')
            write_bash_fixture(root/'rocminfo','#!/bin/sh\nprintf "Name: gfx1201\\n"\n')
            env=dict(os.environ,PATH=str(root)+os.pathsep+os.environ['PATH'],CALLS=str(calls),BUILD=str(build),LOAD=str(load),OLD=old,OWN=str(int(not own)))
            env.pop('LDFLAGS',None);env.pop('PYTHONPATH',None)
            if ldflags is not None:env['LDFLAGS']=ldflags
            result=run_bash_fixture(['-c',command],cwd=root,env=env,capture_output=True,text=True,check=True)
            trial=Path(str(calls)+'.trial');self.trials=trial.read_text().split() if trial.exists() else []
            return [call.replace(self.trials[0],'TRIAL') if self.trials else call for call in calls.read_text().splitlines()],result.stdout

    def test_other_backends_keep_their_exact_command_and_environment(self):
        for (platform,gpu),cmake in self.OTHER_BACKENDS.items():
            with self.subTest(platform=platform,gpu=gpu):
                result=self.run_child(platform,gpu,'llama_cpp result: 1')
                self.assertEqual([{'path':'{{args.path}}','venv':'{{args.venv}}','message':self.COMMAND,'env':{
                    'UV_CONSTRAINT':'{{args.constraints}}','PIP_CONSTRAINT':'{{args.constraints}}','CMAKE_ARGS':cmake}}],result['ran'])
                self.assertEqual([],result['notices'])

    def test_amd_build_appends_the_linker_flag_to_the_flags_of_the_environment(self):
        flag='-Wl,--allow-shlib-undefined'
        for ldflags,expected in ((None,[flag]),('',[flag]),('-Wl,-O2 -L/conda/lib',['-Wl,-O2','-L/conda/lib',flag])):
            with self.subTest(ldflags=ldflags):
                calls,_=self.run_amd_command(ldflags)
                command,_,used=calls[0].partition(' | ')
                self.assertEqual(self.COMMAND,command)
                self.assertEqual(expected,used.split())

    def test_amd_build_is_imported_and_only_a_broken_package_is_removed(self):
        load='python -c import llama_cpp';remove='uv pip uninstall llama-cpp-python'
        for build,imported,after_build in ((0,0,[load]),(0,1,[load,remove]),(1,0,[])):
            with self.subTest(build=build,load=imported):
                calls,printed=self.run_amd_command(build=build,load=imported)
                self.assertEqual([self.COMMAND]+after_build,[call.partition(' | ')[0] for call in calls])
                result=self.run_child('linux','amd',printed)
                self.assertFalse(result['stopped'],'the notice must come after a failure')
                failed=bool(build or imported)
                self.assertEqual(int(failed),len(result['notices']))
                if failed:
                    self.assertIn('did not build or did not load in .env-next.',result['notices'][0])
                    self.assertIn('The LLM Server and the profile stage of Voice Lab need it.',result['notices'][0])
                    self.assertIn('click Reinstall.',result['notices'][0])

    def test_an_older_version_that_loads_stays_until_the_new_one_has_loaded(self):
        load='python -c import llama_cpp';trial=self.COMMAND+' --target '
        for build,loads,expected in ((0,0,[trial+'TRIAL',load,self.COMMAND,load]),(0,1,[trial+'TRIAL',load]),(1,0,None)):
            with self.subTest(build=build,load=loads):
                calls,printed=self.run_amd_command(build=build,load=loads,old='0.3.23')
                calls=[call.partition(' | ')[0] for call in calls]
                if expected is None:
                    self.assertEqual(1,len(calls));self.assertTrue(calls[0].startswith(trial),calls)
                else:
                    self.assertEqual(expected,calls);self.assertFalse(Path(self.trials[0]).exists(),'the trial folder must go')
                result=self.run_child('linux','amd',printed)
                self.assertEqual(int(bool(build or loads)),len(result['notices']))
                for notice in result['notices']:self.assertIn('An older version that loads stays.',notice)

    def test_the_same_version_is_not_built_for_a_trial(self):
        calls,_=self.run_amd_command(old='0.3.38')
        self.assertEqual([self.COMMAND,'python -c import llama_cpp'],[call.partition(' | ')[0] for call in calls])

    def test_a_build_from_a_folder_of_the_user_stays(self):
        calls,printed=self.run_amd_command(old='0.3.23',own=True)
        self.assertEqual(['uv pip install llama-cpp-python[server] --no-binary llama-cpp-python'],[call.partition(' | ')[0] for call in calls])
        self.assertEqual([],self.run_child('linux','amd',printed)['notices'])

    def test_only_a_loading_build_from_a_folder_counts_as_the_users_own(self):
        """Runs the real check: the calls above only see that the command asks for it."""
        command=self.run_child('linux','amd')['ran'][0]['message']
        check=shlex.split(re.search(r'if (python -c "[^"]*dir_info[^"]*")',command)[1])[2]
        folder,wheel='{"url":"file:///src","dir_info":{}}','{"url":"file:///a.tar.gz","archive_info":{}}'
        for source,module,own in ((folder,'',True),(folder.replace('{}','{"editable":true}'),'',True),(wheel,'',False),
                                  (None,'',False),(folder,'raise OSError("no library")',False)):
            with self.subTest(source=source,module=module),tempfile.TemporaryDirectory() as root:
                info=Path(root,'llama_cpp_python-0.3.23.dist-info');info.mkdir()
                (info/'METADATA').write_text('Metadata-Version: 2.1\nName: llama-cpp-python\nVersion: 0.3.23\n')
                Path(root,'llama_cpp.py').write_text(module)
                if source:(info/'direct_url.json').write_text(source)
                result=subprocess.run([sys.executable,'-c',check],env={**os.environ,'PYTHONPATH':root},capture_output=True)
                self.assertEqual(own,result.returncode==0,result.stderr)

    def test_the_notice_says_who_needs_the_package(self):
        app,preparer='The LLM Server and the profile stage of Voice Lab need it.','The annotation in the Preparer needs it.'
        for venv,needs,other in (('env',app,preparer),('.env-next',app,preparer),('../preparer_env',preparer,app),('../.preparer_env-next',preparer,app)):
            with self.subTest(venv=venv):
                notice,=self.run_child('linux','amd','llama_cpp result: 1',venv)['notices']
                self.assertIn(needs,notice);self.assertNotIn(other,notice)

    def test_the_terminal_echo_of_the_amd_command_is_not_taken_for_its_result(self):
        command=self.run_child('linux','amd')['ran'][0]['message']
        self.assertEqual([],self.run_child('linux','amd',command)['notices'])


class WhisperAssetVerificationTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'native Linux owned-hook cleanup')
    def test_git_fsmonitor_timeout_stops_hook_without_accepting_unverified_assets(self):
        import shlex
        import time
        from unittest.mock import patch
        import subprocess_ownership
        pidfile = self.root / 'hook.pid'
        pidtmp = self.root / 'hook.pid.tmp'
        hook = self.root / 'hook'
        # Pure POSIX sh publishes the PID atomically before exec'ing sleep, and
        # waiting for pidfile itself before the timeout clock begins removes the
        # startup race under CPU load (#3820).
        hook.write_text(
            '#!/bin/sh\n'
            f'printf %s "$$" > {shlex.quote(str(pidtmp))} && mv {shlex.quote(str(pidtmp))} {shlex.quote(str(pidfile))}\n'
            'exec sleep 30\n'
        )
        hook.chmod(0o700)
        subprocess.run(['git', '-C', str(self.source), 'config', 'core.fsmonitor', str(hook)], check=True, env=get_isolated_git_environment())
        real_start = subprocess_ownership.start_owned_subprocess

        def start_and_wait_for_hook(command, *args, **kwargs):
            process = real_start(command, *args, **kwargs)
            if 'diff' in command:
                wait_until = time.monotonic() + 10.0
                while not pidfile.exists() and process.poll() is None and time.monotonic() < wait_until:
                    time.sleep(0.01)
            return process

        started = time.monotonic()
        with patch.object(subprocess_ownership, 'start_owned_subprocess', side_effect=start_and_wait_for_hook), \
             patch.object(self.verifier, 'GIT_PROBE_TIMEOUT_SECONDS', 0.5, create=True):
            with self.assertRaises(subprocess.TimeoutExpired):
                self.verifier.verify_whisper_assets(self.root)
        self.assertLess(time.monotonic() - started, 15)
        self.assertTrue(pidfile.exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pidfile.read_text()), 0)
        self.assertEqual(self.content, self.model.read_bytes())
        subprocess.run(['git', '-C', str(self.source), 'config', '--unset', 'core.fsmonitor'], check=True, env=get_isolated_git_environment())
        self.assertEqual(self.assets, dict(self.verifier.verify_whisper_assets(self.root),
                                          model_filename=self.model.name))

    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('tested_whisper_verifier',ROOT/'tools/verify_whisper_assets.py')
        cls.verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.verifier)

    def setUp(self):
        isolate_git_environment(self)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.source=self.root/'whisper.cpp';self.source.mkdir();self.tracked=self.source/'source.c';self.tracked.write_bytes(b'known tracked source bytes\n')
        subprocess.run(['git','init','-q',str(self.source)],check=True, env=get_isolated_git_environment())
        subprocess.run(['git','-C',str(self.source),'add','source.c'],check=True, env=get_isolated_git_environment())
        subprocess.run(['git','-C',str(self.source),'-c','user.name=Fixture','-c','user.email=fixture@example.test','commit','-qm','fixture'],check=True, env=get_isolated_git_environment())
        self.commit=subprocess.check_output(['git','-C',str(self.source),'rev-parse','HEAD'],text=True, env=get_isolated_git_environment()).strip()
        self.model=self.root/'models/whisper.cpp/ggml-small.en.bin';self.model.parent.mkdir(parents=True)
        self.content=b'known model fixture bytes'*(1024*100);self.model.write_bytes(self.content)
        self.assets={'source_commit':self.commit,'model_filename':self.model.name,'model_sha256':hashlib.sha256(self.content).hexdigest()}
        (self.root/'whisper_assets.json').write_text(json.dumps(self.assets))

    def test_valid_full_streamed_bytes_and_tracked_source_are_verified_without_mutation(self):
        before=self.model.read_bytes();result=self.verifier.verify_whisper_assets(self.root)
        self.assertEqual(self.assets['source_commit'],result['source_commit']);self.assertEqual(self.assets['model_sha256'],result['model_sha256'])
        self.assertEqual(before,self.model.read_bytes());self.assertEqual(b'known tracked source bytes\n',self.tracked.read_bytes())

    def test_wrong_commit_and_dirty_tracked_source_are_rejected_before_success(self):
        self.assets['source_commit']='0'*40;(self.root/'whisper_assets.json').write_text(json.dumps(self.assets))
        with self.assertRaisesRegex(ValueError,'commit differs'):self.verifier.verify_whisper_assets(self.root)
        self.assets['source_commit']=self.commit;(self.root/'whisper_assets.json').write_text(json.dumps(self.assets));self.tracked.write_bytes(b'altered tracked source')
        with self.assertRaisesRegex(ValueError,'tracked changes'):self.verifier.verify_whisper_assets(self.root)

    def test_empty_truncated_and_tail_corrupted_model_bytes_are_rejected_and_preserved(self):
        for content in (b'',self.content[:-1],self.content[:-1]+b'!'):
            with self.subTest(length=len(content)):
                self.model.write_bytes(content)
                with self.assertRaisesRegex(ValueError,'checksum mismatch'):self.verifier.verify_whisper_assets(self.root)
                self.assertEqual(content,self.model.read_bytes(),'validation must not delete or silently replace user bytes')

    def test_missing_model_fails_and_cli_exits_nonzero_on_corruption(self):
        self.model.unlink()
        with self.assertRaises(FileNotFoundError):self.verifier.verify_whisper_assets(self.root)
        helper=self.root/'tools/verify_whisper_assets.py';helper.parent.mkdir();shutil.copy2(ROOT/'tools/verify_whisper_assets.py',helper)
        (self.root/'app').mkdir()
        # The owner's platform modules load lazily; macOS needs these two as well.
        # The owner's platform modules load lazily; macOS and Windows each need
        # their own pair, and the Windows pair pulls two more in-repo modules.
        for name in ('subprocess_ownership.py','macos_subprocess_owner.py','macos_subprocess_kernel.py',
                     'windows_subprocess_owner.py','windows_subprocess_job.py','json_depth.py','json_metadata.py'):
            shutil.copy2(ROOT/'app'/name,self.root/'app'/name)
        self.model.write_bytes(self.content)
        result=subprocess.run([sys.executable,str(helper)],capture_output=True,text=True, env=get_isolated_git_environment())
        self.assertEqual(0,result.returncode,result.stderr);self.assertEqual(self.assets['model_sha256'],json.loads(result.stdout)['model_sha256'])
        self.model.write_bytes(b'corrupt')
        result=subprocess.run([sys.executable,str(helper)],capture_output=True,text=True, env=get_isolated_git_environment())
        self.assertNotEqual(0,result.returncode);self.assertIn('checksum mismatch',result.stderr);self.assertEqual('',result.stdout)
