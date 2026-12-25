"""Reset and update admit mutation only after their shared awaited shutdown."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
PYTHON=os.environ.get('AA2_TEST_PYTHON',sys.executable)
WRITER_ARTIFACTS=['annotated_script.json','voice_config.json','state.json','chunks.json',
                  'cloned_audiobook.mp3','audiobook.m4b','chapter_exports','voicelines']
PRESERVED={'scripts/saved.json':'exact saved book',
           'voice_library.json':'exact reusable cast',
           'pronunciation.json':'shared lexicon'}


def fixture_env():
    # Native fixtures own a disposable data root; a caller's override must not
    # redirect the real Reset child into the caller's directory (#2562).
    return {name:value for name,value in os.environ.items()
            if name!='ALEXANDRIA_DATA_DIR'}


def snapshot(root):
    return {str(path.relative_to(root)):None if path.is_dir() else path.read_bytes()
            for path in root.rglob('*')}


def seed_caller(root):
    for name in WRITER_ARTIFACTS:
        path=root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if name in ('chapter_exports','voicelines'):
            path.mkdir(exist_ok=True)
            (path/'fixture.bin').write_bytes(b'caller fixture binary')
        else:
            path.write_bytes(b'caller active project fixture')
    for name,payload in PRESERVED.items():
        path=root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload.encode())


def descriptor(name):
    return json.loads(subprocess.check_output(['node','-e','process.stdout.write(JSON.stringify(require(process.argv[1])))',str(ROOT/name)],text=True))


class LauncherLifecycleTests(unittest.TestCase):
    def test_reset_and_update_use_the_same_awaited_step_before_any_mutation(self):
        for name in ('reset.js','update.js'):
            with self.subTest(name=name):
                run=descriptor(name)['run']
                self.assertEqual('stop_writers',run[0]['method'])
                self.assertEqual('launcher_lifecycle.js',run[0]['uri'])
                self.assertNotIn('script.stop',[step['method'] for step in run])
                if name == 'update.js':
                    self.assertEqual('git pull',run[1]['params']['message'])
                    self.assertEqual('install.js',run[2]['params']['uri'])

    def test_reset_delegates_the_canonical_book_cleanup_to_the_backend(self):
        source=(ROOT/'reset.js').read_text()
        self.assertNotIn('fs.rm',source)
        self.assertNotIn('resetPaths',source)
        run=descriptor('reset.js')['run']
        self.assertEqual(['stop_writers','recover_active_book','clear_active_book'],
                         [step['method'] for step in run])
        self.assertTrue(all(step['uri']=='launcher_lifecycle.js' for step in run))

    def test_all_root_writer_scripts_are_registered_and_callers_are_excluded(self):
        self.assertTrue((ROOT/'launcher_lifecycle.js').is_file())
        script="""const fs=require('fs'),path=require('path'),root=process.argv[1],Lifecycle=require(path.join(root,'launcher_lifecycle.js'));const helper=new Lifecycle();const actual=fs.readdirSync(root).filter(n=>n.endsWith('.js')).filter(n=>{const d=require(path.join(root,n));return Array.isArray(d.run)});process.stdout.write(JSON.stringify({actual,reset:helper.get_writer_scripts('reset.js'),update:helper.get_writer_scripts('update.js')}));"""
        result=json.loads(subprocess.check_output(['node','-e',script,str(ROOT)],text=True))
        self.assertEqual(set(result['actual'])-{'reset.js'},set(result['reset']))
        self.assertEqual(set(result['actual'])-{'update.js'},set(result['update']))
        self.assertIn('run_stage4_checkpoint.js',result['reset']);self.assertIn('start_llm.js',result['reset']);self.assertIn('install.js',result['reset'])

    def run_native_process(self,case):
        return subprocess.run(['node','-e',NATIVE_LIFECYCLE,str(ROOT),case,PYTHON],capture_output=True,text=True,timeout=20,env=fixture_env())

    def run_native_case(self,case):
        result=self.run_native_process(case)
        self.assertEqual(0,result.returncode,result.stdout+result.stderr)
        return json.loads(result.stdout)

    def test_held_shutdown_is_awaited_and_each_success_log_follows_completion(self):
        result=self.run_native_case('held')
        self.assertFalse(result['finishedWhileHeld']);self.assertEqual(result['stops'],result['logs'])
        self.assertEqual(7,len(result['stops']));self.assertNotIn('reset.js',result['stops'])

    def test_shutdown_failure_prevents_reset_deletions_and_update_pull_or_install(self):
        result=self.run_native_case('failure')
        self.assertEqual(['reset.js','update.js'],result['failedCallers']);self.assertEqual([],result['mutations'])

    def test_real_writer_children_exit_before_reset_and_saved_libraries_remain_exact(self):
        result=self.run_native_case('writers')
        self.assertEqual(3,result['nativeChildrenStopped'])
        self.assertEqual(len(WRITER_ARTIFACTS),result['pathsRemoved'])
        self.assertTrue(result['savedLibraryPreserved']);self.assertFalse(result['recreatedChunks'])

    def test_native_fixture_reset_ignores_an_inherited_caller_data_root(self):
        with tempfile.TemporaryDirectory(prefix='alexandria-caller-') as directory:
            caller=Path(directory).resolve()
            seed_caller(caller)
            before=snapshot(caller)
            with patch.dict(os.environ,{'ALEXANDRIA_DATA_DIR':str(caller)}):
                result=self.run_native_process('writers')
            self.assertEqual(before,snapshot(caller),
                             'fixture Reset followed the inherited caller data root')
            self.assertEqual(0,result.returncode,result.stdout+result.stderr)

    def test_cleanup_has_no_fixed_launcher_timeout(self):
        result=self.run_native_case('timeout')
        self.assertTrue(result['noFixedTimeout'])

    def test_foreign_missing_or_unmanaged_caller_cannot_stop_any_checkout_jobs(self):
        result=self.run_native_case('caller')
        self.assertEqual(3,result['rejected']);self.assertEqual([],result['stops'])

    def test_update_on_stop_filters_running_install_children_with_absolute_paths(self):
        result=self.run_native_case('update_on_stop_subsets')
        self.assertEqual(8,result['checkedSubsets'])
        self.assertTrue(result['curlyDirHandled'])

    def test_second_update_completes_after_stop_and_normal_update_stops_no_children(self):
        result=self.run_native_case('update_after_stop')
        self.assertEqual(['stop_writers','git pull','install.js'],result['normal']['steps'])
        self.assertEqual([],result['normal']['onStopChildren'])
        self.assertEqual(['stop_writers','git pull','install.js'],result['stopGitPull']['secondSteps'])
        self.assertEqual([],result['stopGitPull']['onStopChildren'])
        self.assertEqual([],result['resetIdleOnStopChildren'])
        for stage,expected_stopped in (('install.js',['install.js']),('torch.js',['install.js','torch.js']),('llama_cpp.js',['install.js','llama_cpp.js'])):
            with self.subTest(stage=stage):
                case=result['stopInstall'][stage]
                self.assertEqual(['stop_writers','git pull','install.js'],case['secondSteps'])
                self.assertEqual(expected_stopped,case['stoppedOnUserStop'])
                self.assertEqual([],case['secondCompletionOnStopChildren'])


NATIVE_LIFECYCLE = r"""
const assert=require('node:assert/strict'),fs=require('node:fs'),os=require('node:os'),path=require('node:path');
const {spawn}=require('node:child_process');
const root=process.argv[1],which=process.argv[2],Lifecycle=require(path.join(root,'launcher_lifecycle.js'));
const helper=new Lifecycle(),req=caller=>({parent:{path:path.join(root,caller)}});
const turn=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  if(which==='held'){
    let done=false;const queued=[],stops=[],logs=[];
    const kernel={api:{stop:r=>{stops.push(path.basename(r.params.uri));return new Promise(resolve=>queued.push(resolve))}}};
    const pending=helper.stop_writers(req('reset.js'),r=>logs.push(r.raw.match(/Stopped (.+)\r/)[1]),kernel).then(()=>{done=true});
    await turn();assert.equal(done,false);assert.deepEqual(logs,[]);assert.deepEqual(stops,['start.js']);
    for(let i=0;i<20&&!done;i++){const release=queued.shift();if(release){release()}await turn()}
    await pending;assert.equal(done,true);assert.deepEqual(stops,logs);
    console.log(JSON.stringify({finishedWhileHeld:false,stops,logs}));
  }else if(which==='failure'){
    const mutations=[],failedCallers=[];
    for(const caller of ['reset.js','update.js']){
      const steps=require(path.join(root,caller)).run;let calls=0;
      const kernel={api:{stop:async()=>{calls++;if(calls===2){throw new Error('known shutdown failure')}}}};
      try{
        for(const step of steps){
          if(step.uri==='launcher_lifecycle.js'){await helper[step.method](req(caller),()=>{},kernel)}
          else{mutations.push(step.method)}
        }
        assert.fail('shutdown failure was swallowed');
      }catch(error){assert.match(error.message,/known shutdown failure/);failedCallers.push(caller)}
    }
    assert.deepEqual(mutations,[]);console.log(JSON.stringify({failedCallers,mutations}));
  }else if(which==='caller'){
    const stops=[];let rejected=0;const kernel={api:{stop:async r=>stops.push(r.params.uri)}};
    for(const request of [{},{parent:{path:path.join(root,'start.js')}},{parent:{path:path.join(os.tmpdir(),'other-checkout','reset.js')}}]){
      try{await helper.stop_writers(request,()=>{},kernel);assert.fail('invalid caller accepted')}catch(error){assert.match(error.message,/shutdown/);rejected++}
    }
    assert.deepEqual(stops,[]);console.log(JSON.stringify({rejected,stops}));
  }else if(which==='writers'){
    const artifacts=['annotated_script.json','voice_config.json','state.json','chunks.json','cloned_audiobook.mp3','audiobook.m4b','chapter_exports','voicelines'];
    const preserved={'scripts/saved.json':'exact saved book','voice_library.json':'exact reusable cast','pronunciation.json':'shared lexicon'};
    const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'alexandria-lifecycle-')),children=new Map();
    try{
      const steps=require(path.join(root,'reset.js')).run;
      fs.mkdirSync(path.join(tmp,'app'));
      for(const name of fs.readdirSync(path.join(root,'app')).filter(n=>n.endsWith('.py'))){fs.copyFileSync(path.join(root,'app',name),path.join(tmp,'app',name))}
      fs.copyFileSync(path.join(root,'gpu_stats.py'),path.join(tmp,'gpu_stats.py'));
      fs.copyFileSync(path.join(root,'launcher_lifecycle.js'),path.join(tmp,'launcher_lifecycle.js'));
      const scratchHelper=new(require(path.join(tmp,'launcher_lifecycle.js')))();
      for(const name of artifacts){
        const target=path.join(tmp,name);fs.mkdirSync(path.dirname(target),{recursive:true});
        if(['chapter_exports','voicelines'].includes(name)){fs.mkdirSync(target);fs.writeFileSync(path.join(target,'fixture.bin'),'fixture')}
        else{fs.writeFileSync(target,'active project fixture')}
      }
      for(const [name,payload] of Object.entries(preserved)){
        const target=path.join(tmp,name);fs.mkdirSync(path.dirname(target),{recursive:true});fs.writeFileSync(target,payload)
      }
      const code=`const fs=require('fs');const file=process.env.FIXTURE_CHUNKS;let timer=setInterval(()=>fs.writeFileSync(file,'running fixture writer'),5);process.on('SIGTERM',()=>{clearInterval(timer);setTimeout(()=>{fs.writeFileSync(file,'last write during shutdown');process.exit(0)},30)});process.send('ready');`;
      await Promise.all(['start.js','start_llm.js','run_stage4_checkpoint.js'].map(name=>new Promise((resolve,reject)=>{
        const child=spawn(process.execPath,['-e',code],{env:{...process.env,FIXTURE_CHUNKS:path.join(tmp,'chunks.json')},stdio:['ignore','ignore','pipe','ipc']});children.set(name,child);child.once('error',reject);child.once('message',()=>resolve());
      })));
      const kernel={which:()=>process.argv[3],api:{stop:async r=>{
        const child=children.get(path.basename(r.params.uri));
        if(child&&child.exitCode===null&&child.signalCode===null){await new Promise((resolve,reject)=>{child.once('close',resolve);child.once('error',reject);child.kill('SIGTERM')})}
      }}};
      let removed=0,cleared=false;
      for(const step of steps){
        assert.equal(step.uri,'launcher_lifecycle.js');
        if(step.method==='clear_active_book'){
          assert.ok([...children.values()].every(p=>p.exitCode!==null||p.signalCode!==null),'mutation started with a live writer');
        }
        const outcome=await scratchHelper[step.method]({parent:{path:path.join(tmp,'reset.js')}},()=>{},kernel);
        if(step.method==='clear_active_book'){removed=outcome.removed.length;cleared=true}
      }
      assert.equal(cleared,true);
      for(const name of artifacts){assert.equal(fs.existsSync(path.join(tmp,name)),false,name)}
      for(const [name,payload] of Object.entries(preserved)){assert.equal(fs.readFileSync(path.join(tmp,name),'utf8'),payload,name)}
      console.log(JSON.stringify({nativeChildrenStopped:children.size,pathsRemoved:removed,savedLibraryPreserved:true,recreatedChunks:false}));
    }finally{
      for(const child of children.values()){if(child.exitCode===null&&child.signalCode===null){child.kill('SIGKILL');await new Promise(resolve=>child.once('close',resolve))}}
      fs.rmSync(tmp,{recursive:true,force:true});
    }
  }else if(which==='timeout'){
    const cp=require('node:child_process'),original=cp.execFile;let options=null;
    cp.execFile=(file,args,opts,cb)=>{options=opts;cb(null,{stdout:'{"root":"/x","removed":[],"skipped":[],"failed":[]}',stderr:''})};
    const modulePath=path.join(root,'launcher_lifecycle.js');
    delete require.cache[require.resolve(modulePath)];
    const scratch=new(require(modulePath))();
    await scratch.clear_active_book(req('reset.js'),()=>{},{which:()=>process.argv[3]});
    cp.execFile=original;
    assert.equal(options.timeout,undefined);
    console.log(JSON.stringify({noFixedTimeout:true}));
  }else if(which==='update_on_stop_subsets'){
    const names=['install.js','torch.js','llama_cpp.js'];
    const render=(spec,kernel)=>{
      assert.equal(spec&&spec.method,'script.stop');const raw=spec.params&&spec.params.uri;
      return typeof raw==='string'&&/^\{\{.+\}\}$/.test(raw)?new Function('kernel','path',`return ${raw.slice(2,-2)}`)(kernel,path):raw;
    };
    const updateSpec=require(path.join(root,'update.js'));assert.ok(updateSpec.on&&updateSpec.on.stop,'update.js must define on.stop');
    let checkedSubsets=0;
    for(let mask=0;mask<8;mask++){
      const want=names.filter((_,b)=>(mask&(1<<b))!==0).map(n=>path.join(root,n)),active=new Set(want);
      const uris=render(updateSpec.on.stop,{running:u=>active.has(path.resolve(u))});
      assert.ok(Array.isArray(uris));for(const u of uris){assert.ok(path.isAbsolute(u),`expected absolute path: ${u}`)}
      assert.deepEqual(uris,want);checkedSubsets++;
    }
    const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'alexandria-{curly}-'));
    try{
      fs.copyFileSync(path.join(root,'update.js'),path.join(tmp,'update.js'));
      const copied=require(path.join(tmp,'update.js')),want=names.map(n=>path.join(tmp,n)),active=new Set(want);
      assert.deepEqual(render(copied.on.stop,{running:u=>active.has(path.resolve(u))}),want);
      assert.deepEqual(render(copied.on.stop,{running:()=>false}),[]);
    }finally{fs.rmSync(tmp,{recursive:true,force:true})}
    console.log(JSON.stringify({checkedSubsets,curlyDirHandled:true}));
  }else if(which==='update_after_stop'){
    const [updatePath,installPath,torchPath,llamaPath]=['update.js','install.js','torch.js','llama_cpp.js'].map(n=>path.join(root,n));
    const updateSpec=require(updatePath);
    const renderVal=(v,kernel)=>typeof v==='string'&&/^\{\{.+\}\}$/.test(v)?new Function('kernel','path',`return ${v.slice(2,-2)}`)(kernel,path):v;
    const makeEnv=hold=>{
      const running={},done={},shells={},onStopChildren=[];
      const onStopFor=u=>u===updatePath?updateSpec.on&&updateSpec.on.stop:u===installPath?{method:'script.stop',params:{uri:[torchPath,llamaPath]}}:null;
      const kernel={running:u=>!!running[path.resolve(u)],api:{stop:async r=>{
        const uri=r.params.uri;if(!path.isAbsolute(uri)){throw new Error('uri must be either an http uri or start with ~/')}
        await turn();const spec=onStopFor(uri);
        if(spec){
          assert.equal(spec.method,'script.stop');const rendered=renderVal(spec.params.uri,kernel),uris=Array.isArray(rendered)?rendered:[rendered];
          if(uri===updatePath){onStopChildren.push(uris.map(u=>path.basename(u)))}
          for(const child of uris){Promise.resolve().then(()=>kernel.api.stop({params:{uri:child}}))}
        }
        if(shells[uri]){const release=shells[uri];delete shells[uri];release()}
        delete running[uri];return true;
      }}};
      const runShell=async(u,paused)=>{if(paused){await new Promise(resolve=>{shells[u]=resolve})}else{await turn()}};
      const runChild=(u,fns)=>{running[u]=true;return new Promise(resolve=>{done[u]=resolve;(async()=>{
        for(const fn of fns()){if(!running[u]){return}await fn();if(!running[u]){if(done[u]){done[u]({})}return}}
        await kernel.api.stop({params:{uri:u}});if(done[u]){done[u]({})}
      })()})};
      const startInstall=()=>runChild(installPath,()=>[
        ()=>runShell(installPath,hold.stage==='install.js'),
        ()=>runChild(torchPath,()=>[()=>runShell(torchPath,hold.stage==='torch.js')]),
        ()=>runChild(llamaPath,()=>[()=>runShell(llamaPath,hold.stage==='llama_cpp.js')])]);
      const startUpdate=async()=>{
        await turn();running[updatePath]=true;const steps=[];
        for(const step of updateSpec.run){
          if(!running[updatePath]){return steps}
          if(step.uri==='launcher_lifecycle.js'){steps.push(step.method);await helper[step.method](req('update.js'),()=>{},kernel)}
          else if(step.method==='shell.run'){steps.push(step.params.message);await runShell(updatePath,hold.stage==='git pull')}
          else if(step.method==='script.start'){steps.push(step.params.uri);await startInstall()}
          else{throw new Error(`unexpected step ${step.method}`)}
          if(!running[updatePath]){return steps}
        }
        await kernel.api.stop({params:{uri:updatePath}});return steps;
      };
      const drain=async()=>{for(let i=0;i<10;i++){await turn()}};
      const waitShell=async u=>{for(let i=0;i<50&&!shells[u];i++){await turn()}assert.ok(shells[u],`shell not started: ${path.basename(u)}`)};
      return {kernel,startUpdate,onStopChildren,drain,waitShell};
    };
    const normalEnv=makeEnv({stage:null}),normalSteps=await normalEnv.startUpdate();await normalEnv.drain();
    const gitHold={stage:'git pull'},gitEnv=makeEnv(gitHold),git1=gitEnv.startUpdate();
    await gitEnv.waitShell(updatePath);await gitEnv.kernel.api.stop({params:{uri:updatePath}});
    const gitOnStop=gitEnv.onStopChildren.flat();gitHold.stage=null;const git2=await gitEnv.startUpdate();await git1;await gitEnv.drain();
    const resetEnv=makeEnv({stage:null});await helper.stop_writers(req('reset.js'),()=>{},resetEnv.kernel);await resetEnv.drain();
    const stopInstall={};
    for(const stage of ['install.js','torch.js','llama_cpp.js']){
      const hold={stage},env=makeEnv(hold),run1=env.startUpdate();
      await env.waitShell(path.join(root,stage));await env.kernel.api.stop({params:{uri:updatePath}});
      const stoppedOnUserStop=env.onStopChildren.flat();env.onStopChildren.length=0;await env.drain();
      hold.stage=null;const run2=await env.startUpdate();await run1;await env.drain();
      stopInstall[stage]={stoppedOnUserStop,secondSteps:run2,secondCompletionOnStopChildren:env.onStopChildren.flat()};
    }
    console.log(JSON.stringify({normal:{steps:normalSteps,onStopChildren:normalEnv.onStopChildren.flat()},stopGitPull:{secondSteps:git2,onStopChildren:gitOnStop},resetIdleOnStopChildren:resetEnv.onStopChildren.flat(),stopInstall}));
  }else{throw new Error('unknown fixture')}
})().catch(error=>{console.error(error);process.exitCode=1});
"""
