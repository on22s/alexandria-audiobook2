"""Validate native voice-card labels, including attribute-escaping rejects."""
from html.parser import HTMLParser
from pathlib import Path
import json
import os
import re
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir

STATIC = Path(__file__).resolve().parent.parent / 'static'
SOURCE = Path(os.environ.get('VOICE_NAMES_SOURCE', (build_frontend_js_dir() / 'app-core.js')))

class Controls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.controls = []
        self.labels = []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ('input', 'select', 'button'):
            self.controls.append((tag, attrs))
        if tag == 'label':
            self.labels.append(attrs.get('for'))

class VoiceControlNamesJsTests(unittest.TestCase):
    def test_card_names_and_radio_labels_preserve_exact_character(self):
        name = 'ZAVY "< & 日本語'
        script = r'''const fs=require('fs'),vm=require('vm');const s=fs.readFileSync(process.argv[1],'utf8');
const c={document:{getElementById:()=>null},window:{_voicesNames:['OTHER']},AVAILABLE_VOICES:['Ryan'],BUILTIN_LORAS:[],
 getLibraryVoiceReference:()=>null,getTraitBadgeHtml:()=>'',getVoiceCandidateMarkup:()=>'',renderStyleTimeline:()=>'',ensembleMembersMarkup:()=>''};
vm.createContext(c),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.joinUiSentences=c.joinUiSentences||((parts,locale)=>(Array.isArray(parts)?parts:[]).filter(part=>typeof part==='string'&&part.trim()!=='').map(part=>part.trim()).join(' ')),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]]));vm.runInContext(s.slice(s.indexOf('// Voice roster dropdowns:'),s.indexOf('// End voice roster dropdowns.')),c);let a=s.indexOf('function escapeHtml(');vm.runInContext(s.slice(a,s.indexOf('// Parse a numeric input',a)),c);
a=s.indexOf('function getSavedAdapterOption(');vm.runInContext(s.slice(a,s.indexOf('function showVoiceTypeOptions(',a)),c);
a=s.indexOf('function getVoiceReviewButtonsMarkup(');vm.runInContext(s.slice(a,s.indexOf('function createVoiceCard(',a)),c);
a=s.indexOf('function createVoiceCard(');vm.runInContext(s.slice(a,s.indexOf('// Suggest members',a)),c);
const card=voice=>c.createVoiceCard({name:JSON.parse(process.argv[2]),...voice,config:{type:'clone',ref_audio:'clip.wav',voice:'Ryan',...voice.config}},4);
console.log(JSON.stringify(JSON.parse(process.argv[3]).map(card)));'''
        two, point = {'states': [{}, {}]}, {'from_index': 4, 'version_id': 'older'}
        # The panel is the only place that clears saved changes, so it shows without detected states too (#3413).
        cards = [({'traits': two}, 1), ({'traits': {'states': [{}, {}, {}]}, 'config': {'version_timeline': [point]}}, 2),
                 ({'traits': None, 'config': {'version_timeline': [point]}}, 1),
                 ({'traits': {'states': [{}]}, 'config': {'version_timeline': [point, point]}}, 2),
                 ({'traits': {'states': [{}]}}, 0), ({'traits': None, 'config': {'version_timeline': []}}, 0),
                 ({'config': {'version_timeline': 'damaged'}}, 0), ({'config': None}, 0),
                 ({'traits': None, 'version_id': 'state-2', 'persona_states': [{}, {}]}, 0)]
        result = subprocess.run(['node', '-e', script, str(SOURCE), json.dumps(name), json.dumps([card for card, _ in cards])],
                                text=True, capture_output=True, encoding='utf-8', errors='replace', timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        rendered = json.loads(result.stdout)
        for (card, count), html in zip(cards, rendered, strict=True):
            with self.subTest(card=card):
                self.assertEqual(int(count > 0), html.count('onclick="openVoiceStates(this)"'))
                self.assertEqual([str(count)] if count else [], re.findall(r'Voice changes \((\d+) changes?\)', html))
        parser = Controls()
        parser.feed(rendered[0])
        for tag, attrs in parser.controls:
            if tag in ('input', 'select'):
                self.assertTrue(attrs.get('aria-label'), attrs)
                self.assertIn(name, attrs['aria-label'])
        radios = [attrs for tag, attrs in parser.controls if attrs.get('type') == 'radio']
        self.assertEqual(len(radios), 6)
        self.assertEqual(len({a['id'] for a in radios}), 6)
        for attrs in radios:
            self.assertIn(attrs['id'], parser.labels)
        names = [attrs.get('aria-label') for _, attrs in parser.controls]
        self.assertIn('Play reference audio for ' + name, names)
        self.assertIn('Delete uploaded reference voice for ' + name, names)
        self.assertIn('Load voice changes for ' + name, names)

    def test_cast_and_ensemble_names_preserve_exact_character(self):
        name = 'ZAVY "< & 日本語'
        script = r'''const fs=require('fs'),vm=require('vm');const s=fs.readFileSync(process.argv[1],'utf8');
const name=JSON.parse(process.argv[2]),panel={innerHTML:''};const c={window:{_selectedCast:'CAST',_voiceLibrary:{current_characters:[{name:'NARRATOR',line_count:2},{name,line_count:30}]},_voicesNames:[name,'GROUP']},document:{getElementById:()=>panel},_castMatchBadge:()=>'',suggestEnsembleMembers:()=>[]};
(vm.createContext(c),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]])),c);function load(a,b){a=s.indexOf(a);vm.runInContext(s.slice(a,s.indexOf(b,a)),c);}
load('function escapeHtml(','// Parse a numeric input');load('function openCastSave()','function reapplyCastSaveThreshold()');
load('function _renderCastMatchRows(','// Apply a cast to the current book');load('function ensembleMembersMarkup(','window.toggleVoiceType =');
c.openCastSave();const save=panel.innerHTML;const apply=c._renderCastMatchRows([{character:name,line_count:30,match:{key:'member',exact:true}}],[{key:'member',name,source:'cast'}]);
console.log(JSON.stringify(save+'<table>'+apply+'</table>'+c.ensembleMembersMarkup('GROUP',[name])));'''
        result = subprocess.run(['node','-e',script,str(SOURCE),json.dumps(name)],text=True,capture_output=True,
                                encoding='utf-8',errors='replace',timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        parser = Controls()
        parser.feed(json.loads(result.stdout))
        attrs = [a for tag,a in parser.controls if tag in ('input','select')]
        self.assertEqual(len(attrs), 7)
        self.assertTrue(all(a.get('aria-label') for a in attrs))
        names = [a['aria-label'] for a in attrs]
        self.assertIn('Save voice for ' + name + ' to cast', names)
        self.assertIn('Cast voice for ' + name, names)
        self.assertIn('Apply cast voice to ' + name, names)
        self.assertIn('Narrator scope for NARRATOR', names)
        self.assertIn('Include ' + name + ' in voices together for GROUP', names)

    def test_designed_voice_actions_name_exact_resource_and_preserve_arguments(self):
        name = 'ZAVY "< & 日本語\'s'
        script = r'''const fs=require('fs'),vm=require('vm');const core=fs.readFileSync(process.argv[1],'utf8'),source=fs.readFileSync(process.argv[2],'utf8'),voice=JSON.parse(process.argv[3]);const elements={};const c={window:{},console,document:{getElementById:id=>elements[id]||(elements[id]={})},API:{get:async()=>[voice]}};vm.createContext(c),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),c);c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]]));let a=core.indexOf('function escapeHtml(');vm.runInContext(core.slice(a,core.indexOf('// Parse a numeric input',a)),c);a=source.indexOf('async function loadDesignedVoices()');vm.runInContext(source.slice(a,source.indexOf('function getDesignerFormSnapshot()',a)),c);c.loadDesignedVoices().then(()=>console.log(JSON.stringify(elements['designed-voices-list'].innerHTML))).catch(e=>{console.error(e);process.exitCode=1;});'''
        voice = {'id':name, 'name':name, 'filename':name+'.wav', 'description':'description'}
        result = subprocess.run(['node','-e',script,str(SOURCE),str(SOURCE.with_name('app-scripts.js')),json.dumps(voice)],capture_output=True,text=True,
                                encoding='utf-8',errors='replace',timeout=15)
        self.assertEqual(0,result.returncode,result.stderr)
        parser = Controls()
        parser.feed(json.loads(result.stdout))
        actions = [a for tag,a in parser.controls if tag == 'button']
        self.assertEqual(3,len(actions))
        for action, verb, value in zip(actions, ['Play','Edit','Delete'], [voice['filename'],name,name]):
            self.assertEqual(verb+' designed voice '+name,action.get('aria-label'))
            args = action['onclick'].split('(',1)[1].rsplit(')',1)[0]
            if verb == 'Delete':
                args = args.rsplit(', this',1)[0]
            self.assertEqual(value,json.loads(args))

    def test_stop_preview_control_dispatches_native_pause_without_deleting_media(self):
        parser = Controls()
        parser.feed((STATIC / 'index.html').read_text(encoding='utf-8'))
        actions = [a for tag,a in parser.controls if tag=='button' and a.get('onclick')=='stopDesignedVoicePlayback()']
        self.assertEqual(1,len(actions))
        script = r'''const fs=require('fs'),vm=require('vm'),assert=require('assert'),s=fs.readFileSync(process.argv[1],'utf8');const saved={src:'saved.wav',pause(){this.pauses=(this.pauses||0)+1;}},preview={src:'preview.wav',pause(){this.pauses=(this.pauses||0)+1;}};const c={window:{_designedPlaybackAudio:saved},document:{getElementById:()=>preview}};vm.createContext(c),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),c);let a=s.indexOf('function stopDesignedVoicePlayback(');vm.runInContext(s.slice(a,s.indexOf('function invalidateDesignerWork()',a)),c);vm.runInContext(process.argv[2],c);assert.strictEqual(saved.pauses,1);assert.strictEqual(preview.pauses,1);assert.strictEqual(saved.src,'saved.wav');assert.strictEqual(preview.src,'preview.wav');'''
        result=subprocess.run(['node','-e',script,str(SOURCE.with_name('app-scripts.js')),actions[0]['onclick']],capture_output=True,text=True,
                              encoding='utf-8',errors='replace',timeout=10)
        self.assertEqual(0,result.returncode,result.stderr)
