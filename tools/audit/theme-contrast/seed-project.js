// Pure-stdlib synthetic project seeder and tab-loading helpers for
// tools/audit/theme-contrast scripts (#3520).
//
// All text and identifiers are synthetic (Rule 27). Seeding refuses any target
// inside the repository checkout and refuses non-empty directories unless
// forced, so live user data and the checkout stay untouched.
const fs = require('fs');
const os = require('os');
const path = require('path');

const REPO_ROOT = path.resolve(__dirname, '../../..');
const SEED_MARKER_FILE = '.aa2-synthetic-seed.json';

const SEEDED_TABS = {
  voices: ['#voices-list .voice-card', '#voices-list .saved-voice-candidates button'],
  editor: ['#chunks-table-body tr[data-id]'],
  reports: ['#reports-list .report-list-item'],
};
const REQUIRED_SEEDED_SELECTORS = Object.values(SEEDED_TABS).flat();

function getResolvedPathWithAncestor(targetPath) {
  let current = path.resolve(targetPath);
  const suffix = [];
  while (!fs.existsSync(current)) {
    const parent = path.dirname(current);
    if (parent === current) {
      break;
    }
    suffix.unshift(path.basename(current));
    current = parent;
  }
  let base = current;
  try {
    base = fs.realpathSync(current);
  } catch (error) {
    // Keep lexical resolution when a symlink target does not exist yet.
  }
  return suffix.length ? path.join(base, ...suffix) : base;
}

function isPathInside(candidatePath, parentPath) {
  const rel = path.relative(path.resolve(parentPath), path.resolve(candidatePath));
  if (rel === '') {
    return true;
  }
  const escapesParent = rel === '..' || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel);
  return !escapesParent;
}

function assertOutsideRepo(targetDir, repoRoot = REPO_ROOT) {
  const resolvedRepo = getResolvedPathWithAncestor(repoRoot);
  const resolvedTarget = getResolvedPathWithAncestor(targetDir);
  if (isPathInside(resolvedTarget, resolvedRepo)) {
    throw new Error(
      `Refusing to seed inside repository checkout: ${resolvedTarget} (repo root: ${resolvedRepo})`
    );
  }
  return resolvedTarget;
}

function resolveSeedDataDir(requestedDir, options = {}) {
  const repoRoot = options.repoRoot || REPO_ROOT;
  if (requestedDir !== undefined && requestedDir !== null && String(requestedDir).trim() !== '') {
    return assertOutsideRepo(String(requestedDir), repoRoot);
  }
  const tmpRoot = options.tmpRoot || os.tmpdir();
  assertOutsideRepo(tmpRoot, repoRoot);
  const created = fs.mkdtempSync(path.join(tmpRoot, 'aa2-theme-audit-'));
  return assertOutsideRepo(created, repoRoot);
}

function buildSyntheticProject() {
  const annotatedScript = [
    {
      speaker: 'NARRATOR',
      text: 'Morning arrived quietly over the harbor.',
      type: 'narration',
      emotion: 'calm',
      speaker_gender: 'male',
      speaker_age_group: 'adult',
    },
    {
      speaker: 'ALICE',
      text: 'Did the ferry already leave?',
      type: 'dialogue',
      emotion: 'curious',
      speaker_gender: 'female',
      speaker_age_group: 'young_adult',
    },
    {
      speaker: 'MARCUS',
      text: 'The next boat arrives at nine.',
      type: 'dialogue',
      emotion: 'calm',
      speaker_gender: 'male',
      speaker_age_group: 'adult',
    },
  ];

  const narratorCandidate = {
    candidate_id: 'design-synth-narrator-1',
    type: 'custom',
    voice: 'Ryan',
    description: 'Warm, steady narrator for synthetic contrast audits.',
    instruct: 'Calm, even pacing.',
    saved_at: '2026-01-01T11:55:00Z',
    favorite: false,
  };
  const aliceActiveCandidate = {
    candidate_id: 'design-synth-alice-1',
    type: 'custom',
    voice: 'Serena',
    description: 'Bright, clear soprano for synthetic contrast audits.',
    instruct: 'Curious and clear.',
    saved_at: '2026-01-01T12:00:00Z',
    favorite: true,
  };
  const aliceAltCandidate = {
    candidate_id: 'design-synth-alice-2',
    type: 'custom',
    voice: 'Vivian',
    description: 'Warm alto alternate for synthetic contrast audits.',
    instruct: 'Gentle and steady.',
    saved_at: '2026-01-01T12:05:00Z',
    favorite: false,
  };
  const marcusCandidate = {
    candidate_id: 'design-synth-marcus-1',
    type: 'custom',
    voice: 'Aiden',
    description: 'Measured baritone for synthetic contrast audits.',
    instruct: 'Reassuring tone.',
    saved_at: '2026-01-01T12:10:00Z',
    favorite: false,
  };

  const voiceConfig = {
    NARRATOR: {
      type: 'custom',
      voice: 'Ryan',
      description: narratorCandidate.description,
      instruct: narratorCandidate.instruct,
      ready: true,
      persona_status: 'approved',
      voice_status: 'assigned',
      active_candidate: narratorCandidate.candidate_id,
      candidates: [narratorCandidate],
    },
    ALICE: {
      type: 'custom',
      voice: 'Serena',
      description: aliceActiveCandidate.description,
      instruct: aliceActiveCandidate.instruct,
      ready: true,
      persona_status: 'approved',
      voice_status: 'assigned',
      active_candidate: aliceActiveCandidate.candidate_id,
      candidates: [aliceActiveCandidate, aliceAltCandidate],
    },
    MARCUS: {
      type: 'custom',
      voice: 'Aiden',
      description: marcusCandidate.description,
      instruct: marcusCandidate.instruct,
      ready: false,
      persona_status: 'unreviewed',
      voice_status: 'assigned',
      active_candidate: marcusCandidate.candidate_id,
      candidates: [marcusCandidate],
    },
  };

  const chunks = [
    {
      id: 0,
      uid: 'synth-chunk-0001',
      speaker: 'NARRATOR',
      text: 'Morning arrived quietly over the harbor.',
      instruct: 'Calm, even pacing.',
      status: 'done',
      audio_path: null,
      duration: 0,
    },
    {
      id: 1,
      uid: 'synth-chunk-0002',
      speaker: 'ALICE',
      text: 'Did the ferry already leave?',
      instruct: 'Curious and clear.',
      status: 'pending',
      audio_path: null,
      duration: 0,
    },
    {
      id: 2,
      uid: 'synth-chunk-0003',
      speaker: 'MARCUS',
      text: 'The next boat arrives at nine.',
      instruct: 'Reassuring tone.',
      status: 'error',
      audio_path: null,
      duration: 0,
    },
  ];

  const reports = {
    'review_20260101_000000_00000000000000000000000000000001.md': [
      '# Synthetic Review Report',
      '',
      'Generated strictly for theme contrast audits with synthetic sample lines.',
      '',
      '- Entries reviewed: 3',
      '- Issues found: 0',
      '',
    ].join('\n'),
    'comma_pauses_20260101_000000.md': [
      '# Synthetic Comma Pause Report',
      '',
      'Generated strictly for theme contrast audits.',
      '',
      '- Checked lines: 3',
      '- Flagged pauses: 0',
      '',
    ].join('\n'),
  };

  return { annotatedScript, voiceConfig, chunks, reports };
}

function writeFileAtomic(filePath, content) {
  const dir = path.dirname(filePath);
  const tmpPath = path.join(dir, `.${path.basename(filePath)}.${process.pid}.tmp`);
  fs.writeFileSync(tmpPath, content, 'utf8');
  fs.renameSync(tmpPath, filePath);
}

function seedProject(requestedDir, options = {}) {
  const dataDir = resolveSeedDataDir(requestedDir, options);
  const exists = fs.existsSync(dataDir);
  if (exists) {
    const entries = fs.readdirSync(dataDir);
    if (entries.length > 0 && !options.force) {
      throw new Error(
        `Refusing to seed non-empty directory without force: ${dataDir} (${entries.length} entries)`
      );
    }
  } else {
    fs.mkdirSync(dataDir, { recursive: true });
  }

  const reportsDir = path.join(dataDir, 'reports');
  const scriptsDir = path.join(dataDir, 'scripts');
  fs.mkdirSync(reportsDir, { recursive: true });
  fs.mkdirSync(scriptsDir, { recursive: true });

  const project = buildSyntheticProject();
  const writtenFiles = [];

  const scriptPath = path.join(dataDir, 'annotated_script.json');
  writeFileAtomic(scriptPath, JSON.stringify(project.annotatedScript, null, 2) + '\n');
  writtenFiles.push(scriptPath);

  const voicePath = path.join(dataDir, 'voice_config.json');
  writeFileAtomic(voicePath, JSON.stringify(project.voiceConfig, null, 2) + '\n');
  writtenFiles.push(voicePath);

  const chunksPath = path.join(dataDir, 'chunks.json');
  writeFileAtomic(chunksPath, JSON.stringify(project.chunks, null, 2) + '\n');
  writtenFiles.push(chunksPath);

  for (const [filename, body] of Object.entries(project.reports)) {
    const reportPath = path.join(reportsDir, filename);
    writeFileAtomic(reportPath, body);
    writtenFiles.push(reportPath);
  }

  const markerPath = path.join(dataDir, SEED_MARKER_FILE);
  writeFileAtomic(
    markerPath,
    JSON.stringify({ synthetic: true, issue: 3520, createdFiles: writtenFiles.map((f) => path.relative(dataDir, f)) }, null, 2) + '\n'
  );
  writtenFiles.push(markerPath);

  const candidateCount = Object.values(project.voiceConfig)
    .reduce((sum, entry) => sum + (Array.isArray(entry.candidates) ? entry.candidates.length : 0), 0);

  return {
    dataDir,
    files: writtenFiles,
    summary: {
      scriptEntries: project.annotatedScript.length,
      voices: Object.keys(project.voiceConfig).length,
      candidates: candidateCount,
      chunks: project.chunks.length,
      reports: Object.keys(project.reports).length,
    },
  };
}

function findMissingSeededSelectors(theme, requiredSelectors, countsBySelector) {
  const missing = [];
  for (const selector of requiredSelectors) {
    const count = Object.prototype.hasOwnProperty.call(countsBySelector || {}, selector)
      ? countsBySelector[selector]
      : 0;
    if (!(count >= 1)) {
      missing.push({
        theme,
        tab: null,
        control: { tag: 'seeded-selector', id: null, selector, text: '' },
        reason: `seeded content selector ${selector} matched 0 elements`,
      });
    }
  }
  return missing;
}

function isStaleNodeError(error) {
  const message = String((error && error.message) || error || '');
  return /Could not find node with given id|No node with given id found|Node with given id does not belong to the document/i.test(message);
}

async function activateAuditTab(page, tab) {
  await page.evaluate((tab) => {
    const loaderNames = [
      'refreshWorkspaceView',
      'refreshReviewRestart',
      'refreshScriptIngestFacts',
      'pollLmStudioStatus',
      'loadChunks',
      'loadFinalAudio',
      'loadVoices',
      'loadDesignedVoices',
      'loadCastingLibrary',
      'loadLoraDatasets',
      'loadLoraModels',
      'dsbLoadProjects',
      'loadPreparerOutputs',
      'loadVoicelabConfig',
      'voicelabInspect',
      'refreshVoicelabHealth',
      'loadReports',
      'loadCheckpoints',
      'loadRunHistory',
      'refreshBenchmarkStatus',
    ];
    let state = null;
    const restored = [];
    if (typeof window !== 'undefined') {
      if (!window.__aa2AuditTabState) {
        window.__aa2AuditTabState = {
          seq: 0,
          inFlightFetches: 0,
          lastActivityAt: 0,
          pendingLoads: new Set(),
        };
      }
      state = window.__aa2AuditTabState;
      if (typeof window.fetch === 'function' && !window.fetch.__aa2AuditWrapped) {
        const origFetch = window.fetch.bind(window);
        const wrappedFetch = function (...args) {
          state.inFlightFetches += 1;
          state.lastActivityAt = Date.now();
          const finishFetch = () => {
            state.inFlightFetches = Math.max(0, state.inFlightFetches - 1);
            state.lastActivityAt = Date.now();
          };
          try {
            const result = origFetch(...args);
            if (result && typeof result.then === 'function') {
              result.then(finishFetch, finishFetch);
            } else {
              finishFetch();
            }
            return result;
          } catch (error) {
            finishFetch();
            throw error;
          }
        };
        wrappedFetch.__aa2AuditWrapped = true;
        window.fetch = wrappedFetch;
      }
      state.seq += 1;
      state.lastActivityAt = Date.now();
      for (const name of loaderNames) {
        if (typeof window[name] !== 'function') {
          continue;
        }
        const orig = window[name];
        const proxied = new Proxy(orig, {
          apply(target, thisArg, args) {
            const result = Reflect.apply(target, thisArg, args);
            if (result && typeof result.then === 'function') {
              const tracked = Promise.resolve(result).then(
                () => {
                  state.pendingLoads.delete(tracked);
                  state.lastActivityAt = Date.now();
                },
                () => {
                  state.pendingLoads.delete(tracked);
                  state.lastActivityAt = Date.now();
                }
              );
              state.pendingLoads.add(tracked);
              state.lastActivityAt = Date.now();
            }
            return result;
          },
        });
        window[name] = proxied;
        restored.push([name, orig]);
      }
    }
    try {
      const link = document.querySelector(`[data-tab="${tab}"]`);
      if (link && typeof link.click === 'function') {
        link.click();
      }
    } finally {
      if (typeof window !== 'undefined') {
        for (const [name, orig] of restored) {
          window[name] = orig;
        }
      }
    }
    document.querySelectorAll('.tab-content').forEach((el) => {
      el.style.setProperty('display', el.id === tab + '-tab' ? 'block' : 'none', 'important');
    });
  }, tab);
}

async function waitForTabSettle(page, options = {}) {
  const timeoutMs = options.timeoutMs || 3000;
  const quietMs = options.quietMs != null ? options.quietMs : 50;
  await page.evaluate(({ waitMs, quietWindowMs }) => new Promise((resolve) => {
    const deadline = Date.now() + waitMs;
    const poll = () => {
      const state = typeof window !== 'undefined' ? window.__aa2AuditTabState : null;
      const pendingCount = state ? (state.pendingLoads.size + state.inFlightFetches) : 0;
      const quietElapsed = state ? (Date.now() - state.lastActivityAt) : quietWindowMs;
      if (pendingCount === 0 && quietElapsed >= quietWindowMs) {
        resolve();
        return;
      }
      if (Date.now() >= deadline) {
        resolve();
        return;
      }
      setTimeout(poll, 25);
    };
    poll();
  }), { waitMs: timeoutMs, quietWindowMs: quietMs });
}

async function prepareSeededTab(page, tab, options = {}) {
  const selectors = SEEDED_TABS[tab];
  if (!selectors || !selectors.length) {
    return;
  }
  const timeoutMs = options.timeoutMs || 5000;
  const quietMs = options.quietMs != null ? options.quietMs : 50;
  const primarySelector = selectors[0];
  await page.evaluate(({ selector, tabName, waitMs, quietWindowMs }) => new Promise((resolve) => {
    const expandVoiceDetails = () => {
      if (tabName === 'voices') {
        document.querySelectorAll('#voices-list .voice-card-advanced').forEach((el) => {
          el.open = true;
        });
      }
    };
    const deadline = Date.now() + waitMs;
    const poll = () => {
      const state = typeof window !== 'undefined' ? window.__aa2AuditTabState : null;
      const pendingCount = state ? (state.pendingLoads.size + state.inFlightFetches) : 0;
      const quietElapsed = state ? (Date.now() - state.lastActivityAt) : quietWindowMs;
      const hasRows = document.querySelectorAll(selector).length > 0;
      if (pendingCount === 0 && quietElapsed >= quietWindowMs && hasRows) {
        expandVoiceDetails();
        resolve();
        return;
      }
      if (Date.now() >= deadline) {
        expandVoiceDetails();
        resolve();
        return;
      }
      setTimeout(poll, 25);
    };
    poll();
  }), { selector: primarySelector, tabName: tab, waitMs: timeoutMs, quietWindowMs: quietMs });
}

async function collectSeededCoverage(page, tab) {
  const selectors = SEEDED_TABS[tab];
  if (!selectors || !selectors.length) {
    return {};
  }
  const measured = await page.evaluate(({ list }) => {
    const out = {};
    for (const sel of list) {
      out[sel] = document.querySelectorAll(sel).length;
    }
    return out;
  }, { list: selectors });
  return measured && typeof measured === 'object' ? measured : {};
}

function parseCliArgs(argv) {
  const args = { dataDir: null, force: false, json: false };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--force') {
      args.force = true;
    } else if (token === '--json') {
      args.json = true;
    } else if (token === '--data-dir') {
      if (i + 1 >= argv.length) {
        throw new Error('--data-dir requires a directory path');
      }
      args.dataDir = argv[++i];
    } else if (token.startsWith('--data-dir=')) {
      args.dataDir = token.slice('--data-dir='.length);
    } else {
      throw new Error(`Unknown argument: ${token}`);
    }
  }
  if (!args.dataDir) {
    args.dataDir = process.env.AA2_SEED_DATA_DIR || process.env.ALEXANDRIA_DATA_DIR || null;
  }
  return args;
}

if (require.main === module) {
  try {
    const args = parseCliArgs(process.argv.slice(2));
    const result = seedProject(args.dataDir, { force: args.force });
    if (args.json) {
      console.log(JSON.stringify(result, null, 2));
    } else {
      console.log(result.dataDir);
    }
  } catch (error) {
    console.error(error.message);
    process.exit(1);
  }
}

module.exports = {
  REPO_ROOT,
  SEED_MARKER_FILE,
  SEEDED_TABS,
  REQUIRED_SEEDED_SELECTORS,
  isPathInside,
  assertOutsideRepo,
  resolveSeedDataDir,
  buildSyntheticProject,
  seedProject,
  isStaleNodeError,
  findMissingSeededSelectors,
  activateAuditTab,
  waitForTabSettle,
  prepareSeededTab,
  collectSeededCoverage,
};
