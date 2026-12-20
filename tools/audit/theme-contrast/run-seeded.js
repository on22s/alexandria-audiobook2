// Launch the app against a freshly seeded synthetic ALEXANDRIA_DATA_DIR,
// verify /api/voices, /api/chunks/status, and /api/reports serve populated data,
// run one or more audit scripts with AA2_REQUIRE_SEEDED=1, then clean up.
const { spawn } = require('child_process');
const fs = require('fs');
const net = require('net');
const path = require('path');
const { REPO_ROOT, seedProject } = require('./seed-project');

const ALLOWED_SCRIPTS = new Set([
  'audit.js',
  'focus-audit.js',
  'dynamic-audit.js',
  'hover-audit.js',
  'incomplete-audit.js',
  'incomplete-pixel-audit.js',
  'interaction-audit.js',
  'a11y-tree-audit.js',
  'casting-audit.js',
  'theme-e2e.js',
]);

function findPython() {
  if (process.env.AA2_PYTHON) {
    return process.env.AA2_PYTHON;
  }
  const repoEnv = path.join(REPO_ROOT, 'app/env/bin/python');
  if (fs.existsSync(repoEnv)) {
    return repoEnv;
  }
  return process.platform === 'win32' ? 'python' : 'python3';
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      const port = address && typeof address === 'object' ? address.port : 0;
      server.close((err) => {
        if (err) {
          reject(err);
        } else {
          resolve(port);
        }
      });
    });
  });
}

async function waitForSeededServer(baseUrl, child, logChunks, timeoutMs = 60000, spawnState = null) {
  const deadline = Date.now() + timeoutMs;
  let lastError = 'server did not respond';
  let spawnErr = spawnState && spawnState.error ? spawnState.error : null;
  let onError = null;
  let wakeOnError = null;
  const handleError = (error) => {
    spawnErr = error;
    if (spawnState) {
      spawnState.error = error;
    }
    if (wakeOnError) {
      wakeOnError();
    }
  };
  if (spawnState && Array.isArray(spawnState.waiters)) {
    spawnState.waiters.push(handleError);
  } else if (child && typeof child.once === 'function') {
    onError = handleError;
    child.once('error', onError);
  }
  try {
    while (Date.now() < deadline) {
      if (spawnErr || (spawnState && spawnState.error)) {
        const err = spawnErr || spawnState.error;
        throw new Error(`Failed to start seeded server: ${err.message}`);
      }
      if (child.exitCode !== null) {
        throw new Error(`Server exited early with code ${child.exitCode}:\n${logChunks.join('').slice(-2000)}`);
      }
      try {
        const [voicesRes, chunksRes, reportsRes] = await Promise.all([
          fetch(`${baseUrl}api/voices`),
          fetch(`${baseUrl}api/chunks/status`),
          fetch(`${baseUrl}api/reports`),
        ]);
        if (voicesRes.ok && chunksRes.ok && reportsRes.ok) {
          const [voices, chunks, reports] = await Promise.all([
            voicesRes.json(),
            chunksRes.json(),
            reportsRes.json(),
          ]);
          if (Array.isArray(voices) && voices.length > 0
              && chunks && Array.isArray(chunks.chunks) && chunks.chunks.length > 0
              && Array.isArray(reports) && reports.length > 0) {
            return {
              voices: voices.length,
              chunks: chunks.chunks.length,
              reports: reports.length,
            };
          }
          lastError = `seeded endpoints returned empty counts (voices=${voices?.length}, chunks=${chunks?.chunks?.length}, reports=${reports?.length})`;
        } else {
          lastError = `HTTP status voices=${voicesRes.status} chunks=${chunksRes.status} reports=${reportsRes.status}`;
        }
      } catch (error) {
        if (spawnErr || (spawnState && spawnState.error)) {
          const err = spawnErr || spawnState.error;
          throw new Error(`Failed to start seeded server: ${err.message}`);
        }
        lastError = error.message;
      }
      await new Promise((resolve) => {
        const timer = setTimeout(() => {
          wakeOnError = null;
          resolve();
        }, 250);
        wakeOnError = () => {
          clearTimeout(timer);
          wakeOnError = null;
          resolve();
        };
        if (spawnErr || (spawnState && spawnState.error)) {
          wakeOnError();
        }
      });
    }
    throw new Error(`Timed out waiting for seeded server (${lastError}):\n${logChunks.join('').slice(-2000)}`);
  } finally {
    if (spawnState && Array.isArray(spawnState.waiters)) {
      const idx = spawnState.waiters.indexOf(handleError);
      if (idx !== -1) {
        spawnState.waiters.splice(idx, 1);
      }
    }
    if (child && onError && typeof child.removeListener === 'function') {
      child.removeListener('error', onError);
    }
  }
}

function runChildScript(scriptPath, env) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [scriptPath], {
      cwd: __dirname,
      env,
      stdio: 'inherit',
      shell: false,
    });
    child.on('error', reject);
    child.on('exit', (code) => {
      resolve(code == null ? 1 : code);
    });
  });
}

async function stopServer(child) {
  if (!child || !child.pid || child.exitCode !== null) {
    return;
  }
  child.kill('SIGTERM');
  const exited = await new Promise((resolve) => {
    const timer = setTimeout(() => resolve(false), 5000);
    child.once('exit', () => {
      clearTimeout(timer);
      resolve(true);
    });
  });
  if (!exited && child.exitCode === null) {
    child.kill('SIGKILL');
    await new Promise((resolve) => {
      const timer = setTimeout(resolve, 2000);
      child.once('exit', () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
}

async function main() {
  const requested = process.argv.slice(2);
  const scripts = requested.length ? requested : ['audit.js', 'focus-audit.js'];
  for (const name of scripts) {
    if (!ALLOWED_SCRIPTS.has(name)) {
      throw new Error(`Unsupported audit script: ${name}`);
    }
  }

  const configuredDir = process.env.AA2_SEED_DATA_DIR || null;
  const seeded = seedProject(configuredDir, { force: Boolean(configuredDir && process.env.AA2_SEED_FORCE === '1') });
  const keepDir = Boolean(configuredDir) || process.env.AA2_KEEP_SEED_DIR === '1';
  const logChunks = [];
  let server = null;
  let exitCode = 0;

  try {
    const port = await getFreePort();
    const baseUrl = `http://127.0.0.1:${port}/`;
    const python = findPython();
    const spawnState = { error: null, waiters: [] };
    server = spawn(
      python,
      ['-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', String(port)],
      {
        cwd: path.join(REPO_ROOT, 'app'),
        env: { ...process.env, ALEXANDRIA_DATA_DIR: seeded.dataDir },
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: false,
      }
    );
    server.on('error', (error) => {
      spawnState.error = error;
      for (const notify of spawnState.waiters) {
        notify(error);
      }
    });
    server.stdout.on('data', (chunk) => logChunks.push(chunk.toString('utf8')));
    server.stderr.on('data', (chunk) => logChunks.push(chunk.toString('utf8')));

    const counts = await waitForSeededServer(baseUrl, server, logChunks, 60000, spawnState);
    console.log(`Seeded server ready at ${baseUrl} (${JSON.stringify(counts)})`);

    const auditEnv = {
      ...process.env,
      AA2_URL: baseUrl,
      AA2_REQUIRE_SEEDED: '1',
    };
    for (const name of scripts) {
      console.log(`Running ${name}...`);
      const rc = await runChildScript(path.join(__dirname, name), auditEnv);
      if (rc !== 0) {
        exitCode = rc;
      }
    }
  } finally {
    await stopServer(server);
    if (!keepDir && fs.existsSync(seeded.dataDir)) {
      fs.rmSync(seeded.dataDir, { recursive: true, force: true });
    }
  }

  process.exitCode = exitCode;
}

if (require.main === module) {
  main().catch((error) => {
    console.error(error.message);
    process.exit(1);
  });
}

module.exports = { ALLOWED_SCRIPTS, findPython, getFreePort, waitForSeededServer, stopServer, main };
