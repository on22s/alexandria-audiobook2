const path = require("path")
const fs = require("fs")
const { execFile } = require("child_process")
const { promisify } = require("util")
const runFile = promisify(execFile)

// torchvision and torchaudio must belong to the version of torch. A mismatch
// installs without an error, and then the packages do not load.
const get_torch = (index, torch, torchvision, torchaudio, options = "") =>
  `uv pip install torch==${torch} torchvision==${torchvision} torchaudio==${torchaudio} ` +
  `--index-url https://download.pytorch.org/whl/${index} --force-reinstall${options}`
const get_cpu_torch = (...versions) => get_torch("cpu", ...versions, " --no-deps")
// The app needs no torchvision on an AMD card, and triton is a package of its own.
const get_rocm_torch = (index, torch, torchaudio, triton) =>
  `uv pip install torch==${torch} torchaudio==${torchaudio} ` +
  `--index-url https://download.pytorch.org/whl/${index} --force-reinstall --no-deps && ` +
  `uv pip install triton-rocm==${triton} --index-url https://download.pytorch.org/whl/${index}`

// The one table for the installer. The first row that fits the computer counts.
// - python, torch: what a new environment gets.
// - older: the PyTorch for an environment with another Python. It comes with
//   OLDER_PYTHON if the first choice does not work: in a new installation, and
//   in one with an unsupported Python (app/python_support.py has the same number).
// - gpu: PyTorch must find a GPU.
// - gigabytes: the download of an update that moves to the new environments.
// It is in this file because Pinokio reloads a file only if that file changed.
const OLDER_PYTHON = "3.12"
const computers = [{
  name: "Linux with an AMD card",
  gpu: true,
  fits: ({ platform, gpu }) => platform === "linux" && gpu === "amd",
  python: "3.14",
  // Tested on an RX 9070 XT (gfx1201) with Python 3.14, 2026-12-22 (#3676):
  // speech, voice training, llama_cpp and whisper.cpp work.
  torch: get_rocm_torch("rocm7.2", "2.14.1", "2.11.0", "3.8.0"),
  // Measured on the same card, 2026-07-14: speech was 18 to 21% faster than
  // with PyTorch 2.7.0 and ROCm 6.3.
  older: get_rocm_torch("rocm7.0", "2.10.0", "2.10.0", "3.6.0"),
  // With preparer_env, which gets the same PyTorch from uv's cache.
  gigabytes: 8
}, {
  // CUDA 12.6 has no support for these cards, and CUDA 13 only for the GTX 16 and later.
  name: "NVIDIA RTX 50 card",
  gpu: true,
  fits: ({ gpu, gpu_target }) => gpu === "nvidia" && gpu_target === "sm_120",
  python: "3.14",
  torch: get_torch("cu130", "2.14.1", "0.29.1", "2.11.0"),
  older: get_torch("cu128", "2.7.0", "0.22.0", "2.7.0"),
  gigabytes: 5
}, {
  // From the GTX 900 to the RTX 40.
  name: "NVIDIA card",
  gpu: true,
  fits: ({ gpu }) => gpu === "nvidia",
  python: "3.14",
  torch: get_torch("cu126", "2.14.1", "0.29.1", "2.11.0"),
  older: get_torch("cu128", "2.7.0", "0.22.0", "2.7.0"),
  gigabytes: 5
}, {
  // PyTorch for Intel Macs ends at 2.2.2 and Python 3.12.
  name: "Mac with an Intel chip",
  fits: ({ platform, arch }) => platform === "darwin" && arch !== "arm64",
  python: "3.12",
  torch: get_cpu_torch("2.2.2", "0.17.2", "2.2.2"),
  older: get_cpu_torch("2.2.2", "0.17.2", "2.2.2"),
  gigabytes: 1
}, {
  // Also Windows with an AMD card: the app has no GPU support there.
  name: "any other computer",
  fits: () => true,
  python: "3.14",
  torch: get_cpu_torch("2.14.1", "0.29.1", "2.11.0"),
  older: get_cpu_torch("2.7.0", "0.22.0", "2.7.0"),
  gigabytes: 1
}]
const get_computer = kernel => computers.find(computer => computer.fits(kernel))
// A test version, such as "3.14 candidate", is older than 3.14.
const get_minor = version => parseInt(version.split(".")[1])
const is_older = (version, other) => version !== other && get_minor(version) <= get_minor(other)

// Windows also takes this form of a path.
const get_relative = (from, folder) => path.relative(from, folder).split(path.sep).join("/")
// install.js runs its commands in the app folder, and the user sees the whole app.
const app = path.join(__dirname, "app")
const get_venv = folder => get_relative(app, folder)
const get_name = folder => get_relative(__dirname, folder)

const WAIT_DAYS = 30
const get_wait_days = ({ wait }) => fs.existsSync(wait)
  ? Math.max(0, Math.ceil(WAIT_DAYS - (Date.now() - fs.statSync(wait).mtimeMs) / 86400000)) : 0
// The Python that failed, and the time. Without this text, or with another time, a
// user made or touched the file, and wants to keep the old Python.
const get_failed = ({ wait }) => {
  try {
    const [python, time] = fs.readFileSync(wait, "utf8").split(" ")
    return Math.abs(fs.statSync(wait).mtimeMs - time) < 5000 ? python : ""
  } catch (_) {
    return ""
  }
}
// The newer set failed, and the older one did not get to its end: a Stop, or a download that broke.
const is_older_left = (place, version) => get_wait_days(place) > 0 && is_older(version, OLDER_PYTHON) &&
  !["", OLDER_PYTHON].includes(get_failed(place))
// A new environment needs a little more room than the one that it replaces.
const get_needed = ({ size }) => size * 1.2
const get_environment = (folder, name, rest) => ({
  folder,
  live: path.join(folder, name),
  next: path.join(folder, `.${name}-next`),
  previous: path.join(folder, `.${name}-previous`),
  // Written when a complete new environment cannot use the GPU or llama_cpp. The
  // same download would fail again, so the next updates wait before they retry.
  // A user can also make this file.
  wait: path.join(folder, `.${name}-wait`),
  ...rest
})
// The app and the Preparer have an environment each, because pyannote.audio must
// not replace a package of the app. Only Linux with an AMD card has preparer_env.
// - user: who uses it. The check starts "program" and waits for the text "ready".
// - packages: the main ones that must load.
// - renewed: what the same update renews as well, and needs disk space for.
// - needsAll: the last try must load every package. The app shows what is missing
//   better than an installation that stops, and the Preparer does not.
// - button, failed: what the user reads if there is no environment after it.
const preparer = get_environment(__dirname, "preparer_env", {
  user: "the Preparer",
  packages: ["torch", "torchaudio", "transformers", "librosa", "soundfile", "mutagen",
    "intervaltree", "ebooklib", "bs4", "selectolax.lexbor", "pyannote.audio"],
  program: [__dirname, "alexandria_preparer_rocm_compatible.py", "--help"],
  ready: "usage:",
  renewed: [],
  needsAll: true,
  button: "Update",
  failed: "The app works without the Preparer. ",
  gigabytes: 1
})
const environments = {
  app: get_environment(app, "env", {
    user: "the app",
    packages: ["torch", "torchaudio", "transformers", "qwen_tts", "peft",
      "fastapi", "librosa", "soundfile", "pydub", "speechbrain"],
    program: [app, "app.py"],
    ready: "Uvicorn running on",
    renewed: [preparer.live],
    button: "Install",
    failed: ""
  }),
  preparer
}
const get_checks = ({ packages, user }) => [...packages, user, "the GPU", "llama_cpp"]
const capitalize = text => text[0].toUpperCase() + text.slice(1)

// Each probe runs in the environment that it describes. Its answer is the last
// line that starts like one, because a package can print something as well.
// The new environment goes beside the old one, and app/env can be a link to
// another disk. An old uv offers a test version as Python 3.14: it is not one.
const environmentProbe = `
import importlib.util, json, os, shutil, sys
beside, *roots = sys.argv[1:]
size = sum(os.lstat(os.path.join(folder, name)).st_size
           for root in roots for folder, _, names in os.walk(root) for name in names)
final = "" if sys.version_info.releaselevel == "final" else " " + sys.version_info.releaselevel
print(json.dumps({"version": "%d.%d" % sys.version_info[:2] + final,
                  "torch": importlib.util.find_spec("torch") is not None,
                  "size": size, "free": shutil.disk_usage(beside).free}))
`

// What an environment can do: which main packages load, whether its program
// starts, and whether PyTorch can calculate on the GPU (null: there is no GPU). PyTorch
// also reports a card that is too old for it, so only a calculation is a proof.
// A package can crash Python, so there is an answer after each step. llama_cpp
// is built for one processor and is the likeliest to crash: it is last.
const get_capability_probe = ({ packages, user, ready }) => `
import importlib, json, os, signal, subprocess, sys, tempfile, threading, time
found = {}
def check(name, works):
    try:
        found[name] = works()
    except Exception as error:
        print(name, type(error).__name__, error)
        found[name] = False
    print(json.dumps({"version": "%d.%d" % sys.version_info[:2], "works": found}), flush=True)
def loads(name):
    if name == "qwen_tts" and os.path.isfile(os.path.join(sys.argv[1], "qwen_tts_compat.py")):
        # The app loads it through this file, which makes it work with transformers 5.
        sys.path.insert(0, sys.argv[1])
        try:
            compat = importlib.import_module("qwen_tts_compat")
        finally:
            sys.path.remove(sys.argv[1])
        compat.ensure_qwen_tts_compat()
    importlib.import_module(name)
    return True
def program_starts():
    from subprocess_ownership import start_owned_subprocess, release_owned_subprocess
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        data = os.path.join(folder, "data")
        os.mkdir(data)
        exited = os.path.join(folder, "exited")
        stopped = False
        def on_term(signum, frame):
            nonlocal stopped
            stopped = True
        # A helper can inherit both output handles and start its own session.
        # Only the reader waits for bytes. The probe owns the whole tree.
        marker = ${JSON.stringify(ready)}.encode()
        output = bytearray()
        def read_output():
            while block := server.stdout.read(32768):
                output.extend(block)
                if marker in output:
                    return
                del output[:-65536]
        prev_term = signal.signal(signal.SIGTERM, on_term)
        try:
            server = start_owned_subprocess(
                [sys.executable, *sys.argv[2:]], cwd=sys.argv[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=0, start_new_session=os.name != "nt", exit_notice_path=exited, termination_grace=.1,
                env=dict(os.environ, ALEXANDRIA_DATA_DIR=data, ALEXANDRIA_HOST="127.0.0.1", ALEXANDRIA_PORT="0"))
            with server.stdout:
                try:
                    deadline = time.monotonic() + 180
                    reader = threading.Thread(target=read_output, daemon=True)
                    reader.start()
                    while reader.is_alive() and not stopped and not os.path.exists(exited):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        reader.join(min(.05, remaining))
                    # The Preparer can write its help and exit before the reader
                    # runs. Give buffered output one poll before stopping helpers.
                    remaining = deadline - time.monotonic()
                    if reader.is_alive() and not stopped and remaining > 0:
                        reader.join(min(.05, remaining))
                    started = time.monotonic() < deadline and not reader.is_alive() and marker in output
                finally:
                    release_owned_subprocess(server)
                reader.join(timeout=1)
                if started:
                    return True
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            if stopped:
                raise SystemExit(128 + signal.SIGTERM)
        print("${user} does not start:", *output.decode(errors="replace").splitlines(keepends=True)[-15:])
        return False
def gpu_calculates():
    import torch
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    return device and (torch.ones(8, device=device) * 2).sum().item() == 16
check("Python", lambda: True)
for name in ${JSON.stringify(packages)}:
    check(name, lambda: loads(name))
sys.path.insert(0, ${JSON.stringify(app)})
try:
    check("${user}", program_starts)
finally:
    sys.path.pop(0)
check("the GPU", gpu_calculates)
check("llama_cpp", lambda: loads("llama_cpp"))
`

// What the new environment lost against the old one. Without an old one, all
// must work that its user needs. llama_cpp is not needed, and a computer without
// a GPU has none to lose. PyTorch also finds no GPU if the driver is too old for
// it, so a computer of a GPU row has one to lose.
const get_lost = (checks, before, after, hasGpu) => checks.filter(name => !after[name] &&
  (before ? before[name] : name !== "llama_cpp" && (hasGpu || after[name] !== null)))

const get_gigabytes = bytes => Math.ceil(bytes / 1e9)

// Windows ends a process at once and without its children. The app that the check
// started would then stay and keep the folder in use. taskkill finds them only while
// their parent runs, so it does all of it. If it fails, the check ends by itself.
const end_probe = (child, controller) => process.platform === "win32" && child?.pid
  ? execFile("taskkill", ["/pid", String(child.pid), "/T", "/F"], { windowsHide: true }, () => {})
  : controller.abort()

// Returns null for an environment that does not run. The exit code does not
// count: a package can crash Python after the answer.
async function run_probe(folder, probe, args, ondata, run, kernel) {
  if (is_over(run, kernel)) {
    return null
  }
  const python = path.join(folder, process.platform === "win32" ? "Scripts/python.exe" : "bin/python")
  const controller = new AbortController()
  const answer = runFile(python, ["-c", probe, ...args], {
    cwd: folder, timeout: 600000, maxBuffer: 16 * 1024 * 1024, windowsHide: true, signal: controller.signal
  })
  const watcher = kernel ? setInterval(() => {
    if (is_over(run, kernel)) {
      clearInterval(watcher)
      end_probe(answer.child, controller)
    }
  }, 100) : null
  if (watcher && watcher.unref) {
    watcher.unref()
  }
  let result
  try {
    result = await answer.catch(error => error)
  } finally {
    if (watcher) {
      clearInterval(watcher)
    }
  }
  if (is_over(run, kernel)) {
    return null
  }
  const lines = (result.stdout || "").trim().split(/\r?\n/)
  // A cut can fall inside the version key, even before a final log message.
  // An earlier answer cannot describe the checks that followed it.
  const prefix = '{"version"'
  const answers = lines.filter(line => line && (line.startsWith(prefix) || prefix.startsWith(line)))
  const log = lines.filter(line => line && !line.startsWith(prefix))
  if (ondata && log.length) {
    ondata({ raw: log.join("\r\n") + "\r\n" })
  }
  if (result.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") {
    return null
  }
  try {
    const answer = answers.length ? JSON.parse(answers.pop()) : null
    return typeof answer?.version === "string" && answer.version ? answer : null
  } catch (_) {
    // An earlier answer may cover only the first few packages.
    return null
  }
}

// Stop cannot end a method of this file. Pinokio drops this object at Stop, and
// the next run of install.js gets another one. So a method sees that its run is over.
// On a page with a session, a run also has an id, such as "~/api/x/install.js&session=1".
// Stop can then drop only the object of the id, so a run needs both.
const installer = path.join(__dirname, "install.js")
const sessions = new WeakMap()
const has_object = (kernel, key, object) => kernel.memory?.local?.[key] === object
const is_over = (run, kernel) => Boolean(kernel) && !(has_object(kernel, installer, run) &&
  (!sessions.has(run) || has_object(kernel, ...sessions.get(run))))
function ensure_object(kernel, key) {
  const { local } = kernel.memory
  local[key] = local[key] || {}
  return local[key]
}
function ensure_run(kernel, id) {
  if (is_over(kernel.memory.local[installer], kernel)) {
    // Left by a run with an id.
    delete kernel.memory.local[installer]
  }
  const run = ensure_object(kernel, installer)
  if (id) {
    sessions.set(run, [id, ensure_object(kernel, id)])
  }
  return run
}

const has_newer_object = (run, kernel) => Boolean(kernel.memory?.local?.[installer]) && !has_object(kernel, installer, run)

// The file that a key of Pinokio stands for, and the rest of the key, such as "&session=1".
function get_script(key, kernel) {
  const windows = kernel.platform === "win32"
  const { resolve } = windows ? path.win32 : path
  const [name] = key.split(/\?|&session=/)
  let file
  try {
    file = resolve(kernel.api.filePath(name, __dirname))
  } catch (_) {
    // An address that Pinokio does not know. It still equals itself.
    file = resolve(__dirname, name)
  }
  // For Windows, "C:\Pinokio" and "c:\pinokio" are one folder.
  return { file: windows ? file.toLowerCase() : file, session: key.slice(name.length) }
}
const get_running_keys = kernel => Object.entries(kernel.api?.running || {}).filter(([, running]) => running).map(([key]) => key)
// Pinokio counts a script as running at once, but install.js has no object until its
// first select(), and "uv cache clean" comes before. "except" is a key that does not count.
const is_running = (kernel, script, except) => {
  const { file } = get_script(script, kernel)
  return get_running_keys(kernel).some(key => key !== except && get_script(key, kernel).file === file)
}
// The key of the script that started this run of install.js, if that script still runs.
// Pinokio adds a key at the start of a run and deletes it at Stop. So that script comes
// before install.js. If it comes after, it was stopped, and this is its next run (#3893).
function get_caller_key({ path: own, caller }, kernel) {
  const keys = get_running_keys(kernel)
  const { file, session } = get_script(caller, kernel)
  return keys.slice(0, keys.indexOf(own) + 1).find(key => {
    const script = get_script(key, kernel)
    return script.file === file && script.session === session
  })
}

const get_state = async ({ folder, renewed }, environment, run, kernel) => {
  const state = await run_probe(environment, environmentProbe, [folder, environment, ...renewed], null, run, kernel)
  return typeof state?.torch === "boolean" && Number.isFinite(state.size) && Number.isFinite(state.free) ? state : null
}
const get_current = async (place, run, kernel) =>
  !is_over(run, kernel) && fs.existsSync(place.live) ? get_state(place, place.live, run, kernel) : null
const get_capabilities = async (place, environment, ondata, run, kernel) => {
  const answer = await run_probe(environment, get_capability_probe(place), place.program, ondata, run, kernel)
  const works = answer?.works
  if (!works || typeof works !== "object" || Array.isArray(works)) {
    return null
  }
  return Object.entries(works).every(([name, value]) =>
    typeof value === "boolean" || (name === "the GPU" && value === null)) ? answer : null
}

async function remove_folder(folder, ondata, run, kernel) {
  if (is_over(run, kernel)) {
    return false
  }
  if (!fs.existsSync(folder)) {
    return true
  }
  const name = get_name(folder)
  ondata({ raw: `Removing ${name}...\r\n` })
  if (is_over(run, kernel)) {
    return false
  }
  try {
    await fs.promises.rm(folder, { recursive: true, force: true, maxRetries: 3 })
    return true
  } catch (error) {
    if (!is_over(run, kernel)) {
      ondata({ raw: `Could not remove ${name}: ${error.message}\r\n` })
    }
    return false
  }
}

// On Windows, a virus scanner can hold a file of a new folder for a moment.
async function rename_folder(from, to, run, kernel) {
  for (let attempt = 1; ; attempt++) {
    if (is_over(run, kernel)) {
      return false
    }
    try {
      await fs.promises.rename(from, to)
      return true
    } catch (error) {
      if (is_over(run, kernel)) {
        return false
      }
      if (attempt === 10) {
        throw error
      }
      await new Promise(resolve => setTimeout(resolve, 500))
    }
  }
}

// A Stop between the two renames of a swap leaves no environment, and then the app
// does not start. If there is a newer run, its select() puts the old one back.
async function put_back(live, previous, run, kernel) {
  for (let attempt = 1; attempt <= 10; attempt++) {
    if (has_newer_object(run, kernel) || fs.existsSync(live) || !fs.existsSync(previous)) {
      return
    }
    try {
      return await fs.promises.rename(previous, live)
    } catch (_) {
      if (attempt < 10) {
        await new Promise(resolve => setTimeout(resolve, 500))
      }
    }
  }
}

// Writes to the log, and shows a notice that stays until the user closes it.
function show_result(text, ondata) {
  ondata({ raw: `\r\n${text}\r\n\r\n` })
  ondata({ html: text }, "notify")
}

// Gives an environment the Python of the table. The new one is built beside the
// old one, so an install that stops at any point leaves the app and the Preparer
// as they were. install.js says in "environment" which one of the two it means.
// Each method returns what install.js does next:
// - venv: the folder that it writes to, seen from the app folder.
// - python, torch: what that folder gets.
// - fallback: a failure is not the end, because there is another way.
// - again: it goes back and makes the environment again.
const get_plan = ({ python: wanted, torch, older }, venv, python, fallback, again = false) =>
  ({ venv, python, torch: python === wanted ? torch : older, fallback, again })

// After an error or a Stop in a child script, Pinokio still counts it as running.
// script.start then skips it without an error until Pinokio starts again.
async function stop_children(kernel, run) {
  for (const name of ["torch.js", "llama_cpp.js"]) {
    if (run && is_over(run, kernel)) {
      return
    }
    await kernel.api.stop({ params: { uri: path.join(__dirname, name) } })
  }
}

class PythonEnvironment {
  async select(req, ondata, kernel) {
    const run = ensure_run(kernel)
    await stop_children(kernel, run)
    if (is_over(run, kernel)) {
      return
    }
    const place = environments[req.params.environment]
    const { live, next, previous, wait, user } = place
    const computer = get_computer(kernel)
    // The Preparer gets the Python that the app has now, and so the same PyTorch.
    // An update then downloads it once.
    let wanted = req.params.python || computer.python
    let current = await get_current(place, run, kernel)
    if (is_over(run, kernel)) {
      return
    }
    if (fs.existsSync(previous) && !(current && current.torch)) {
      const removed = await remove_folder(live, ondata, run, kernel)
      if (is_over(run, kernel)) {
        return
      }
      if (removed) {
        // The last install stopped between its two renames. If the app was started
        // after that, Pinokio made an empty app/env.
        await rename_folder(previous, live, run, kernel)
        if (is_over(run, kernel)) {
          return
        }
        current = await get_current(place, run, kernel)
        if (is_over(run, kernel)) {
          return
        }
      }
    }
    // An unfinished environment can hold half a package that looks complete.
    const cleared = await remove_folder(next, ondata, run, kernel)
    if (is_over(run, kernel)) {
      return
    }
    const older = current && current.torch && wanted === computer.python && is_older_left(place, current.version)
    if (older) {
      wanted = OLDER_PYTHON
    }
    const move = get_plan(computer, get_venv(next), wanted, older || wanted === computer.python)
    if (!current) {
      if (!cleared) {
        throw new Error(`Delete the folder ${get_name(next)}, then run ${place.button} again.`)
      }
      return move
    }
    const keep = get_plan(computer, get_venv(live), current.version, false)
    // If the app has an older Python, it is the newest that the Preparer can get.
    if (current.version === wanted || wanted !== computer.python && !is_older(current.version, wanted)) {
      await remove_folder(previous, ondata, run, kernel)
      if (is_over(run, kernel)) {
        return
      }
      return keep
    }
    const stay = `${capitalize(user)} keeps Python ${current.version} and works as before. `
    // Found here, a folder that cannot go costs no download.
    const stuck = !cleared ? next : !await remove_folder(previous, ondata, run, kernel) && previous
    if (is_over(run, kernel)) {
      return
    }
    if (stuck) {
      show_result(stay + `To move to Python ${wanted}, delete the folder ${get_name(stuck)} and run Update again.`, ondata)
      return keep
    }
    const days = is_older_left(place, current.version) ? 0 : get_wait_days(place)
    if (days) {
      show_result(stay + `The last move to Python ${wanted} did not work, so the update tries again in ` +
        `${days} days. To try now, delete the file ${get_name(wait)} and run Update again.`, ondata)
      return keep
    }
    const needed = get_needed(current)
    if (current.free < needed) {
      show_result(stay + `Python ${wanted} needs ${get_gigabytes(needed)} GB of free disk space, and ` +
        `${Math.floor(current.free / 1e9)} GB are free. Free some space and run Update again.`, ondata)
      return keep
    }
    const cost = `It downloads up to ${place.gigabytes || computer.gigabytes} GB and needs ${get_gigabytes(needed)} GB of free disk space. `
    ondata({ html: `This update moves ${user} from Python ${current.version} to Python ${wanted}. ${cost}` +
      "It can take 30 minutes or more. The log can stand still for a long time while PyTorch downloads. " +
      "Your books, voices and settings stay as they are." }, "notify")
    ondata({ raw: [
      "",
      `This update moves ${user} from Python ${current.version} to Python ${wanted}.`,
      `- ${cost}${Math.floor(current.free / 1e9)} GB are free.`,
      "- It can take 30 minutes or more. This log can stand still for a long time while PyTorch downloads.",
      `- ${capitalize(user)} keeps its current environment until the new one is complete and checked.`,
      "- If the update stops early, start the app as usual, or run Update again.",
      "- Your books, voices and settings stay as they are.",
      "", ""
    ].join("\r\n") })
    return move
  }

  // Python is a download too. Without the wanted one, there is nothing to build on.
  async confirm(req, ondata, kernel) {
    const run = ensure_run(kernel)
    const { environment, venv, python, fallback } = req.params
    const place = environments[environment]
    const plan = get_plan(get_computer(kernel), venv, python, fallback)
    if (venv === get_venv(place.live)) {
      return plan
    }
    const made = await get_state(place, place.next, run, kernel)
    if (is_over(run, kernel)) {
      return
    }
    if (made && made.version === python) {
      return plan
    }
    return this.give_up(place, plan, `Python ${python} could not be downloaded or does not run. `,
      "Check the internet connection and the log, then run Update again.", ondata, kernel, false, run)
  }

  // Puts the finished environment in place of the old one.
  async activate(req, ondata, kernel) {
    const run = ensure_run(kernel)
    await stop_children(kernel, run)
    if (is_over(run, kernel)) {
      return
    }
    const { environment, venv, python, fallback } = req.params
    const place = environments[environment]
    const { live, next, wait, user } = place
    const computer = get_computer(kernel)
    const plan = get_plan(computer, venv, python, fallback)
    if (venv === get_venv(live)) {
      return plan
    }
    ondata({ raw: "Checking the new environment. This can take a few minutes.\r\n" })
    const old = fs.existsSync(live) ? await get_capabilities(place, live, null, run, kernel) : null
    if (is_over(run, kernel)) {
      return
    }
    const before = old && old.works.torch ? old.works : null
    const after = (await get_capabilities(place, next, ondata, run, kernel) || { works: {} }).works
    if (is_over(run, kernel)) {
      // The app may run again, or the next installation removes the folder that was checked.
      return
    }
    // The packages are installed only if PyTorch is there.
    const complete = after.torch
    const lost = complete ? get_lost(get_checks(place), before, after, computer.gpu) : []
    let problem = complete ? "" : "The new environment is not complete. A download that stopped is the usual cause. "
    if (lost.length) {
      problem = `The new environment could not use ${lost.join(", ")}. `
    }
    // If any other package is missing, a download may have stopped, and a new try can work.
    const waits = lost.length > 0 && lost.every(name => name === "the GPU" || name === "llama_cpp")
    if (complete && !before && !fallback && (waits || !place.needsAll)) {
      // This was the last try, and there is nothing better to go back to.
      problem = ""
    }
    if (waits && problem) {
      fs.writeFileSync(wait, `${python} ${Date.now()}`)
    }
    if (!problem) {
      try {
        await this.replace_live(place, ondata, run, kernel)
      } catch (error) {
        if (is_over(run, kernel)) {
          return
        }
        if (!before || !fs.existsSync(live)) {
          throw error
        }
        problem = `The new environment could not take its place (${error.message}). ` +
          "Close programs that use the app folder. "
      }
      if (is_over(run, kernel)) {
        return
      }
    }
    if (problem) {
      return this.give_up(place, plan, problem, "Check the log, then run Update again.", ondata, kernel, waits, run)
    }
    if (python !== computer.python && fs.existsSync(wait)) {
      // The older set has done its part. Who goes back to the old Python now wants to stay on it.
      fs.writeFileSync(wait, "")
    }
    if (before) {
      show_result(`${capitalize(user)} now uses Python ${python}. Your books, voices and settings are the same. ` +
        `The old environment stays in ${get_name(place.previous)} until the next update.`, ondata)
    }
    return get_plan(computer, get_venv(live), python, false)
  }

  // The new environment is not good enough. Its user keeps the old one. Without
  // an old one, there is one more try with the older set. On a Mac with an Intel
  // chip that is the same set, and a stopped download can work the second time.
  // "waits" means that this computer cannot use the new set. The older one can
  // still replace a Python that is no longer supported.
  async give_up(place, plan, problem, advice, ondata, kernel, waits = false, run = ensure_run(kernel)) {
    if (is_over(run, kernel)) {
      return
    }
    const computer = get_computer(kernel)
    const cleared = await remove_folder(place.next, ondata, run, kernel)
    if (is_over(run, kernel)) {
      return
    }
    const current = await get_current(place, run, kernel)
    if (is_over(run, kernel)) {
      return
    }
    const try_older = fallback => {
      show_result(`${problem}The ${current ? "update" : "installer"} tries once more, with Python ${OLDER_PYTHON} for ${place.user}. ` +
        "This can download PyTorch again.", ondata)
      return get_plan(computer, get_venv(place.next), OLDER_PYTHON, fallback, true)
    }
    if (current && current.torch) {
      const needed = get_needed(current)
      const days = get_wait_days(place)
      if (waits && cleared && plan.python !== OLDER_PYTHON && is_older(current.version, OLDER_PYTHON)) {
        if (current.free >= needed) {
          return try_older(true)
        }
        advice = `Python ${OLDER_PYTHON} may work, but it needs ${get_gigabytes(needed)} GB of free disk space. Free some space and run Update again.`
      } else if (is_older_left(place, current.version)) {
        advice += ` Each update tries Python ${OLDER_PYTHON} again and can download PyTorch again. ` +
          `To keep Python ${current.version} for 30 days, create an empty file named ${get_name(place.wait)}.`
      } else if (days) {
        advice = `Check the log. The update tries again in ${days} days. To try sooner, delete the file ${get_name(place.wait)} and run Update again.`
      }
      show_result(`${capitalize(place.user)} keeps Python ${current.version} and works as before. ${problem}${advice}`, ondata)
      return get_plan(computer, get_venv(place.live), current.version, false)
    }
    if (!plan.fallback) {
      throw new Error(`${problem}${place.failed}Check the log above, then run ${place.button} again.`)
    }
    return try_older(false)
  }

  async replace_live({ live, next, previous }, ondata, run, kernel) {
    if (is_over(run, kernel)) {
      return
    }
    if (!fs.existsSync(live)) {
      // A link to a disk that is gone stops the rename.
      try {
        await fs.promises.rm(live, { force: true })
      } catch (error) {
        if (is_over(run, kernel)) {
          return
        }
        throw error
      }
      if (is_over(run, kernel)) {
        return
      }
      await rename_folder(next, live, run, kernel)
      return
    }
    const removed = await remove_folder(previous, ondata, run, kernel)
    if (is_over(run, kernel)) {
      return
    }
    if (!removed) {
      throw new Error(`${get_name(previous)} is in use`)
    }
    await rename_folder(live, previous, run, kernel)
    try {
      await rename_folder(next, live, run, kernel)
    } catch (error) {
      await rename_folder(previous, live, run, kernel)
      if (!is_over(run, kernel)) {
        throw error
      }
    }
    if (is_over(run, kernel)) {
      await put_back(live, previous, run, kernel)
    }
  }
}

// After Stop, a method answers without a plan, as a stopped shell does: update.js waits
// for that answer, and until then the menu shows only "Updating" (#3894). But Pinokio
// goes on with a stopped run if another run of the same script has started meanwhile.
// Two runs of install.js would then write to the same folders, and the old run of
// update.js (the caller) would end the new one. So in both cases there is no answer.
for (const name of ["select", "confirm", "activate"]) {
  const method = PythonEnvironment.prototype[name]
  PythonEnvironment.prototype[name] = async function (req, ondata, kernel) {
    const { id, caller } = req.parent || {}
    const run = ensure_run(kernel, id)
    // Stop also drops the object of this key. So a run that starts later has another one.
    const callerKey = caller && get_caller_key(req.parent, kernel)
    const callerObject = callerKey && ensure_object(kernel, callerKey)
    try {
      const plan = await method.call(this, req, ondata, kernel)
      if (!is_over(run, kernel)) {
        return plan
      }
    } catch (error) {
      if (!is_over(run, kernel)) {
        throw error
      }
    }
    const callerRuns = callerKey && has_object(kernel, callerKey, callerObject)
    if (has_newer_object(run, kernel) || is_running(kernel, installer) ||
        (caller && is_running(kernel, caller, callerRuns ? callerKey : null))) {
      return new Promise(() => {})
    }
  }
}

module.exports = PythonEnvironment
module.exports.get_computer = get_computer
module.exports.computers = computers
module.exports.OLDER_PYTHON = OLDER_PYTHON
