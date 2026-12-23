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
// - older: the PyTorch for an environment with another Python. A new
//   installation gets it with OLDER_PYTHON if the first choice does not work.
// - gpu: PyTorch must find a GPU.
// - gigabytes: the download of an update that moves to the new environment.
// It is in this file because Pinokio reloads a file only if that file changed.
const OLDER_PYTHON = "3.10"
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
  // preparer_env has the older Python, so this update downloads two PyTorches.
  gigabytes: 13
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

const app = path.join(__dirname, "app")
const live = path.join(app, "env")
const next = path.join(app, ".env-next")
const previous = path.join(app, ".env-previous")
// Written when a complete new environment cannot use the GPU or llama_cpp. The
// same download would fail again, so the next updates wait before they retry.
const wait = path.join(app, ".env-wait")
const WAIT_DAYS = 30
// Only on Linux with an AMD card. Its numpy has no build for Python 3.14.
const preparer = path.join(__dirname, "preparer_env")

// Each probe runs in the environment that it describes. Its answer is the last
// line that starts like one, because a package can print something as well.
// The new environment goes on the disk of the app folder. app/env can be a link
// to another disk. An old uv offers a test version as Python 3.14: it is not one.
const environmentProbe = `
import importlib.util, json, os, shutil, sys
app, *roots = sys.argv[1:]
size = sum(os.lstat(os.path.join(folder, name)).st_size
           for root in roots for folder, _, names in os.walk(root) for name in names)
final = "" if sys.version_info.releaselevel == "final" else " " + sys.version_info.releaselevel
print(json.dumps({"version": "%d.%d" % sys.version_info[:2] + final,
                  "torch": importlib.util.find_spec("torch") is not None,
                  "size": size, "free": shutil.disk_usage(app).free}))
`

// What an environment can do: which main packages load, whether the app starts,
// and whether PyTorch can calculate on the GPU (null: there is no GPU). PyTorch
// also reports a card that is too old for it, so only a calculation is a proof.
// A package can crash Python, so there is an answer after each step. llama_cpp
// is built for one processor and is the likeliest to crash: it is last.
const PACKAGES = ["torch", "torchaudio", "transformers", "qwen_tts", "peft",
  "fastapi", "librosa", "soundfile", "pydub", "speechbrain"]
const CHECKS = [...PACKAGES, "the app", "the GPU", "llama_cpp"]
const capabilityProbe = `
import importlib, json, os, subprocess, sys, tempfile, threading
found = {}
def check(name, works):
    try:
        found[name] = works()
    except Exception as error:
        print(name, type(error).__name__, error)
        found[name] = False
    print(json.dumps({"version": "%d.%d" % sys.version_info[:2], "works": found}), flush=True)
def loads(name):
    importlib.import_module(name)
    return True
def app_starts():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        server = subprocess.Popen(
            [sys.executable, "app.py"], cwd=sys.argv[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
            env=dict(os.environ, ALEXANDRIA_DATA_DIR=data, ALEXANDRIA_HOST="127.0.0.1", ALEXANDRIA_PORT="0"))
        limit = threading.Timer(180, server.kill)
        limit.start()
        lines = []
        try:
            for line in server.stdout:
                lines.append(line)
                if "Uvicorn running on" in line:
                    return True
        finally:
            limit.cancel()
            server.kill()
            server.wait()
        print("the app does not start:", *lines[-15:])
        return False
def gpu_calculates():
    import torch
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    return device and (torch.ones(8, device=device) * 2).sum().item() == 16
check("Python", lambda: True)
for name in ${JSON.stringify(PACKAGES)}:
    check(name, lambda: loads(name))
check("the app", app_starts)
check("the GPU", gpu_calculates)
check("llama_cpp", lambda: loads("llama_cpp"))
`

// What the new environment lost against the old one. Without an old one, all
// must work that the app needs. llama_cpp is not needed, and a computer without
// a GPU has none to lose. PyTorch also finds no GPU if the driver is too old for
// it, so a computer of a GPU row has one to lose.
const get_lost = (before, after, hasGpu) => CHECKS.filter(name => !after[name] &&
  (before ? before[name] : name !== "llama_cpp" && (hasGpu || after[name] !== null)))

const get_gigabytes = bytes => Math.ceil(bytes / 1e9)

// Returns null for an environment that does not run. The exit code does not
// count: a package can crash Python after the answer.
async function run_probe(folder, probe, ondata) {
  const python = path.join(folder, process.platform === "win32" ? "Scripts/python.exe" : "bin/python")
  const result = await runFile(python, ["-c", probe, app, folder, preparer], {
    cwd: folder, timeout: 600000, maxBuffer: 16 * 1024 * 1024, windowsHide: true
  }).catch(error => error)
  const lines = (result.stdout || "").trim().split("\n")
  const answers = lines.filter(line => line.startsWith('{"version"'))
  const log = lines.filter(line => line && !answers.includes(line))
  if (ondata && log.length) {
    ondata({ raw: log.join("\r\n") + "\r\n" })
  }
  return answers.length ? JSON.parse(answers.pop()) : null
}

// Stop cannot end a method of this file. Pinokio drops this object at Stop, and
// the next run of install.js gets another one. So a method sees that its run is over.
const installer = path.join(__dirname, "install.js")
function ensure_run(kernel) {
  const { local } = kernel.memory
  local[installer] = local[installer] || {}
  return local[installer]
}
const is_over = (run, kernel) => kernel.memory.local[installer] !== run

const get_current = async () => fs.existsSync(live) ? run_probe(live, environmentProbe) : null

async function remove_folder(folder, ondata) {
  if (!fs.existsSync(folder)) {
    return true
  }
  const name = `app/${path.basename(folder)}`
  ondata({ raw: `Removing ${name}...\r\n` })
  try {
    await fs.promises.rm(folder, { recursive: true, force: true, maxRetries: 3 })
    return true
  } catch (error) {
    ondata({ raw: `Could not remove ${name}: ${error.message}\r\n` })
    return false
  }
}

// On Windows, a virus scanner can hold a file of a new folder for a moment.
async function rename_folder(from, to) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await fs.promises.rename(from, to)
    } catch (error) {
      if (attempt === 10) {
        throw error
      }
      await new Promise(resolve => setTimeout(resolve, 500))
    }
  }
}

// Writes to the log, and shows a notice that stays until the user closes it.
function show_result(text, ondata) {
  ondata({ raw: `\r\n${text}\r\n\r\n` })
  ondata({ html: text }, "notify")
}

// Gives app/env the Python of the table. The new environment is built beside
// the old one, so an install that stops at any point leaves the app as it was.
// Each method returns what install.js does next:
// - venv: the folder under app/ that it writes to.
// - python, torch: what that folder gets.
// - older: the PyTorch for preparer_env, which has its own Python.
// - fallback: a failure is not the end, because there is another way.
// - again: it goes back and makes the environment again.
const get_plan = ({ python: wanted, torch, older }, venv, python, fallback, again = false) =>
  ({ venv, python, torch: python === wanted ? torch : older, older, fallback, again })

// After an error or a Stop in a child script, Pinokio still counts it as running.
// script.start then skips it without an error until Pinokio starts again.
async function stop_children(kernel) {
  for (const name of ["torch.js", "llama_cpp.js"]) {
    await kernel.api.stop({ params: { uri: path.join(__dirname, name) } })
  }
}

class PythonEnvironment {
  async select(req, ondata, kernel) {
    await stop_children(kernel)
    const computer = get_computer(kernel)
    const wanted = computer.python
    let current = await get_current()
    if (fs.existsSync(previous) && !(current && current.torch) && await remove_folder(live, ondata)) {
      // The last install stopped between its two renames. If the app was started
      // after that, Pinokio made an empty app/env.
      await rename_folder(previous, live)
      current = await get_current()
    }
    // An unfinished environment can hold half a package that looks complete.
    const cleared = await remove_folder(next, ondata)
    const move = get_plan(computer, ".env-next", wanted, true)
    if (!current) {
      if (!cleared) {
        throw new Error("Delete the folder app/.env-next, then run Install again.")
      }
      return move
    }
    const keep = get_plan(computer, "env", current.version, false)
    if (current.version === wanted) {
      await remove_folder(previous, ondata)
      return keep
    }
    const stay = `The app keeps Python ${current.version} and works as before. `
    // Found here, a folder that cannot go costs no download.
    const stuck = !cleared ? ".env-next" : !await remove_folder(previous, ondata) && ".env-previous"
    if (stuck) {
      show_result(stay + `To move to Python ${wanted}, delete the folder app/${stuck} and run Update again.`, ondata)
      return keep
    }
    const days = fs.existsSync(wait) ? WAIT_DAYS - (Date.now() - fs.statSync(wait).mtimeMs) / 86400000 : 0
    if (days > 0) {
      show_result(stay + `The last move to Python ${wanted} did not work, so the update tries again in ` +
        `${Math.ceil(days)} days. To try now, delete the file app/.env-wait and run Update again.`, ondata)
      return keep
    }
    const needed = current.size * 1.2
    if (current.free < needed) {
      show_result(stay + `Python ${wanted} needs ${get_gigabytes(needed)} GB of free disk space, and ` +
        `${Math.floor(current.free / 1e9)} GB are free. Free some space and run Update again.`, ondata)
      return keep
    }
    const cost = `It downloads up to ${computer.gigabytes} GB and needs ${get_gigabytes(needed)} GB of free disk space. `
    ondata({ html: `This update moves the app from Python ${current.version} to Python ${wanted}. ${cost}` +
      "It can take 30 minutes or more. The log can stand still for a long time while PyTorch downloads. " +
      "Your books, voices and settings stay as they are." }, "notify")
    ondata({ raw: [
      "",
      `This update moves the app from Python ${current.version} to Python ${wanted}.`,
      `- ${cost}${Math.floor(current.free / 1e9)} GB are free.`,
      "- It can take 30 minutes or more. This log can stand still for a long time while PyTorch downloads.",
      "- The app keeps its current environment until the new one is complete and checked.",
      "- If the update stops early, start the app as usual, or run Update again.",
      "- Your books, voices and settings stay as they are.",
      "", ""
    ].join("\r\n") })
    return move
  }

  // Python is a download too. Without the wanted one, there is nothing to build on.
  async confirm(req, ondata, kernel) {
    const { venv, python, fallback } = req.params
    const plan = get_plan(get_computer(kernel), venv, python, fallback)
    if (venv === "env") {
      return plan
    }
    const made = await run_probe(next, environmentProbe)
    if (made && made.version === python) {
      return plan
    }
    return this.give_up(plan, `Python ${python} could not be downloaded or does not run. `,
      "Check the internet connection and the log, then run Update again.", ondata, kernel)
  }

  // Puts the finished environment in place of the old one.
  async activate(req, ondata, kernel) {
    const run = ensure_run(kernel)
    await stop_children(kernel)
    const { venv, python, fallback } = req.params
    const computer = get_computer(kernel)
    const plan = get_plan(computer, venv, python, fallback)
    if (venv === "env") {
      return plan
    }
    ondata({ raw: "Checking the new environment. This can take a few minutes.\r\n" })
    const old = fs.existsSync(live) ? await run_probe(live, capabilityProbe) : null
    const before = old && old.works.torch ? old.works : null
    const after = (await run_probe(next, capabilityProbe, ondata) || { works: {} }).works
    if (is_over(run, kernel)) {
      // The app may run again, or the next installation removes the folder that was checked.
      return
    }
    // The packages are installed only if PyTorch is there.
    const complete = after.torch
    const lost = complete ? get_lost(before, after, computer.gpu) : []
    let problem = complete ? "" : "The new environment is not complete. A download that stopped is the usual cause. "
    if (lost.length) {
      problem = `The new environment could not use ${lost.join(", ")}. `
    }
    // If any other package is missing, a download may have stopped, and a new try can work.
    const waits = lost.length > 0 && lost.every(name => name === "the GPU" || name === "llama_cpp")
    if (complete && !before && !fallback) {
      // This was the last try, and there is nothing better to go back to.
      problem = ""
    }
    if (waits && problem) {
      fs.writeFileSync(wait, "")
    }
    if (!problem) {
      try {
        await this.replace_live(ondata)
      } catch (error) {
        if (!before || !fs.existsSync(live)) {
          throw error
        }
        problem = `The new environment could not take its place (${error.message}). ` +
          "Close programs that use the app folder. "
      }
    }
    if (problem) {
      return this.give_up(plan, problem, waits
        ? `Check the log. The update tries again in ${WAIT_DAYS} days. To try sooner, delete the file app/.env-wait and run Update again.`
        : "Check the log, then run Update again.", ondata, kernel)
    }
    if (before) {
      show_result(`The app now uses Python ${python}. Your books, voices and settings are the same. ` +
        "The old environment stays in app/.env-previous until the next update.", ondata)
    }
    return get_plan(computer, "env", python, false)
  }

  // The new environment is not good enough. The app keeps the old one. Without
  // an old one, there is one more try with the older set.
  async give_up(plan, problem, advice, ondata, kernel) {
    const computer = get_computer(kernel)
    await remove_folder(next, ondata)
    const current = await get_current()
    if (current && current.torch) {
      show_result(`The app keeps Python ${current.version} and works as before. ${problem}${advice}`, ondata)
      return get_plan(computer, "env", current.version, false)
    }
    if (!plan.fallback) {
      throw new Error(`${problem}Check the log above, then run Install again.`)
    }
    show_result(`${problem}The installer now makes an environment with Python ${OLDER_PYTHON}. ` +
      "This downloads PyTorch again.", ondata)
    return get_plan(computer, ".env-next", OLDER_PYTHON, false, true)
  }

  async replace_live(ondata) {
    if (!fs.existsSync(live)) {
      // A link to a disk that is gone stops the rename.
      await fs.promises.rm(live, { force: true })
      return rename_folder(next, live)
    }
    if (!await remove_folder(previous, ondata)) {
      throw new Error("app/.env-previous is in use")
    }
    await rename_folder(live, previous)
    try {
      await rename_folder(next, live)
    } catch (error) {
      await rename_folder(previous, live)
      throw error
    }
  }
}

// Pinokio goes on with the answer of a stopped run if another run has started
// meanwhile. The two would then write to the same folders, so there is no answer.
for (const name of ["select", "confirm", "activate"]) {
  const method = PythonEnvironment.prototype[name]
  PythonEnvironment.prototype[name] = function (req, ondata, kernel) {
    const run = ensure_run(kernel)
    return method.call(this, req, ondata, kernel).finally(() => is_over(run, kernel) && new Promise(() => {}))
  }
}

module.exports = PythonEnvironment
module.exports.get_computer = get_computer
module.exports.computers = computers
module.exports.OLDER_PYTHON = OLDER_PYTHON
