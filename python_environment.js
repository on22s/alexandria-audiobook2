const path = require("path")
const fs = require("fs")
const { execFile } = require("child_process")
const { promisify } = require("util")
const runFile = promisify(execFile)

// The Python that new environments get. install.js creates them with it.
const PYTHON = "3.12"
const app = path.join(__dirname, "app")
const live = path.join(app, "env")
const next = path.join(app, ".env-next")
const previous = path.join(app, ".env-previous")
// Only on Linux with an AMD card. It keeps an older Python, so the update that
// renews it downloads a second PyTorch and holds the old one until that is done.
const preparer = path.join(__dirname, "preparer_env")

// Each probe runs in the environment that it describes. Its answer is the last
// line of output, because a package can print something first.
const environmentProbe = `
import importlib.util, json, os, shutil, sys
size = sum(os.lstat(os.path.join(folder, name)).st_size
           for root in (".", "../../preparer_env")
           for folder, _, names in os.walk(root) for name in names)
print(json.dumps({"version": "%d.%d" % sys.version_info[:2],
                  "torch": importlib.util.find_spec("torch") is not None,
                  "size": size, "free": shutil.disk_usage(".").free}))
`

// What an environment can do: which main packages load, and whether PyTorch
// sees a GPU.
const capabilityProbe = `
import importlib, json, sys
found = {}
for name in ("torch", "torchaudio", "transformers", "qwen_tts", "peft", "llama_cpp",
             "fastapi", "librosa", "soundfile", "pydub", "speechbrain"):
    try:
        importlib.import_module(name)
        found[name] = True
    except Exception as error:
        print(name, type(error).__name__, error)
        found[name] = False
try:
    import torch
    found["the GPU"] = torch.cuda.is_available() or torch.backends.mps.is_available()
except Exception:
    found["the GPU"] = False
print(json.dumps({"version": "%d.%d" % sys.version_info[:2], "works": found}))
`

const get_gigabytes = bytes => Math.ceil(bytes / 1e9)

// Returns null for an environment that does not run.
async function run_probe(folder, probe, ondata) {
  const python = path.join(folder, process.platform === "win32" ? "Scripts/python.exe" : "bin/python")
  try {
    const result = await runFile(python, ["-c", probe], {
      cwd: folder, timeout: 600000, maxBuffer: 16 * 1024 * 1024, windowsHide: true
    })
    const lines = result.stdout.trim().split("\n")
    const answer = JSON.parse(lines.pop())
    if (ondata && lines.length) {
      ondata({ raw: lines.join("\r\n") + "\r\n" })
    }
    return answer
  } catch (error) {
    return null
  }
}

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

// Moves app/env to a newer Python. The new environment is built beside the old
// one, so an install that stops at any point leaves the app as it was.
class PythonEnvironment {
  // Returns the folder under app/ that this install writes to, and whether the
  // current environment can take over if the new one fails.
  async select(req, ondata) {
    if (!fs.existsSync(live) && fs.existsSync(previous)) {
      // The last install stopped between its two renames.
      await rename_folder(previous, live)
    }
    // An unfinished environment can hold half a package that looks complete.
    const cleared = await remove_folder(next, ondata)
    const current = fs.existsSync(live) ? await run_probe(live, environmentProbe) : null
    if (current && current.version === PYTHON) {
      await remove_folder(previous, ondata)
      return { venv: "env", fallback: false }
    }
    if (!current) {
      if (!cleared) {
        throw new Error("Delete the folder app/.env-next, then run Install again.")
      }
      return { venv: ".env-next", fallback: false }
    }
    const stay = `The app keeps Python ${current.version} and works as before. `
    if (!cleared) {
      show_result(stay + `To move to Python ${PYTHON}, delete the folder app/.env-next and run Update again.`, ondata)
      return { venv: "env", fallback: false }
    }
    const needed = current.size * 1.2
    if (current.free < needed) {
      show_result(stay + `Python ${PYTHON} needs ${get_gigabytes(needed)} GB of free disk space, and ` +
        `${Math.floor(current.free / 1e9)} GB are free. Free some space and run Update again.`, ondata)
      return { venv: "env", fallback: false }
    }
    ondata({ html: `This update moves the app from Python ${current.version} to Python ${PYTHON}. ` +
      "It can take 30 minutes or more. The log can stand still for a long time while PyTorch downloads. " +
      "Your books, voices and settings stay as they are." }, "notify")
    ondata({ raw: [
      "",
      `This update moves the app from Python ${current.version} to Python ${PYTHON}.`,
      `- It downloads up to ${fs.existsSync(preparer) ? 11 : 5} GB and needs ${get_gigabytes(needed)} GB of free disk space. ` +
        `${Math.floor(current.free / 1e9)} GB are free.`,
      "- It can take 30 minutes or more. This log can stand still for a long time while PyTorch downloads.",
      "- The app keeps its current environment until the new one is complete and checked.",
      "- If the update stops early, start the app as usual, or run Update again.",
      "- Your books, voices and settings stay as they are.",
      "", ""
    ].join("\r\n") })
    // Without PyTorch, the packages would bring one that does not fit the GPU.
    return { venv: ".env-next", fallback: current.torch }
  }

  // Python is a download too. Without it, this update renews the current
  // environment in place.
  async confirm(req, ondata) {
    const { venv, fallback } = req.params
    if (!fallback || await run_probe(next, environmentProbe)) {
      return { venv, fallback }
    }
    const current = await run_probe(live, environmentProbe)
    show_result(`The app keeps Python ${current.version} and works as before. ` +
      `Python ${PYTHON} could not be downloaded or does not run. ` +
      "Check the internet connection and the log, then run Update again.", ondata)
    await remove_folder(next, ondata)
    return { venv: "env", fallback: false }
  }

  // Puts the finished environment in place of the old one.
  async activate(req, ondata) {
    if (req.params.venv !== ".env-next") {
      return
    }
    ondata({ raw: "Checking the new environment. This can take a few minutes.\r\n" })
    const before = fs.existsSync(live) ? await run_probe(live, capabilityProbe) : null
    const after = await run_probe(next, capabilityProbe, ondata)
    if (!before && !after) {
      throw new Error(`The new Python ${PYTHON} environment does not run. Check the log above, then run Install again.`)
    }
    let problem
    if (before) {
      const lost = Object.keys(before.works).filter(name => before.works[name] && !(after && after.works[name]))
      // The packages are installed only if PyTorch is there.
      problem = lost.includes("torch")
        ? "The new environment is not complete. A download that stopped is the usual cause. "
        : lost.length && `The new environment could not use ${lost.join(", ")}. `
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
      show_result(`The app keeps Python ${before.version} and works as before. ${problem}` +
        "Check the log, then run Update again.", ondata)
      await remove_folder(next, ondata)
    } else if (before) {
      show_result(`The app now uses Python ${PYTHON}. Your books, voices and settings are the same. ` +
        "The old environment stays in app/.env-previous until the next update.", ondata)
    }
  }

  async replace_live(ondata) {
    if (!fs.existsSync(live)) {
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

module.exports = PythonEnvironment
