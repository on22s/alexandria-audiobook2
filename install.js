const path = require("path")
const whisperAssets = require("./whisper_assets.json")

// Pin torch/torchaudio/torchvision/triton to exactly what torch.js just
// installed for this machine's GPU. Without this, a transitive
// dependency below (or any later manual pip/uv install) can silently
// replace the GPU-specific build with a generic PyPI one - the install
// succeeds, there's no error, GPU acceleration just quietly stops
// working and everything runs on CPU instead.
// Without a torch, m.version raises, and the commands after it do not run.
const get_pin_command = file => "python -c \"import importlib.metadata as m, pathlib; m.version('torch'); wanted={'torch','torchvision','torchaudio','pytorch-triton','pytorch-triton-rocm','triton-rocm'}; rows=[f'{d.metadata[\\\"Name\\\"]}=={d.version}' for d in m.distributions() if d.metadata[\\\"Name\\\"].lower() in wanted]; pathlib.Path('" + file + "').write_text('\\n'.join(rows)+'\\n')\""

// An error ends the install only if errorsStop is true. Otherwise a later step
// ("confirm", "activate", or the Whisper notice) handles the outcome.
const handle_errors = errorsStop => [
  { event: "/error:/i", break: errorsStop },
  { event: "/errno /i", break: errorsStop }
]

// Keep every base interpreter in the project's .python directory. Pinokio's
// Reset Cache can delete uv's default directory, and a system upgrade can
// remove a Python that uv found on PATH.
const get_python_env = directory => ({
  UV_PYTHON_INSTALL_DIR: directory,
  UV_PYTHON_PREFERENCE: "only-managed"
})
const appleSilicon = "platform === 'darwin' && arch === 'arm64'"

// The app and the Preparer have an environment each, so adding pyannote cannot
// replace a package that the app or Voice Lab needs. Only Linux with an AMD card
// has preparer_env. All commands run in the app folder, so "venv" is seen from there.
const environments = {
  app: {
    venv: "env",
    get_constraints: () => "torch-constraints.txt",
    commands: [
      // An older version of the app installed gradio, and gradio brought orjson.
      "uv pip uninstall google-genai gradio orjson",
      // A selectolax that is there and does not load stays, unless uv installs it again.
      "uv pip install --reinstall-package selectolax -r requirements.txt",
      // requirements.txt has what it needs. Without --no-deps, it brings gradio
      // back, and gradio brings an older Pillow.
      "uv pip install --no-deps qwen-tts==0.1.1"
    ],
    errorsStop: "{{!local.fallback}}"
  },
  preparer: {
    when: "platform === 'linux' && gpu === 'amd'",
    // The Python that the app has by now.
    python: "{{local.python}}",
    venv: "../preparer_env",
    get_constraints: venv => `${venv}/torch-constraints.txt`,
    // One command for both files. A second one brings a newer
    // pytorch-metric-learning, and that replaces the numpy of the first.
    commands: ["uv pip install -r ../requirements-preparer.txt -r ../requirements-diarization.txt"],
    // While it is built aside, "confirm" and "activate" tell the user in one
    // sentence what is wrong. The app works without it.
    errorsStop: "{{local.venv === '../preparer_env'}}"
  }
}

const install_packages = ({ get_constraints, commands }, venv, errorsStop) => ({
  method: "shell.run",
  params: {
    venv,
    path: "app",
    env: {
      UV_CONSTRAINT: get_constraints(venv),
      PIP_CONSTRAINT: get_constraints(venv)
    },
    // One command: Pinokio runs each entry of a list, even after a failure.
    message: [
      get_pin_command(get_constraints(venv)),
      ...commands,
      // librosa saves its compiled functions at their first use, and two processes
      // that do this together can leave files that crash every later voice
      // analysis (#3685). So one process does it here, before anything else uses
      // the environment. A rerun checks the files and makes broken ones again.
      // It comes before llama_cpp.js, whose build can stop this script.
      "python ../tools/prepare_librosa_cache.py"
    ].join(" && "),
    on: handle_errors(errorsStop)
  }
})

// The steps that make, move or update one environment.
const get_environment_steps = name => {
  const environment = environments[name]
  const { when, python, venv, get_constraints, errorsStop } = environment
  const only_if = (...conditions) => ({ when: `{{${[...(when ? [when] : []), ...conditions].join(" && ")}}}` })
  // A step without a condition has no "when".
  const always = when ? only_if() : {}
  const make = `make-${name}-environment`
  // python_environment.js answers with the next part of the plan. If "again" is
  // set, the installation goes back and makes another environment.
  const ask = (method, params) => [{
    ...always,
    uri: "python_environment.js",
    method,
    params: { environment: name, ...params }
  }, {
    ...always,
    method: "local.set",
    params: Object.fromEntries(["venv", "python", "torch", "fallback", "again"].map(answer => [answer, `{{input.${answer}}}`]))
  }, {
    ...only_if("local.again"),
    method: "jump",
    params: { id: make }
  }]
  const plan = { venv: "{{local.venv}}", python: "{{local.python}}", fallback: "{{local.fallback}}" }
  return [
    // An environment with an older Python keeps working until its replacement
    // is complete. The steps up to "activate" write to the folder chosen here.
    ...ask("select", python && { python }), {
      // The code is already the new version. The current environment gets the
      // packages for that code first, because the move can stop at any time.
      ...only_if(`local.venv !== '${venv}'`, `exists('app/${venv}')`),
      ...install_packages(environment, venv, false)
    }, {
      id: make,
      ...only_if("!exists('app/' + local.venv)"),
      method: "shell.run",
      params: {
        path: "app",
        env: get_python_env("../.python"),
        message: "uv venv --python {{local.python}} --relocatable {{local.venv}}",
        on: handle_errors(errorsStop)
      }
    }, ...ask("confirm", plan), {
      // Install the platform-correct torch FIRST so transitive deps below
      // (peft, qwen-tts) see it already satisfied and don't pull a CUDA build.
      ...always,
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          path: "app",
          venv: "{{local.venv}}",
          torch: "{{local.torch}}"
        }
      }
    }, {
      ...always,
      ...install_packages(environment, "{{local.venv}}", errorsStop)
    }, {
      ...always,
      method: "script.start",
      params: {
        uri: "llama_cpp.js",
        params: { path: "app", venv: "{{local.venv}}", constraints: get_constraints("{{local.venv}}") }
      }
    }, ...ask("activate", plan)
  ]
}

module.exports = {
  requires: {
    bundle: "ai"
  },
  // Stop ends the shells of this script only. Without this, a download in a child
  // script goes on, and it writes to the folder of the next installation.
  on: {
    stop: {
      method: "script.stop",
      params: { uri: ["torch.js", "llama_cpp.js"].map(name => path.join(__dirname, name)) }
    }
  },
  run: [{
    method: "fs.write",
    params: { path: "app/.whisper-install-pending", text: "Whisper install in progress or incomplete.\n" }
  }, {
    // A previous successful run must never make a failed retry look successful.
    when: "{{exists('app/.whisper-install-ok')}}",
    method: "fs.rm",
    params: { path: "app/.whisper-install-ok" }
  }, {
    method: "shell.run",
    params: {
      message: "uv cache clean"
    }
  }, ...get_environment_steps("app"), {
    // Finish an interrupted whisper.cpp clone without re-fetching a complete
    // checkout or deleting user changes, and check whether the model needs
    // downloading before calling fs.download (#3849).
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/verify_whisper_assets.py --prepare",
      on: [{ event: "/whisper_model_status: download/" }]
    }
  }, {
    when: "{{input.event}}",
    method: "fs.download",
    params: {
      url: `https://huggingface.co/${whisperAssets.model_repo}/resolve/${whisperAssets.model_revision}/${whisperAssets.model_filename}`,
      dir: "models/whisper.cpp"
    }
  }, {
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/verify_whisper_assets.py"
    }
  }, {
    // Xcode Command Line Tools do not include CMake. Install a reproducible
    // build tool into the existing application environment on every platform.
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "uv pip install cmake==3.31.10"
    }
  }, {
    when: "{{platform === 'linux' && gpu === 'amd'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py hip",
      // A failed build must reach the notice at the end of this list.
      on: handle_errors(false)
    }
  }, {
    when: "{{platform !== 'darwin' && gpu === 'nvidia'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py cuda",
      on: handle_errors(false)
    }
  }, {
    when: "{{platform === 'darwin'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py metal",
      on: handle_errors(false)
    }
  }, {
    // An mlx_env built from Pinokio's default Python 3.10 can never install
    // transformers 5.x; rebuild it rather than retrying inside it.
    when: `{{${appleSilicon} && exists('mlx_env') && !exists('mlx_env/bin/python3.11')}}`,
    method: "fs.rm",
    params: { path: "mlx_env" }
  }, {
    // Refresh the interpreter link even on Update. An existing 3.11 may
    // still point into the cache. Keep its installed packages.
    when: `{{${appleSilicon}}}`,
    method: "shell.run",
    params: {
      env: get_python_env(".python"),
      message: "uv venv --python 3.11 --relocatable --allow-existing mlx_env"
    }
  }, {
    // Optional Apple MLX TTS (#1442): its own env, because mlx-audio needs
    // its own transformers version (5.21, Python >= 3.11). The models are
    // AA2's own Qwen repos, shared with local mode, fetched here so the first
    // render does not stall on a large download.
    when: `{{${appleSilicon}}}`,
    method: "shell.run",
    params: {
      venv: "mlx_env",
      // One command: Pinokio runs each entry of a list, even after a failure.
      message: [
        "uv pip install -r requirements-mlx.txt",
        "python -c \"import sys; sys.path.insert(0, 'app'); from model_revisions import download_model_snapshot as s; [s('Qwen/Qwen3-TTS-12Hz-1.7B-' + f) for f in ('CustomVoice', 'Base', 'VoiceDesign')]\""
      ].join(" && ")
    }
  }, {
    when: "{{!(platform === 'linux' && gpu === 'amd') && gpu !== 'nvidia' && platform !== 'darwin'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py cpu",
      on: handle_errors(false)
    }
    // If the part of the Preparer stops, the app and its whisper.cpp are complete.
  }, ...get_environment_steps("preparer"), {
    when: "{{exists('app/.whisper-install-ok') && !exists('app/.whisper-install-pending')}}",
    method: "notify",
    params: {
      html: "Whisper build completed. Check the installer log for any earlier errors, then click Start."
    }
  }, {
    when: "{{!exists('app/.whisper-install-ok') || exists('app/.whisper-install-pending')}}",
    method: "notify",
    params: {
      html: "Whisper installation did not complete. Check the installer log and retry Install."
    }
  }]
}
