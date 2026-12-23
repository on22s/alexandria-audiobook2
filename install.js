const path = require("path")
const whisperAssets = require("./whisper_assets.json")

// Pin torch/torchaudio/torchvision/triton to exactly what torch.js just
// installed for this machine's GPU. Without this, a transitive
// dependency below (or any later manual pip/uv install) can silently
// replace the GPU-specific build with a generic PyPI one - the install
// succeeds, there's no error, GPU acceleration just quietly stops
// working and everything runs on CPU instead.
// Without a torch, m.version raises, and the commands after it do not run.
const pinTorch = "python -c \"import importlib.metadata as m, pathlib; m.version('torch'); wanted={'torch','torchvision','torchaudio','pytorch-triton','pytorch-triton-rocm','triton-rocm'}; rows=[f'{d.metadata[\\\"Name\\\"]}=={d.version}' for d in m.distributions() if d.metadata[\\\"Name\\\"].lower() in wanted]; pathlib.Path('torch-constraints.txt').write_text('\\n'.join(rows)+'\\n')\""

// An error ends the install only if errorsStop is true. Otherwise "confirm" or
// "activate" decides whether the environment is good enough.
const handle_errors = errorsStop => [
  { event: "/error:/i", break: errorsStop },
  { event: "/errno /i", break: errorsStop }
]

const install_packages = (venv, errorsStop) => ({
  method: "shell.run",
  params: {
    venv,
    path: "app",
    env: {
      UV_CONSTRAINT: "torch-constraints.txt",
      PIP_CONSTRAINT: "torch-constraints.txt"
    },
    // One command: Pinokio runs each entry of a list, even after a failure.
    message: [
      pinTorch,
      "uv pip uninstall google-genai",
      "uv pip install -r requirements.txt",
      "uv pip install qwen-tts==0.1.1",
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

// python_environment.js answers with the next part of the plan. If "again" is
// set, the installation goes back and makes another environment.
const follow_plan = [{
  method: "local.set",
  params: Object.fromEntries(["venv", "python", "torch", "older", "fallback", "again"].map(name => [name, `{{input.${name}}}`]))
}, {
  when: "{{local.again}}",
  method: "jump",
  params: { id: "make-environment" }
}]
const plan = { venv: "{{local.venv}}", python: "{{local.python}}", fallback: "{{local.fallback}}" }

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
  }, {
    // An environment with an older Python keeps working until its replacement
    // is complete. The steps up to "activate" write to the folder chosen here.
    uri: "python_environment.js",
    method: "select"
  }, ...follow_plan, {
    // The app's code is already the new version. Its current environment gets
    // the packages for that code first, because the move can stop at any time.
    when: "{{local.venv !== 'env' && exists('app/env')}}",
    ...install_packages("env", false)
  }, {
    // Keep the Python beside the app. uv's own folder is part of Pinokio's
    // cache, and the reset button for that cache would delete it.
    id: "make-environment",
    when: "{{!exists('app/' + local.venv)}}",
    method: "shell.run",
    params: {
      path: "app",
      // Without "only-managed", uv takes a Python of the system instead.
      env: { UV_PYTHON_INSTALL_DIR: "../.python", UV_PYTHON_PREFERENCE: "only-managed" },
      message: "uv venv --python {{local.python}} --relocatable {{local.venv}}",
      on: handle_errors("{{!local.fallback}}")
    }
  }, {
    uri: "python_environment.js",
    method: "confirm",
    params: plan
  }, ...follow_plan, {
    // Install the platform-correct torch FIRST so transitive deps below
    // (peft, qwen-tts) see it already satisfied and don't pull a CUDA build.
    method: "script.start",
    params: {
      uri: "torch.js",
      params: {
        path: "app",
        venv: "{{local.venv}}",
        torch: "{{local.torch}}"
      }
    }
  }, install_packages("{{local.venv}}", "{{!local.fallback}}"), {
    method: "script.start",
    params: {
      uri: "llama_cpp.js",
      params: { path: "app", venv: "{{local.venv}}", constraints: "torch-constraints.txt" }
    }
  }, {
    uri: "python_environment.js",
    method: "activate",
    params: plan
  }, ...follow_plan, {
    // The preparer has a separate ML environment so adding pyannote cannot
    // replace Voice Lab's known-working torch/ROCm stack. It keeps Python 3.10,
    // because its numpy has no build for 3.14.
    when: "{{platform === 'linux' && gpu === 'amd'}}",
    method: "script.start",
    params: {
      uri: "torch.js",
      params: {
        path: ".",
        venv: "preparer_env",
        torch: "{{local.older}}"
      }
    }
  }, {
    when: "{{platform === 'linux' && gpu === 'amd'}}",
    method: "shell.run",
    params: {
      venv: "preparer_env",
      message: "python -c \"import importlib.metadata as m, pathlib; wanted={'torch','torchvision','torchaudio','pytorch-triton','pytorch-triton-rocm','triton-rocm'}; rows=[f'{d.metadata[\\\"Name\\\"]}=={d.version}' for d in m.distributions() if d.metadata[\\\"Name\\\"].lower() in wanted]; pathlib.Path('preparer_env/torch-constraints.txt').write_text('\\n'.join(rows)+'\\n')\""
    }
  }, {
    when: "{{platform === 'linux' && gpu === 'amd'}}",
    method: "shell.run",
    params: {
      venv: "preparer_env",
      env: {
        UV_CONSTRAINT: "preparer_env/torch-constraints.txt",
        PIP_CONSTRAINT: "preparer_env/torch-constraints.txt"
      },
      message: [
        "uv pip install -r requirements-preparer.txt",
        "uv pip install -r requirements-diarization.txt"
      ]
    }
  }, {
    when: "{{platform === 'linux' && gpu === 'amd'}}",
    method: "shell.run",
    params: {
      venv: "preparer_env",
      message: "python tools/prepare_librosa_cache.py"
    }
  }, {
    when: "{{platform === 'linux' && gpu === 'amd'}}",
    method: "script.start",
    params: {
      uri: "llama_cpp.js",
      params: { path: ".", venv: "preparer_env", constraints: "preparer_env/torch-constraints.txt" }
    }
  }, {
    when: "{{!exists('whisper.cpp')}}",
    method: "shell.run",
    params: {
      message: [
        "git init whisper.cpp",
        `git -C whisper.cpp remote add origin ${whisperAssets.source_repo}`,
        `git -C whisper.cpp fetch --depth 1 origin ${whisperAssets.source_commit}`,
        "git -C whisper.cpp checkout --detach FETCH_HEAD"
      ]
    }
  }, {
    when: "{{!exists('models/whisper.cpp/ggml-small.en.bin')}}",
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
      on: [{ event: "/error:/i", break: false }, { event: "/errno /i", break: false }]
    }
  }, {
    when: "{{platform !== 'darwin' && gpu === 'nvidia'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py cuda"
    }
  }, {
    when: "{{platform === 'darwin'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py metal"
    }
  }, {
    // An mlx_env built from Pinokio's default Python 3.10 can never install
    // transformers 5.x; rebuild it rather than retrying inside it.
    when: "{{platform === 'darwin' && arch === 'arm64' && exists('mlx_env') && !exists('mlx_env/bin/python3.11')}}",
    method: "fs.rm",
    params: { path: "mlx_env" }
  }, {
    // Optional Apple MLX TTS (#1442): its own env, because mlx-audio needs
    // transformers 5.x (Python >= 3.11) and app/env pins 4.x. The models are
    // AA2's own Qwen repos, shared with local mode, fetched here so the first
    // render does not stall on a large download.
    when: "{{platform === 'darwin' && arch === 'arm64'}}",
    method: "shell.run",
    params: {
      venv: "mlx_env",
      venv_python: "3.11",
      message: [
        "uv pip install -r requirements-mlx.txt",
        "python -c \"from huggingface_hub import snapshot_download as s; [s('Qwen/Qwen3-TTS-12Hz-1.7B-' + f) for f in ('CustomVoice', 'Base', 'VoiceDesign')]\""
      ]
    }
  }, {
    when: "{{!(platform === 'linux' && gpu === 'amd') && gpu !== 'nvidia' && platform !== 'darwin'}}",
    method: "shell.run",
    params: {
      venv: "app/env",
      message: "python tools/build_whisper.py cpu"
    }
  }, {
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
