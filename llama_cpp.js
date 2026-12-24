// Backend selection is shared by the app and the isolated AMD preparer.
const version = "0.3.38"
const get_command = wanted => `uv pip install llama-cpp-python[server]${wanted} --no-binary llama-cpp-python`
const command = get_command(`==${version}`)
const step = (when, env, message = command) => ({
  when,
  method: "shell.run",
  params: {
    path: "{{args.path}}",
    venv: "{{args.venv}}",
    env: {
      UV_CONSTRAINT: "{{args.constraints}}",
      PIP_CONSTRAINT: "{{args.constraints}}",
      ...env
    },
    message
  },
  next: null
})

// ld from Pinokio's conda looks for the libraries behind the system's ROCm in
// conda's own older system folder, and calls their functions missing (#3805).
// The flag lets it link anyway, but it also lets a library through that cannot
// load. So the import tests the result, and a package that fails it is removed:
// the app and the preparer can do without llama_cpp, but not with a broken one.
// An older one that loads stays until the new one has loaded from a folder of
// its own. uv keeps the build, so the second install only copies it.
// A build from a folder of the user's own stays, whatever its version is: pip
// and uv write "dir_info" for it. Without a version, uv adds only what it needs.
const load = `python -c "import llama_cpp"`
const own = `python -c "import importlib.metadata as m, llama_cpp; raise SystemExit('dir_info' not in (m.distribution('llama-cpp-python').read_text('direct_url.json') or ''))" 2>/dev/null`
const amd = step("{{platform === 'linux' && gpu === 'amd'}}", {},
  `export LDFLAGS="$LDFLAGS -Wl,--allow-shlib-undefined" CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=$(rocminfo | awk '/Name: *gfx/{print $2; exit}')"; ` +
  `trial=$(mktemp -d); old=$(python -c "import llama_cpp; print(llama_cpp.__version__)" 2>/dev/null); ` +
  `if ${own}; then ${get_command("")}; else ` +
  `{ [ -z "$old" ] || [ "$old" = ${version} ] || { ${command} --target "$trial" && PYTHONPATH="$trial" ${load}; }; } && ` +
  `${command} && { ${load} || { uv pip uninstall llama-cpp-python; false; }; }; fi; ` +
  `result=$?; rm -rf "$trial"; echo "llama_cpp result: $result"`)
// By default, Pinokio ends the script at the text "error:", before the notice.
amd.params.on = [
  { event: "/error:/i", break: false },
  { event: "/errno /i", break: false },
  { event: "/llama_cpp result: [1-9]/" }
]
amd.next = 1

module.exports = {
  run: [
    amd,
    {
      when: "{{platform === 'linux' && gpu === 'amd' && input.event}}",
      method: "notify",
      params: {
        html: "The AMD version of llama_cpp did not build or did not load in {{args.venv}}. It needs ROCm 6.3 or newer. The installation goes on, and the app works without it. An older version that loads stays. {{args.venv.includes('preparer_env') ? 'The annotation in the Preparer needs it.' : 'The LLM Server and the profile stage of Voice Lab need it.'}} The installer log shows the reason. To try again, click Reinstall."
      }
    },
    step("{{gpu === 'nvidia'}}", { CMAKE_ARGS: "-DGGML_CUDA=ON" }),
    step("{{platform === 'darwin' && gpu !== 'nvidia'}}", { CMAKE_ARGS: "-DGGML_METAL=ON" }),
    step("{{!(platform === 'linux' && gpu === 'amd') && gpu !== 'nvidia' && platform !== 'darwin'}}",
      { CMAKE_ARGS: "-DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_METAL=OFF" })
  ]
}
