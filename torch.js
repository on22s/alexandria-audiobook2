// Installs the PyTorch that python_environment.js chose for this computer.
module.exports = {
  run: [{
    method: "shell.run",
    params: {
      venv: "{{args.venv}}",
      path: "{{args.path}}",
      message: "{{args.torch}}"
    }
  }]
}
