# Pinokio launcher work

Apply these rules only when editing launcher files at the project root (`install.js`, `start.js`, `update.js`, `reset.js`, `pinokio.js`, or `pinokio.json`).

- Before editing launcher files, check `pinokio.js` to see which scripts are actually wired into the UI. Don't create a redundant one for something an existing script already does.
- No separate "stop" script is ever needed. Pinokio can natively stop anything it started.
- **Check examples first.** Check the working examples in `PINOKIO_HOME/prototype/system/examples`, the API and syntax reference in `PINOKIO_HOME/prototype/PINOKIO.md`, and the CLI reference in `PINOKIO_HOME/prototype/PTERM.md` before writing launcher syntax; imitate the closest match instead of guessing.
- **Standard server `start.js`:**
  ```javascript
  module.exports = {
    daemon: true,  // required so the shell survives after run[] finishes
    run: [{
      method: "shell.run",
      params: {
        venv: "env", path: "app", message: ["python app.py"],
        on: [{ event: "/(http:\\/\\/\\S+)/", done: true }]
      }
    }, {
      // input.event is the regex match from the previous step;
      // [1] is the first capture group. Sets the URL pinokio.js opens.
      method: "local.set", params: { url: "{{input.event[1]}}" }
    }]
  }
  ```
  Always copy this capture-block shape (see `PINOKIO_HOME/prototype/system/examples/mochi/start.js`) and use the most generic regex that matches the server's printed URL.
- **Creating a brand-new launcher project:** Resolve `PINOKIO_HOME` first from `~/.pinokio/config.json` (`home`), else `GET http://127.0.0.1:42000/pinokio/home` (`path`), else `$PINOKIO_HOME`. App launchers live at `PINOKIO_HOME/api/<name>`, plugins at `PINOKIO_HOME/plugin/<name>`. Ask before picking a folder name; never default to the current workspace without confirming the destination.

## Best practices for launcher edits

- **Ports and IP:** Never hardcode a port. Use `{{port}}` (save with `local.set` if reused across steps). Bind servers to `127.0.0.1` or `localhost`, not `0.0.0.0`. If an app picks its own free port (such as Gradio), don't pass `--port`.
- **Flags:** Minimize them. Use `python app.py`, not `python app.py --port 8610`, unless a flag is the only way to get the desired behavior.
- **Python dependencies:** Install via the `venv` attribute using `uv pip install -r requirements.txt`, even if the project's own docs mention pip or poetry. For global binaries prefer `conda`, then `brew` (Mac-only).
- **Commands:** Resolve with `{{which('cmd')}}` or `shell: "{{which('bash')}}"` rather than assuming `PATH`. `pterm which <cmd>` is for debugging only; never hardcode its output into a script.
- `path` in `shell.run` is always relative to the script file's own directory.
- AI and local-model launchers: `install.js` needs `requires: { bundle: "ai" }` even when also using `torch.js` (for `xformers`, `triton`, `sageattention`, and similar packages).
- `.gitignore` anything generated at install or run time (cloned repos, downloads, databases, env files, benchmark output).
- Don't change `pinokio.json`'s `version` field. For an icon, ask before pulling one from the project's GitHub `avatar_url`.
- Stay cross-platform: avoid OS-specific commands; use `platform`, `arch`, `gpu`, `exists()`, `running()`, and `which()` template helpers, or declare platform limits in `pinokio.json` if unavoidable. Avoid Docker; prefer native per-platform install and launch steps.

## Retrofitting an already-working ad-hoc setup

If the user wants a launcher for a setup that already works, preserve it.

1. Record the exact clones, package commands, environment variables, model downloads, ports, working directories, and fixes that worked.
2. Convert those steps into `install.js`, `start.js`, and any other required launcher files. Don't start over or silently change the approach.
3. Replace machine-specific paths, ports, and cache locations with `{{...}}` template expressions so other machines can reproduce the result.
4. Verify the launcher from as clean a state as practical.

## Troubleshooting with logs

For app runtime logs, see [CLAUDE.md](../CLAUDE.md#debugging-llm-calls-concurrency-and-remote-runs).

Check `logs/api/` (launcher script runs), `logs/dev/` (AI coding tool sessions), and `logs/shell/` (direct terminal use) before debugging a launcher issue (`latest` for the current problem, timestamped files for history). Use `pinokio/logs/` if a `pinokio/` subfolder exists, else `logs/` at the project root.
