module.exports = {
  daemon: true,
  run: [
    {
      method: "local.set",
      params: { port: "{{port}}" }
    },
    {
      // Clear any stale URL before launch without setting local.url to ""
      // (setting url triggers Pinokio's PINOKIO_SHARE_VAR share hook).
      method: "local.rm",
      params: ["url"]
    },
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        env: {
          ALEXANDRIA_PORT: "{{local.port}}",
          PYTHONUNBUFFERED: "1"
        },
        message: "python app.py",
        on: [{
          // Capture the serving announcement after Uvicorn has bound the app.
          // Leading SGR codes are skipped; trailing whitespace or ESC proves
          // the port is complete and keeps ANSI codes out of local.url.
          event: "/Uvicorn running on (?:\\x1b\\[[0-9;:]*m)*(http:\\/\\/(?:\\[[0-9A-Fa-f:.]+\\]|[0-9A-Za-z.-]+):[0-9]+)(?:\\s|\\x1b)/",
          done: true
        }, {
          // Stop visibly instead of leaving "Starting" waiting for a URL
          // after a Python/import/syntax/bind/startup failure.
          event: "/(ModuleNotFoundError|ImportError|SyntaxError\\b|IndentationError\\b|TabError\\b|WinError (?:10013|10048|10049)\\b|Errno \\d+\\b|Address already in use|error while attempting to bind|Application startup failed|Fatal Python error|['\\x22]?python(?:\\.exe|\\d[\\d.]*)?['\\x22]?:\\s*(?:(?:command )?not found|no such file or directory|permission denied)|(?:command not found|no such file or directory|permission denied):\\s*(?:[^\\s:]*[\\\\/])?python(?:\\.exe|\\d[\\d.]*)?(?![0-9._-])|['\\x22]?python(?:\\.exe|\\d[\\d.]*)?['\\x22]?\\s+is not recognized as (?:an internal or external command|the name of a cmdlet)|Traceback \\(most recent call last\\):)/i",
          break: true
        }]
      }
    },
    {
      // Set the local variable 'url' for pinokio.js to display "Open Web UI"
      // only when shell.run captured a ready URL.
      method: "local.set",
      params: {
        url: "{{input.event[1]}}"
      },
      when: "{{!!(input && input.event && input.event[1])}}"
    },
    {
      // A crash, OOM kill, or early exit prints no line that `on` matches.
      // Stop with an error instead of staying in daemon mode without a URL.
      method: "script.return",
      params: {
        error: "Alexandria stopped before it was ready; see the output above."
      },
      when: "{{!local.url}}"
    }
  ]
}
