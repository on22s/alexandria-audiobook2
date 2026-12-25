const path = require("path")

const childInstallers = ["install.js", "torch.js", "llama_cpp.js"].map(name => path.join(__dirname, name))
const encodedChildren = JSON.stringify(childInstallers).replace(/\{/g, "\\u007b").replace(/\}/g, "\\u007d")

module.exports = {
  // Stop ends the shells of this script only. Without this, install.js keeps
  // running until the next Update stops it, waking the stopped run so Pinokio
  // cancels the new Update. Filter to running children because Pinokio 8.4.1
  // also runs on.stop on normal completion (internal_completion: true).
  on: {
    stop: {
      method: "script.stop",
      params: {
        uri: `{{${encodedChildren}.filter(uri => kernel.running(uri))}}`
      }
    }
  },
  run: [{
    uri: "launcher_lifecycle.js",
    method: "stop_writers"
  }, {
    method: "shell.run",
    params: {
      message: "git pull"
    }
  }, {
    method: "script.start",
    params: {
      uri: "install.js"
    }
  }]
}
