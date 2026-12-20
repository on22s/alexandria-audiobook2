// Frontend lint enforcing CLAUDE.md Rule 18 (curly braces on all
// if/for/while/do/else bodies). Run from the repository root;
// app/eslint_gate.py invokes this config.
import { Parser } from "htmlparser2";

// Complete WHATWG JavaScript MIME type essence list
// (https://mimesniff.spec.whatwg.org/#javascript-mime-type),
// case-insensitive with optional surrounding whitespace and parameters.
const CLASSIC_JS_MIME_RE =
  /^\s*(?:application\/(?:ecmascript|javascript|x-ecmascript|x-javascript)|text\/(?:ecmascript|javascript(?:1\.[0-5])?|jscript|livescript|x-ecmascript|x-javascript))\s*(?:;[\s\S]*)?$/i;
const MODULE_TYPE_RE = /^\s*module\s*$/i;

function classifyScriptType(attrs) {
  if (!Object.hasOwn(attrs, "type") || attrs.type === "") {
    return "classic";
  }
  if (MODULE_TYPE_RE.test(attrs.type)) {
    return "module";
  }
  if (CLASSIC_JS_MIME_RE.test(attrs.type)) {
    return "classic";
  }
  return null;
}

function lineColAt(text, offset) {
  let line = 1;
  let lastBreakEnd = 0;
  const re = /\r\n|\n|\r/g;
  let match;
  while ((match = re.exec(text)) !== null && match.index < offset) {
    line += 1;
    lastBreakEnd = match.index + match[0].length;
  }
  return { line, column: offset - lastBreakEnd + 1 };
}

function createHtmlScriptProcessor() {
  const blocksByFile = new Map();
  return {
    meta: { name: "aa2-html-scripts", version: "1.0.0" },
    preprocess(text, filename) {
      const blocks = [];
      let inScript = false;
      let scriptStart = -1;
      let scriptKind = null;
      const parser = new Parser({
        onopentag(name, attrs) {
          if (name !== "script" || attrs.src) {
            return;
          }
          const kind = classifyScriptType(attrs);
          if (!kind) {
            return;
          }
          scriptStart = parser.endIndex + 1;
          scriptKind = kind;
          inScript = true;
        },
        onclosetag(name) {
          if (name !== "script" || !inScript) {
            return;
          }
          inScript = false;
          const end = parser.startIndex;
          if (end > scriptStart) {
            const loc = lineColAt(text, scriptStart);
            const ext = scriptKind === "module" ? "mjs" : "js";
            blocks.push({
              text: text.slice(scriptStart, end),
              filename: `${blocks.length}_${scriptKind}.${ext}`,
              startLine: loc.line,
              startColumn: loc.column,
            });
          }
        },
      });
      parser.parseComplete(text);
      blocksByFile.set(filename, blocks);
      return blocks.map(({ text: blockText, filename: blockName }) => ({
        text: blockText,
        filename: blockName,
      }));
    },
    postprocess(messageLists, filename) {
      const blocks = blocksByFile.get(filename) || [];
      blocksByFile.delete(filename);
      const out = [];
      for (let i = 0; i < messageLists.length; i += 1) {
        const block = blocks[i];
        for (const msg of messageLists[i]) {
          const remapped = { ...msg };
          if (block && typeof msg.line === "number" && msg.line >= 1) {
            remapped.line = block.startLine + msg.line - 1;
            if (typeof msg.column === "number" && msg.column >= 1) {
              remapped.column = msg.line === 1
                ? block.startColumn + msg.column - 1
                : msg.column;
            }
          }
          if (block && typeof msg.endLine === "number" && msg.endLine >= 1) {
            remapped.endLine = block.startLine + msg.endLine - 1;
            if (typeof msg.endColumn === "number" && msg.endColumn >= 1) {
              remapped.endColumn = msg.endLine === 1
                ? block.startColumn + msg.endColumn - 1
                : msg.endColumn;
            }
          }
          out.push(remapped);
        }
      }
      out.sort((a, b) => (a.line || 0) - (b.line || 0) || (a.column || 0) - (b.column || 0));
      return out;
    },
  };
}

const htmlScripts = createHtmlScriptProcessor();

export default [
  {
    files: ["app/static/js/**/*.js", "app/static/index.html/*.js"],
    linterOptions: { reportUnusedDisableDirectives: "off", noInlineConfig: true },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "script",
    },
    rules: {
      curly: ["error", "all"],
    },
  },
  {
    files: ["app/static/index.html"],
    processor: htmlScripts,
  },
  {
    files: ["app/static/index.html/*.mjs"],
    linterOptions: { reportUnusedDisableDirectives: "off", noInlineConfig: true },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
    },
    rules: {
      curly: ["error", "all"],
    },
  },
];
