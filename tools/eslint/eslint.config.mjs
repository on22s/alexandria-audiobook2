// Frontend lint enforcing CLAUDE.md Rule 18 (curly braces on all
// if/for/while/do/else bodies). Run from the repository root;
// app/eslint_gate.py invokes this config.
import { DecodingMode, HtmlEntityDecoder } from "entities/decode";
import { html, parse } from "parse5";

// Complete WHATWG JavaScript MIME type essence list
// (https://mimesniff.spec.whatwg.org/#javascript-mime-type),
// case-insensitive with optional surrounding whitespace and parameters.
const CLASSIC_JS_MIME_RE =
  /^\s*(?:application\/(?:ecmascript|javascript|x-ecmascript|x-javascript)|text\/(?:ecmascript|javascript(?:1\.[0-5])?|jscript|livescript|x-ecmascript|x-javascript))\s*(?:;[\s\S]*)?$/i;

function classifyScriptType(attrs) {
  if (attrs.some(attr => attr.name === "src")) {
    return null;
  }
  const type = attrs.find(attr => attr.name === "type")?.value;
  if (!type || CLASSIC_JS_MIME_RE.test(type)) {
    return "classic";
  }
  return /^module$/i.test(type) ? "module" : null;
}

// parse5 coalesces CDATA, character references and ordinary text into one
// node. Use its value as the JS source and map each UTF-16 unit back to HTML.
function getSourceOffsets(text, nodes, svg) {
  const starts = [];
  const ends = [];
  let units = 0;
  const decoder = new HtmlEntityDecoder(cp => {
    units += cp > 0xffff ? 2 : 1;
  });
  for (const node of nodes) {
    const { startOffset, endOffset } = node.sourceCodeLocation;
    const first = starts.length;
    let pos = startOffset;
    let inCdata = false;
    while (pos < endOffset) {
      if (svg && !inCdata && text.startsWith("<![CDATA[", pos)) {
        inCdata = true;
        pos += 9;
        continue;
      }
      if (inCdata && text.startsWith("]]>", pos)) {
        inCdata = false;
        pos += 3;
        continue;
      }
      const start = pos;
      units = 0;
      if (svg && !inCdata && text[pos] === "&") {
        decoder.startEntity(DecodingMode.Legacy);
        const length = decoder.write(text, pos + 1);
        pos += length < 0 ? decoder.end() : length;
      }
      if (pos === start) {
        pos += text.startsWith("\r\n", pos) ? 2 : 1;
        units = 1;
      }
      for (let i = 0; i < units; i++) {
        starts.push(start);
        ends.push(pos);
      }
    }
    if (starts.length - first !== node.value.length) {
      throw new Error("Cannot map inline script to its HTML source");
    }
  }
  return { starts, ends };
}

function getScriptBlock(text, script, kind, index) {
  const nodes = script.childNodes.filter(child => child.nodeName === "#text");
  const source = nodes.map(node => node.value).join("");
  const svg = script.namespaceURI === html.NS.SVG;
  const offsets = getSourceOffsets(text, nodes, svg);
  // ESLint strips a leading BOM and counts JS line separators, including
  // newlines introduced by character references, as virtual line breaks.
  const lineStarts = [source.startsWith("\uFEFF") ? 1 : 0];
  for (const match of source.matchAll(/\r\n|[\n\r\u2028\u2029]/g)) {
    lineStarts.push(match.index + match[0].length);
  }
  const ext = kind === "module" ? "mjs" : "js";
  return {
    text: source,
    filename: `${index}_${kind}.${ext}`,
    getLocation(line, column = 1, end = false) {
      const index = lineStarts[line - 1] + column - 1;
      // At a gap in the source, an exclusive end belongs to the previous unit.
      const offset = (end || index === source.length) && index > 0
        ? offsets.ends[index - 1]
        : offsets.starts[index];
      return lineColAt(text, offset);
    },
  };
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
      const document = parse(text, { scriptingEnabled: true, sourceCodeLocationInfo: true });
      const stack = [document];
      while (stack.length) {
        const node = stack.pop();
        if (node.tagName === "script" &&
            (node.namespaceURI === html.NS.HTML || node.namespaceURI === html.NS.SVG)) {
          const kind = classifyScriptType(node.attrs);
          if (kind && node.childNodes.length) {
            blocks.push(getScriptBlock(text, node, kind, blocks.length));
          }
        }
        for (let i = (node.childNodes?.length ?? 0) - 1; i >= 0; i--) {
          stack.push(node.childNodes[i]);
        }
      }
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
          if (block && msg.line >= 1) {
            Object.assign(remapped, block.getLocation(msg.line, msg.column));
          }
          if (block && msg.endLine >= 1) {
            const end = block.getLocation(msg.endLine, msg.endColumn, true);
            remapped.endLine = end.line;
            remapped.endColumn = end.column;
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
