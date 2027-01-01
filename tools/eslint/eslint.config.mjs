// Frontend lint enforcing CLAUDE.md Rule 18 (curly braces on all
// if/for/while/do/else bodies) plus the correctness rules below. Run from the
// repository root; app/eslint_gate.py invokes this config.
import * as acorn from "acorn";
import { DecodingMode, HtmlEntityDecoder } from "entities/decode";
import fs from "node:fs";
import path from "node:path";
import { html, InsertionMode, Parser, Token } from "parse5";

// Complete WHATWG JavaScript MIME type essence list
// (https://mimesniff.spec.whatwg.org/#javascript-mime-type),
// case-insensitive with optional ASCII whitespace and parameters.
const CLASSIC_JS_MIME_RE =
  /^[\t\n\f\r ]*(?:application\/(?:ecmascript|javascript|x-ecmascript|x-javascript)|text\/(?:ecmascript|javascript(?:1\.[0-5])?|jscript|livescript|x-ecmascript|x-javascript))[\t\n\f\r ]*(?:;[\s\S]*)?$/i;

// Legacy HTML <script language="..."> fallback when type is absent:
// "text/" + language must be an exact JS MIME type essence match.
const CLASSIC_JS_LANG_RE =
  /^(?:ecmascript|javascript(?:1\.[0-5])?|jscript|livescript|x-ecmascript|x-javascript)$/i;

const DECLARATIVE_SHADOW_HOSTS = new Set([
  "article", "aside", "blockquote", "body", "div", "footer",
  "h1", "h2", "h3", "h4", "h5", "h6", "header", "main", "nav",
  "p", "section", "span",
]);

const FORBIDDEN_CUSTOM_ELEMENTS = new Set([
  "annotation-xml", "color-profile", "font-face", "font-face-src",
  "font-face-uri", "font-face-format", "font-face-name", "missing-glyph",
]);

function isDeclarativeShadowHost(node) {
  if (node?.namespaceURI !== html.NS.HTML) {
    return false;
  }
  if (DECLARATIVE_SHADOW_HOSTS.has(node.tagName)) {
    return true;
  }
  return node.tagName.includes("-") && !FORBIDDEN_CUSTOM_ELEMENTS.has(node.tagName);
}

function isDeclarativeShadowTemplate(node) {
  if (node.tagName !== "template" || node.namespaceURI !== html.NS.HTML || !node.content) {
    return false;
  }
  const mode = node.attrs?.find(attr => attr.name === "shadowrootmode" && !attr.namespace)?.value;
  if (!mode || !/^(?:open|closed)$/i.test(mode)) {
    return false;
  }
  return isDeclarativeShadowHost(node.parentNode);
}

function classifyScriptType(attrs, namespaceURI) {
  const isSvg = namespaceURI === html.NS.SVG;
  const isExternal = isSvg
    ? attrs.some(attr => attr.name === "href" && (!attr.namespace || attr.namespace === html.NS.XLINK))
    : attrs.some(attr => attr.name === "src" && !attr.namespace);
  if (isExternal) {
    return null;
  }
  const typeAttr = attrs.find(attr => attr.name === "type" && !attr.namespace);
  if (typeAttr !== undefined) {
    const type = typeAttr.value;
    if (!type || CLASSIC_JS_MIME_RE.test(type)) {
      return "classic";
    }
    return /^module$/i.test(type) ? "module" : null;
  }
  if (!isSvg) {
    const language = attrs.find(attr => attr.name === "language" && !attr.namespace)?.value;
    if (language && !CLASSIC_JS_LANG_RE.test(language)) {
      return null;
    }
  }
  return "classic";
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

const TAG = html.TAG_ID;

const SELECT_BODY_MODES = new Set([
  InsertionMode.IN_BODY,
  InsertionMode.IN_CAPTION,
  InsertionMode.IN_CELL,
  InsertionMode.IN_TABLE,
  InsertionMode.IN_TABLE_BODY,
  InsertionMode.IN_ROW,
  InsertionMode.AFTER_BODY,
  InsertionMode.AFTER_AFTER_BODY,
]);

const TABLE_HIDDEN_INPUT_MODES = new Set([
  InsertionMode.IN_TABLE,
  InsertionMode.IN_TABLE_BODY,
  InsertionMode.IN_ROW,
]);

const SELECT_ANCESTOR_MODES = new Map([
  [TAG.TR, InsertionMode.IN_ROW],
  [TAG.TBODY, InsertionMode.IN_TABLE_BODY],
  [TAG.THEAD, InsertionMode.IN_TABLE_BODY],
  [TAG.TFOOT, InsertionMode.IN_TABLE_BODY],
  [TAG.CAPTION, InsertionMode.IN_CAPTION],
  [TAG.TABLE, InsertionMode.IN_TABLE],
  [TAG.TD, InsertionMode.IN_CELL],
  [TAG.TH, InsertionMode.IN_CELL],
  [TAG.BODY, InsertionMode.IN_BODY],
]);

// parse5 8 still uses the legacy select modes that discard customizable select
// children. Keep the enclosing insertion mode (matching WHATWG HTML
// customizable <select>) while preserving in-scope implicit closes on <input>
// and nested <select>, plus </select> closing past special elements.
class FrontendParser extends Parser {
  _startTagOutsideForeignContent(token) {
    if (SELECT_BODY_MODES.has(this.insertionMode) &&
        this.openElements.hasInScope(TAG.SELECT)) {
      if (token.tagID === TAG.SELECT) {
        this.openElements.popUntilTagNamePopped(TAG.SELECT);
        return;
      }
      if (token.tagID === TAG.INPUT &&
          !(TABLE_HIDDEN_INPUT_MODES.has(this.insertionMode) &&
            Token.getTokenAttr(token, html.ATTRS.TYPE)?.toLowerCase() === "hidden")) {
        this.openElements.popUntilTagNamePopped(TAG.SELECT);
      }
    }
    super._startTagOutsideForeignContent(token);
    if (this.insertionMode === InsertionMode.IN_SELECT ||
        this.insertionMode === InsertionMode.IN_SELECT_IN_TABLE) {
      this._resetInsertionMode();
    }
  }

  _endTagOutsideForeignContent(token) {
    if (token.tagID === TAG.SELECT && SELECT_BODY_MODES.has(this.insertionMode)) {
      if (this.openElements.hasInScope(TAG.SELECT)) {
        this.openElements.popUntilTagNamePopped(TAG.SELECT);
      }
      return;
    }
    super._endTagOutsideForeignContent(token);
  }

  _resetInsertionModeForSelect(selectIdx) {
    const { openElements, treeAdapter } = this;
    for (let i = openElements.slotBelow(selectIdx); i >= 0; i = openElements.slotBelow(i)) {
      const node = openElements.items[i];
      if (treeAdapter.getNamespaceURI(node) !== html.NS.HTML) {
        continue;
      }
      const tagID = openElements.tagIDs[i];
      if (tagID === TAG.TEMPLATE) {
        this.insertionMode = this.tmplInsertionModeStack[this.tmplInsertionModeStack.length - 1];
        return;
      }
      const mode = SELECT_ANCESTOR_MODES.get(tagID);
      if (mode !== undefined) {
        this.insertionMode = mode;
        return;
      }
    }
    this.insertionMode = InsertionMode.IN_BODY;
  }
}

function createHtmlScriptProcessor() {
  const blocksByFile = new Map();
  return {
    meta: { name: "aa2-html-scripts", version: "1.0.0" },
    preprocess(text, filename) {
      const blocks = [];
      const document = FrontendParser.parse(text, { scriptingEnabled: true, sourceCodeLocationInfo: true });
      const shadowHosts = new Set();
      const stack = [document];
      while (stack.length) {
        const node = stack.pop();
        if (node.tagName === "script" &&
            (node.namespaceURI === html.NS.HTML || node.namespaceURI === html.NS.SVG)) {
          const kind = classifyScriptType(node.attrs, node.namespaceURI);
          if (kind && node.childNodes.length) {
            blocks.push(getScriptBlock(text, node, kind, blocks.length));
          }
        }
        if (isDeclarativeShadowTemplate(node) && !shadowHosts.has(node.parentNode)) {
          shadowHosts.add(node.parentNode);
          stack.push(node.content);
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

const BROWSER_GLOBALS = [
  "AbortController", "Audio", "Blob", "CSS", "CSSTransition", "CustomEvent",
  "DOMParser", "DOMPurify", "Element", "Event", "FileReader", "FormData",
  "HTMLElement", "HTMLInputElement", "Image", "IntersectionObserver",
  "KeyboardEvent", "MutationObserver", "Node", "Notification", "Option",
  "ResizeObserver", "TextDecoder", "TextEncoder", "URL", "URLSearchParams",
  "bootstrap", "cancelAnimationFrame", "clearInterval", "clearTimeout",
  "confirm", "console", "crypto", "document", "fetch", "getComputedStyle",
  "globalThis", "localStorage", "location", "marked", "navigator",
  "performance", "requestAnimationFrame", "self", "setInterval", "setTimeout",
  "structuredClone", "window",
];

function normalizePosixRel(rootDir, filePath) {
  return path.relative(rootDir, filePath).split(path.sep).join("/");
}

function collectPatternIds(pattern, out = []) {
  if (!pattern) {
    return out;
  }
  if (pattern.type === "Identifier") {
    out.push(pattern);
    return out;
  }
  if (pattern.type === "ObjectPattern") {
    for (const prop of pattern.properties) {
      collectPatternIds(prop.type === "RestElement" ? prop.argument : prop.value, out);
    }
    return out;
  }
  if (pattern.type === "ArrayPattern") {
    for (const item of pattern.elements) {
      collectPatternIds(item, out);
    }
    return out;
  }
  if (pattern.type === "AssignmentPattern") {
    return collectPatternIds(pattern.left, out);
  }
  if (pattern.type === "RestElement") {
    return collectPatternIds(pattern.argument, out);
  }
  return out;
}

function collectDirectLexicalNames(statements, blocked, includeBlockFunctions = true) {
  let next = null;
  for (const stmt of statements) {
    if (!stmt) {
      continue;
    }
    if (stmt.type === "VariableDeclaration" && stmt.kind !== "var") {
      next ??= new Set(blocked);
      for (const declarator of stmt.declarations) {
        for (const id of collectPatternIds(declarator.id)) {
          next.add(id.name);
        }
      }
    } else if (stmt.type === "ClassDeclaration" && stmt.id) {
      next ??= new Set(blocked);
      next.add(stmt.id.name);
    } else if (includeBlockFunctions && stmt.type === "FunctionDeclaration"
        && (stmt.async || stmt.generator) && stmt.id) {
      next ??= new Set(blocked);
      next.add(stmt.id.name);
    }
  }
  return next ?? blocked;
}

// Every place where a statement can hold another statement.
const STATEMENT_KEYS = [
  "init", "left", "body", "consequent", "alternate", "cases", "block", "handler", "finalizer",
];

// A "var" in a block, loop, or try, and a sloppy-mode non-async non-generator
// "function" in a block (Annex B.3.3.2), still declare a global of their script
// (#4368, #4700). Lexical declarations, strict-mode block functions, async or
// generator block functions, and declarations inside functions or classes stay local.
function collectTopLevelDeclarations(program) {
  const declarations = [];
  const isStrict = program.body.some(stmt => stmt.directive === "use strict");
  const visit = (node, nested, blocked) => {
    if (!node) {
      return;
    }
    if (node.type === "VariableDeclaration") {
      if (nested && node.kind !== "var") {
        return;
      }
      for (const declarator of node.declarations) {
        for (const id of collectPatternIds(declarator.id)) {
          declarations.push({ id, name: id.name, kind: node.kind });
        }
      }
    } else if (node.type === "FunctionDeclaration") {
      if (node.id && (!nested || (!isStrict && !node.async && !node.generator && !blocked.has(node.id.name)))) {
        declarations.push({ id: node.id, name: node.id.name, kind: "function" });
      }
    } else if (node.type === "ClassDeclaration") {
      if (!nested && node.id) {
        declarations.push({ id: node.id, name: node.id.name, kind: "class" });
      }
    } else if (/Function|Class/.test(node.type)) {
      return;
    } else {
      let nextBlocked = blocked;
      if (node.type === "BlockStatement") {
        nextBlocked = collectDirectLexicalNames(node.body, blocked);
      } else if (node.type === "SwitchStatement") {
        nextBlocked = collectDirectLexicalNames(
          node.cases.flatMap(item => item.consequent), blocked);
      } else if ((node.type === "ForStatement" && node.init?.type === "VariableDeclaration" && node.init.kind !== "var")
          || ((node.type === "ForInStatement" || node.type === "ForOfStatement")
              && node.left?.type === "VariableDeclaration" && node.left.kind !== "var")) {
        const decl = node.type === "ForStatement" ? node.init : node.left;
        nextBlocked = collectDirectLexicalNames([decl], blocked);
      } else if (node.type === "CatchClause" && node.param && node.param.type !== "Identifier") {
        nextBlocked = new Set(blocked);
        for (const id of collectPatternIds(node.param)) {
          nextBlocked.add(id.name);
        }
      }
      for (const key of STATEMENT_KEYS) {
        for (const child of [node[key] ?? []].flat()) {
          visit(child, true, nextBlocked);
        }
      }
    }
  };
  const topBlocked = collectDirectLexicalNames(program.body, new Set(), false);
  for (const node of program.body) {
    visit(node, false, topBlocked);
  }
  return declarations;
}

function isWindowPropertyTarget(node) {
  return node
    && node.type === "MemberExpression"
    && !node.computed
    && node.object
    && node.object.type === "Identifier"
    && node.object.name === "window"
    && node.property
    && node.property.type === "Identifier";
}

function collectWindowWrites(node, out) {
  if (!node || typeof node !== "object") {
    return;
  }
  if (Array.isArray(node)) {
    for (const item of node) {
      collectWindowWrites(item, out);
    }
    return;
  }
  if ((node.type === "AssignmentExpression" && isWindowPropertyTarget(node.left))
      || (node.type === "UpdateExpression" && isWindowPropertyTarget(node.argument))) {
    const target = node.type === "AssignmentExpression" ? node.left : node.argument;
    out.add(target.property.name);
  }
  for (const [key, value] of Object.entries(node)) {
    if (key === "type" || key === "start" || key === "end" || key === "loc" || key === "range") {
      continue;
    }
    if (value && typeof value === "object") {
      collectWindowWrites(value, out);
    }
  }
}

function isClassicExternalType(attrs, namespaceURI) {
  const typeAttr = attrs.find(attr => attr.name === "type" && !attr.namespace);
  if (typeAttr !== undefined) {
    return !typeAttr.value || CLASSIC_JS_MIME_RE.test(typeAttr.value);
  }
  if (namespaceURI !== html.NS.SVG) {
    const language = attrs.find(attr => attr.name === "language" && !attr.namespace)?.value;
    if (language && !CLASSIC_JS_LANG_RE.test(language)) {
      return false;
    }
  }
  return true;
}

function collectClassicScriptsFromIndex(rootDir) {
  const indexPath = path.join(rootDir, "app", "static", "index.html");
  if (!fs.existsSync(indexPath)) {
    return [];
  }
  let htmlText;
  try {
    htmlText = fs.readFileSync(indexPath, "utf8");
  } catch {
    return [];
  }
  const jsRoot = path.resolve(rootDir, "app", "static", "js");
  const scripts = [];
  const seenExternal = new Set();
  const document = FrontendParser.parse(htmlText, { scriptingEnabled: true });
  const shadowHosts = new Set();
  const stack = [document];
  let inlineBlockCount = 0;

  while (stack.length) {
    const node = stack.pop();
    if (node.tagName === "script"
        && (node.namespaceURI === html.NS.HTML || node.namespaceURI === html.NS.SVG)) {
      const isSvg = node.namespaceURI === html.NS.SVG;
      const srcAttr = isSvg
        ? null
        : node.attrs?.find(attr => attr.name === "src" && !attr.namespace);
      if (srcAttr && srcAttr.value) {
        if (isClassicExternalType(node.attrs, node.namespaceURI)) {
          const cleanUrl = srcAttr.value.trim().split(/[?#]/, 1)[0];
          const normalized = path.posix.normalize(cleanUrl);
          if (normalized.startsWith("/static/js/") && normalized.endsWith(".js")) {
            const relFromJs = normalized.slice("/static/js/".length);
            const absPath = path.resolve(jsRoot, relFromJs);
            const relCheck = path.relative(jsRoot, absPath);
            if (relCheck && !relCheck.startsWith("..") && !path.isAbsolute(relCheck)
                && !seenExternal.has(absPath) && fs.existsSync(absPath)) {
              seenExternal.add(absPath);
              try {
                scripts.push({
                  relPath: normalizePosixRel(rootDir, absPath),
                  source: fs.readFileSync(absPath, "utf8"),
                  isInline: false,
                });
              } catch {
                // Skip unreadable files here; ESLint reports them directly.
              }
            }
          }
        }
      } else {
        const kind = classifyScriptType(node.attrs, node.namespaceURI);
        if (kind && node.childNodes.length) {
          const blockIndex = inlineBlockCount++;
          if (kind === "classic") {
            const source = node.childNodes
              .filter(child => child.nodeName === "#text")
              .map(child => child.value)
              .join("");
            scripts.push({
              relPath: `app/static/index.html/${blockIndex}_${blockIndex}_classic.js`,
              source,
              isInline: true,
            });
          }
        }
      }
    }
    if (isDeclarativeShadowTemplate(node) && !shadowHosts.has(node.parentNode)) {
      shadowHosts.add(node.parentNode);
      stack.push(node.content);
    }
    for (let i = (node.childNodes?.length ?? 0) - 1; i >= 0; i--) {
      stack.push(node.childNodes[i]);
    }
  }
  return scripts;
}

function buildClassicScriptIndex(rootDir) {
  const scripts = collectClassicScriptsFromIndex(rootDir);
  const declsByName = new Map();
  const declsByFile = new Map();
  const windowProps = new Set();

  for (const script of scripts) {
    let ast;
    try {
      ast = acorn.parse(script.source, { ecmaVersion: "latest", sourceType: "script" });
    } catch {
      // ESLint reports fatal syntax errors itself with exact source locations.
      continue;
    }
    const fileDecls = new Set();
    for (const { name, kind } of collectTopLevelDeclarations(ast)) {
      fileDecls.add(name);
      if (!declsByName.has(name)) {
        declsByName.set(name, []);
      }
      declsByName.get(name).push({ relPath: script.relPath, kind });
    }
    declsByFile.set(script.relPath, fileDecls);
    collectWindowWrites(ast, windowProps);
  }

  return { scripts, declsByName, declsByFile, windowProps };
}

function createNoDuplicateGlobalDeclRule(rootDir, classicIndex) {
  return {
    meta: {
      type: "problem",
      docs: {
        description: "Disallow duplicate top-level declarations across classic browser scripts.",
      },
      schema: [],
    },
    create(context) {
      if (context.languageOptions?.sourceType !== "script") {
        return {};
      }
      const relPath = normalizePosixRel(rootDir, context.filename);
      return {
        Program(node) {
          for (const { id, name, kind } of collectTopLevelDeclarations(node)) {
            const entries = classicIndex.declsByName.get(name);
            if (!entries || !entries.length) {
              continue;
            }
            const first = entries[0];
            if (first.relPath !== relPath) {
              context.report({
                node: id,
                message: `Top-level ${kind} '${name}' is already declared in ${first.relPath} (${first.kind}).`,
              });
            }
          }
        },
      };
    },
  };
}

function buildGlobalsMap(classicIndex, ownRelPath) {
  const globals = Object.fromEntries(BROWSER_GLOBALS.map(name => [name, "readonly"]));
  const ownDecls = ownRelPath ? classicIndex.declsByFile.get(ownRelPath) : null;
  for (const name of classicIndex.declsByName.keys()) {
    if (!ownDecls || !ownDecls.has(name)) {
      globals[name] = "readonly";
    }
  }
  for (const prop of classicIndex.windowProps) {
    if (!classicIndex.declsByName.has(prop)) {
      globals[prop] = "writable";
    }
  }
  return globals;
}

// Rules shared by classic scripts and inline modules.
const COMMON_RULES = {
  curly: ["error", "all"],
  // "== null" is the established test for null or undefined.
  eqeqeq: ["error", "always", { null: "ignore" }],
  "no-unsafe-finally": "error",
  radix: "error",
};

const repoRoot = process.cwd();
const classicIndex = buildClassicScriptIndex(repoRoot);
const htmlScripts = createHtmlScriptProcessor();
const aa2Plugin = {
  meta: { name: "aa2-classic-scripts", version: "1.0.0" },
  rules: {
    "no-duplicate-global-decl": createNoDuplicateGlobalDeclRule(repoRoot, classicIndex),
  },
};
const baseBrowserGlobals = Object.fromEntries(BROWSER_GLOBALS.map(name => [name, "readonly"]));
const knownScriptFiles = classicIndex.scripts.map(script => script.relPath);
const perScriptGlobalConfigs = classicIndex.scripts.map(script => ({
  files: [script.relPath],
  languageOptions: {
    globals: buildGlobalsMap(classicIndex, script.relPath),
  },
}));
const unlistedClassicConfig = {
  files: ["app/static/js/**/*.js", "app/static/index.html/*.js"],
  ignores: knownScriptFiles,
  languageOptions: {
    globals: buildGlobalsMap(classicIndex, null),
  },
};

export default [
  {
    files: ["app/static/js/**/*.js", "app/static/index.html/*.js"],
    plugins: { aa2: aa2Plugin },
    linterOptions: { reportUnusedDisableDirectives: "off", noInlineConfig: true },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "script",
      globals: baseBrowserGlobals,
    },
    rules: {
      ...COMMON_RULES,
      "no-undef": ["error", { typeof: true }],
      "no-global-assign": "error",
      "no-redeclare": ["error", { builtinGlobals: false }],
      "aa2/no-duplicate-global-decl": "error",
    },
  },
  ...perScriptGlobalConfigs,
  unlistedClassicConfig,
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
    rules: COMMON_RULES,
  },
];
