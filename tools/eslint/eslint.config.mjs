// Frontend lint enforcing CLAUDE.md Rule 18 (curly braces on all
// if/for/while/do/else bodies). Run from the repository root;
// app/eslint_gate.py invokes this config.
import html from "eslint-plugin-html";

export default [
  {
    files: ["app/static/js/**/*.js", "app/static/index.html"],
    plugins: { html },
    linterOptions: { reportUnusedDisableDirectives: "off", noInlineConfig: true },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "script",
    },
    rules: {
      curly: ["error", "all"],
    },
  },
];
