// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Syntactic export census: follows barrels without a type checker.
// Usage, from the repository root: node dev-docs/research/design-review-2026-11-30/scripts/export-census.cjs . [exports.json]
// Prints names per package entry point by class of name; writes [{name, kind, file}] per entry when a path is given.
const REPOSITORY_ROOT = require('path').resolve(process.argv[2] || process.cwd());
const ts = require(REPOSITORY_ROOT + '/node_modules/typescript');
const fs = require('fs');
const path = require('path');
const root = REPOSITORY_ROOT + '/modules/analysis/src';
const cache = new Map();
function resolve(from, spec) {
  const base = path.resolve(path.dirname(from), spec);
  for (const c of [base + '.ts', base + '/index.ts', base]) if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
  return null;
}
function exportsOf(file, stack = new Set()) {
  if (cache.has(file)) return cache.get(file);
  if (stack.has(file)) return new Map();
  stack.add(file);
  const out = new Map(); // name -> {kind, file}
  const sf = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'), ts.ScriptTarget.Latest, true);
  const local = new Map();
  const imports = new Map();
  for (const st of sf.statements) {
    const mods = st.modifiers ? st.modifiers.map(m => m.kind) : [];
    const exported = mods.includes(ts.SyntaxKind.ExportKeyword);
    const add = (name, kind) => { local.set(name, kind); if (exported) out.set(name, {kind, file}); };
    if (ts.isClassDeclaration(st) && st.name) add(st.name.text, 'class');
    else if (ts.isFunctionDeclaration(st) && st.name) add(st.name.text, 'function');
    else if (ts.isInterfaceDeclaration(st)) add(st.name.text, 'type');
    else if (ts.isTypeAliasDeclaration(st)) add(st.name.text, 'type');
    else if (ts.isEnumDeclaration(st)) add(st.name.text, 'enum');
    else if (ts.isVariableStatement(st)) for (const d of st.declarationList.declarations) if (ts.isIdentifier(d.name)) add(d.name.text, 'const');
    else if (ts.isImportDeclaration(st) && st.importClause && st.importClause.namedBindings && ts.isNamedImports(st.importClause.namedBindings)) {
      for (const el of st.importClause.namedBindings.elements) imports.set(el.name.text, {spec: st.moduleSpecifier.text, name: (el.propertyName || el.name).text});
    }
  }
  for (const st of sf.statements) {
    if (!ts.isExportDeclaration(st)) continue;
    const spec = st.moduleSpecifier ? st.moduleSpecifier.text : null;
    const target = spec && spec.startsWith('.') ? resolve(file, spec) : null;
    if (!st.exportClause) {
      if (target) for (const [n, v] of exportsOf(target, stack)) out.set(n, v);
      else if (spec) out.set('*:' + spec, {kind: 'external-star', file});
    } else if (ts.isNamedExports(st.exportClause)) {
      const src = target ? exportsOf(target, stack) : null;
      for (const el of st.exportClause.elements) {
        const orig = (el.propertyName || el.name).text;
        let v = src ? src.get(orig) : null;
        if (!v && !spec) {
          const im = imports.get(orig);
          if (im && im.spec.startsWith('.')) { const t = resolve(file, im.spec); if (t) v = exportsOf(t, stack).get(im.name); }
          if (!v && local.has(orig)) v = {kind: local.get(orig), file};
        }
        out.set(el.name.text, v || {kind: (st.isTypeOnly || el.isTypeOnly) ? 'type' : 'unresolved', file: spec || file});
      }
    } else if (ts.isNamespaceExport(st.exportClause)) out.set(st.exportClause.name.text, {kind: 'namespace', file});
  }
  stack.delete(file);
  cache.set(file, out);
  return out;
}
const pkg = JSON.parse(fs.readFileSync(REPOSITORY_ROOT + '/modules/analysis/package.json', 'utf8'));
const result = {};
for (const key of Object.keys(pkg.exports)) {
  const rel = pkg.exports[key].import.replace('./dist/', '').replace(/\.js$/, '.ts');
  const ex = exportsOf(path.join(root, rel));
  result[key] = [...ex].map(([name, v]) => ({name, kind: v.kind, file: path.relative(root, v.file)}));
}
if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(result));
function cls(e) {
  const n = e.name;
  if (e.kind === 'class') return /^CPU/.test(n) ? 'class CPU*' : /Operation$/.test(n) ? 'class *Operation' : /^GPU/.test(n) ? 'class GPU*' : 'class other';
  if (e.kind === 'function') return /^add.*Recipe$/.test(n) ? 'fn add*Recipe' : /^compute.*OnCPU$/.test(n) ? 'fn compute*OnCPU' : /^getGPU.*ParameterValues$/.test(n) ? 'fn get*ParameterValues' : /^validate/.test(n) ? 'fn validate*' : /^decode|^read|^unpack/.test(n) ? 'fn decode/read/unpack' : /^create/.test(n) ? 'fn create*' : /^get/.test(n) ? 'fn get*' : /^prepare/.test(n)? 'fn prepare*' : /^resolve/.test(n) ? 'fn resolve*' : /^describe/.test(n) ? 'fn describe*' : /^(is|has)[A-Z]/.test(n) ? 'fn is*' : 'fn other';
  if (e.kind === 'type') return /Props$/.test(n) ? 'type *Props' : /Output(s)?$/.test(n) ? 'type *Output' : /Status(Port)?$/.test(n) ? 'type *Status' : /Port$/.test(n)? 'type *Port' : /Options$/.test(n) ? 'type *Options' : /Result$/.test(n) ? 'type *Result' : 'type other';
  if (e.kind === 'const') return /WGSL/.test(n) ? 'const *WGSL*' : /^[A-Z0-9_]+$/.test(n) ? 'const CAPITAL' : 'const other';
  return e.kind;
}
const all = new Set();
const rows = {};
for (const [key, list] of Object.entries(result)) {
  const c = {};
  for (const e of list) { const k = cls(e); c[k] = (c[k] || 0) + 1; all.add(k); }
  rows[key] = {total: list.length, ...c};
}
const kinds = [...all].sort();
console.log(['entry', 'total', ...kinds].join('\t'));
for (const [key, r] of Object.entries(rows)) console.log([key, r.total, ...kinds.map(k => r[k] || 0)].join('\t'));
