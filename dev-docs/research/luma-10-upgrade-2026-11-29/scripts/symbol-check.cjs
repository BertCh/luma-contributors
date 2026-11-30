// Compares the luma.gl symbols this repo imports against two installs (alpha.16 in node_modules, 10.0.0 unpacked).
const path = require('path');
const fs = require('fs');
const repo = process.argv[2];
const next = process.argv[3];
const ts = require(path.join(repo, 'node_modules/typescript'));
const PACKAGES = ['core', 'shaders', 'graph', 'engine'];
const roots = ['modules', 'examples', 'website/src', 'test', 'scripts'];
const files = [];
function walk(directory) {
  for (const entry of fs.readdirSync(directory, {withFileTypes: true})) {
    if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name.startsWith('.')) continue;
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) walk(full);
    else if (/\.(ts|tsx|mts|mjs|js)$/.test(entry.name) && !entry.name.endsWith('.d.ts')) files.push(full);
  }
}
for (const root of roots) if (fs.existsSync(path.join(repo, root))) walk(path.join(repo, root));
// specifier -> symbol -> Set(files)
const usage = new Map();
function note(specifier, name, file) {
  if (!usage.has(specifier)) usage.set(specifier, new Map());
  const names = usage.get(specifier);
  if (!names.has(name)) names.set(name, new Set());
  names.get(name).add(path.relative(repo, file));
}
for (const file of files) {
  const text = fs.readFileSync(file, 'utf8');
  if (!text.includes('@luma.gl/')) continue;
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, false, file.endsWith('x') ? ts.ScriptKind.TSX : undefined);
  for (const statement of source.statements) {
    if ((ts.isImportDeclaration(statement) || ts.isExportDeclaration(statement)) && statement.moduleSpecifier && ts.isStringLiteral(statement.moduleSpecifier)) {
      const specifier = statement.moduleSpecifier.text;
      if (!specifier.startsWith('@luma.gl/')) continue;
      if (ts.isImportDeclaration(statement)) {
        const clause = statement.importClause;
        if (!clause) { note(specifier, '*side-effect*', file); continue; }
        if (clause.name) note(specifier, 'default', file);
        if (clause.namedBindings) {
          if (ts.isNamespaceImport(clause.namedBindings)) note(specifier, '*namespace*', file);
          else for (const element of clause.namedBindings.elements) note(specifier, (element.propertyName || element.name).text, file);
        }
      } else if (statement.exportClause && ts.isNamedExports(statement.exportClause)) {
        for (const element of statement.exportClause.elements) note(specifier, (element.propertyName || element.name).text, file);
      } else note(specifier, '*namespace*', file);
    }
  }
}
function typesTarget(packageDirectory, specifierSubpath) {
  const manifest = JSON.parse(fs.readFileSync(path.join(packageDirectory, 'package.json'), 'utf8'));
  const entry = manifest.exports && manifest.exports[specifierSubpath];
  if (!entry) return null;
  const pick = value => (typeof value === 'string' ? value : value.types || (value.import && pick(value.import)) || (value.default && pick(value.default)));
  let target = pick(entry);
  if (!target) return null;
  if (!target.endsWith('.d.ts')) target = target.replace(/\.js$/, '.d.ts');
  return path.join(packageDirectory, target);
}
function describe(installRoot) {
  const result = new Map();
  const entryFiles = new Map();
  for (const specifier of usage.keys()) {
    const match = /^@luma\.gl\/([a-z0-9-]+)(\/.*)?$/.exec(specifier);
    if (!match || !PACKAGES.includes(match[1])) continue;
    const packageDirectory = path.join(installRoot, match[1]);
    const target = fs.existsSync(packageDirectory) ? typesTarget(packageDirectory, '.' + (match[2] || '')) : null;
    if (target && fs.existsSync(target)) entryFiles.set(specifier, target);
    else result.set(specifier, null);
  }
  const program = ts.createProgram([...entryFiles.values()], {skipLibCheck: true, noEmit: true, moduleResolution: ts.ModuleResolutionKind.Bundler, module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022, types: []});
  const checker = program.getTypeChecker();
  for (const [specifier, target] of entryFiles) {
    const moduleSymbol = checker.getSymbolAtLocation(program.getSourceFile(target));
    const exportsMap = new Map();
    if (moduleSymbol) for (const exported of checker.getExportsOfModule(moduleSymbol)) {
      let resolved = exported;
      if (resolved.flags & ts.SymbolFlags.Alias) { try { resolved = checker.getAliasedSymbol(resolved); } catch {} }
      const text = (resolved.declarations || []).map(declaration => declaration.getText().replace(/\/\*[\s\S]*?\*\//g, '').replace(/\s+/g, ' ')).join('\n');
      exportsMap.set(exported.name, text);
    }
    result.set(specifier, exportsMap);
  }
  return result;
}
const before = describe(path.join(repo, 'node_modules/@luma.gl'));
const after = describe(next);
const report = {missingSpecifiers: [], missingSymbols: [], changedSymbols: [], totals: {}};
let used = 0;
for (const [specifier, names] of usage) {
  const match = /^@luma\.gl\/([a-z0-9-]+)/.exec(specifier);
  if (!PACKAGES.includes(match[1])) { report.missingSpecifiers.push({specifier, note: 'package outside the four checked', files: [...new Set([...names.values()].flatMap(set => [...set]))].slice(0, 6)}); continue; }
  const old = before.get(specifier), fresh = after.get(specifier);
  const allFiles = [...new Set([...names.values()].flatMap(set => [...set]))];
  if (!fresh) { report.missingSpecifiers.push({specifier, inAlpha16: Boolean(old), fileCount: allFiles.length, files: allFiles.slice(0, 8)}); continue; }
  for (const [name, fileSet] of names) {
    if (name.startsWith('*')) continue;
    used++;
    if (!fresh.has(name)) report.missingSymbols.push({specifier, name, inAlpha16: Boolean(old && old.has(name)), fileCount: fileSet.size, files: [...fileSet].slice(0, 5)});
    else if (old && old.has(name) && old.get(name) !== fresh.get(name)) report.changedSymbols.push({specifier, name, fileCount: fileSet.size, beforeLength: old.get(name).length, afterLength: fresh.get(name).length});
  }
}
report.totals = {filesScanned: files.length, specifiers: usage.size, distinctSymbolUses: used};
// new exports per used specifier
report.newExports = {};
for (const [specifier, fresh] of after) { if (!fresh) continue; const old = before.get(specifier); if (!old) continue; const added = [...fresh.keys()].filter(name => !old.has(name)); const removed = [...old.keys()].filter(name => !fresh.has(name)); report.newExports[specifier] = {before: old.size, after: fresh.size, addedCount: added.length, removed, added}; }
fs.writeFileSync(process.argv[4], JSON.stringify(report, null, 1));
console.log(JSON.stringify(report.totals), 'missingSpecifiers', report.missingSpecifiers.length, 'missingSymbols', report.missingSymbols.length, 'changed', report.changedSymbols.length);
