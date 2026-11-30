// For a package scope, maps every symbol this repo imports to the entry points that export it in a candidate install.
const path = require('path');
const fs = require('fs');
const [repo, candidateModules, scope, outFile] = process.argv.slice(2);
const ts = require(path.join(repo, 'node_modules/typescript'));
const files = [];
function walk(directory) {
  for (const entry of fs.readdirSync(directory, {withFileTypes: true})) {
    if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name.startsWith('.')) continue;
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) walk(full);
    else if (/\.(ts|tsx|mts|mjs|js)$/.test(entry.name) && !entry.name.endsWith('.d.ts')) files.push(full);
  }
}
for (const root of ['modules', 'examples', 'website/src', 'test', 'scripts']) if (fs.existsSync(path.join(repo, root))) walk(path.join(repo, root));
const usage = new Map();
const area = file => { const relative = path.relative(repo, file); const parts = relative.split(path.sep); if (parts[0] === 'modules') return `${parts[0]}/${parts[1]}/${parts[2]}`; return parts.slice(0, 2).join('/'); };
function note(specifier, name, file) {
  if (!usage.has(specifier)) usage.set(specifier, new Map());
  const names = usage.get(specifier);
  if (!names.has(name)) names.set(name, new Map());
  const areas = names.get(name); areas.set(area(file), (areas.get(area(file)) || 0) + 1);
}
for (const file of files) {
  const text = fs.readFileSync(file, 'utf8');
  if (!text.includes(scope + '/')) continue;
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, false, file.endsWith('x') ? ts.ScriptKind.TSX : undefined);
  for (const statement of source.statements) {
    if (!(ts.isImportDeclaration(statement) || ts.isExportDeclaration(statement)) || !statement.moduleSpecifier || !ts.isStringLiteral(statement.moduleSpecifier)) continue;
    const specifier = statement.moduleSpecifier.text;
    if (!specifier.startsWith(scope + '/')) continue;
    if (ts.isImportDeclaration(statement)) {
      const clause = statement.importClause;
      if (!clause) { note(specifier, '*side-effect*', file); continue; }
      if (clause.name) note(specifier, 'default', file);
      if (clause.namedBindings) {
        if (ts.isNamespaceImport(clause.namedBindings)) note(specifier, '*namespace*', file);
        else for (const element of clause.namedBindings.elements) note(specifier, (element.propertyName || element.name).text, file);
      }
    } else if (statement.exportClause && ts.isNamedExports(statement.exportClause)) for (const element of statement.exportClause.elements) note(specifier, (element.propertyName || element.name).text, file);
    else note(specifier, '*namespace*', file);
  }
}
// index candidate entries
const scopeDirectory = path.join(candidateModules, scope);
const entries = new Map();
const pick = value => (value == null ? null : typeof value === 'string' ? value : value.types || pick(value.import) || pick(value.default) || pick(value.require));
for (const packageName of fs.existsSync(scopeDirectory) ? fs.readdirSync(scopeDirectory) : []) {
  const packageDirectory = path.join(scopeDirectory, packageName);
  const manifest = JSON.parse(fs.readFileSync(path.join(packageDirectory, 'package.json'), 'utf8'));
  for (const [subpath, value] of Object.entries(manifest.exports || {'.': manifest.types || manifest.main})) {
    if (subpath.includes('*') || /\.(json|js|cjs)$/.test(subpath)) continue;
    let target = pick(value); if (!target) continue;
    if (!target.endsWith('.d.ts')) target = target.replace(/\.js$/, '.d.ts');
    const full = path.join(packageDirectory, target);
    if (fs.existsSync(full)) entries.set(`${scope}/${packageName}${subpath.slice(1)}`, full);
  }
}
const program = ts.createProgram([...entries.values()], {skipLibCheck: true, noEmit: true, moduleResolution: ts.ModuleResolutionKind.Bundler, module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022, types: []});
const checker = program.getTypeChecker();
const exportedBy = new Map();
const entryNames = new Map();
for (const [entry, file] of entries) {
  const moduleSymbol = checker.getSymbolAtLocation(program.getSourceFile(file));
  const names = new Set(moduleSymbol ? checker.getExportsOfModule(moduleSymbol).map(symbol => symbol.name) : []);
  entryNames.set(entry, names);
  for (const name of names) { if (!exportedBy.has(name)) exportedBy.set(name, []); exportedBy.get(name).push(entry); }
}
const rows = [];
for (const [specifier, names] of usage) for (const [name, areas] of names) {
  const count = [...areas.values()].reduce((a, b) => a + b, 0);
  const sameEntry = entryNames.has(specifier);
  let status, where = [];
  if (name.startsWith('*')) status = sameEntry ? 'entry-present' : 'ENTRY-GONE';
  else if (sameEntry && entryNames.get(specifier).has(name)) status = 'ok';
  else { where = (exportedBy.get(name) || []).sort((a, b) => a.length - b.length).slice(0, 4); status = where.length ? 'MOVED' : 'MISSING'; }
  rows.push({specifier, name, count, status, where, areas: Object.fromEntries(areas)});
}
fs.writeFileSync(outFile, JSON.stringify({entries: [...entries.keys()], rows}, null, 1));
const tally = {};
for (const row of rows) { const key = row.status; tally[key] = tally[key] || {symbols: 0, importSites: 0}; tally[key].symbols++; tally[key].importSites += row.count; }
console.log(scope, JSON.stringify(tally));
for (const row of rows.filter(row => row.status !== 'ok' && row.status !== 'entry-present').sort((a, b) => b.count - a.count)) console.log(' ', row.status.padEnd(10), String(row.count).padStart(4), row.specifier, row.name, '->', row.where.join(' | ') || '-', ' ', Object.keys(row.areas).join(','));
