// Rewrites math.gl import declarations to the 5.0 subpath entries, using the symbol map built from the 5.0.5 declarations.
const fs = require('fs');
const path = require('path');
const [repo, mapFile, mode] = process.argv.slice(2);
const ts = require(path.join(repo, 'node_modules/typescript'));
const map = JSON.parse(fs.readFileSync(mapFile, 'utf8'));
const target = new Map();
for (const row of map.rows) target.set(`${row.specifier}\n${row.name}`, row);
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
let changedFiles = 0, changedDeclarations = 0;
const unresolved = [];
for (const file of files) {
  const text = fs.readFileSync(file, 'utf8');
  if (!text.includes('@math.gl/')) continue;
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, file.endsWith('x') ? ts.ScriptKind.TSX : undefined);
  const edits = [];
  for (const statement of source.statements) {
    const isImport = ts.isImportDeclaration(statement);
    const isExport = ts.isExportDeclaration(statement);
    if (!(isImport || isExport) || !statement.moduleSpecifier || !ts.isStringLiteral(statement.moduleSpecifier)) continue;
    const specifier = statement.moduleSpecifier.text;
    if (!specifier.startsWith('@math.gl/')) continue;
    const elements = isImport
      ? statement.importClause && statement.importClause.namedBindings && ts.isNamedImports(statement.importClause.namedBindings) ? statement.importClause.namedBindings.elements : null
      : statement.exportClause && ts.isNamedExports(statement.exportClause) ? statement.exportClause.elements : null;
    if (!elements || (isImport && statement.importClause.name)) { const row = target.get(`${specifier}\n*namespace*`); if (!row || row.status !== 'entry-present') unresolved.push(`${path.relative(repo, file)}: non-named ${specifier}`); continue; }
    const rows = elements.map(element => target.get(`${specifier}\n${(element.propertyName || element.name).text}`));
    if (rows.every(row => row && row.status === 'ok')) continue;
    if (rows.some(row => !row || row.status === 'MISSING')) { unresolved.push(`${path.relative(repo, file)}: ${specifier} {${elements.map((e, i) => (!rows[i] || rows[i].status === 'MISSING' ? (e.propertyName || e.name).text : '')).filter(Boolean).join(', ')}}`); }
    // choose one destination per element, preferring a destination shared with its neighbours
    const votes = new Map();
    rows.forEach(row => { if (row && row.status === 'MOVED') for (const entry of row.where) votes.set(entry, (votes.get(entry) || 0) + 1); });
    const groups = new Map();
    elements.forEach((element, index) => {
      const row = rows[index];
      let destination = specifier;
      if (row && row.status === 'MOVED') destination = [...row.where].sort((a, b) => (votes.get(b) - votes.get(a)) || (row.where.indexOf(a) - row.where.indexOf(b)))[0];
      if (!groups.has(destination)) groups.set(destination, []);
      groups.get(destination).push(element.getText(source));
    });
    const declarationTypeOnly = isImport ? statement.importClause.isTypeOnly : statement.isTypeOnly;
    const keyword = `${isImport ? 'import' : 'export'}${declarationTypeOnly ? ' type' : ''}`;
    const replacement = [...groups].map(([destination, names]) => `${keyword} {${names.join(', ')}} from '${destination}';`).join('\n');
    edits.push({start: statement.getStart(source), end: statement.getEnd(), replacement});
    changedDeclarations++;
  }
  if (!edits.length) continue;
  changedFiles++;
  if (mode === '--write') {
    let output = text;
    for (const edit of edits.sort((a, b) => b.start - a.start)) output = output.slice(0, edit.start) + edit.replacement + output.slice(edit.end);
    fs.writeFileSync(file, output);
  }
}
console.log(`${mode === '--write' ? 'rewrote' : 'would rewrite'} ${changedDeclarations} declarations in ${changedFiles} files`);
for (const line of unresolved) console.log('UNRESOLVED', line);
