// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Enforce dev-docs/upstream-first-plan.md:
// - luma.gl is imported only through published public entry points
// - named imports of luma.gl declarations tagged @internal match the baseline
// - analysis source lives only in analysis-owned directories
import fs from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {findLumaReExportSites} from './luma-binding-origins.mjs';

const require = createRequire(import.meta.url);
const typeScript = require('typescript');
const INTERNAL_BASELINE = 'scripts/upstream-first-internal-baseline.json';
const LUMA_SPECIFIER = /^@luma\.gl\/([a-z0-9-]+)(\/.*)?$/;
const INTERNAL_SEGMENT = /\/_internal(\/|$)/;
// Include escapes before or after a literal @, since the parser decodes specifiers.
const POSSIBLE_LUMA_LITERAL = /['"](?=@luma\.gl\/|@[^'"\\\r\n]*\\|\\)/g;
const ALLOWED_DIRECTORIES = new Set([
  'analysis-core',
  'computation-record',
  'gpu-spatial-analysis',
  'gpu-network',
  'gpu-terrain',
  'testing',
  'dataframe-analysis',
  'raster-analysis',
  'pointcloud-analysis',
  'splat-analysis',
  'geospatial-analysis'
]);
let publicExports;
const getPublicExports = () => {
  if (publicExports) return publicExports;
  publicExports = Object.create(null);
  for (const name of ['core', 'shaders', 'graph', 'engine']) {
    const packageJson = JSON.parse(
      fs.readFileSync(`node_modules/@luma.gl/${name}/package.json`, 'utf8')
    );
    publicExports[name] = new Map(
      Object.entries(packageJson.exports).filter(([entry]) => !entry.includes('*'))
    );
  }
  return publicExports;
};
const walk = directory =>
  fs.existsSync(directory)
    ? fs.readdirSync(directory, {withFileTypes: true}).flatMap(entry => {
        if (['node_modules', 'dist'].includes(entry.name)) return [];
        const full = path.join(directory, entry.name);
        return entry.isDirectory()
          ? walk(full)
          : /\.(?:[cm]?[jt]s|[jt]sx)$/.test(entry.name)
            ? [full]
            : [];
      })
    : [];

// A luma.gl specifier is public only when it is an explicit, wildcard-free key of the package `exports`
// and has no `_internal` path segment. `@luma.gl/graph` lists `./_internal/arrow` as an explicit key, so
// the exports map alone does not decide it: `_internal` is rejected for every `@luma.gl/*` package.
export const findNonPublicLumaImports = (sourceText, fileName) =>
  inspectLumaImports(sourceText, fileName);

function inspectLumaImports(sourceText, fileName, candidates) {
  const found = [];
  const checkSpecifier = specifier => {
    const match = specifier.match(LUMA_SPECIFIER);
    if (!match) return true;
    const [, name, subpath = ''] = match;
    if (INTERNAL_SEGMENT.test(subpath)) {
      found.push(`${fileName}: luma.gl internal import '${specifier}'`);
      return false;
    }
    if (!Object.hasOwn(getPublicExports(), name)) {
      found.push(
        `${fileName}: disallowed luma.gl package '${specifier}' (allowed: core, shaders, graph; engine in tests/examples)`
      );
      return false;
    }
    const normalizedFile = path
      .relative(process.cwd(), path.resolve(fileName))
      .split(path.sep)
      .join('/');
    const testOrExample = /^(?:examples\/|modules\/[^/]+\/test\/|test\/)/.test(normalizedFile);
    if (name === 'engine' && !testOrExample) {
      found.push(`${fileName}: engine is restricted to tests and examples: '${specifier}'`);
      return false;
    }
    const exportsOfPackage = getPublicExports()[name];
    if (!exportsOfPackage.has(subpath ? `.${subpath}` : '.')) {
      found.push(`${fileName}: non-public luma.gl import '${specifier}'`);
      return false;
    }
    return true;
  };
  for (const {fileName: specifier} of typeScript.preProcessFile(sourceText, true, true)
    .importedFiles) {
    checkSpecifier(specifier);
  }
  const parseJSDoc = /\.[cm]?jsx?$/.test(fileName);
  if (candidates || parseJSDoc) {
    collectNamedLumaImports(sourceText, fileName, parseJSDoc, candidates, checkSpecifier);
  }
  return found;
}

function getPublicDeclarationPath(specifier) {
  const match = specifier.match(LUMA_SPECIFIER);
  if (!match) return undefined;
  const [, packageName, subpath = ''] = match;
  if (INTERNAL_SEGMENT.test(subpath)) return undefined;
  const target = getPublicExports()[packageName]?.get(subpath ? `.${subpath}` : '.');
  return target?.types && path.resolve('node_modules/@luma.gl', packageName, target.types);
}

function collectNamedLumaImports(sourceText, file, parseJSDoc, candidates, checkSpecifier) {
  let lastLiteralStart;
  for (const {index} of sourceText.matchAll(POSSIBLE_LUMA_LITERAL)) lastLiteralStart = index;
  if (lastLiteralStart === undefined) return;
  let sourceToParse = sourceText;
  if (!parseJSDoc) {
    // Named import declarations are complete at their module specifier. Preserve the whole
    // prefix so ambient module bodies parse, and skip kernel bodies after the last candidate.
    const scanner = typeScript.createScanner(
      typeScript.ScriptTarget.Latest,
      true,
      typeScript.LanguageVariant.Standard,
      sourceText,
      undefined,
      lastLiteralStart
    );
    scanner.scan();
    sourceToParse = sourceText.slice(0, scanner.getTextPos());
  }
  // In JavaScript, JSDoc imports and import types need the closing comment and the node it attaches to.
  const sourceFile = typeScript.createSourceFile(file, sourceToParse, {
    languageVersion: typeScript.ScriptTarget.Latest,
    jsDocParsingMode: parseJSDoc
      ? typeScript.JSDocParsingMode.ParseAll
      : typeScript.JSDocParsingMode.ParseNone
  });
  const relativeFile = path.relative(process.cwd(), path.resolve(file)).split(path.sep).join('/');
  const collectNames = (entry, names) => {
    if (!getPublicDeclarationPath(entry)) return;
    for (const name of names) {
      const site = {file: relativeFile, name, entry};
      candidates.set(getSiteKey(site), site);
    }
  };
  const collectImportBindings = ({importClause, moduleSpecifier}, jsdoc) => {
    if (!typeScript.isStringLiteral(moduleSpecifier)) return;
    const entry = moduleSpecifier.text;
    if (jsdoc && !checkSpecifier(entry)) return;
    if (!candidates) return;
    const bindings = importClause?.namedBindings;
    if (!bindings || !typeScript.isNamedImports(bindings)) return;
    collectNames(
      entry,
      bindings.elements.map(element => (element.propertyName ?? element.name).text)
    );
  };
  const collectImportType = node => {
    if (
      !typeScript.isLiteralTypeNode(node.argument) ||
      !typeScript.isStringLiteral(node.argument.literal)
    ) {
      return;
    }
    const entry = node.argument.literal.text;
    if (!checkSpecifier(entry) || !candidates || !node.qualifier) return;
    let qualifier = node.qualifier;
    while (typeScript.isQualifiedName(qualifier)) qualifier = qualifier.left;
    collectNames(entry, [qualifier.text]);
  };
  const visit = (node, inJSDoc = false) => {
    if (typeScript.isImportDeclaration(node)) collectImportBindings(node, false);
    if (typeScript.isJSDocImportTag(node)) collectImportBindings(node, true);
    if (inJSDoc && typeScript.isImportTypeNode(node)) collectImportType(node);
    if (parseJSDoc) {
      // getChildren includes all parsed JSDoc blocks. getJSDocTags can omit an import
      // block when it is followed by another block, such as @type on a declaration.
      const childInJSDoc = inJSDoc || typeScript.isJSDoc(node);
      for (const child of node.getChildren(sourceFile)) visit(child, childInJSDoc);
    } else if (
      typeScript.isSourceFile(node) ||
      typeScript.isModuleDeclaration(node) ||
      typeScript.isModuleBlock(node)
    ) {
      typeScript.forEachChild(node, visit);
    }
  };
  visit(sourceFile);
}

const getSiteKey = ({file, name, entry}) => JSON.stringify([file, name, entry]);

function findTaggedLumaImports(candidates) {
  const entries = new Map();
  for (const {entry} of candidates.values()) {
    if (!entries.has(entry)) entries.set(entry, getPublicDeclarationPath(entry));
  }
  if (!entries.size) return new Map();

  // Bind only the installed declarations reachable from used entry points. The checker follows
  // barrel aliases and star exports without typechecking the repository or the dependencies.
  const program = typeScript.createProgram([...entries.values()], {
    module: typeScript.ModuleKind.ESNext,
    moduleResolution: typeScript.ModuleResolutionKind.Bundler,
    noLib: true,
    types: []
  });
  const checker = program.getTypeChecker();
  const exportsByEntry = new Map();
  for (const [entry, declarationPath] of entries) {
    const declaration = program.getSourceFile(declarationPath);
    const moduleSymbol = declaration && checker.getSymbolAtLocation(declaration);
    if (!moduleSymbol) throw new Error(`Cannot read luma.gl declarations for '${entry}'`);
    exportsByEntry.set(
      entry,
      new Map(checker.getExportsOfModule(moduleSymbol).map(symbol => [symbol.name, symbol]))
    );
  }

  const taggedNames = new Map();
  return new Map(
    [...candidates].filter(([, {name, entry}]) => {
      const exported = exportsByEntry.get(entry).get(name);
      if (!exported) return false;
      const declarationSymbol =
        exported.flags & typeScript.SymbolFlags.Alias
          ? checker.getAliasedSymbol(exported)
          : exported;
      if (!taggedNames.has(declarationSymbol)) {
        taggedNames.set(
          declarationSymbol,
          declarationSymbol.declarations?.some(declaration =>
            typeScript.getJSDocTags(declaration).some(tag => tag.tagName.text === 'internal')
          ) ?? false
        );
      }
      return taggedNames.get(declarationSymbol);
    })
  );
}

function compareSites(first, second) {
  return (
    first.entry.localeCompare(second.entry) ||
    first.name.localeCompare(second.name) ||
    first.file.localeCompare(second.file)
  );
}

function reportTaggedLumaImports(taggedImports, problems, arguments_) {
  const sites = [...taggedImports.values()].sort(compareSites);
  const grouped = Object.create(null);
  for (const {file, name, entry} of sites) {
    grouped[entry] ??= Object.create(null);
    grouped[entry][name] ??= [];
    grouped[entry][name].push(file);
  }
  if (sites.length) {
    process.stdout.write('luma.gl @internal imports by name:\n');
    for (const [entry, names] of Object.entries(grouped)) {
      for (const [name, files] of Object.entries(names)) {
        process.stdout.write(`  ${files.length} ${name} <- ${entry}\n`);
      }
    }
  }
  const updateBaseline = arguments_.includes('--update-internal-baseline');
  let baseline;
  try {
    baseline = JSON.parse(fs.readFileSync(INTERNAL_BASELINE, 'utf8'));
  } catch (error) {
    problems.push(
      `${INTERNAL_BASELINE}: could not read @internal import allowances (${error.message})`
    );
    return;
  }
  const baselineKeys = new Set();
  const describeSite = ({file, name, entry}) =>
    `${file}: luma.gl @internal import '${name}' from '${entry}'`;
  for (const [entry, names] of Object.entries(baseline)) {
    for (const [name, files] of Object.entries(names)) {
      for (const file of files) {
        const site = {file, name, entry};
        const key = getSiteKey(site);
        baselineKeys.add(key);
        if (!updateBaseline && !taggedImports.has(key))
          problems.push(`STALE ${describeSite(site)}`);
      }
    }
  }
  for (const site of sites) {
    if (!baselineKeys.has(getSiteKey(site))) problems.push(`NEW ${describeSite(site)}`);
    else if (arguments_.includes('--all')) process.stdout.write(`${describeSite(site)}\n`);
  }
  if (updateBaseline && !problems.length) {
    fs.writeFileSync(INTERNAL_BASELINE, `${JSON.stringify(grouped, null, 2)}\n`);
    process.stdout.write(`Wrote ${INTERNAL_BASELINE} with ${sites.length} findings.\n`);
  }
}

// Re-exporting luma.gl APIs from the package source is forbidden (AGENTS.md); import the symbol where it is used.
// Besides `export ... from '@luma.gl/...'`, this rejects exporting an imported luma.gl binding by name
// (`import {Device} from '@luma.gl/core'; export {Device};`), as the default export, or through a
// value alias (`const LocalDevice = Device;` or a namespace member). Type aliases such as
// `export type FixtureDevice = Device;` are permitted, and so is a CAPITAL_CASE constant that names
// a CAPITAL_CASE luma.gl constant for the analysis domain
// (`export const MAXIMUM_RASTER_SPECTRAL_FILTER_DIMENSION = GPU_FFT2D_MAX_DIMENSION;`) (TOOL-116).
export const findLumaReExports = (sourceText, fileName) =>
  findLumaReExportSites(sourceText, fileName).map(site => site.message);

function runUpstreamFirst(arguments_) {
  const problems = [];
  const candidates = new Map();
  const checkImports = (sourceText, file) => {
    problems.push(...inspectLumaImports(sourceText, file, candidates));
  };
  const analysisSource = 'modules/analysis/src';
  for (const entry of fs.readdirSync(analysisSource, {withFileTypes: true})) {
    if (entry.isDirectory() && !ALLOWED_DIRECTORIES.has(entry.name)) {
      const count = walk(path.join(analysisSource, entry.name)).length;
      problems.push(
        `${analysisSource}/${entry.name}: not an analysis-owned directory (${count} files)`
      );
    } else if (entry.isFile() && entry.name !== 'index.ts') {
      problems.push(
        `${analysisSource}/${entry.name}: only index.ts is allowed directly in the source root`
      );
    }
  }
  const roots = [
    'modules/analysis/src',
    'modules/acoustics/src',
    'modules/lenses/src',
    'modules/react/src',
    'modules/analysis/test',
    'modules/acoustics/test',
    'modules/lenses/test',
    'modules/react/test',
    'examples/deck',
    'examples/perception',
    'examples/splat'
  ];
  for (const file of roots.flatMap(walk)) {
    checkImports(fs.readFileSync(file, 'utf8'), file);
  }
  const sourceRoots = fs.readdirSync('modules').map(name => `modules/${name}/src`);
  for (const file of sourceRoots.flatMap(walk)) {
    problems.push(...findLumaReExports(fs.readFileSync(file, 'utf8'), file));
  }
  // Guard self-test: UPSTREAM_FIRST_SCRATCH_FILE=<path> also checks a file outside the tree, with both the
  // import rule and the re-export rule (modules/analysis/test/analysis-core/upstream-first-guard.node.spec.ts).
  if (process.env.UPSTREAM_FIRST_SCRATCH_FILE) {
    const scratchFile = process.env.UPSTREAM_FIRST_SCRATCH_FILE;
    const scratchText = fs.readFileSync(scratchFile, 'utf8');
    checkImports(scratchText, scratchFile);
    problems.push(...findLumaReExports(scratchText, scratchFile));
  }
  reportTaggedLumaImports(findTaggedLumaImports(candidates), problems, arguments_);
  if (problems.length) {
    process.stdout.write(`${problems.join('\n')}\n${problems.length} upstream-first violations\n`);
    process.exitCode = 1;
  } else {
    process.stdout.write('upstream-first: no violations\n');
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runUpstreamFirst(process.argv.slice(2));
}
