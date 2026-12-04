// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {getInlineJavaScriptScripts} from './format-parser-html-scripts.mjs';

const typeScript = createRequire(import.meta.url)('typescript');
const BASELINE_FILE = 'scripts/format-parser-import-baseline.json';
const SOURCE_ROOTS = ['modules', 'examples', 'website'];
const SOURCE_EXTENSION = /\.(?:[cm]?[jt]s|[jt]sx|html)$/;
const JAVASCRIPT_EXTENSION = /\.(?:[cm]?js|jsx)$/;
const GENERATED_DIRECTORIES = new Set([
  '.cache',
  '.docusaurus',
  '.git',
  '.output',
  '.reports',
  '.tanstack',
  '.typecheck',
  'coverage',
  'dist',
  'kepler-demo-cache',
  'node_modules'
]);
const DEPENDENCY_SECTIONS = [
  'peerDependencies',
  'devDependencies',
  'dependencies',
  'optionalDependencies'
];
const SOURCE_KINDS = [
  'import',
  'type-import',
  're-export',
  'dynamic-import',
  'require',
  'require-resolve'
];

// Readers and writers for formats assigned to loaders.gl. Keep this list explicit so schema types,
// rendering and geometry operations can use packages that do not read or write these formats.
const FORMAT_PARSERS = new Set([
  // CSV and other delimited text.
  '@fast-csv/format',
  '@fast-csv/parse',
  'csv',
  'csv-parse',
  'csv-parser',
  'csv-stringify',
  'd3-dsv',
  'fast-csv',
  'papaparse',
  // Parquet and GeoParquet.
  '@dsnp/parquetjs',
  'hyparquet',
  'hyparquet-writer',
  'parquet-wasm',
  'parquetjs',
  'parquetjs-lite',
  // Vector tiles and tile archives.
  '@mapbox/vector-tile',
  'pbf',
  'pmtiles',
  // TIFF and images used as rasters.
  '@cantoo/utif2',
  'geotiff',
  'jpeg-js',
  'jimp',
  'pngjs',
  'sharp',
  'tiff',
  'tiff.js',
  'upng-js',
  'utif',
  // GeoJSON and other vector exchange formats.
  '@mapbox/togeojson',
  '@terraformer/wkt',
  '@tmcw/togeojson',
  'flatgeobuf',
  'geobuf',
  'geojson-stream',
  'shapefile',
  'shpjs',
  'wellknown',
  'wkx'
]);

function getPackageName(specifier) {
  return /^(?:@[^/?#]+\/)?[^/?#]+/.exec(specifier)?.[0];
}

function getParserPackage(specifier, aliases) {
  const packageName = getPackageName(specifier);
  const target = aliases?.get(packageName) ?? packageName;
  return FORMAT_PARSERS.has(target) ? target : undefined;
}

function getNpmAlias(requirement) {
  return /^npm:((?:@[^/@]+\/)?[^/@]+)(?:@|$)/.exec(requirement)?.[1];
}

function getDeclaredParser(dependency, requirement) {
  return getParserPackage(getNpmAlias(requirement) ?? dependency);
}

function* walkFiles(root, directory) {
  for (const entry of readdirSync(path.join(root, directory), {withFileTypes: true})) {
    if (GENERATED_DIRECTORIES.has(entry.name)) continue;
    const file = `${directory}/${entry.name}`;
    if (entry.isDirectory()) yield* walkFiles(root, file);
    else if (
      entry.isFile() &&
      (entry.name === 'package.json' || SOURCE_EXTENSION.test(entry.name))
    ) {
      yield file;
    }
  }
}

function collectPackageDeclarations(sourceText, file) {
  const manifest = parseJSON(sourceText, file);
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new Error(`${file}: expected a package object`);
  }
  const sites = [];
  const aliases = new Map();
  for (const section of DEPENDENCY_SECTIONS) {
    for (const [specifier, requirement] of Object.entries(manifest[section] ?? {})) {
      aliases.set(specifier, getNpmAlias(requirement));
      const packageName = getDeclaredParser(specifier, requirement);
      if (packageName) {
        sites.push({file, kind: 'dependency', section, specifier, requirement, packageName});
      }
    }
  }
  return {sites, aliases};
}

// Match the transparent wrappers used by the test selection expression scan. This guard uses the
// compiler's bound declarations below so the same lookup also distinguishes shadowed Node calls.
function unwrapExpression(expression) {
  while (
    expression &&
    (typeScript.isParenthesizedExpression(expression) ||
      typeScript.isAsExpression(expression) ||
      typeScript.isTypeAssertionExpression(expression) ||
      typeScript.isSatisfiesExpression(expression) ||
      typeScript.isNonNullExpression(expression))
  ) {
    expression = expression.expression;
  }
  return expression;
}

function collectSourceImports(
  sourceText,
  file,
  aliases,
  {lineOffset = 0, kind: htmlScriptKind} = {}
) {
  // Any escaped literal might decode to a parser name. The AST makes the final decision.
  const hasEscapes = sourceText.includes('\\');
  if (
    !hasEscapes &&
    ![...FORMAT_PARSERS, ...aliases.keys()].some(name => sourceText.includes(name))
  ) {
    return [];
  }
  const classicScript = htmlScriptKind === 'classic';
  const scriptFile = htmlScriptKind ? `${file}.${classicScript ? 'js' : 'mjs'}` : file;
  const scanJSDoc = !classicScript && JAVASCRIPT_EXTENSION.test(scriptFile);
  const mayUseNodeFactory = hasEscapes || sourceText.includes('createRequire');
  const sourceFile = typeScript.createSourceFile(
    scriptFile,
    sourceText,
    typeScript.ScriptTarget.Latest,
    true
  );
  const sites = [];
  let checker;

  function getSymbol(identifier) {
    // Bind this file only. The guard does not need to resolve or install any imports.
    checker ??= typeScript
      .createProgram(
        [scriptFile],
        {allowJs: true, noResolve: true, noLib: true, types: []},
        {
          ...typeScript.createCompilerHost({}),
          getSourceFile: name => (name === scriptFile ? sourceFile : undefined),
          fileExists: name => name === scriptFile,
          readFile: name => (name === scriptFile ? sourceText : undefined),
          directoryExists: () => true
        }
      )
      .getTypeChecker();
    return checker.getSymbolAtLocation(identifier);
  }

  function getConstantInitializer(symbol) {
    const declaration = symbol?.valueDeclaration;
    if (
      declaration &&
      typeScript.isVariableDeclaration(declaration) &&
      declaration.parent.flags & typeScript.NodeFlags.Const
    ) {
      return declaration.initializer;
    }
    return undefined;
  }

  function getConstantValue(expression) {
    let value = unwrapExpression(expression);
    if (!value || !typeScript.isIdentifier(value)) return value;
    const visited = new Set();
    while (value && typeScript.isIdentifier(value)) {
      const initializer = getConstantInitializer(getSymbol(value));
      if (!initializer || visited.has(initializer)) return undefined;
      visited.add(initializer);
      value = unwrapExpression(initializer);
    }
    return value;
  }

  function isNodeFactoryCall(expression) {
    if (!expression || !typeScript.isCallExpression(expression)) return false;
    const factory = unwrapExpression(expression.expression);
    const member = typeScript.isPropertyAccessExpression(factory) ? factory : undefined;
    if (member && member.name.text !== 'createRequire') return false;
    const identifier = unwrapExpression(member?.expression ?? factory);
    if (!typeScript.isIdentifier(identifier)) return false;
    const binding = getSymbol(identifier)?.declarations?.[0];
    if (!binding) return false;

    let importClause;
    if (member && typeScript.isNamespaceImport(binding)) {
      importClause = binding.parent;
    }
    if (
      !member &&
      typeScript.isImportSpecifier(binding) &&
      !binding.isTypeOnly &&
      (binding.propertyName ?? binding.name).text === 'createRequire'
    ) {
      importClause = binding.parent.parent;
    }
    if (
      !importClause ||
      importClause.isTypeOnly ||
      !typeScript.isImportDeclaration(importClause.parent)
    ) {
      return false;
    }
    const moduleName = importClause.parent.moduleSpecifier.text;
    return moduleName === 'node:module' || moduleName === 'module';
  }

  function isNodeRequire(expression) {
    const candidate = unwrapExpression(expression);
    if (!typeScript.isIdentifier(candidate)) return isNodeFactoryCall(candidate);
    const symbol = getSymbol(candidate);
    return (
      (candidate.text === 'require' && !symbol?.declarations?.length) ||
      isNodeFactoryCall(unwrapExpression(getConstantInitializer(symbol)))
    );
  }

  function isCommonJSModule(expression) {
    const candidate = unwrapExpression(expression);
    if (!typeScript.isIdentifier(candidate) || candidate.text !== 'module') return false;
    const symbol = getSymbol(candidate);
    // In JavaScript an assignment to module.exports can declare the built-in in the binder.
    return (
      !symbol?.declarations?.length || Boolean(symbol.flags & typeScript.SymbolFlags.ModuleExports)
    );
  }

  function record(kind, literal, location = literal) {
    if (classicScript && kind !== 'dynamic-import') return;
    if (!literal || !typeScript.isStringLiteralLike(literal)) return;
    const packageName = getParserPackage(literal.text, aliases);
    if (!packageName) return;
    const {line} = sourceFile.getLineAndCharacterOfPosition(location.getStart(sourceFile));
    sites.push({file, line: line + lineOffset + 1, kind, specifier: literal.text, packageName});
  }

  function recordCall(node) {
    const [argument] = node.arguments;
    if (!argument) return;
    const callee = unwrapExpression(node.expression);
    const dynamic = callee.kind === typeScript.SyntaxKind.ImportKeyword;
    if (classicScript && !dynamic) return;
    const property = typeScript.isPropertyAccessExpression(callee) ? callee : undefined;
    const receiver = property?.expression ?? callee;
    const name = property?.name.text;
    if (
      !dynamic &&
      name !== 'resolve' &&
      name !== 'require' &&
      !mayUseNodeFactory &&
      !(typeScript.isIdentifier(receiver) && receiver.text === 'require')
    ) {
      return;
    }
    const value = getConstantValue(argument);
    if (
      !value ||
      !typeScript.isStringLiteralLike(value) ||
      !getParserPackage(value.text, aliases)
    ) {
      return;
    }
    if (dynamic) record('dynamic-import', value, argument);
    else if (!property && isNodeRequire(receiver)) record('require', value, argument);
    else if (name === 'resolve' && isNodeRequire(receiver))
      record('require-resolve', value, argument);
    else if (name === 'require' && isCommonJSModule(receiver)) record('require', value, argument);
  }

  function visit(node) {
    if (typeScript.isImportDeclaration(node)) {
      record(node.importClause?.isTypeOnly ? 'type-import' : 'import', node.moduleSpecifier);
    } else if (typeScript.isExportDeclaration(node)) {
      record('re-export', node.moduleSpecifier);
    } else if (typeScript.isImportEqualsDeclaration(node)) {
      if (typeScript.isExternalModuleReference(node.moduleReference)) {
        record(node.isTypeOnly ? 'type-import' : 'require', node.moduleReference.expression);
      }
    } else if (typeScript.isImportTypeNode(node) && typeScript.isLiteralTypeNode(node.argument)) {
      record('type-import', node.argument.literal);
    } else if (scanJSDoc && typeScript.isJSDocImportTag(node)) {
      record('type-import', node.moduleSpecifier);
    } else if (typeScript.isCallExpression(node)) {
      recordCall(node);
    }
    if (scanJSDoc) {
      for (const documentation of node.jsDoc ?? []) visit(documentation);
    }
    typeScript.forEachChild(node, visit);
  }
  visit(sourceFile);
  return sites;
}

function parseJSON(contents, file) {
  try {
    return JSON.parse(contents);
  } catch (error) {
    throw new Error(`${file}: ${error.message}`);
  }
}

function getSiteKey({file, kind, specifier, packageName, section, requirement}) {
  return JSON.stringify([file, kind, specifier, packageName, section, requirement]);
}

function readBaseline(root) {
  const entries = parseJSON(readFileSync(path.join(root, BASELINE_FILE), 'utf8'), BASELINE_FILE);
  if (!Array.isArray(entries)) throw new Error(`${BASELINE_FILE}: expected an array`);

  const baseline = new Map();
  for (const [index, entry] of entries.entries()) {
    const location = `${BASELINE_FILE}: entry ${index + 1}`;
    if (
      !entry ||
      typeof entry.file !== 'string' ||
      typeof entry.specifier !== 'string' ||
      typeof entry.reason !== 'string' ||
      !entry.reason.trim() ||
      !Number.isSafeInteger(entry.count) ||
      entry.count < 1
    ) {
      throw new Error(
        `${location} needs file, kind, specifier, positive count and migration reason`
      );
    }
    if (
      entry.introduced !== undefined &&
      (entry.introduced !== 'wave-2' ||
        typeof entry.owner !== 'string' ||
        !entry.owner.trim() ||
        typeof entry.removeWhen !== 'string' ||
        !entry.removeWhen.trim())
    ) {
      throw new Error(`${location} needs a recognized wave, owner and removal condition`);
    }
    const packageName =
      entry.kind === 'dependency'
        ? DEPENDENCY_SECTIONS.includes(entry.section) &&
          typeof entry.requirement === 'string' &&
          getDeclaredParser(entry.specifier, entry.requirement)
        : SOURCE_KINDS.includes(entry.kind) &&
          entry.section === undefined &&
          entry.requirement === undefined &&
          (entry.packageName ?? getParserPackage(entry.specifier));
    if (!FORMAT_PARSERS.has(packageName)) {
      throw new Error(`${location} needs a recognized parser and site kind`);
    }
    const key = getSiteKey({...entry, packageName});
    if (baseline.has(key)) throw new Error(`${location} duplicates an earlier migration entry`);
    baseline.set(key, {...entry, packageName, remaining: entry.count});
  }
  return baseline;
}

function describeSite(site) {
  if (site.kind === 'dependency') {
    return `${site.file}: ${site.section} declares '${site.specifier}' at '${site.requirement}'`;
  }
  const location = site.line === undefined ? site.file : `${site.file}:${site.line}`;
  return `${location}: ${site.kind} '${site.specifier}'`;
}

function getWorkspaceAliases(directory, manifests, cachedAliases) {
  const cached = cachedAliases.get(directory);
  if (cached) return cached;
  const inherited =
    directory === '.'
      ? new Map()
      : getWorkspaceAliases(path.posix.dirname(directory), manifests, cachedAliases);
  const manifest = manifests.get(directory === '.' ? 'package.json' : `${directory}/package.json`);
  const aliases = manifest ? new Map(inherited) : inherited;
  for (const [name, target] of manifest?.aliases ?? []) {
    if (target) aliases.set(name, target);
    else aliases.delete(name);
  }
  cachedAliases.set(directory, aliases);
  return aliases;
}

function collectFileImports(root, file, aliases) {
  const contents = readFileSync(path.join(root, file), 'utf8');
  if (!file.endsWith('.html')) return collectSourceImports(contents, file, aliases);
  const sites = [];
  for (const {sourceText, lineOffset, kind} of getInlineJavaScriptScripts(contents)) {
    sites.push(...collectSourceImports(sourceText, file, aliases, {lineOffset, kind}));
  }
  return sites;
}

function checkFormatParserImports(root) {
  const baseline = readBaseline(root);
  const files = existsSync(path.join(root, 'package.json')) ? ['package.json'] : [];
  for (const directory of SOURCE_ROOTS) {
    if (existsSync(path.join(root, directory))) files.push(...walkFiles(root, directory));
  }
  files.sort();
  const manifests = new Map();
  for (const file of files) {
    if (path.posix.basename(file) === 'package.json') {
      manifests.set(
        file,
        collectPackageDeclarations(readFileSync(path.join(root, file), 'utf8'), file)
      );
    }
  }

  const cachedAliases = new Map();
  let existingCount = 0;
  let exceptionCount = 0;
  let newCount = 0;
  let staleCount = 0;
  for (const file of files) {
    const sites =
      manifests.get(file)?.sites ??
      collectFileImports(
        root,
        file,
        getWorkspaceAliases(path.posix.dirname(file), manifests, cachedAliases)
      );
    for (const site of sites) {
      const entry = baseline.get(getSiteKey(site));
      if (entry?.remaining > 0) {
        entry.remaining--;
        if (entry.introduced === 'wave-2') {
          exceptionCount++;
          console.log(
            `WAVE-2 EXCEPTION ${describeSite(site)} (${entry.reason}. Owner: ${entry.owner}. Remove when: ${entry.removeWhen})`
          );
        } else {
          existingCount++;
          console.log(`PRE-EXISTING ${describeSite(site)} (${entry.reason})`);
        }
      } else {
        newCount++;
        console.log(`NEW ${describeSite(site)} (use loaders.gl for '${site.packageName}')`);
      }
    }
  }
  for (const entry of baseline.values()) {
    if (!entry.remaining) continue;
    staleCount += entry.remaining;
    console.log(
      `STALE ${describeSite(entry)} (${entry.remaining} missing, prune ${BASELINE_FILE})`
    );
  }
  const exceptions = exceptionCount > 0 ? `, ${exceptionCount} wave-2 exception(s)` : '';
  console.log(
    `format-parser imports: ${existingCount} pre-existing${exceptions}, ${newCount} new, ${staleCount} stale`
  );
  return newCount || staleCount ? 1 : 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    process.exitCode = checkFormatParserImports(process.cwd());
  } catch (error) {
    console.error(`format-parser imports: ${error.message}`);
    process.exitCode = 1;
  }
}
