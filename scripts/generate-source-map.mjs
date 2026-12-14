// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readFileSync, readdirSync, writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import GithubSlugger from 'github-slugger';
import MarkdownIt from 'markdown-it';
import typeScript from 'typescript';
import {
  createPublicSourceInventory,
  createSourceResolvers
} from './contributor-contract-source-inventory.mjs';

const SOURCE_ROOT = 'modules/analysis/src';
const TEST_ROOT = 'modules/analysis/test';
const REFERENCE_ROOT = 'docs/api';
const CATALOG_FILE = `${REFERENCE_ROOT}/analysis-catalog.md`;
const FORM_CATALOG_ROOT = `${SOURCE_ROOT}/gpu-spatial-analysis/ontology/all-entry-points`;
const OUTPUT_FILE = 'dev-docs/source-map.md';
const SOURCE_SUFFIX = /\.[cm]?[jt]sx?$/;
const SPEC_SUFFIX = /(?:\.node)?\.spec\.[jt]s$/;
const IDENTIFIER = /[$\p{ID_Start}][$\u200c\u200d\p{ID_Continue}]*/gu;
const SPATIAL_SUBJECTS = [
  [
    'Neighbors, joins and weights',
    /^(neighbor-search|spatial-join|pair-gather|bounds-filter|spatial-weights|neighborhood-summary)$/
  ],
  [
    'Statistics and inference',
    /^(global-spatial-statistics|spatial-autocorrelation|permutation-inference|multiple-testing|rate-smoothing|categorical-association|geographical-detector|segregation|spatial-entropy|change-points|scan-statistics|outlier-detection)$/
  ],
  [
    'Models, interpolation and validation',
    /^(spatial-regression|spatial-interpolation|areal-interpolation|spatial-validation|scoring-rules|optimal-transport|spatial-interaction)$/
  ],
  [
    'Points, density and regions',
    /^(point-density|point-process|study-window|spatial-clustering|spatial-regionalization|redcap-regions|geographic-distribution|dot-density|region-statistics|analysis-spacing|similar-locations)$/
  ],
  [
    'Geometry, lines and polygons',
    /^(geometry-.+|line-.+|polygon-.+|linear-referencing|concave-hull|delaunay-tessellation|dorling-cartogram|group-geometry|label-point|map-coloring|minimum-bounds|minimum-clearance|offset-expansion|outline-geometry|rectangle-clip|ring-assembly|segment-intersection|shape-descriptors|vertex-snap|sections|tile-feature-merge|indexed-mesh-handoffs)$/
  ],
  [
    'Cells and global coordinates',
    /^(cell-.+|healpix-cells|global-coordinates|lon-lat-polygons|hilbert-keys|grid-generators)$/
  ],
  [
    'Movement and time',
    /^(trajectory-.+|space-time-.+|track-similarity|emerging-hot-spots|distribution-dynamics)$/
  ],
  [
    'Applied workflows',
    /^(catchment-accessibility|location-allocation|urban-morphology|landscape-ecology|zonal-statistics|recipes)$/
  ]
];

const markdown = new MarkdownIt({html: true});
const compareText = (left, right) => (left < right ? -1 : left > right ? 1 : 0);
const getWords = text => new Set(text.match(IDENTIFIER) ?? []);

function getSpatialSubject(file) {
  const directory = file.slice(SOURCE_ROOT.length + 1).split('/')[1];
  const subject = SPATIAL_SUBJECTS.find(([, pattern]) => pattern.test(directory));
  if (!subject)
    throw new Error(`Assign a spatial subject to ${file} in scripts/generate-source-map.mjs`);
  return subject[0];
}

function getDeclarationKind(declaration, name) {
  if (typeScript.isClassDeclaration(declaration)) {
    const bases = declaration.heritageClauses?.flatMap(clause =>
      clause.types.map(({expression}) =>
        typeScript.isPropertyAccessExpression(expression) ? expression.name.text : expression.text
      )
    );
    if (
      bases?.includes('GPUCommandNodeProducer') ||
      declaration.members.some(member => member.name?.text === 'getCommandNodes')
    )
      return 'producer';
    if (
      bases?.some(base =>
        ['GPUContributorOperation', 'CPUAnalysisOperation', 'AnalysisCommandOperation'].includes(
          base
        )
      )
    )
      return 'operation class';
  }
  if (
    typeScript.isFunctionDeclaration(declaration) ||
    (typeScript.isVariableDeclaration(declaration) &&
      declaration.initializer &&
      (typeScript.isArrowFunction(declaration.initializer) ||
        typeScript.isFunctionExpression(declaration.initializer)))
  ) {
    if (/^add\w+Recipe$/.test(name)) return 'recipe';
    if (/^compute\w+OnCPU$/.test(name)) return 'CPU function';
    if (/^create\w+Operation$/.test(name)) return 'operation factory';
    return 'function';
  }
  return undefined;
}

function collectDeclarations(sourceTrees) {
  const declarations = new Map();
  for (const [file, tree] of sourceTrees) {
    for (const statement of tree.statements) {
      const entries = typeScript.isVariableStatement(statement)
        ? statement.declarationList.declarations
        : [statement];
      for (const declaration of entries) {
        const name = declaration.name?.text;
        if (!name) continue;
        const kind = getDeclarationKind(declaration, name);
        if (kind) declarations.set(`${file}#${name}`, {file, name, kind});
      }
    }
  }
  return declarations;
}

function getObjectProperty(object, name) {
  return object.properties.find(
    property => typeScript.isPropertyAssignment(property) && property.name.text === name
  )?.initializer;
}

function collectCatalogBuilders(sourceTrees) {
  const builders = new Set();
  for (const file of ['recipe-operation-forms.ts', 'operator-form-relationships.ts']) {
    for (const statement of sourceTrees.get(`${FORM_CATALOG_ROOT}/${file}`)?.statements ?? []) {
      if (!typeScript.isVariableStatement(statement)) continue;
      for (const {initializer} of statement.declarationList.declarations) {
        if (!initializer || !typeScript.isObjectLiteralExpression(initializer)) continue;
        for (const owner of initializer.properties) {
          if (
            !typeScript.isPropertyAssignment(owner) ||
            !typeScript.isObjectLiteralExpression(owner.initializer)
          )
            continue;
          if (
            typeScript.isStringLiteral(owner.name) &&
            getObjectProperty(owner.initializer, 'recipeStages')
          )
            builders.add(owner.name.text);
          const variants = getObjectProperty(owner.initializer, 'variants');
          if (!variants || !typeScript.isArrayLiteralExpression(variants)) continue;
          for (const variant of variants.elements) {
            if (!typeScript.isObjectLiteralExpression(variant)) continue;
            const relationship = getObjectProperty(variant, 'relationship');
            const entry = getObjectProperty(variant, 'package');
            const name = getObjectProperty(variant, 'exportName');
            if (
              relationship &&
              typeScript.isStringLiteral(relationship) &&
              relationship.text === 'tiled-builder' &&
              entry &&
              typeScript.isStringLiteral(entry) &&
              name &&
              typeScript.isStringLiteral(name)
            )
              builders.add(`${entry.text}:${name.text}`);
          }
        }
      }
    }
  }
  return builders;
}

function getImportedOrigins(file, text, resolveImports) {
  const origins = new Map();
  const namespaces = new Map();
  const tree = typeScript.createSourceFile(file, text, typeScript.ScriptTarget.Latest);
  function addOrigin(name, imports) {
    const origin = imports?.get(name);
    if (!origin) return;
    if (!origins.has(name)) origins.set(name, new Set());
    origins.get(name).add(origin);
  }
  for (const statement of tree.statements) {
    if (
      !typeScript.isImportDeclaration(statement) ||
      !typeScript.isStringLiteral(statement.moduleSpecifier)
    )
      continue;
    const bindings = statement.importClause?.namedBindings;
    if (!bindings) continue;
    const imports = resolveImports(file, statement.moduleSpecifier.text);
    if (!imports) continue;
    if (typeScript.isNamespaceImport(bindings)) namespaces.set(bindings.name.text, imports);
    else
      for (const item of bindings.elements)
        addOrigin((item.propertyName ?? item.name).text, imports);
  }
  function visit(node) {
    if (typeScript.isPropertyAccessExpression(node) && typeScript.isIdentifier(node.expression))
      addOrigin(node.name.text, namespaces.get(node.expression.text));
    typeScript.forEachChild(node, visit);
  }
  if (namespaces.size) visit(tree);
  return origins;
}

function collectSpecs(specFiles, originsByName, resolveImports) {
  const specsByOrigin = new Map();
  for (const [file, text] of [...specFiles].sort(([left], [right]) => compareText(left, right))) {
    if (!SPEC_SUFFIX.test(file)) continue;
    const project = /\.node\.spec\.[jt]s$/.test(file) ? 'node' : 'headless';
    const matches = new Set();
    let imported;
    for (const name of getWords(text)) {
      const origins = originsByName.get(name);
      if (!origins) continue;
      if (origins.size > 1) imported ??= getImportedOrigins(file, text, resolveImports);
      const importedOrigins = imported?.get(name);
      for (const origin of origins)
        if (!importedOrigins || importedOrigins.has(origin)) matches.add(origin);
    }
    for (const origin of matches) {
      if (!specsByOrigin.has(origin)) specsByOrigin.set(origin, []);
      specsByOrigin.get(origin).push({file, project});
    }
  }
  return specsByOrigin;
}

function getCatalogReference(cells, packageName, hasCpuFunction) {
  const [entry, exports, reference, cpuFunction] = cells;
  if (!entry || !exports || !reference) return [];
  const entryName = entry.children.find(token => token.type === 'code_inline')?.content;
  const destination = reference.children.find(token => token.type === 'link_open')?.attrGet('href');
  if (!entryName || !destination || !/^(?:\.\/[^#]+\.md)?#.+$/.test(destination)) return [];
  const packageEntry = entryName === '.' ? packageName : `${packageName}/${entryName}`;
  const target = destination.startsWith('#')
    ? CATALOG_FILE + destination
    : path.posix.join(REFERENCE_ROOT, destination);
  return [...exports.children, ...(hasCpuFunction ? (cpuFunction?.children ?? []) : [])]
    .filter(token => token.type === 'code_inline')
    .map(token => [`${packageEntry}:${token.content}`, target]);
}

function collectReferences(referenceFiles, packageName, names) {
  const catalog = new Map();
  const browse = new Map();
  const headings = new Map();
  for (const [file, content] of [...referenceFiles].sort(([left], [right]) =>
    compareText(left, right)
  )) {
    let body = content.replace(/^---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/, '');
    // Rejoin separated catalog rows whose first column is a code-formatted entry suffix.
    if (file === CATALOG_FILE)
      body = body.replace(
        /^(\|[^\r\n]*\r?\n)(?:[ \t]*\r?\n)+(?=\|[ \t]*`[^`\r\n]+`[ \t]*\|)/gm,
        '$1'
      );
    const lines = body.split(/\r?\n/);
    const generatedLines = new Set();
    let generated = false;
    for (const [line, text] of lines.entries()) {
      if (/^\s*\{\/\* parameters: /u.test(text)) generated = true;
      if (generated) generatedLines.add(line);
      if (/^\s*\{\/\* \/parameters \*\/\}/u.test(text)) generated = false;
    }

    const tokens = markdown.parse(body, {});
    const slugger = new GithubSlugger();
    let section;
    let tableReferences;
    let hasCpuFunction = false;
    let cells = [];
    for (const [index, token] of tokens.entries()) {
      if (token.type === 'heading_open') {
        const heading = tokens[index + 1].children
          .filter(inline => inline.type === 'text' || inline.type === 'code_inline')
          .map(inline => inline.content)
          .join('');
        const anchor = slugger.slug(heading);
        if (token.tag === 'h1' || token.tag === 'h2') section = heading;
        if (generatedLines.has(token.map[0])) continue;
        for (const name of getWords(heading)) {
          if (!names.has(name)) continue;
          if (!headings.has(name)) headings.set(name, []);
          headings.get(name).push({target: `${file}#${anchor}`, exact: name === heading});
        }
      }
      if (file !== CATALOG_FILE) continue;
      if (token.type === 'table_open') tableReferences = undefined;
      if (token.type === 'tr_open') cells = [];
      if (token.type === 'inline' && ['th_open', 'td_open'].includes(tokens[index - 1]?.type))
        cells.push(token);
      if (token.type !== 'tr_close') continue;
      if (tokens[index + 1]?.type === 'thead_close') {
        const [entry, exports, reference, details] = cells.map(cell => cell.content);
        if (entry !== 'Entry' || exports !== 'Exports' || reference !== 'Reference') continue;
        hasCpuFunction = details === 'Pure CPU function';
        if (section === 'Public class reference targets' && (cells.length === 3 || hasCpuFunction))
          tableReferences = catalog;
        if (section === 'Find an operation' && details === 'Input or calculation')
          tableReferences = browse;
      } else if (tableReferences) {
        for (const [identity, target] of getCatalogReference(cells, packageName, hasCpuFunction))
          if (!tableReferences.has(identity)) tableReferences.set(identity, target);
      }
    }
  }
  return {catalog: new Map([...browse, ...catalog]), headings};
}

function collectRows({analysisManifest, sourceFiles, specFiles, referenceFiles}) {
  const packageName = analysisManifest.name ?? '@luma-contributors/analysis';
  const sourceTrees = new Map(
    [...sourceFiles].map(([file, text]) => [
      file,
      typeScript.createSourceFile(file, text, typeScript.ScriptTarget.Latest)
    ])
  );
  const resolvers = createSourceResolvers(sourceTrees);
  const {inventory, publicSourceTargets, getExports} = createPublicSourceInventory({
    analysisManifest,
    sourceRoot: SOURCE_ROOT,
    sourceTrees,
    ...resolvers
  });
  const declarations = collectDeclarations(sourceTrees);
  const catalogBuilders = collectCatalogBuilders(sourceTrees);
  const entries = new Map(
    [...new Set([...publicSourceTargets.values()].flatMap(targets => [...targets]))]
      .sort(compareText)
      .map(entry => [entry, []])
  );
  const exports = inventory.filter(({entryPoint, exportName, declaration}) => {
    const kind = declarations.get(declaration)?.kind;
    return kind === 'function'
      ? /^add\w+$/.test(exportName) && catalogBuilders.has(`${entryPoint}:${exportName}`)
      : Boolean(kind);
  });
  const originsByName = new Map();
  for (const {exportName, declaration} of exports) {
    for (const spelling of [exportName, declarations.get(declaration).name]) {
      if (!originsByName.has(spelling)) originsByName.set(spelling, new Set());
      originsByName.get(spelling).add(declaration);
    }
  }
  const publicExports = new Map();
  for (const {entryPoint, exportName, declaration} of inventory) {
    if (!publicExports.has(entryPoint)) publicExports.set(entryPoint, new Map());
    publicExports.get(entryPoint).set(exportName, declaration);
  }
  const specsByOrigin = collectSpecs(specFiles, originsByName, (from, specifier) => {
    const target = resolvers.resolveModule(from, specifier);
    return target ? getExports(target) : publicExports.get(specifier);
  });
  const {catalog, headings} = collectReferences(referenceFiles, packageName, originsByName);
  for (const {entryPoint, exportName, declaration} of exports) {
    const {file, name, kind} = declarations.get(declaration);
    const candidates = headings.get(exportName) ?? headings.get(name) ?? [];
    const reference =
      catalog.get(`${entryPoint}:${exportName}`) ??
      (candidates.find(heading => heading.exact) ?? candidates[0])?.target;
    const stem = path.posix.basename(file).replace(SOURCE_SUFFIX, '');
    const mismatch =
      (kind === 'producer' || kind === 'operation class') &&
      stem.replaceAll('-', '').toLowerCase() !== name.toLowerCase();
    entries.get(entryPoint).push({
      exportName,
      declaration,
      file,
      name,
      specs: specsByOrigin.get(declaration) ?? [],
      reference,
      mismatch
    });
  }
  return {entries, packageName};
}

/** Build the map from repository-relative paths and file contents. */
export function renderSourceMap(input) {
  const {entries, packageName} = collectRows(input);
  const mismatches = new Map(
    [...entries.values()].flatMap(rows =>
      rows.filter(row => row.mismatch).map(row => [row.declaration, row])
    )
  );
  const link = (label, file) => `[${label}](../${file})`;
  const lines = [
    '# Analysis source map',
    '',
    '<!-- Generated by scripts/generate-source-map.mjs. -->',
    '',
    'Regenerate with `node scripts/generate-source-map.mjs`. Check with `node scripts/generate-source-map.mjs --check`.',
    '',
    'Spec counts use whole-name mentions and resolve named and namespace imports for shared spellings. A mention is a lead for finding evidence.',
    'The first three paths are shown in path order, with project labels based on filename suffixes.',
    'References prefer the qualified catalog target, then a heading that names the export or its defining declaration.',
    '',
    '## Class names and defining file stems',
    ''
  ];
  for (const {name, file} of [...mismatches.values()].sort(
    (left, right) => compareText(left.name, right.name) || compareText(left.file, right.file)
  ))
    lines.push(`- \`${name}\` → ${link(`\`${path.posix.basename(file)}\``, file)}`);
  if (!mismatches.size) lines.push('All listed class names match their defining file stems.');

  function renderRows(rows) {
    lines.push('', '| Export | Defining file | Specs | Reference |', '| --- | --- | --- | --- |');
    for (const {exportName, file, specs, reference} of rows.sort(
      (left, right) =>
        compareText(left.exportName, right.exportName) || compareText(left.file, right.file)
    )) {
      const specLinks = specs
        .slice(0, 3)
        .map(({file, project}) => `${link(`\`${file}\``, file)} (${project})`);
      const evidence = specs.length ? `${specs.length} · ${specLinks.join('<br>')}` : '**No spec**';
      const section = reference ? link('Reference', reference) : '**No reference**';
      lines.push(`| \`${exportName}\` | ${link(`\`${file}\``, file)} | ${evidence} | ${section} |`);
    }
  }

  for (const [entry, rows] of entries) {
    lines.push('', `## \`${entry}\``);
    if (!rows.length) {
      lines.push('', 'No producer, recipe, operation form or CPU compute export.');
    } else if (entry === `${packageName}/gpu-spatial-analysis`) {
      const subjects = new Map(SPATIAL_SUBJECTS.map(([subject]) => [subject, []]));
      for (const row of rows) subjects.get(getSpatialSubject(row.file)).push(row);
      for (const [subject, subjectRows] of subjects) {
        if (!subjectRows.length) continue;
        lines.push('', `### ${subject}`);
        renderRows(subjectRows);
      }
    } else {
      renderRows(rows);
    }
  }
  return `${lines.join('\n')}\n`;
}

function readFiles(root, directory, suffix) {
  const files = new Map();
  function readDirectory(relativeDirectory) {
    for (const entry of readdirSync(path.join(root, relativeDirectory), {withFileTypes: true})) {
      const file = `${relativeDirectory}/${entry.name}`;
      if (entry.isDirectory()) readDirectory(file);
      if (entry.isFile() && suffix.test(entry.name))
        files.set(file, readFileSync(path.join(root, file), 'utf8'));
    }
  }
  readDirectory(directory);
  return files;
}

function main(arguments_) {
  const check = arguments_[0] === '--check';
  if (arguments_.length !== Number(check)) {
    console.error('Usage: node scripts/generate-source-map.mjs [--check]');
    return 2;
  }
  const root = fileURLToPath(new URL('../', import.meta.url));
  const rendered = renderSourceMap({
    analysisManifest: JSON.parse(
      readFileSync(path.join(root, 'modules/analysis/package.json'), 'utf8')
    ),
    sourceFiles: readFiles(root, SOURCE_ROOT, SOURCE_SUFFIX),
    specFiles: readFiles(root, TEST_ROOT, SPEC_SUFFIX),
    referenceFiles: readFiles(root, REFERENCE_ROOT, /\.md$/)
  });
  const output = path.join(root, OUTPUT_FILE);
  if (!check) {
    writeFileSync(output, rendered);
    return 0;
  }
  if (existsSync(output) && readFileSync(output, 'utf8') === rendered) return 0;
  console.error(`${OUTPUT_FILE} is stale. Run node scripts/generate-source-map.mjs.`);
  return 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url))
  process.exitCode = main(process.argv.slice(2));
