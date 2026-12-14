// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Extracts the user-facing operations of @luma-contributors/analysis into
// src/catalog/generated/inventory.json, using the TypeScript compiler API.
//
// Usage (from the website directory, Node 22.6+):
//   node --experimental-strip-types scripts/extract-inventory.ts
//
// An export is user-facing when it is a non-abstract class named GPU*, a function named
// add*Recipe / add*ToGraph / create* / make*, or any class or function listed as an operator in the
// spatial-analysis ontology. Analysis-core internals (kernels, contracts, graph support,
// ring assembly), low-level helpers, WGSL builders, types and constants are skipped unless
// the export is a catalog operator or an explicitly listed public core helper.
// Eligible declarations without qualified metadata fail extraction after actual re-exports are
// deduplicated. Function overloads are retained, including literal mode discriminants.
//
// Classes derived from GPUContributorOperation or CPUAnalysisOperation and factories returning
// those types are attached to their owners through the catalog's qualified graph-form relationships.
// This also covers direct AnalysisCommandOperation subclasses that bind graph state.

import {existsSync, readdirSync, readFileSync, statSync, writeFileSync, mkdirSync} from 'node:fs';
import {dirname, join, relative, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import ts from 'typescript';
import {build} from 'esbuild';
import type {CatalogAnalysisMetadata, CatalogOperationForms} from '../src/catalog/analysis-metadata';
import type {GPUAnalysisOperator} from '../../modules/analysis/src/gpu-spatial-analysis/ontology/index';

// The extracted operations use domain verbs rather than create/make. Their word arithmetic,
// selection-expression builders and upload helpers remain implementation building blocks.
const WIDE_NUMERIC_HELPER_FILE_PATTERN =
  /\/column-profile\/(?:gpu-wide-numeric-scan|wide-numeric-gpu-|numeric-narrowing-diagnostics)/;

const websiteDirectory = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repositoryRoot = resolve(websiteDirectory, '..');
const analysisSource = join(repositoryRoot, 'modules/analysis/src');
const packageName = '@luma-contributors/analysis';
const lensesSource = join(repositoryRoot, 'modules/lenses/src');
const LENS_SELECTION_ENTRY_POINT = {
  importPath: '@luma-contributors/lenses/computation-views',
  file: join(lensesSource, 'computation-views/index.ts'),
  symbol: 'GPUCrossfilterMaskBackend'
};
// Explicit host helpers whose names do not match the factory convention.
const PUBLIC_HOST_HELPERS = new Set([
  `${packageName}/analysis-core:validateGPURepresentationDescriptor`,
  `${packageName}/analysis-core:validateGPURepresentationFrameCompatibility`,
  `${packageName}/geospatial-analysis:exportGeoArrowResult`,
  `${packageName}/gpu-network:prepareOvertureTransportationExtract`,
  `${packageName}/gpu-network:prepareOvertureTransportationRouting`,
  `${packageName}/raster-analysis:planRasterWindows`
]);
// These qualified core helpers publish a single product instead of a record of outputs.
const PUBLIC_CORE_HELPER_PRODUCTS = new Map([
  [`${packageName}/geospatial-analysis:exportGeoArrowResult`, 'file'],
  [`${packageName}/gpu-terrain:createGPUTerrainRunoffCMAESModel`, 'addModelNodes'],
  [`${packageName}/raster-analysis:makeGPURasterBand`, 'band']
]);

export type InventoryProp = {name: string; type: string; optional: boolean; jsdoc: string};
export type InventoryContract = {
  propsType: string | null;
  props: InventoryProp[];
  /** Fields from an output/outputs prop type or the function return type. */
  outputs: InventoryProp[];
  mode?: {values: string[]; optional: boolean};
};
type InventoryOutputs = Pick<InventoryContract, 'outputs'> & {
  /** True when output fields were extracted or the signature declares no outputs. */
  outputsExtracted: boolean;
};
type ExtractedInventoryContract = InventoryContract & InventoryOutputs;
type DocumentationPage = {slug: string; text: string};
type InventoryOntology = {
  capability: string;
  domain: string;
  stage: string;
  inputs: string[];
  outputs: string[];
};
type InventorySymbol = CatalogAnalysisMetadata &
  InventoryOutputs &
  Partial<CatalogOperationForms> & {
    symbol: string;
    kind: 'class' | 'function' | 'recipe';
    importPath: string;
    sourceFile: string;
    directory: string;
    propsType: string | null;
    props: InventoryProp[];
    overloads?: ExtractedInventoryContract[];
    summary: string;
    docsSlug: string | null;
    lensScenarios: string[];
    ontology: InventoryOntology | null;
  };

const FUNCTION_NAME_PATTERN = /^(add\w+Recipe|add\w+ToGraph|create[A-Z]\w*|make[A-Z]\w*)$/;
const LOW_LEVEL_PATTERN = /(Wgsl|WGSL|Shader|Kernel|Descriptor|Annotation|Ref$|Validator|Hash)/;
const REFERENCE_ROW_PATTERN = /^\| `([^`]+)` \| (.+?) \| \[[^\]]+\]\(([^)]+)\) \|/gm;
const EXPORT_NAME_PATTERN = /`(\w+)`/g;
const MAX_TYPE_LENGTH = 60;
const MAX_JSDOC_LENGTH = 70;
const MAX_LENS_SCENARIOS = 3;
const MAX_CONTENT_LENS_MATCHES = 3;
const RENAMED_OPERATOR_SCENARIOS = new Map([
  ['GPUDBSCAN', {recordedName: 'GPUSpatialClustering', id: 'gpu-spatial-analysis.spatial-clustering'}],
  [
    'GPUHDBSCAN',
    {
      recordedName: 'GPUHierarchicalDensityClustering',
      id: 'gpu-spatial-analysis.hierarchical-density-clustering'
    }
  ],
  ['GPUKeyLookup', {recordedName: 'GPUKeyJoin', id: 'gpu-dataframe.key-join'}],
  [
    'GPUPycnophylacticInterpolation',
    {recordedName: 'GPUPycnophylactic', id: 'gpu-spatial-analysis.pycnophylactic'}
  ]
]);

function listEntryPoints(): {importPath: string; file: string}[] {
  const packageJson = JSON.parse(
    readFileSync(join(repositoryRoot, 'modules/analysis/package.json'), 'utf8')
  ) as {exports: Record<string, {import: string}>};
  const entryPoints: {importPath: string; file: string}[] = [];
  for (const [exportKey, target] of Object.entries(packageJson.exports)) {
    const importPath = exportKey === '.' ? packageName : `${packageName}/${exportKey.slice(2)}`;
    const file = join(analysisSource, target.import.slice('./dist/'.length).replace(/\.js$/, '.ts'));
    if (existsSync(file)) entryPoints.push({importPath, file});
  }
  entryPoints.push(LENS_SELECTION_ENTRY_POINT);
  return entryPoints;
}

type OperationFormKind = 'gpu' | 'cpu';

function getModuleExports(checker: ts.TypeChecker, sourceFile: ts.SourceFile | undefined) {
  const moduleSymbol = sourceFile && checker.getSymbolAtLocation(sourceFile);
  return moduleSymbol ? checker.getExportsOfModule(moduleSymbol) : [];
}

function resolveExport(checker: ts.TypeChecker, symbol: ts.Symbol): ts.Symbol {
  return symbol.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(symbol) : symbol;
}

/** Follow extends clauses through the actual class symbols, including aliases and intermediates. */
function getOperationClassKind(
  checker: ts.TypeChecker,
  declaration: ts.ClassLikeDeclaration,
  bases: ReadonlyMap<ts.Symbol, OperationFormKind>
): OperationFormKind | undefined {
  const visited = new Set<ts.ClassLikeDeclaration>();
  let current: ts.ClassLikeDeclaration | undefined = declaration;
  while (current && !visited.has(current)) {
    visited.add(current);
    const base: ts.ExpressionWithTypeArguments | undefined = current.heritageClauses?.find(
      clause => clause.token === ts.SyntaxKind.ExtendsKeyword
    )?.types[0];
    if (!base) return undefined;
    const reference: ts.Symbol | undefined = checker.getSymbolAtLocation(base.expression);
    const target = reference && resolveExport(checker, reference);
    if (target && bases.has(target)) return bases.get(target);
    const symbol: ts.Symbol | undefined =
      target && (target.flags & ts.SymbolFlags.Class) !== 0
        ? target
        : checker.getTypeAtLocation(base.expression).getSymbol();
    if (!symbol) return undefined;
    const kind = bases.get(symbol);
    if (kind) return kind;
    current = symbol.declarations?.find(ts.isClassLike);
  }
  return undefined;
}

export function getOperationFormKind(
  checker: ts.TypeChecker,
  declaration: ts.ClassDeclaration | ts.FunctionDeclaration,
  bases: ReadonlyMap<ts.Symbol, OperationFormKind>
): OperationFormKind | undefined {
  if (ts.isClassDeclaration(declaration)) return getOperationClassKind(checker, declaration, bases);

  let kind: OperationFormKind | undefined;
  for (const signature of checker.getTypeAtLocation(declaration).getCallSignatures()) {
    const symbol = checker.getReturnTypeOfSignature(signature).getSymbol();
    if (!symbol) return undefined;
    const returnedClass = symbol.declarations?.find(ts.isClassLike);
    const returnedKind =
      bases.get(symbol) ?? (returnedClass && getOperationClassKind(checker, returnedClass, bases));
    if (!returnedKind || (kind && kind !== returnedKind)) return undefined;
    kind = returnedKind;
  }
  return kind;
}

function getOperationFormBases(program: ts.Program, checker: ts.TypeChecker) {
  const coreFile = join(analysisSource, 'analysis-core/index.ts');
  const operationFile = join(analysisSource, 'analysis-core/operations/cpu-analysis-operation.ts');
  const bases = new Map<ts.Symbol, OperationFormKind>();
  for (const [kind, name, file] of [
    ['gpu', 'GPUContributorOperation', coreFile],
    ['gpu', 'AnalysisCommandOperation', operationFile],
    ['cpu', 'CPUAnalysisOperation', operationFile]
  ] as const) {
    const exported = getModuleExports(
      checker,
      file ? program.getSourceFile(file) : undefined
    ).find(symbol => symbol.name === name);
    if (!exported) throw new Error(`Inventory cannot resolve graph operation base ${name}`);
    bases.set(resolveExport(checker, exported), kind);
  }
  return bases;
}

function listFilesRecursive(
  directory: string,
  extension: string,
  skipDirectories: string[] = []
): string[] {
  const files: string[] = [];
  for (const name of readdirSync(directory)) {
    const path = join(directory, name);
    if (statSync(path).isDirectory()) {
      if (!skipDirectories.includes(name))
        files.push(...listFilesRecursive(path, extension, skipDirectories));
    } else if (name.endsWith(extension)) {
      files.push(path);
    }
  }
  return files;
}

function summarizeText(text: string, maxLength: number): string {
  const firstSentence =
    text
      .replace(/\s+/g, ' ')
      .trim()
      .split(/(?<=\.)\s/)[0] ?? '';
  return firstSentence.length > maxLength
    ? `${firstSentence.slice(0, maxLength - 1)}…`
    : firstSentence;
}

async function readAnalysisLibrary(): Promise<
  typeof import('../src/catalog/analysis-metadata') & {
    getGPUAnalysisCapabilityCatalog: typeof import('../../modules/analysis/src/gpu-spatial-analysis/ontology/index')['getGPUAnalysisCapabilityCatalog'];
    getGPUAnalysisOperatorCatalog: typeof import('../../modules/analysis/src/gpu-spatial-analysis/ontology/index')['getGPUAnalysisOperatorCatalog'];
  }
> {
  const bundled = await build({
    stdin: {
      contents: `export * from './src/catalog/analysis-metadata.ts';
        export {getGPUAnalysisOperatorCatalog, getGPUAnalysisCapabilityCatalog} from '../modules/analysis/src/gpu-spatial-analysis/ontology/index.ts';`,
      resolveDir: websiteDirectory
    },
    bundle: true,
    platform: 'node',
    format: 'esm',
    write: false
  });
  return import(
    `data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`
  );
}

function getDocumentationSlug(path: string): string {
  return path.replace(/\.md$/, '').replace(/\/README$/, '');
}

function readDocumentationPages(): {slugs: string[]; pages: DocumentationPage[]} {
  const docsRoot = join(repositoryRoot, 'docs');
  const pages = listFilesRecursive(join(docsRoot, 'api'), '.md').map(file => ({
    slug: getDocumentationSlug(relative(docsRoot, file)),
    text: readFileSync(file, 'utf8')
  }));
  return {slugs: pages.map(page => page.slug).sort(), pages};
}

function getQualifiedReferencePages(catalog: string): Map<string, string> {
  const pages = new Map<string, string>();
  // Qualified tables put a Markdown reference link after the entry suffix and export names.
  const referenceRows = catalog.matchAll(REFERENCE_ROW_PATTERN);
  for (const [, entry, exports, target] of referenceRows) {
    const importPath = entry === '.' ? packageName : `${packageName}/${entry}`;
    const [page] = target.split('#');
    const slug = getDocumentationSlug(join('api', page || 'analysis-catalog.md'));
    for (const [, name] of exports.matchAll(EXPORT_NAME_PATTERN)) {
      const identity = `${importPath}:${name}`;
      // The dedicated prose tables precede the browse index when an export appears in both.
      if (!pages.has(identity)) pages.set(identity, slug);
    }
  }
  return pages;
}

function getScoredDocumentationSlug(name: string, pages: DocumentationPage[]): string | null {
  const pattern = new RegExp(`\\b${name}\\b`, 'g');
  const scores = pages
    .map(page => ({slug: page.slug, count: (page.text.match(pattern) ?? []).length}))
    .filter(({count}) => count > 0)
    .map(({slug, count}) => ({
      slug,
      score: count - (/catalog|cross-reference|^api$/.test(slug) ? 1000 : 0)
    }))
    .sort((left, right) => right.score - left.score || left.slug.localeCompare(right.slug));
  return scores[0]?.slug ?? null;
}

function readLensScenarios(): {ids: string[]; records: {id: string; text: string}[]} {
  const directory = join(repositoryRoot, 'docs/lens-records');
  const records = readdirSync(directory)
    .filter(name => name.endsWith('.json') && statSync(join(directory, name)).isFile())
    .map(name => ({
      id: name.replace(/\.json$/, ''),
      text: readFileSync(join(directory, name), 'utf8')
    }));
  return {ids: records.map(record => record.id).sort(), records};
}

/** Resolves the object contract behind a generic constructor parameter. */
export function resolveInventoryParameterType(checker: ts.TypeChecker, type: ts.Type): ts.Type {
  const visited = new Set<ts.Type>();
  while ((type.flags & ts.TypeFlags.TypeParameter) !== 0 && !visited.has(type)) {
    visited.add(type);
    const constraint = checker.getBaseConstraintOfType(type);
    if (!constraint) break;
    type = constraint;
  }
  return checker.getNonNullableType(type);
}

function formatType(checker: ts.TypeChecker, type: ts.Type): string {
  const text = checker
    .typeToString(
      type,
      undefined,
      ts.TypeFormatFlags.NoTruncation | ts.TypeFormatFlags.UseAliasDefinedOutsideCurrentScope
    )
    .replace(/\s+/g, ' ');
  return text.length > MAX_TYPE_LENGTH ? `${text.slice(0, MAX_TYPE_LENGTH - 1)}…` : text;
}

function listObjectFields(checker: ts.TypeChecker, type: ts.Type, location: ts.Node): InventoryProp[] {
  const fields: InventoryProp[] = [];
  const members = type.isUnion() ? type.types : [type];
  const seen = new Set<string>();
  for (const member of members) {
    if (!(member.flags & ts.TypeFlags.Object || member.isIntersection())) continue;
    if (checker.getSignaturesOfType(member, ts.SignatureKind.Call).length > 0) continue;
    for (const property of checker.getPropertiesOfType(member)) {
      if (property.name.startsWith('__@') || seen.has(property.name)) continue;
      const propertyFile = property.declarations?.[0]?.getSourceFile().fileName ?? '';
      if (propertyFile.includes('node_modules') || propertyFile.includes('lib.')) continue;
      seen.add(property.name);
      const combinedProperty = checker.getPropertyOfType(type, property.name) ?? property;
      fields.push({
        name: property.name,
        type: formatType(checker, checker.getTypeOfSymbolAtLocation(combinedProperty, location)),
        optional: (combinedProperty.flags & ts.SymbolFlags.Optional) !== 0,
        jsdoc: summarizeText(
          ts.displayPartsToString(property.getDocumentationComment(checker)),
          MAX_JSDOC_LENGTH
        )
      });
    }
  }
  return fields;
}

/** Reads named outputs and distinguishes unknown fields from a declared absence of outputs. */
export function resolveOutputs(
  checker: ts.TypeChecker,
  isClass: boolean,
  parameter: ts.Symbol | undefined,
  signature: ts.Signature,
  location: ts.Node,
  returnedProductName?: string
): InventoryOutputs {
  const parameters = isClass ? (parameter ? [parameter] : []) : signature.getParameters();
  const parameterTypes = parameters.map(parameter =>
    resolveInventoryParameterType(checker, checker.getTypeOfSymbolAtLocation(parameter, location))
  );
  const propOutputs = parameterTypes.flatMap(parameterType => {
    const outputProp =
      checker.getPropertyOfType(parameterType, 'outputs') ??
      checker.getPropertyOfType(parameterType, 'output');
    if (!outputProp) return [];
    const outputType = resolveInventoryParameterType(
      checker,
      checker.getTypeOfSymbolAtLocation(outputProp, location)
    );
    return listObjectFields(checker, outputType, location);
  });
  if (isClass) return {outputs: propOutputs, outputsExtracted: propOutputs.length > 0};

  let returnType = checker.getReturnTypeOfSignature(signature);
  if (returnType.symbol?.name === 'Promise')
    returnType = checker.getTypeArguments(returnType as ts.TypeReference)[0] ?? returnType;
  if (returnedProductName) {
    return {
      outputs: [
        {name: returnedProductName, type: formatType(checker, returnType), optional: false, jsdoc: ''}
      ],
      outputsExtracted: true
    };
  }
  // Recipe return fields also describe allocated products and metadata.
  const returnedOutputs = listObjectFields(checker, returnType, location);
  if (returnedOutputs.length > 0) return {outputs: returnedOutputs, outputsExtracted: true};
  if (propOutputs.length > 0) return {outputs: propOutputs, outputsExtracted: true};

  const returnTypes = returnType.isUnion() ? returnType.types : [returnType];
  const returnsNothing = returnTypes.every(
    type => (type.flags & (ts.TypeFlags.Void | ts.TypeFlags.Undefined)) !== 0
  );
  const outputName = /^(?:outputs?(?:$|[A-Z_])|destinations?$)/;
  const outputsExtracted =
    returnsNothing &&
    !parameters.some(parameter => outputName.test(parameter.name)) &&
    !parameterTypes.some(type =>
      (type.isUnion() ? type.types : [type]).some(member =>
        checker.getPropertiesOfType(member).some(property => outputName.test(property.name))
      )
    );
  return {outputs: [], outputsExtracted};
}

export async function extractInventory(operatorsOverride?: readonly GPUAnalysisOperator[]) {
  const entryPoints = listEntryPoints();
  const configFile = ts.readConfigFile(join(repositoryRoot, 'tsconfig.json'), ts.sys.readFile);
  const parsed = ts.parseJsonConfigFileContent(configFile.config, ts.sys, repositoryRoot);
  const program = ts.createProgram({
    rootNames: entryPoints.map(entryPoint => entryPoint.file),
    options: {...parsed.options, noEmit: true, plugins: undefined}
  });
  const checker = program.getTypeChecker();
  const operationFormBases = getOperationFormBases(program, checker);
  const library = await readAnalysisLibrary();
  const operators = operatorsOverride ?? library.getGPUAnalysisOperatorCatalog();
  const operatorByIdentity = new Map(
    operators.map(operator => [`${operator.package}:${operator.exportName}`, operator])
  );
  const ambiguousNames = new Set(
    operators
      .filter(operator =>
        operators.some(
          other => other.exportName === operator.exportName && other.package !== operator.package
        )
      )
      .map(operator => operator.exportName)
  );
  const capabilities = new Map(
    library.getGPUAnalysisCapabilityCatalog().map(capability => [capability.id, capability])
  );
  const ontologyByOperator = new Map(
    operators.map(operator => [
      `${operator.package}:${operator.exportName}`,
      {
        capability: operator.primaryCapability,
        domain: capabilities.get(operator.primaryCapability)?.domain ?? operator.package,
        stage:
          capabilities.get(operator.primaryCapability)?.stage ?? operator.role ?? 'unspecified',
        inputs: [
          ...library.getCatalogAnalysisMetadata(operator.exportName, operator.package).dataKinds
            .input
        ],
        outputs: [
          ...library.getCatalogAnalysisMetadata(operator.exportName, operator.package).dataKinds
            .output
        ]
      }
    ])
  );
  const documentation = readDocumentationPages();
  const documentationSlugs = new Set(documentation.slugs);
  const documentationCatalog = documentation.pages.find(
    page => page.slug === 'api/analysis-catalog'
  );
  if (!documentationCatalog) throw new Error('Missing docs/api/analysis-catalog.md');
  const referencePages = getQualifiedReferencePages(documentationCatalog.text);
  const lensScenarios = readLensScenarios();

  const resolveProps = (
    parameter: ts.Symbol | undefined,
    location: ts.Node
  ): Pick<InventoryContract, 'propsType' | 'props' | 'mode'> => {
    if (!parameter) return {propsType: null, props: []};
    const declaredType = checker.getTypeOfSymbolAtLocation(parameter, location);
    const parameterType = resolveInventoryParameterType(checker, declaredType);
    const declaration = parameter.valueDeclaration;
    const typeNode = declaration && ts.isParameter(declaration) ? declaration.type : undefined;
    const propsType = typeNode && (declaredType.flags & ts.TypeFlags.TypeParameter) === 0
      ? typeNode.getText().replace(/\s+/g, ' ').slice(0, MAX_TYPE_LENGTH)
      : formatType(checker, parameterType);
    const props: InventoryProp[] = [];
    let mode: InventoryContract['mode'];
    // Unions (for example discriminated option sets) contribute every member's props; a prop that
    // is missing from some member is reported as optional.
    const members = parameterType.isUnion() ? parameterType.types : [parameterType];
    const merged = new Map<string, {property: ts.Symbol; count: number; optional: boolean}>();
    for (const member of members) {
      if (!(member.flags & ts.TypeFlags.Object || member.isIntersection())) continue;
      for (const property of checker.getPropertiesOfType(member)) {
        if (property.name.startsWith('__@')) continue;
        const propertyFile = property.declarations?.[0]?.getSourceFile().fileName ?? '';
        if (propertyFile.includes('node_modules')) continue;
        const entry = merged.get(property.name);
        if (entry) {
          entry.count += 1;
          entry.optional ||= (property.flags & ts.SymbolFlags.Optional) !== 0;
        } else {
          merged.set(property.name, {
            property,
            count: 1,
            optional: (property.flags & ts.SymbolFlags.Optional) !== 0
          });
        }
      }
    }
    for (const {property, count, optional} of merged.values()) {
      // A union's first arm may explicitly forbid this port with `never`; read the combined
      // symbol so the catalog retains the usable type and documentation from the other arm.
      const combinedProperty = checker.getPropertyOfType(parameterType, property.name) ?? property;
      const propertyType = checker.getTypeOfSymbolAtLocation(combinedProperty, location);
      const isOptional = optional || count < members.length;
      if (property.name === 'mode') {
        const nonNullableType = checker.getNonNullableType(propertyType);
        const modeTypes = nonNullableType.isUnion() ? nonNullableType.types : [nonNullableType];
        if (modeTypes.every(modeType => modeType.isStringLiteral()))
          mode = {values: modeTypes.map(modeType => modeType.value), optional: isOptional};
      }
      props.push({
        name: property.name,
        type: formatType(checker, propertyType),
        optional: isOptional,
        jsdoc: summarizeText(
          ts.displayPartsToString(combinedProperty.getDocumentationComment(checker)),
          MAX_JSDOC_LENGTH
        )
      });
    }
    return {propsType, props, ...(mode ? {mode} : {})};
  };

  // Functions whose options are not a single props object: report every parameter by name and
  // flatten object-typed parameters as dotted names such as \`options.scale\`.
  const resolveParameterProps = (signature: ts.Signature, location: ts.Node): InventoryProp[] => {
    const props: InventoryProp[] = [];
    for (const parameter of signature.getParameters()) {
      if (/^(device|graph|commandGraph)$/.test(parameter.name)) continue;
      const declaration = parameter.valueDeclaration;
      const optional =
        !!declaration &&
        ts.isParameter(declaration) &&
        (!!declaration.questionToken || !!declaration.initializer);
      const parameterType = checker.getNonNullableType(
        checker.getTypeOfSymbolAtLocation(parameter, location)
      );
      props.push({
        name: parameter.name,
        type: formatType(checker, parameterType),
        optional,
        jsdoc: ''
      });
      const isPlainObject =
        (parameterType.flags & ts.TypeFlags.Object) !== 0 &&
        checker.getSignaturesOfType(parameterType, ts.SignatureKind.Call).length === 0 &&
        parameterType.symbol?.name !== 'Float32Array' &&
        !checker.isArrayLikeType(parameterType);
      if (!isPlainObject) continue;
      for (const field of resolveProps(parameter, location).props)
        props.push({...field, name: `${parameter.name}.${field.name}`});
    }
    return props;
  };

  const symbols = new Map<string, Omit<InventorySymbol, keyof CatalogAnalysisMetadata>>();
  const operationForms = new Map<string, {kind: OperationFormKind; target: ts.Symbol}>();
  for (const entryPoint of entryPoints) {
    for (const exported of getModuleExports(checker, program.getSourceFile(entryPoint.file))) {
      const name = exported.name;
      const target = resolveExport(checker, exported);
      const declaration = target.declarations?.find(
        candidate => ts.isClassDeclaration(candidate) || ts.isFunctionDeclaration(candidate)
      );
      if (!declaration) continue;
      const declarationFile = declaration.getSourceFile().fileName;
      const isPublicLensSelection =
        entryPoint.importPath === LENS_SELECTION_ENTRY_POINT.importPath &&
        name === LENS_SELECTION_ENTRY_POINT.symbol &&
        declarationFile.startsWith(dirname(LENS_SELECTION_ENTRY_POINT.file) + '/');
      const isPublicInverseProblem =
        entryPoint.importPath === `${packageName}/testing/inverse-problem` &&
        declarationFile.startsWith(join(analysisSource, 'testing/inverse-problem') + '/');
      if (
        !(declarationFile.startsWith(analysisSource) || isPublicLensSelection) ||
        (declarationFile.includes('/testing/') && !isPublicInverseProblem)
      )
        continue;
      const isClass = ts.isClassDeclaration(declaration);
      const identity = `${entryPoint.importPath}:${name}`;
      const isOperator = ontologyByOperator.has(identity);
      const returnedProductName = PUBLIC_CORE_HELPER_PRODUCTS.get(identity);
      const isAbstract =
        isClass && (ts.getCombinedModifierFlags(declaration) & ts.ModifierFlags.Abstract) !== 0;
      const included = isClass
        ? !isAbstract && (/^GPU[A-Z]/.test(name) || isOperator)
        : (FUNCTION_NAME_PATTERN.test(name) && !LOW_LEVEL_PATTERN.test(name)) ||
          isOperator ||
          PUBLIC_HOST_HELPERS.has(identity);
      const isCoreInternal =
        /\/analysis-core\/(kernels|graph-support|contracts|ring-assembly)\//.test(declarationFile);
      // Exports tagged @internal in their JSDoc (for example the pointcloud grid-index builder that
      // GPUPointCloudICP, GPUPointCloudSurfaces and GPUPointCloudNeighborhoods share) are building
      // blocks of other operations, not operations a reader would call, so they are not catalog symbols.
      const isMarkedInternal = ts
        .getJSDocTags(declaration)
        .some(tag => tag.tagName.text === 'internal');
      if (operationFormBases.has(target) || isMarkedInternal) continue;
      const formKind = getOperationFormKind(checker, declaration, operationFormBases);
      if (formKind) {
        if (!isAbstract) operationForms.set(identity, {kind: formKind, target});
        const cpuForm = operatorByIdentity.get(identity)?.forms?.cpu;
        const isStandaloneCpuOperator =
          formKind === 'cpu' &&
          cpuForm?.package === entryPoint.importPath &&
          cpuForm.exportName === name;
        if (!isStandaloneCpuOperator) continue;
      }
      if (WIDE_NUMERIC_HELPER_FILE_PATTERN.test(declarationFile) && !isOperator) continue;
      if (!included || (isCoreInternal && !isOperator && !returnedProductName))
        continue;

      // Use the resolved export's public signatures. TypeScript excludes the implementation of an
      // overloaded function, while retaining any declared overload that accepts a union.
      const targetType = checker.getTypeOfSymbolAtLocation(target, declaration);
      const signatures = isClass
        ? targetType.getConstructSignatures()
        : targetType.getCallSignatures();
      const contracts: ExtractedInventoryContract[] = signatures.map(signature => {
        const constructor = signature.getDeclaration();
        if (
          isClass &&
          constructor &&
          ts.isConstructorDeclaration(constructor) &&
          (ts.getCombinedModifierFlags(constructor) & ts.ModifierFlags.Private) !== 0
        ) {
          const factory = targetType.getProperty('create');
          const factorySignature =
            factory && checker.getTypeOfSymbolAtLocation(factory, declaration).getCallSignatures()[0];
          if (factorySignature) signature = factorySignature;
        }
        // Skip leading infrastructure parameters (device, graph) to reach the options object.
        const parameter = signature.getParameters().find(candidate => {
          const typeText = checker.typeToString(
            checker.getTypeOfSymbolAtLocation(candidate, declaration)
          );
          return (
            !/^(device|graph|commandGraph)$/.test(candidate.name) &&
            !/^(Device|GPUCommandGraph)\b/.test(typeText)
          );
        });
        const {propsType, props: resolvedProps, mode} = resolveProps(parameter, declaration);
        const props =
          resolvedProps.length > 0 || isClass
            ? resolvedProps
            : resolveParameterProps(signature, declaration);
        return {
          propsType,
          props,
          ...resolveOutputs(checker, isClass, parameter, signature, declaration, returnedProductName),
          ...(mode ? {mode} : {})
        };
      });
      const contract = contracts.find(contract => contract.mode?.optional) ??
        contracts[0] ?? {propsType: null, props: [], outputs: [], outputsExtracted: false};

      const importPath = entryPoint.importPath;
      // Re-exports of one declaration share a record; distinct same-name declarations do not.
      const declarationIdentity = `${declarationFile}:${declaration.pos}:${name}`;
      const existing = symbols.get(declarationIdentity);
      const existingIsOperator =
        existing && ontologyByOperator.has(`${existing.importPath}:${name}`);
      if (
        existing &&
        ((existingIsOperator && !isOperator) ||
          (Boolean(existingIsOperator) === isOperator &&
            existing.importPath.length >= importPath.length))
      )
        continue;

      const sourcePath = relative(repositoryRoot, declarationFile);
      const kind: InventorySymbol['kind'] = isClass
        ? 'class'
        : /Recipe$|ToGraph$/.test(name)
          ? 'recipe'
          : 'function';
      const evidencePage = operatorByIdentity.get(identity)?.evidence.documentation;
      const evidenceSlug =
        evidencePage && getDocumentationSlug(evidencePage.replace(/^docs\//, ''));
      const docsSlug =
        referencePages.get(identity) ??
        (evidenceSlug && documentationSlugs.has(evidenceSlug) ? evidenceSlug : undefined) ??
        getScoredDocumentationSlug(name, documentation.pages);
      const kebabName = name
        .replace(/^(GPU|add|create|make)/, '')
        .replace(/(Recipe|ToGraph)$/, '')
        .replace(/([a-z0-9])([A-Z])/g, '$1-$2')
        .replace(/([A-Z]+)([A-Z][a-z])/g, '$1-$2')
        .toLowerCase();
      const scenarioName = (id: string): string => id.slice(id.indexOf('.') + 1);
      const qualifiedLensRecords = ambiguousNames.has(name)
        ? lensScenarios.records.filter(record =>
            record.id.startsWith(`${importPath.split('/').at(-1)}.`)
          )
        : lensScenarios.records;
      const archivedScenario = RENAMED_OPERATOR_SCENARIOS.get(name);
      const nameMatches = qualifiedLensRecords
        .filter(
          record =>
            record.id === archivedScenario?.id ||
            [kebabName, `${kebabName}-recipe`].includes(scenarioName(record.id))
        )
        .map(record => record.id);
      const nearMatches = qualifiedLensRecords
        .filter(
          record => scenarioName(record.id).includes(kebabName) && !nameMatches.includes(record.id)
        )
        .map(record => record.id);
      // Content references are only trusted when specific: a symbol named in many records is noise.
      const wordPattern = new RegExp(
        archivedScenario ? `\\b(?:${name}|${archivedScenario.recordedName})\\b` : `\\b${name}\\b`
      );
      const contentMatches = qualifiedLensRecords
        .filter(
          record =>
            wordPattern.test(record.text) &&
            !nameMatches.includes(record.id) &&
            !nearMatches.includes(record.id)
        )
        .map(record => record.id);
      const lensMatches = [
        ...nameMatches,
        ...nearMatches,
        ...(contentMatches.length <= MAX_CONTENT_LENS_MATCHES ? contentMatches : [])
      ];
      symbols.set(declarationIdentity, {
        symbol: name,
        kind,
        importPath,
        sourceFile: sourcePath,
        directory: relative(
          isPublicLensSelection ? lensesSource : analysisSource,
          dirname(declarationFile)
        )
          .split('/')
          .slice(0, 2)
          .join('/'),
        propsType: contract.propsType,
        props: contract.props,
        outputs: contract.outputs,
        outputsExtracted: contract.outputsExtracted,
        ...(contracts.length > 1 ? {overloads: contracts} : {}),
        summary: summarizeText(
          ts.displayPartsToString(target.getDocumentationComment(checker)),
          MAX_JSDOC_LENGTH * 2
        ),
        docsSlug,
        lensScenarios: lensMatches.slice(0, MAX_LENS_SCENARIOS),
        ontology: ontologyByOperator.get(identity) ?? null
      });
    }
  }

  const missing: string[] = [];
  const attachedForms = new Set<ts.Symbol>();
  const resolveOperationForms = (operator: GPUAnalysisOperator) => {
    const forms = library.projectCatalogOperationForms(operator);
    for (const [kind, form] of [
      ['gpu', forms.graphOperation],
      ['cpu', forms.cpuTwin === 'none' ? undefined : forms.cpuTwin.operation]
    ] as const) {
      if (!form) continue;
      const identity = `${form.package}:${form.exportName}`;
      const discovered = operationForms.get(identity);
      if (discovered?.kind !== kind)
        throw new Error(`${identity} is not a public ${kind.toUpperCase()} operation form`);
      attachedForms.add(discovered.target);
    }
    return forms;
  };
  const sorted: InventorySymbol[] = [...symbols.values()]
    .map(symbol => {
      const identity = `${symbol.importPath}:${symbol.symbol}`;
      try {
        // Metadata is checked after declaration-level re-export deduplication, never by bare name.
        const original = library
          .getGPUAnalysisOperatorCatalog()
          .find(
            operator =>
              operator.package === symbol.importPath && operator.exportName === symbol.symbol
          );
        const operator = operatorByIdentity.get(identity);
        if (original && !operator) throw new Error('missing qualified operator descriptor');
        return {
          ...library.getCatalogAnalysisMetadata(symbol.symbol, symbol.importPath),
          ...symbol,
          ...(operator && resolveOperationForms(operator))
        };
      } catch (error) {
        missing.push(`${identity}: ${error instanceof Error ? error.message : String(error)}`);
        return {questions: [], dataKinds: {input: [], output: []}, ...symbol};
      }
    })
    .sort(
      (left, right) =>
        left.symbol.localeCompare(right.symbol) || left.importPath.localeCompare(right.importPath)
    );
  if (missing.length) throw new Error(`Inventory metadata missing:\n${missing.join('\n')}`);
  const unattached = [...operationForms].filter(([, form]) => !attachedForms.has(form.target));
  if (unattached.length)
    throw new Error(
      `Inventory graph operation forms need owners:\n${unattached.map(([identity]) => identity).join('\n')}`
    );
  const referenceMismatches = sorted.flatMap(symbol => {
    const identity = `${symbol.importPath}:${symbol.symbol}`;
    const expected = referencePages.get(identity);
    if (!expected) return [];
    if (!documentationSlugs.has(expected))
      return [`${identity}: missing Markdown page ${expected}`];
    return symbol.docsSlug === expected
      ? []
      : [`${identity}: resolved ${symbol.docsSlug}, expected ${expected}`];
  });
  if (referenceMismatches.length)
    throw new Error(
      `Inventory reference destinations differ from the Markdown catalog:\n${referenceMismatches.join('\n')}`
    );
  const output = {
    entryPoints: entryPoints.map(entryPoint => entryPoint.importPath),
    docSlugs: documentation.slugs,
    lensScenarioIds: lensScenarios.ids,
    symbols: sorted
  };
  return output;
}

async function main(): Promise<void> {
  const output = await extractInventory();
  const outputFile = join(websiteDirectory, 'src/catalog/generated/inventory.json');
  mkdirSync(dirname(outputFile), {recursive: true});
  // Match the committed JSON layout so regenerated contracts produce focused diffs.
  writeFileSync(outputFile, `${JSON.stringify(output, null, 2)}\n`);
  console.log(
    `inventory: ${output.symbols.length} symbols -> ${relative(repositoryRoot, outputFile)}`
  );
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
