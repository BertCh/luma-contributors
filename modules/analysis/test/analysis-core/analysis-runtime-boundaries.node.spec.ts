// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {dirname, join, relative, resolve, sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import typescript from 'typescript';
import {expect, it} from 'vitest';

const SOURCE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../src');
const ONTOLOGY_DIRECTORY = 'gpu-spatial-analysis/ontology';
const ADVICE_DIRECTORY = `${ONTOLOGY_DIRECTORY}/analysis-experience`;
const ROOT_BARREL = 'index.ts';
const ANALYSIS_ENTRIES = [
  '.',
  ONTOLOGY_DIRECTORY,
  'geospatial-analysis',
  'dataframe-analysis',
  'raster-analysis',
  'pointcloud-analysis',
  'splat-analysis',
  'gpu-terrain',
  'gpu-spatial-analysis',
  'gpu-network'
];

function getRuntimeSpecifiers(source: string): string[] {
  const sourceFile = typescript.createSourceFile(
    'source.ts',
    source,
    typescript.ScriptTarget.Latest
  );
  const specifiers: string[] = [];
  function addSpecifier(specifier: typescript.Node | undefined): void {
    while (specifier && typescript.isParenthesizedExpression(specifier))
      specifier = specifier.expression;
    if (specifier && typescript.isStringLiteralLike(specifier)) {
      specifiers.push(specifier.text);
    }
  }
  function visit(node: typescript.Node): void {
    if (typescript.isImportDeclaration(node)) {
      const clause = node.importClause;
      const bindings = clause?.namedBindings;
      const onlyTypes =
        clause?.isTypeOnly ||
        (!clause?.name &&
          bindings &&
          typescript.isNamedImports(bindings) &&
          bindings.elements.length > 0 &&
          bindings.elements.every(element => element.isTypeOnly));
      if (!onlyTypes && typescript.isStringLiteral(node.moduleSpecifier)) {
        specifiers.push(node.moduleSpecifier.text);
      }
    } else if (typescript.isExportDeclaration(node)) {
      const clause = node.exportClause;
      const onlyTypes =
        node.isTypeOnly ||
        (clause &&
          typescript.isNamedExports(clause) &&
          clause.elements.length > 0 &&
          clause.elements.every(element => element.isTypeOnly));
      if (!onlyTypes && node.moduleSpecifier && typescript.isStringLiteral(node.moduleSpecifier)) {
        specifiers.push(node.moduleSpecifier.text);
      }
    } else if (
      typescript.isImportEqualsDeclaration(node) &&
      !node.isTypeOnly &&
      typescript.isExternalModuleReference(node.moduleReference)
    ) {
      addSpecifier(node.moduleReference.expression);
    } else if (
      typescript.isCallExpression(node) &&
      (node.expression.kind === typescript.SyntaxKind.ImportKeyword ||
        (typescript.isIdentifier(node.expression) && node.expression.text === 'require'))
    ) {
      addSpecifier(node.arguments[0]);
    }
    typescript.forEachChild(node, visit);
  }
  visit(sourceFile);
  return specifiers;
}

function getSourceRelativePath(file: string): string {
  return relative(SOURCE_ROOT, file).split(sep).join('/');
}

function resolveRuntimeTarget(file: string, specifier: string): string | undefined {
  if (specifier.startsWith('.')) {
    return resolve(dirname(file), specifier.replace(/\.(?:js|mjs|cjs)$/, ''));
  }
  if (specifier === '@luma-contributors/analysis') return join(SOURCE_ROOT, ROOT_BARREL);
  if (specifier === '@luma-contributors/analysis/catalog')
    return join(SOURCE_ROOT, ONTOLOGY_DIRECTORY);
  const packagePrefix = '@luma-contributors/analysis/';
  return specifier.startsWith(packagePrefix)
    ? resolve(SOURCE_ROOT, specifier.slice(packagePrefix.length))
    : undefined;
}

function resolveRuntimeSourceFile(
  target: string,
  fileExists: (file: string) => boolean
): string | undefined {
  return [
    target,
    ...['.ts', '.tsx', '.mts', '.cts', '.js', '.jsx', '.mjs', '.cjs'].map(
      extension => `${target}${extension}`
    ),
    join(target, 'index.ts')
  ].find(candidate => /\.[cm]?[jt]sx?$/.test(candidate) && fileExists(candidate));
}

it('recognizes runtime imports and re-exports while allowing type-only dependencies', () => {
  expect(
    getRuntimeSpecifiers(`
      import type {ViewPack} from './type-import';
      import {type ViewPack} from './inline-type-import';
      export type * from './type-export';
      export {type ViewPack} from './inline-type-export';
      import './registration';
      import {type ViewPack, register} from './mixed-import';
      export * from './barrel';
      export {register} from './named-export';
      void import('./lazy-view');
      require('./required-view');
    `)
  ).toEqual([
    './registration',
    './mixed-import',
    './barrel',
    './named-export',
    './lazy-view',
    './required-view'
  ]);
});

function findRuntimeBoundaryViolations(
  entry: string,
  readSource: (file: string) => string = file => readFileSync(file, 'utf8'),
  fileExists: (file: string) => boolean = existsSync
): {visited: Set<string>; violations: string[]} {
  const visited = new Set<string>();
  const violations: string[] = [];
  function visit(file: string, chain: string[]): void {
    if (visited.has(file)) return;
    visited.add(file);
    for (const specifier of getRuntimeSpecifiers(readSource(file))) {
      if (
        /^(?:@deck\.gl(?:\/|$)|deck\.gl(?:\/|$)|@kepler\.gl(?:\/|$)|react(?:-dom)?(?:\/|$)|@luma\.gl\/engine(?:\/|$)|@luma-contributors\/(?:lenses|kepler)(?:\/|$)|@luma-contributors\/analysis\/(?:testing|test)(?:\/|$))/.test(
          specifier
        )
      ) {
        violations.push([...chain, specifier].join(' -> '));
        continue;
      }
      const target = resolveRuntimeTarget(file, specifier);
      if (!target) continue;
      const targetPath = getSourceRelativePath(target);
      const nextChain = [...chain, targetPath];
      if (
        targetPath === 'testing' ||
        targetPath.startsWith('testing/') ||
        targetPath.startsWith('..')
      ) {
        violations.push(nextChain.join(' -> '));
        continue;
      }
      const resolvedFile = resolveRuntimeSourceFile(target, fileExists);
      if (resolvedFile) visit(resolvedFile, nextChain);
    }
  }
  visit(join(SOURCE_ROOT, entry, 'index.ts'), [entry]);
  return {visited, violations};
}

function findAdviceImportViolations(
  sourceFiles: readonly string[],
  readSource: (file: string) => string = file => readFileSync(file, 'utf8'),
  fileExists: (file: string) => boolean = existsSync
): string[] {
  function findAdviceChain(file: string, visited: Set<string>): string[] | undefined {
    if (visited.has(file)) return undefined;
    visited.add(file);
    const sourcePath = getSourceRelativePath(file);
    for (const specifier of getRuntimeSpecifiers(readSource(file))) {
      const target = resolveRuntimeTarget(file, specifier);
      if (!target) continue;
      const targetPath = getSourceRelativePath(target);
      if (targetPath === ADVICE_DIRECTORY || targetPath.startsWith(`${ADVICE_DIRECTORY}/`)) {
        return [sourcePath, targetPath];
      }
      // Follow discovery facades and ontology helpers to catch indirect imports from producers.
      const resolvedFile = resolveRuntimeSourceFile(target, fileExists);
      if (!resolvedFile) continue;
      const resolvedPath = getSourceRelativePath(resolvedFile);
      if (resolvedPath === ROOT_BARREL || resolvedPath.startsWith(`${ONTOLOGY_DIRECTORY}/`)) {
        const chain = findAdviceChain(resolvedFile, visited);
        if (chain) return [sourcePath, ...chain];
      }
    }
    return undefined;
  }

  const violations: string[] = [];
  for (const file of sourceFiles) {
    const sourcePath = getSourceRelativePath(file);
    // The root intentionally forwards catalog lookups, which consult analysis experience.
    if (sourcePath === ROOT_BARREL || sourcePath.startsWith(`${ONTOLOGY_DIRECTORY}/`)) continue;
    const chain = findAdviceChain(file, new Set());
    if (chain) violations.push(chain.join(' -> '));
  }
  return violations;
}

it('reports direct and barrel-mediated advice imports while allowing type-only imports', () => {
  const files = new Map([
    [
      join(SOURCE_ROOT, 'gpu-spatial-analysis/direct.ts'),
      "import {getAdvice} from './ontology/analysis-experience/index';"
    ],
    [
      join(SOURCE_ROOT, 'gpu-spatial-analysis/indirect.ts'),
      "import {getAdvice} from '@luma-contributors/analysis/catalog';"
    ],
    [
      join(SOURCE_ROOT, 'gpu-spatial-analysis/root-import.ts'),
      "import {search} from '@luma-contributors/analysis';"
    ],
    [
      join(SOURCE_ROOT, 'gpu-spatial-analysis/dynamic.ts'),
      "void import(('./ontology/analysis-experience/index'));"
    ],
    [
      join(SOURCE_ROOT, 'gpu-spatial-analysis/import-equals.ts'),
      "import advice = require('./ontology/analysis-experience/index'); void advice;"
    ],
    [
      join(SOURCE_ROOT, 'gpu-spatial-analysis/type-only.ts'),
      `export {type Advice} from './ontology/analysis-experience/index';
       import type AdviceModule = require('./ontology/analysis-experience/index');`
    ],
    [join(SOURCE_ROOT, ONTOLOGY_DIRECTORY, 'index.ts'), "export * from './analysis-experience';"],
    [join(SOURCE_ROOT, ROOT_BARREL), "export {search} from '@luma-contributors/analysis/catalog';"]
  ]);
  expect(
    findAdviceImportViolations(
      [...files.keys()],
      file => files.get(file)!,
      file => files.has(file)
    )
  ).toEqual([
    'gpu-spatial-analysis/direct.ts -> gpu-spatial-analysis/ontology/analysis-experience/index',
    'gpu-spatial-analysis/indirect.ts -> gpu-spatial-analysis/ontology/index.ts -> gpu-spatial-analysis/ontology/analysis-experience',
    'gpu-spatial-analysis/root-import.ts -> index.ts -> gpu-spatial-analysis/ontology/index.ts -> gpu-spatial-analysis/ontology/analysis-experience',
    'gpu-spatial-analysis/dynamic.ts -> gpu-spatial-analysis/ontology/analysis-experience/index',
    'gpu-spatial-analysis/import-equals.ts -> gpu-spatial-analysis/ontology/analysis-experience/index'
  ]);
});

it.each(['../../index', '../..'])('follows the root barrel imported as %s', specifier => {
  const producer = 'gpu-spatial-analysis/point-density/fixture.ts';
  const catalogBarrel = `${ONTOLOGY_DIRECTORY}/index.ts`;
  const files = new Map([
    [join(SOURCE_ROOT, producer), `import {search} from '${specifier}';`],
    [join(SOURCE_ROOT, ROOT_BARREL), "export {search} from '@luma-contributors/analysis/catalog';"],
    [join(SOURCE_ROOT, catalogBarrel), "export * from './analysis-experience';"]
  ]);
  expect(
    findAdviceImportViolations(
      [...files.keys()],
      file => files.get(file)!,
      file => files.has(file)
    )
  ).toEqual([`${producer} -> ${ROOT_BARREL} -> ${catalogBarrel} -> ${ADVICE_DIRECTORY}`]);
});

it('keeps value imports into analysis experience within ontology', () => {
  const sourceFiles = readdirSync(SOURCE_ROOT, {recursive: true, withFileTypes: true})
    .filter(entry => entry.isFile() && /\.[cm]?[jt]sx?$/.test(entry.name))
    .map(entry => join(entry.parentPath, entry.name))
    .sort();
  expect(sourceFiles.length).toBeGreaterThan(0);
  const violations = findAdviceImportViolations(sourceFiles);
  expect(violations, violations.join('\n')).toEqual([]);
});

it('rejects a transitive runtime visualization dependency', () => {
  const files = new Map([
    [join(SOURCE_ROOT, 'fixture/index.ts'), "export * from './helper';"],
    [join(SOURCE_ROOT, 'fixture/helper.ts'), "import {Layer} from '@deck.gl/core';"]
  ]);
  const result = findRuntimeBoundaryViolations(
    'fixture',
    file => files.get(file)!,
    file => files.has(file)
  );
  expect(result.violations).toEqual(['fixture -> fixture/helper -> @deck.gl/core']);
});

it.each([
  "import '@kepler.gl/layers';",
  "import '@luma-contributors/analysis/test/utils/require-test-device';",
  'void import(`@deck.gl/core`);'
])('rejects transitive runtime dependency %s', source => {
  const files = new Map([
    [join(SOURCE_ROOT, 'fixture/index.ts'), "export * from './helper';"],
    [join(SOURCE_ROOT, 'fixture/helper.ts'), source]
  ]);
  const result = findRuntimeBoundaryViolations(
    'fixture',
    file => files.get(file)!,
    file => files.has(file)
  );
  expect(result.visited.size).toBe(2);
  expect(result.violations).toHaveLength(1);
});

it('allows a transitive type-only host dependency', () => {
  const files = new Map([
    [join(SOURCE_ROOT, 'fixture/index.ts'), "export * from './helper';"],
    [join(SOURCE_ROOT, 'fixture/helper.ts'), "export type {Layer} from '@kepler.gl/layers';"]
  ]);
  expect(
    findRuntimeBoundaryViolations(
      'fixture',
      file => files.get(file)!,
      file => files.has(file)
    ).violations
  ).toEqual([]);
});

it('checks a nonempty inventory of runtime entry points', () => {
  expect(ANALYSIS_ENTRIES.length).toBeGreaterThan(0);
});

it.each([
  '@luma.gl/engine',
  '@luma-contributors/lenses',
  '../testing/index'
])('rejects the runtime boundary %s', specifier => {
  const result = findRuntimeBoundaryViolations(
    'fixture',
    () => `import '${specifier}';`,
    () => false
  );
  expect(result.violations).toHaveLength(1);
});

it.each(ANALYSIS_ENTRIES)('%s never reaches visualization adapters at runtime', entry => {
  const {visited, violations} = findRuntimeBoundaryViolations(entry);
  expect(visited.size, entry).toBeGreaterThan(1);
  expect(violations, entry).toEqual([]);
});
