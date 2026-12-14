// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readdirSync, readFileSync, writeFileSync} from 'node:fs';
import {basename, join, relative} from 'node:path';
import typescript from 'typescript';
import {expect, it} from 'vitest';
import {createVirtualProgram, getRepositoryCompilerOptions, REPOSITORY_ROOT} from './doc-program';

// D5 (release pass 2026-12-01): every published analysis subpath has a reviewed export list.
// The inventory below is the whole public surface, runtime and type-only names, per subpath.
// A change to it is an interface change: rerun this spec with UPDATE_EXPORT_INVENTORY=1 and say so
// in the changelog. Entry barrels may re-export another barrel's index, never an implementation file.

const ANALYSIS_ROOT = join(REPOSITORY_ROOT, 'modules/analysis');
const INVENTORY_PATH = join(import.meta.dirname, 'public-export-inventory.json');

type ExportTarget = {types?: string};

function getPublishedEntries(): Map<string, string> {
  const manifest = JSON.parse(readFileSync(join(ANALYSIS_ROOT, 'package.json'), 'utf8')) as {
    exports: Record<string, ExportTarget | string>;
  };
  const entries = new Map<string, string>();
  for (const [subpath, target] of Object.entries(manifest.exports)) {
    // Every published subpath must be pinned: refuse a target shape this inventory cannot follow.
    if (subpath.includes('*') || typeof target === 'string' || !target.types) {
      throw new Error(`${subpath}: unsupported export target ${JSON.stringify(target)}`);
    }
    const source = target.types.replace(/^\.\/dist\//, 'src/').replace(/\.d\.ts$/, '.ts');
    entries.set(subpath, join(ANALYSIS_ROOT, source));
  }
  if (entries.size === 0) throw new Error('modules/analysis/package.json publishes no entries');
  return entries;
}

function getValueExportNames(
  checker: typescript.TypeChecker,
  moduleSymbol: typescript.Symbol
): Set<string> {
  const names = new Set<string>();
  const modules = new Set([moduleSymbol]);
  for (const current of modules) {
    // The module type applies type-only aliases. Its chosen symbol can hide
    // a value with the same name, so also visit every ordinary wildcard path.
    const moduleType = checker.getTypeOfSymbol(current);
    for (const symbol of checker.getExportsOfModule(current)) {
      if (
        (current === moduleSymbol || (symbol.name !== 'default' && symbol.name !== 'export=')) &&
        moduleType.getProperty(symbol.name) === symbol
      ) {
        names.add(symbol.name);
      }
    }
    for (const declaration of current.declarations ?? []) {
      if (!typescript.isSourceFile(declaration)) continue;
      for (const statement of declaration.statements) {
        if (
          typescript.isExportDeclaration(statement) &&
          !statement.isTypeOnly &&
          !statement.exportClause &&
          statement.moduleSpecifier
        ) {
          const target = checker.getSymbolAtLocation(statement.moduleSpecifier);
          if (target) modules.add(target);
        }
      }
    }
  }
  return names;
}

function getExportNames(
  checker: typescript.TypeChecker,
  moduleSymbol: typescript.Symbol
): string[] {
  const values = getValueExportNames(checker, moduleSymbol);
  return checker
    .getExportsOfModule(moduleSymbol)
    .map(symbol => {
      const target =
        symbol.flags & typescript.SymbolFlags.Alias ? checker.getAliasedSymbol(symbol) : symbol;
      const isValue = values.has(symbol.name);
      const isType = Boolean(target.flags & typescript.SymbolFlags.Type);
      // `name` pins a value, `type name` a type-only export and `name+type` both meanings.
      return isValue && isType
        ? `${symbol.name}+type`
        : isValue
          ? symbol.name
          : `type ${symbol.name}`;
    })
    .sort((left, right) => {
      const leftName = left.replace(/^type /, '');
      const rightName = right.replace(/^type /, '');
      return leftName < rightName ? -1 : leftName > rightName ? 1 : 0;
    });
}

function getExportInventory(): Record<string, string[]> {
  const entries = getPublishedEntries();
  const program = typescript.createProgram([...entries.values()], getRepositoryCompilerOptions());
  const checker = program.getTypeChecker();
  const inventory: Record<string, string[]> = {};
  for (const [subpath, file] of entries) {
    const source = program.getSourceFile(file);
    const moduleSymbol = source && checker.getSymbolAtLocation(source);
    if (!moduleSymbol) throw new Error(`${subpath}: entry ${file} is not a module`);
    inventory[subpath] = getExportNames(checker, moduleSymbol);
  }
  return inventory;
}

function getSourceFiles(directory: string): string[] {
  return readdirSync(directory, {withFileTypes: true}).flatMap(entry => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return getSourceFiles(path);
    return /\.tsx?$/.test(entry.name) && !entry.name.endsWith('.d.ts') ? [path] : [];
  });
}

function getVirtualEntryExports(entryText: string, barrelText: string): string[] {
  // Use existing directories so the compiler can resolve the relative virtual files.
  const entry = join(import.meta.dirname, '../index.ts');
  const program = createVirtualProgram(
    new Map([
      [entry, entryText],
      [join(import.meta.dirname, 'index.ts'), barrelText],
      [join(import.meta.dirname, 'leaf.ts'), 'export class X {}']
    ]),
    {...getRepositoryCompilerOptions(), noLib: true, types: []}
  );
  const checker = program.getTypeChecker();
  const source = program.getSourceFile(entry)!;
  const moduleSymbol = checker.getSymbolAtLocation(source)!;
  return getExportNames(checker, moduleSymbol);
}

it.each([
  ['*', '{X}', 'X+type'],
  ['type *', '{X}', 'type X'],
  ['*', 'type *', 'type X'],
  ['*', 'type {X}', 'type X'],
  ['*', '{type X}', 'type X']
])('follows export %s from the entry and export %s from its barrel', (entryExport, barrelExport, expected) => {
  expect(
    getVirtualEntryExports(
      `export ${entryExport} from './analysis-core/index';`,
      `export ${barrelExport} from './leaf';`
    )
  ).toEqual([expected]);
});

it.each([
  ['*', 'X+type'],
  ['type *', 'type X']
])('combines an explicit type export with export %s of the same barrel', (wildcard, expected) => {
  expect(
    getVirtualEntryExports(
      `export type {X} from './analysis-core/index'; export ${wildcard} from './analysis-core/index';`,
      "export {X} from './leaf';"
    )
  ).toEqual([expected]);
});

it('pins the sorted export inventory of every published analysis subpath', () => {
  const inventory = getExportInventory();
  for (const [subpath, names] of Object.entries(inventory)) {
    expect(names.length, `${subpath} exports nothing`).toBeGreaterThan(0);
  }
  if (process.env['UPDATE_EXPORT_INVENTORY'] === '1') {
    writeFileSync(INVENTORY_PATH, `${JSON.stringify(inventory, null, 1)}\n`);
  }
  const pinned = JSON.parse(readFileSync(INVENTORY_PATH, 'utf8')) as Record<string, string[]>;
  expect(Object.keys(inventory).sort()).toEqual(Object.keys(pinned).sort());
  for (const [subpath, names] of Object.entries(inventory)) {
    const expected = new Set(pinned[subpath]);
    const actual = new Set(names);
    expect({
      subpath,
      added: names.filter(name => !expected.has(name)),
      removed: [...expected].filter(name => !actual.has(name))
    }).toEqual({subpath, added: [], removed: []});
  }
});

it('re-exports wholesale only from barrel index files', () => {
  const options = getRepositoryCompilerOptions();
  const findings: string[] = [];
  for (const root of ['acoustics', 'analysis', 'lenses', 'react']) {
    for (const file of getSourceFiles(join(REPOSITORY_ROOT, 'modules', root, 'src'))) {
      const source = typescript.createSourceFile(
        file,
        readFileSync(file, 'utf8'),
        typescript.ScriptTarget.Latest
      );
      for (const statement of source.statements) {
        // `export * from`, `export type * from` and `export * as name from` all forward a whole module.
        if (
          !typescript.isExportDeclaration(statement) ||
          !statement.moduleSpecifier ||
          (statement.exportClause && !typescript.isNamespaceExport(statement.exportClause))
        ) {
          continue;
        }
        const specifier = (statement.moduleSpecifier as typescript.StringLiteral).text;
        const resolved = typescript.resolveModuleName(specifier, file, options, typescript.sys)
          .resolvedModule?.resolvedFileName;
        if (!resolved || !/^index\.tsx?$/.test(basename(resolved))) {
          findings.push(`${relative(REPOSITORY_ROOT, file)}: export * from '${specifier}'`);
        }
      }
    }
  }
  expect(findings).toEqual([]);
});
