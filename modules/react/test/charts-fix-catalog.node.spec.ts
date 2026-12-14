// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {
  ScriptTarget,
  createSourceFile,
  isExportDeclaration,
  isNamedExports,
  isStringLiteral
} from 'typescript';
import {expect, test} from 'vitest';

test('lightweight chart exports come directly from the catalog-free plan', () => {
  const source = readFileSync(new URL('../src/charts/index.ts', import.meta.url), 'utf8');
  const barrel = createSourceFile('index.ts', source, ScriptTarget.Latest);
  const exports = new Map<string, string>();
  for (const statement of barrel.statements) {
    if (
      !isExportDeclaration(statement) ||
      !statement.moduleSpecifier ||
      !isStringLiteral(statement.moduleSpecifier) ||
      !statement.exportClause ||
      !isNamedExports(statement.exportClause)
    ) {
      continue;
    }
    for (const element of statement.exportClause.elements) {
      exports.set(element.name.text, statement.moduleSpecifier.text);
    }
  }
  for (const name of [
    'CONTRIBUTOR_CHART_TYPES',
    'getContributorColumnView',
    'getContributorChartPlan',
    'ContributorChartType'
  ]) {
    expect(exports.get(name)).toBe('./contributor-plan');
  }
  expect(exports.has('getContributorChartOptions')).toBe(false);
});
