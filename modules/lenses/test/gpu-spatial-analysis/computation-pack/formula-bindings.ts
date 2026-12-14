// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect} from 'vitest';
import type {GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';
import {getGPUCommandNodeKernelSources} from '@luma-contributors/analysis/testing';
import {stripWGSLComments} from '@luma-contributors/analysis/test/analysis-core/kernel-audit/kernel-audit-wgsl';
import {listTexTerms} from '../../../src/computation-views/views/formula-tex';
import {SPATIAL_GUARDS} from '../../../src/gpu-spatial-analysis/computation-pack/guards';
import {isSpatialAnalysisStage} from '../../../src/gpu-spatial-analysis/computation-pack/stages';
import {SPATIAL_VARIABLE_KINDS} from '../../../src/gpu-spatial-analysis/computation-pack/variable-kinds';
import type {SpatialOperatorEntry} from '../../../src/gpu-spatial-analysis/computation-pack/types';

type FormulaBindingPatterns = Readonly<Partial<Record<string, (identifier: string) => RegExp>>>;

/** Checks curated symbols against whole identifiers in repo-relative WGSL generator sources. */
export function expectFormulaBindingsExist(
  formula: GPUComputationFormulaRef,
  sourceFiles: string[]
): void {
  const sources = sourceFiles.map(path => readFileSync(path, 'utf8'));
  expectFormulaBindingsInSources(formula, () => sources);
}

/** Checks each curated WGSL symbol against its own declared command node's generated shader. */
export function expectFormulaBindingsOnNodes<Parameters>(
  formula: GPUComputationFormulaRef,
  nodes: readonly GPUCommandNode<Parameters>[],
  nodeIdsBySymbol: Readonly<Record<string, string>>,
  patternsBySymbol?: FormulaBindingPatterns
): void {
  expect(Object.keys(nodeIdsBySymbol).sort(), formula.id).toEqual(
    formula.symbols
      .filter(symbol => symbol.binding?.startsWith('wgsl:'))
      .map(symbol => symbol.id)
      .sort()
  );
  const expectedNodeIds = new Set(Object.values(nodeIdsBySymbol));
  const kernels = getGPUCommandNodeKernelSources(
    nodes.filter(node => expectedNodeIds.has(node.id))
  );
  expect(kernels.map(kernel => kernel.id).sort(), formula.id).toEqual([...expectedNodeIds].sort());
  const sourcesByNode = new Map(
    kernels.map(kernel => [kernel.id, stripWGSLComments(kernel.source)])
  );
  expectFormulaBindingsInSources(
    formula,
    symbolId => {
      const nodeId = nodeIdsBySymbol[symbolId];
      const source = sourcesByNode.get(nodeId);
      if (source === undefined) throw new Error(`${formula.id}: missing WGSL for node ${nodeId}`);
      return [source];
    },
    patternsBySymbol
  );
}

function expectFormulaBindingsInSources(
  formula: GPUComputationFormulaRef,
  getSources: (symbolId: string) => readonly string[],
  patternsBySymbol?: FormulaBindingPatterns
): void {
  expect(formula.derivation).toBe('curated');
  expect(formula.ascii.trim()).not.toBe('');
  const symbols = formula.symbols.map(symbol => symbol.id);
  expect(new Set(symbols).size).toBe(symbols.length);
  expect([...new Set(listTexTerms(formula.tex).map(term => term.symbolId))].sort()).toEqual(
    [...symbols].sort()
  );
  for (const symbol of formula.symbols) {
    if (!symbol.binding?.startsWith('wgsl:')) continue;
    const identifier = symbol.binding.slice(5);
    expect(identifier).toMatch(/^[A-Za-z_][A-Za-z0-9_]*$/);
    const pattern =
      patternsBySymbol?.[symbol.id]?.(identifier) ??
      new RegExp(`(?<![A-Za-z0-9_])${identifier}(?![A-Za-z0-9_])`);
    expect(
      getSources(symbol.id).some(source => pattern.test(source)),
      `${formula.id}: ${symbol.binding}`
    ).toBe(true);
  }
}

/** Checks an entry; use `family/Element` as name to check its owning family file too. */
export function expectSpatialEntryWellFormed(name: string, entry: SpatialOperatorEntry): void {
  const [family] = name.split('/');
  if (name.includes('/')) expect(entry.family, name).toBe(family);
  expect(entry.stages.length, name).toBeGreaterThan(0);
  for (const stage of entry.stages) expect(isSpatialAnalysisStage(stage), name).toBe(true);
  for (const guard of entry.guards) expect(guard in SPATIAL_GUARDS, name).toBe(true);
  for (const kind of Object.values(entry.variables))
    expect(kind in SPATIAL_VARIABLE_KINDS, name).toBe(true);
  for (const choice of entry.choices) expect(isSpatialAnalysisStage(choice.stage), name).toBe(true);
  if ('formula' in entry.formula) {
    expect(entry.formula.formula).toBe('none');
    expect(entry.formula.reason.trim(), name).not.toBe('');
  }
}
