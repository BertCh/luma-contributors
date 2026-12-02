// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {describe, expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createGPUComputationCaptures,
  createGPUComputationRecord,
  describeGPUCommandGraph
} from '@luma-contributors/analysis/computation-record';
import {GPUGroupStatistics} from '@luma-contributors/analysis/dataframe-analysis';
import {createNullWebGPUDevice} from '../../../../analysis/src/testing/gpu-contributor-test-utils';
import {buildFormulaCardModel} from '../../../src/computation-views/views/formula-card';
import {makeContext} from '../../computation-views/fixtures/v4-record';
import type {OperatorReduction, OperatorScope} from '../../../src/computation-views/types';
import {FORMULA_TEX_MACROS, listTexTerms} from '../../../src/computation-views/views/formula-tex';
import {DATAFRAME_GUARDS} from '../../../src/gpu-dataframe/computation-pack/guards';
import {DATAFRAME_ANALYSIS_STAGES} from '../../../src/gpu-dataframe/computation-pack/stages';
import {CLASSIFICATION_OPERATORS} from '../../../src/gpu-dataframe/computation-pack/operators/classification';
import {TEMPORAL_OPERATORS} from '../../../src/gpu-dataframe/computation-pack/operators/temporal';
import {GROUPS_JOINS_OPERATORS} from '../../../src/gpu-dataframe/computation-pack/operators/groups-joins';
import {PAIR_STATISTICS_OPERATORS} from '../../../src/gpu-dataframe/computation-pack/operators/pair-statistics';
import {INDICATORS_OPERATORS} from '../../../src/gpu-dataframe/computation-pack/operators/indicators';

const ROOT = fileURLToPath(new URL('../../../../../', import.meta.url));
const EXPECTED_ELEMENTS = [
  'GPUColumnQuantiles',
  'GPUClassBreaks',
  'GPUColorScale',
  'GPUScalarScale',
  'GPUBivariateClassification',
  'GPUColumnProfile',
  'GPUForestInference',
  'GPUTimeWindowFilter',
  'GPUTemporalReduction',
  'GPUCalendarBuckets',
  'GPUGroupStatistics',
  'GPUKeyLookup',
  'GPUVariogram',
  'GPUCrossVariogram',
  'GPUSpaceTimeVariogram',
  'GPUMarkedPointStatistics',
  'GPUSpatialCorrelogram',
  'GPURipley',
  'GPURipleyDistanceFunctions',
  'GPURipleyEnvelope',
  'GPUPointPatternIndices',
  'GPUCompositeScore',
  'GPUInequality'
];

// Exhaustive records keep the runtime validation vocabulary tied to the type-only contract.
const SCOPES: Record<OperatorScope, true> = {
  local: true,
  focal: true,
  block: true,
  zonal: true,
  global: true,
  frontier: true,
  pairwise: true,
  solver: true
};
const REDUCTIONS: Record<OperatorReduction, true> = {
  none: true,
  count: true,
  sum: true,
  'weighted-mean': true,
  argmin: true,
  histogram: true,
  mode: true,
  select: true,
  'scan-sort': true,
  solve: true
};
const FAMILIES = {
  classification: CLASSIFICATION_OPERATORS,
  temporal: TEMPORAL_OPERATORS,
  'groups-joins': GROUPS_JOINS_OPERATORS,
  'pair-statistics': PAIR_STATISTICS_OPERATORS,
  indicators: INDICATORS_OPERATORS
};
const ENTRIES = Object.values(FAMILIES).flatMap(table => Object.entries(table));

type FormulaRenderer = {
  renderToString(
    tex: string,
    options: {macros: Readonly<Record<string, string>>; trust: boolean; throwOnError: boolean}
  ): string;
};
const requireFromRoot = createRequire(resolve(ROOT, 'package.json'));
let katex: FormulaRenderer | undefined;
let katexPath: string | undefined;
try {
  katexPath = requireFromRoot.resolve('katex');
} catch (error) {
  // Absence is optional; a broken installed renderer must fail the spec rather than be skipped.
  if ((error as NodeJS.ErrnoException).code !== 'MODULE_NOT_FOUND') throw error;
}
if (katexPath) katex = requireFromRoot(katexPath) as FormulaRenderer;

function readPublicExportSources(path: string, visited = new Set<string>()): string {
  if (visited.has(path)) return '';
  visited.add(path);
  const source = readFileSync(path, 'utf8');
  const reexports = [...source.matchAll(/export\s*\*\s*from\s*'([^']+)'/g)];
  return [
    source,
    ...reexports.map(match =>
      readPublicExportSources(resolve(dirname(path), `${match[1]}.ts`), visited)
    )
  ].join('\n');
}

it('links the group variance denominator to the column validCount writer', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: () => ({hash: '', destroy() {}})
  });
  const graph = new GPUCommandGraph(device, {id: 'group-variance'});
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUGroupStatistics({
        id: 'group-test',
        keyCount: 1,
        keys: view('keys', 'uint32', 2),
        columns: [
          {
            values: view('values', 'float32', 2),
            statistics: ['count', 'variance'],
            output: {
              validCount: view('column-valid-count', 'uint32', 1),
              variance: view('variance', 'float32', 1)
            }
          }
        ],
        output: {
          keys: view('group-keys', 'uint32', 1),
          rowCount: view('group-row-count', 'uint32', 1),
          status: {count: view('group-count', 'uint32', 1), overflow: view('overflow', 'uint32', 1)}
        }
      })
    );
    compiled = graph.compile();
    const formula = GROUPS_JOINS_OPERATORS['GPUGroupStatistics'].formula;
    if ('formula' in formula) throw new Error('Group statistics must declare a formula');
    const record = createGPUComputationRecord({
      id: 'group-variance-record',
      adapter: {backend: 'webgpu'},
      domains: ['dataframe'],
      graphs: [describeGPUCommandGraph(compiled, {graph})],
      formulas: [formula]
    });

    const [graphRecord] = record.graphs;
    const rowCountWriter = graphRecord.nodes.find(node => node.writes.includes('group-row-count'));
    const validCountWriter = graphRecord.nodes.find(node =>
      node.writes.includes('column-valid-count')
    );
    expect(rowCountWriter?.workload?.variant).toBe('dense-groups');
    expect(validCountWriter?.workload?.variant).toBe('finish-sums');

    const captures = createGPUComputationCaptures({
      runId: record.runId,
      snapshots: [
        {
          id: 'row-count',
          name: 'rowCount',
          graph: graphRecord.id,
          role: 'output',
          resource: 'group-row-count',
          elementType: 'u32',
          provenance: 'gpu-readback',
          values: [2]
        },
        {
          id: 'valid-count',
          name: 'validCount',
          graph: graphRecord.id,
          role: 'output',
          resource: 'column-valid-count',
          elementType: 'u32',
          provenance: 'gpu-readback',
          values: [1]
        }
      ]
    });
    const context = makeContext({record: {...record, captures}, bindings: {entity: 0}});
    const model = buildFormulaCardModel(context);
    expect(model.symbols.find(symbol => symbol.id === 'validCount')).toMatchObject({
      value: 1,
      binding: {
        status: 'bound',
        kind: 'resource',
        target: 'column-valid-count',
        nodeIds: [`${graphRecord.id}:${validCountWriter!.id}`]
      }
    });
  } finally {
    compiled?.destroy();
    device.destroy();
  }
});

describe('dataframe curated analysis formulas', () => {
  it('covers exactly the 23 public analysis contributors without duplicates', () => {
    expect(ENTRIES.map(([name]) => name).sort()).toEqual([...EXPECTED_ELEMENTS].sort());
    expect(new Set(ENTRIES.map(([name]) => name)).size).toBe(23);
    const publicEntry = readPublicExportSources(
      resolve(ROOT, 'modules/analysis/src/dataframe-analysis/index.ts')
    );
    for (const name of EXPECTED_ELEMENTS) {
      expect(publicEntry).toMatch(new RegExp(`export\\s*\\{[^}]*\\b${name}\\b[^}]*\\}\\s*from`));
    }
  });

  for (const [family, table] of Object.entries(FAMILIES)) {
    for (const [name, entry] of Object.entries(table)) {
      it(`${name} has valid descriptors, stages, guards and kernel-bound terms`, () => {
        expect(entry.family).toBe(family);
        expect(Object.hasOwn(SCOPES, entry.descriptor.scope)).toBe(true);
        expect(Object.hasOwn(REDUCTIONS, entry.descriptor.reduction)).toBe(true);
        if (entry.descriptor.scopeSecondary)
          expect(Object.hasOwn(SCOPES, entry.descriptor.scopeSecondary)).toBe(true);
        expect(entry.stages.length).toBeGreaterThan(0);
        for (const stage of entry.stages) expect(DATAFRAME_ANALYSIS_STAGES).toContain(stage);
        for (const guard of entry.guards) expect(Object.hasOwn(DATAFRAME_GUARDS, guard)).toBe(true);
        expect(entry.datumKinds.length).toBeGreaterThan(0);
        for (const datum of entry.datumKinds) {
          expect(datum.kind.trim()).not.toBe('');
          expect(datum.label.trim()).not.toBe('');
          expect(datum.indexSpace).toBe('1d');
        }
        expect(entry.sourceFiles.length).toBeGreaterThan(0);
        const sourceTexts = entry.sourceFiles.map(path => {
          expect(path).toMatch(/^modules\/.*\.ts$/);
          return readFileSync(resolve(ROOT, path), 'utf8');
        });
        const formula = entry.formula;
        if ('formula' in formula) {
          expect(formula.formula).toBe('none');
          expect(formula.reason.trim()).not.toBe('');
          return;
        }
        // The lookup's formula ID is already referenced by committed lens records.
        const formulaName = name === 'GPUKeyLookup' ? 'GPUKeyJoin' : name;
        expect(formula.id).toBe(`gpu-dataframe:${formulaName}`);
        expect(formula.derivation).toBe('curated');
        expect(formula.tex.trim()).not.toBe('');
        expect(formula.ascii.trim()).not.toBe('');
        const symbolIds = formula.symbols.map(symbol => symbol.id);
        expect(symbolIds.length).toBeGreaterThan(0);
        expect(new Set(symbolIds).size).toBe(symbolIds.length);
        expect([...new Set(listTexTerms(formula.tex).map(term => term.symbolId))].sort()).toEqual(
          [...symbolIds].sort()
        );
        for (const symbol of formula.symbols) {
          expect(['input', 'output', 'parameter', 'index', 'intermediate', 'constant']).toContain(
            symbol.role
          );
          if (symbol.binding?.startsWith('capture:')) {
            expect(symbol.role).toBe('output');
            expect(symbol.binding).toBe(`capture:${symbol.id}`);
            continue;
          }
          expect(symbol.binding).toMatch(/^wgsl:[A-Za-z_]\w*$/);
          const identifier = symbol.binding!.slice('wgsl:'.length);
          expect(
            sourceTexts.some(source => new RegExp(`\\b${identifier}\\b`).test(source)),
            `${name}: ${symbol.binding}`
          ).toBe(true);
        }
      });
      it.skipIf(!katex)(`${name} TeX parses with the term macro`, () => {
        const formula = entry.formula;
        if ('formula' in formula) return;
        expect(() =>
          katex!.renderToString(formula.tex, {
            macros: FORMULA_TEX_MACROS,
            trust: true,
            throwOnError: true
          })
        ).not.toThrow();
      });
    }
  }
});
