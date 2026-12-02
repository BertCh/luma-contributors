// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import typescript from 'typescript';
import {expect, it, vi} from 'vitest';
import {extractSnippets} from '../analysis-core/doc-snippet-diagnostics.test-utils';

function runGuideExample(
  marker: string,
  bindings: Record<string, unknown>,
  modules: Record<string, object>,
  result = ''
): unknown {
  const snippet = extractSnippets('splat-analysis.md').find(example =>
    example.code.includes(marker)
  );
  if (!snippet) throw new Error(`Missing splat guide example with ${marker}`);
  const {outputText} = typescript.transpileModule(snippet.code, {
    compilerOptions: {
      target: typescript.ScriptTarget.ES2022,
      module: typescript.ModuleKind.CommonJS
    }
  });
  const requirePublic = (specifier: string) => {
    if (!Object.hasOwn(modules, specifier)) throw new Error(`Unexpected import ${specifier}`);
    return modules[specifier];
  };
  return new Function('require', 'exports', ...Object.keys(bindings), `${outputText}\n${result}`)(
    requirePublic,
    {},
    ...Object.values(bindings)
  );
}

it('passes coverage validity and both readable loss views to zonal statistics', () => {
  const candidateOverflow = {id: 'coverage-capacity'};
  const precisionCullCount = {id: 'graph-owned-coverage-precision'};
  const incomplete = {id: 'zonal-incomplete'};
  const opacityMeans = {id: 'opacity-means'};
  const opacity = {id: 'opacity'};
  const validity = {id: 'validity'};
  const grid = {width: 1, height: 1};
  const coverage = vi.fn(function () {
    return {status: {candidateOverflow, precisionCullCount}};
  });
  const zonalStatistics = vi.fn(function () {});
  const makeBand = vi.fn(() => ({kind: 'buffer'}));
  runGuideExample(
    'const coverageParameters = new GPUParameterBuffer',
    {
      graph: {add: vi.fn()},
      frameProducer: {port: {}},
      opacity,
      validity,
      candidateOverflow,
      grid,
      zones: {},
      zoneCapacity: 1,
      opacityMeans,
      incomplete
    },
    {
      '@luma-contributors/analysis/analysis-core': {
        GPUParameterBuffer: class {
          importToGraph() {
            return {};
          }
        }
      },
      '@luma-contributors/analysis/raster-analysis': {
        GPURasterZonalStatistics: zonalStatistics,
        makeGPURasterBand: makeBand
      },
      '@luma-contributors/analysis/splat-analysis': {
        GPUSplatCoverage: coverage,
        getGPUSplatCoverageParameterValues: () => []
      }
    }
  );
  expect(makeBand).toHaveBeenCalledWith(opacity, grid, {validity});
  expect(zonalStatistics).toHaveBeenCalledWith(
    expect.objectContaining({
      values: makeBand.mock.results[0]?.value,
      incompleteSources: [candidateOverflow, precisionCullCount],
      output: {mean: opacityMeans, status: {incomplete}}
    })
  );
});

it('hands all three single-observation fusion status views to mesh extraction', () => {
  const status = {
    candidateOverflow: {id: 'fusion-capacity'},
    precisionCullCount: {id: 'fusion-precision'},
    complete: {id: 'fusion-complete'}
  };
  const fusedFields = {distances: {}, weights: {}, status};
  const fusedMesh = {status: {candidateOverflow: {}, precisionCullCount: {}, complete: {}}};
  const fusion = vi.fn(function () {});
  const mesh = vi.fn(function () {});
  runGuideExample(
    "id: 'density-mesh'",
    {
      graph: {add: vi.fn()},
      scene: {},
      grid: {},
      voxelOutput: {status: {}},
      densityMesh: {},
      depthRaster: {},
      observations: [{}],
      fusionStatuses: [status],
      fusedFields,
      fusedMesh
    },
    {
      '@luma-contributors/analysis/splat-analysis': {
        GPUSplatTSDFFusion: fusion,
        GPUSplatToMesh: mesh,
        GPUSplatToVoxelGrid: class {}
      }
    }
  );
  expect(fusion).toHaveBeenCalledOnce();
  expect(mesh).toHaveBeenLastCalledWith(
    expect.objectContaining({fieldStatus: status, output: fusedMesh})
  );
});

it('combines capacity, precision and completeness across fusion observations', () => {
  const combineFusionStatus = runGuideExample(
    'function combineFusionStatus',
    {},
    {},
    'return combineFusionStatus;'
  ) as (observations: readonly object[]) => object;
  expect(
    combineFusionStatus([
      {candidateOverflow: 0, precisionCullCount: 0, complete: 1},
      {candidateOverflow: 1, precisionCullCount: 2, complete: 0},
      {candidateOverflow: 0, precisionCullCount: 3, complete: 1}
    ])
  ).toEqual({candidateOverflow: 1, precisionCullCount: 5, complete: 0});
  expect(
    combineFusionStatus([
      {candidateOverflow: 0, precisionCullCount: 0xffffffff, complete: 0},
      {candidateOverflow: 0, precisionCullCount: 1, complete: 0}
    ])
  ).toEqual({candidateOverflow: 0, precisionCullCount: 0xffffffff, complete: 0});
  expect(
    combineFusionStatus([
      {candidateOverflow: 0, precisionCullCount: 0, complete: 1},
      {candidateOverflow: 0, precisionCullCount: 0, complete: 1}
    ])
  ).toEqual({candidateOverflow: 0, precisionCullCount: 0, complete: 1});
});
