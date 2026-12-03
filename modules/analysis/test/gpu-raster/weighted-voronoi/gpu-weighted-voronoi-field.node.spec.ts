// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUWeightedVoronoiField,
  GPU_WEIGHTED_VORONOI_NONE,
  getGPUWeightedVoronoiFieldParameterValues,
  type GPUWeightedVoronoiFieldProps
} from '../../../src/raster-analysis/weighted-voronoi/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeWeightedVoronoiOnCPU,
  DISCONNECTED_SEEDS,
  SHEARED_GRID,
  TIED_SEEDS
} from './weighted-voronoi-oracle';

function makeProps(graph: GPUCommandGraph, width = 19): GPUWeightedVoronoiFieldProps {
  return {
    id: 'voronoi-test',
    grid: {...TIED_SEEDS.grid, width},
    seedPositions: createTransientView(graph, 'positions', 'float32x2', 2),
    seedWeights: createTransientView(graph, 'weights', 'float32', 2),
    parameters: createTransientView(graph, 'parameters', 'float32', 10),
    mask: createTransientView(graph, 'mask', 'uint32', width),
    output: {
      allocation: createTransientView(graph, 'allocation', 'uint32', width),
      distances: createTransientView(graph, 'distances', 'float32', width),
      validity: createTransientView(graph, 'validity', 'uint32', width),
      cellCount: createTransientView(graph, 'counts', 'uint32', 2),
      status: {approximation: createTransientView(graph, 'approximation', 'uint32', 1)}
    }
  };
}

it('refuses unsupported configuration, shapes, storage aliasing and unwritten statuses', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const check = (overrides: Partial<GPUWeightedVoronoiFieldProps>, message: string) => {
      expect(() => new GPUWeightedVoronoiField({...props, ...overrides})).toThrow(
        `voronoi-test ${message}`
      );
    };
    check({metric: 'euclidean' as never}, 'metric must be additive, multiplicative or power');
    check({mode: 'automatic' as never}, 'mode must be exact or jump-flood');
    check({cellSizeMode: 'geographic'}, 'cellSizeMode must be uniform');
    check(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      'does not support longitude-latitude coordinates'
    );
    check(
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      'does not support the none metric'
    );
    check({grid: {...props.grid, width: 0}}, 'grid.width must be an integer in [1, 16384]');
    check({grid: {...props.grid, height: 16385}}, 'grid.height must be an integer in [1, 16384]');
    check({grid: {...props.grid, width: 16384, height: 16384}}, 'grid cell count must');
    check(
      {grid: {...props.grid, pixelInterpretation: 'unknown' as never}},
      'grid.pixelInterpretation must be area or point'
    );
    check(
      {grid: {...props.grid, affine: [1, 0, NaN, 0, 1, 0]}},
      'grid.affine must be an array of six finite values'
    );
    check(
      {grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}},
      'grid.affine axes must be invertible'
    );
    check(
      {grid: {...props.grid, affine: [2 ** 40, 0, 0, 0, 1, 0]}},
      'grid.affine must keep absolute local coordinate contributions within'
    );
    check(
      {mode: 'jump-flood', grid: {...props.grid, affine: [2 ** -80, 0, 0, 0, 1, 0]}},
      'grid.affine inverse axes must be within'
    );
    check(
      {
        grid: {...props.grid, width: 1024, height: 1024},
        seedPositions: createTransientView(graph, 'large-positions', 'float32x2', 1024)
      },
      'grid cell count times seedPositions.length must'
    );
    check(
      {parameters: createTransientView(graph, 'short-parameters', 'float32', 9)},
      'parameters must contain at least 10 values'
    );
    check(
      {seedPositions: createTransientView(graph, 'too-many-seeds', 'float32x2', 1025)},
      'seedPositions.length must be an integer in [1, 1024]'
    );
    check(
      {seedPositions: createTransientView(graph, 'no-seeds', 'float32x2', 0)},
      'seedPositions.length must be an integer in [1, 1024]'
    );
    check(
      {seedPositions: createTransientView(graph, 'scalar-seeds', 'float32', 2) as never},
      'seedPositions must be packed'
    );
    check(
      {seedWeights: createTransientView(graph, 'short-weights', 'float32', 1)},
      'seedWeights must have 2 rows'
    );
    check({mask: createTransientView(graph, 'short-mask', 'uint32', 18)}, 'mask must have 19 rows');
    check(
      {output: {...props.output, status: {} as never}},
      'output.status.approximation must be a view'
    );
    check(
      {output: {...props.output, status: undefined as never}},
      'output.status must provide one uint32 approximation row'
    );
    const unsupportedStatus = {...props.output.status, complete: props.output.status.approximation};
    check({output: {...props.output, status: unsupportedStatus}}, 'output.status.complete');
    check(
      {output: {...props.output, allocation: props.mask!}},
      'outputs must not share buffers with inputs'
    );
    check(
      {output: {...props.output, validity: props.output.allocation}},
      'output views must use separate buffers'
    );
    for (const [name, length] of [
      ['allocation', 19],
      ['distances', 19],
      ['validity', 19],
      ['cellCount', 2]
    ] as const) {
      check(
        {
          output: {
            ...props.output,
            [name]: createTransientView(graph, `short-${name}`, 'uint32', 1)
          }
        },
        `output.${name} must have ${length} rows`
      );
    }
    check(
      {output: {...props.output, status: {approximation: props.output.cellCount}}},
      'output.status.approximation must have 1 rows'
    );
    check(
      {output: {...props.output, distances: props.output.validity as never}},
      'output.distances must be packed'
    );
    const contributor = new GPUWeightedVoronoiField(props);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      /voronoi-test.*target graph/
    );
  } finally {
    device.destroy();
  }
});

it('keeps the 1,024-seed exact power route inside core WGSL limits', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const seedCount = 1024;
    const contributor = new GPUWeightedVoronoiField({
      ...props,
      metric: 'power',
      seedPositions: createTransientView(graph, 'maximum-positions', 'float32x2', seedCount),
      seedWeights: createTransientView(graph, 'maximum-weights', 'float32', seedCount),
      output: {
        ...props.output,
        cellCount: createTransientView(graph, 'maximum-counts', 'uint32', seedCount)
      }
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const [kernel] = sources.getConfigurations('voronoi-test-exact-tiles');
    expect(kernel.source).toContain('const SEED_ROUNDS = 16u;');
    expect(kernel.source).toContain('let sumError = getAdditionRoundingError(');
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('packs the full affine relative to a local origin and validates the inverse', () => {
  const {grid, localOrigin} = SHEARED_GRID;
  const destination = new Float32Array(11).fill(-12);
  expect(
    getGPUWeightedVoronoiFieldParameterValues({localOrigin, mode: 'jump-flood'}, grid, destination)
  ).toBe(destination);
  expect(Array.from(destination.slice(0, 6))).toEqual([2, 1, 5, 1, -3, 2]);
  expect(Array.from(destination.slice(6, 10))).toEqual(
    Array.from(Float32Array.of(3 / 7, 1 / 7, 1 / 7, -2 / 7))
  );
  expect(destination[10]).toBe(-12);
  expect(() => getGPUWeightedVoronoiFieldParameterValues({}, grid, new Float32Array(9))).toThrow(
    /hold 10 values/
  );
  expect(() => getGPUWeightedVoronoiFieldParameterValues({localOrigin: [NaN, 0]}, grid)).toThrow(
    /localOrigin must be finite/
  );
  expect(() =>
    getGPUWeightedVoronoiFieldParameterValues({}, {...grid, affine: [1, 2, 0, 2, 4, 0]})
  ).toThrow(/axes must be invertible/);
  expect(() =>
    getGPUWeightedVoronoiFieldParameterValues({}, {...grid, affine: [2 ** 40, 0, 0, 0, 1, 0]})
  ).toThrow(/absolute local coordinate contributions/);
  expect(() =>
    getGPUWeightedVoronoiFieldParameterValues(
      {mode: 'jump-flood'},
      {...grid, affine: [2 ** -80, 0, 0, 0, 1, 0]}
    )
  ).toThrow(/inverse axes must be within/);
});

it.each([
  'exact',
  'jump-flood'
] as const)('rejects %s affines whose determinant vanishes or changes sign through packing', mode => {
  const device = createNullWebGPUDevice();
  try {
    const props = makeProps(new GPUCommandGraph(device));
    const affineCases = [
      [[1, 1 + 2 ** -24, 0, 3, 3 + 3 * 2 ** -24, 0], /axes must be invertible/],
      [[1, 1 + 2 ** -24, 0, 3, 3, 0], /axes must be invertible/],
      [[1, 1 + 2 ** -24, 0, 3, 3 + 5 * 2 ** -25, 0], /determinant must keep its sign/]
    ] as const;
    for (const [affine, message] of affineCases) {
      const grid = {...props.grid, affine};
      expect(() => getGPUWeightedVoronoiFieldParameterValues({mode}, grid)).toThrow(message);
      expect(() => new GPUWeightedVoronoiField({...props, grid, mode})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('the brute-force oracle gives ordinary zones and lowest-row ties for equal weights', () => {
  const result = computeWeightedVoronoiOnCPU(TIED_SEEDS);
  expect(Array.from(result.allocation)).toEqual([0, 0, 0, 1, 1]);
  expect(Array.from(result.distances)).toEqual([-1, 0, 1, 0, -1]);
  expect(Array.from(result.cellCount)).toEqual([3, 2]);
});

it('the multiplicative oracle assigns a disconnected region to the heavy seed', () => {
  const result = computeWeightedVoronoiOnCPU(DISCONNECTED_SEEDS);
  expect(Array.from(result.allocation.slice(0, 8))).toEqual([0, 0, 1, 1, 1, 0, 0, 0]);
  expect(result.distances[0]).toBe(15 / 8);
  expect(Array.from(result.cellCount)).toEqual([14, 3, 0, 0]);
});

it('the power oracle considers outside seeds and writes no-data for excluded cells', () => {
  const result = computeWeightedVoronoiOnCPU(SHEARED_GRID);
  expect(result.allocation[0]).toBe(0);
  expect(result.distances[0]).toBe(-18);
  expect(result.allocation[1]).toBe(GPU_WEIGHTED_VORONOI_NONE);
  expect(result.validity[1]).toBe(0);
  expect(result.distances[1]).toBeNaN();
  expect(result.cellCount[3]).toBe(0);
  expect(result.cellCount.reduce((sum, count) => sum + count)).toBe(85);
});

it('snapshots port maps, parses both shaders and bounds the pass schedule', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const contributor = new GPUWeightedVoronoiField(props);
    props.grid.width = 1000;
    props.metric = 'power';
    props.output.distances = props.parameters;
    props.output.status.approximation = props.output.cellCount;

    const exactNodes = contributor.getCommandNodes(graph);
    expect(exactNodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const exactSources = getParsedKernelSources(exactNodes);
    const exact = exactSources.get('voronoi-test-exact-tiles')!;
    expect(exact).toContain('const WIDTH = 19u;');
    expect(exact).toContain('let score = distance - weight;');
    expect(exact).toContain('lowerBound <= bestUpperBound');
    expect(exact).toContain('score == bestScore && seedIndex < bestIndex');

    const jumpGraph = new GPUCommandGraph(device);
    const jump = new GPUWeightedVoronoiField({
      ...makeProps(jumpGraph),
      mode: 'jump-flood',
      metric: 'multiplicative'
    });
    const jumpNodes = jump.getCommandNodes(jumpGraph);
    expect(jumpNodes).toHaveLength(jump.estimatedCommandNodeCount);
    const jumpSources = getParsedKernelSources(jumpNodes);
    const passes = jumpNodes.filter(node => /jump-flood-\d+$/.test(node.id));
    expect(passes.map(node => jumpSources.constantsById.get(node.id)?.['JUMP_STEP'])).toEqual([
      16, 8, 4, 2, 1
    ]);
    expect(new Set(passes.map(node => jumpSources.get(node.id))).size).toBe(1);
    expect(jumpSources.get('voronoi-test-approximation')).toContain('= 1u;');
    for (const kernel of [...exactSources.configurations, ...jumpSources.configurations]) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('validates required untyped arguments before dereferencing them', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = makeProps(new GPUCommandGraph(device));
    const check = (overrides: Partial<GPUWeightedVoronoiFieldProps>, message: RegExp) =>
      expect(
        () => new GPUWeightedVoronoiField({...props, ...overrides, id: 'named-raster'})
      ).toThrow(message);
    check({grid: undefined as never}, /^named-raster grid must be a raster metadata object$/);
    check(
      {grid: {...props.grid, affine: null as never}},
      /^named-raster grid\.affine must be an array of six finite values$/
    );
    check({output: undefined as never}, /^named-raster output must be a raster result object$/);
    check(
      {parameters: undefined as never},
      /^named-raster parameters must be one packed view; received undefined$/
    );
  } finally {
    device.destroy();
  }
});

it('admits tiny forward axes in exact mode and checks the inverse only for jump flooding', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 2);
    const grid = {...props.grid, affine: [2 ** -80, 0, 0, 0, 1, 0] as const};
    expect(Array.from(getGPUWeightedVoronoiFieldParameterValues({}, grid))).toEqual([
      2 ** -80,
      0,
      0,
      0,
      1,
      0,
      0,
      0,
      0,
      0
    ]);
    expect(() => new GPUWeightedVoronoiField({...props, grid})).not.toThrow();
    expect(() => new GPUWeightedVoronoiField({...props, grid, mode: 'jump-flood'})).toThrow(
      /^voronoi-test grid\.affine inverse axes must be within/
    );
  } finally {
    device.destroy();
  }
});

it('the oracle retains all positive weights across a common scale change', () => {
  for (const scale of [1, 2]) {
    const result = computeWeightedVoronoiOnCPU({
      ...TIED_SEEDS,
      grid: {...TIED_SEEDS.grid, width: 1},
      positions: Float32Array.of(0, 0, 1, 0),
      weights: Float32Array.of(scale * 2 ** -33, scale),
      metric: 'multiplicative'
    });
    expect(Array.from(result.allocation)).toEqual([0]);
    expect(Array.from(result.distances)).toEqual([0]);
    expect(Array.from(result.cellCount)).toEqual([1, 0]);
  }
});
