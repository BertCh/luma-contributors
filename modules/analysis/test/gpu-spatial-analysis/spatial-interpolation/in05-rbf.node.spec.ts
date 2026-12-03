// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {GPULocalKriging} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {GPULocalRBF} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf';
import {getTiledEquilibratedSolveStorageBytes} from '../../../src/gpu-spatial-analysis/spatial-interpolation/tiled-equilibrated-solve-wgsl';
import {
  GPUGlobalRBF,
  getGPUGlobalRBFParameterValues
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/global-rbf/index';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources,
  getWorkgroupMemoryBytes
} from '../../utils/gpu-contributor-test-utils';
import {
  predictIndependentOrdinaryKriging,
  predictNearestRBF,
  predictTwoSampleGlobalRBF,
  ROUNDED_DISTANCE_TIE_HEIGHT
} from './in05-rbf-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createLocalRBFProps(graph: GPUCommandGraph, sampleCount: number = 2) {
  return {
    positions: createTransientView(graph, 'positions', 'float32x2', sampleCount),
    values: createTransientView(graph, 'values', 'float32', sampleCount),
    queries: createTransientView(graph, 'queries', 'float32x2', 2),
    output: {
      values: createTransientView(graph, 'results', 'float32x4', 2),
      status: createTransientView(graph, 'statuses', 'uint32', 2)
    }
  };
}

function createGlobalRBFProps(graph: GPUCommandGraph) {
  return {
    ...createLocalRBFProps(graph),
    output: {
      values: createTransientView(graph, 'predictions', 'float32', 2),
      validity: createTransientView(graph, 'validity', 'uint32', 2),
      status: {
        code: createTransientView(graph, 'status-code', 'uint32', 1),
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'limit', 'uint32', 1)
      }
    }
  };
}

it('derives hand-checkable one-basis predictions, two global eigencoefficients and ordinary weights', () => {
  const positions = [
    [0, 0],
    [0, 0],
    [-1, 0],
    [1, 0]
  ] as const;
  expect(predictNearestRBF(positions, [NaN, 99, 5, 9], [0, -1, 0, 0], [0, 0], 1)).toBeCloseTo(
    5 / Math.E,
    14
  );
  expect(predictNearestRBF(positions, [NaN, 99, 5, 9], [0, -1, 0, 0], [0, 0], 0.5)).toBeNaN();
  // Inverse quadratic off-diagonal 1/2, diagonal 5/4. With b=[2,-1], weights are [16/7,-12/7].
  expect(predictTwoSampleGlobalRBF('inverse-quadratic', 0, 0.5, 0.25)).toBeCloseTo(10 / 7, 14);
  expect(predictTwoSampleGlobalRBF('inverse-quadratic', 0, 0.5, 0.25, true)).toBeCloseTo(
    30 / 17,
    14
  );
  expect(predictIndependentOrdinaryKriging([0, 0, 3])).toEqual({
    prediction: 1,
    variance: 4 / 3,
    weight: 1 / 3
  });
});

it('distinguishes a squared-distance ranking from a Euclidean tie and rejects nonfinite coordinates', () => {
  const height = ROUNDED_DISTANCE_TIE_HEIGHT;
  expect(Math.fround(1 + height ** 2)).toBe(1 + 2 ** -23);
  expect(Math.fround(Math.hypot(1, height))).toBe(1);
  expect(Math.fround(Math.sqrt(Math.fround(1 + height ** 2)))).toBe(1);
  expect(
    predictNearestRBF(
      [
        [1, height],
        [1, 0]
      ],
      [5, 9],
      [0, 0],
      [0, 0],
      1
    )
  ).toBeCloseTo(5 / Math.E, 14);
  expect(predictNearestRBF([[Infinity, 0]], [5], [0], [0, 0], Infinity)).toBeNaN();
  expect(predictNearestRBF([[0, 0]], [5], [0], [Infinity, 0], Infinity)).toBeNaN();
});

it('selects a shared grid above the auto threshold and filters usable rows before indexing', () => {
  const graph = new GPUCommandGraph(device);
  const props = createLocalRBFProps(graph, 4097);
  const sampleSmoothing = createTransientView(
    graph,
    'smoothing',
    'float32',
    props.positions.length
  );
  const contributor = new GPULocalRBF({...props, sampleSmoothing});
  expect(contributor.sampleIndex).toBe('grid');
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.workload?.variant === 'sample-index-prepare')).toHaveLength(1);
  const source = getGPUCommandNodeKernelSources(nodes)
    .map(kernel => kernel.source)
    .join('\n');
  expect(source).toContain('lattice.valid && isUsableSample(index)');
  expect(source).toContain('sampleSmoothing[sampleSmoothingOffset + sampleRow]');
  expect(source).toContain('separation == distances[neighbor] && sampleRow < neighbors[neighbor]');
  expect(source).toContain('candidateDistanceUncertain');
  expect(() => Reflect.construct(GPULocalRBF, [{...props, sampleIndex: 'tree'}])).toThrow(
    /^local-rbf sampleIndex must be/
  );
  expect(
    () =>
      new GPULocalRBF({
        ...props,
        sampleIndex: 'grid',
        neighborhoods: createTransientView(graph, 'neighbors', 'uint32', 32)
      })
  ).toThrow(/^local-rbf sampleIndex 'grid' needs neighborhoods to be omitted/);
});

it('enforces the same worst-case pair cap for scans and grid fallbacks across chunks', () => {
  const graph = new GPUCommandGraph(device);
  const lengths = [32_768, 32_768];
  const rows = <Format extends 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format
  ) =>
    createVectorView(
      name,
      format,
      lengths.map((length, chunkIndex) =>
        createTransientView(graph, `${name}-${chunkIndex}`, format, length)
      )
    );
  const props = {
    ...createLocalRBFProps(graph, 65_537),
    neighborCount: 1,
    queries: rows('many-queries', 'float32x2'),
    output: {
      values: rows('many-values', 'float32x4'),
      status: rows('many-statuses', 'uint32')
    }
  };
  expect(
    () =>
      new GPULocalRBF({
        ...props,
        sampleIndex: 'brute-force'
      })
  ).toThrow(/^local-rbf sampleIndex brute-force work .* must be at most 4294967296/);
  for (const sampleIndex of ['auto', 'grid'] as const)
    expect(() => new GPULocalRBF({...props, sampleIndex})).toThrow(
      /^local-rbf sampleIndex grid fallback work .* must be at most 4294967296/
    );
  expect(
    new GPULocalRBF({
      ...props,
      positions: createTransientView(graph, 'boundary-positions', 'float32x2', 65_536),
      values: createTransientView(graph, 'boundary-values', 'float32', 65_536)
    }).sampleIndex
  ).toBe('grid');
  expect(
    new GPULocalRBF({
      ...props,
      neighborhoods: createTransientView(graph, 'one-candidate-per-query', 'uint32', 65_536)
    }).sampleIndex
  ).toBe('supplied');
});

it('opts into a bounded workgroup LU without changing the private construction cap', () => {
  const graph = new GPUCommandGraph(device);
  const {positions, queries: supports, output} = createLocalRBFProps(graph, 48);
  const props = {
    positions,
    supports,
    output,
    observations: createTransientView(graph, 'observations', 'float32x4', 48),
    mode: 'ordinary' as const,
    covariance: {model: 'spherical' as const, sill: 1, nugget: 0, range: 0.5}
  };
  expect(() => new GPULocalKriging({...props, neighborCount: 33})).toThrow(
    /^local-kriging neighborCount.*\[1, 32\]/
  );
  expect(() => new GPULocalKriging({...props, neighborCount: 49, solver: 'tiled'})).toThrow(
    /^local-kriging neighborCount.*\[1, 48\]/
  );
  expect(() => Reflect.construct(GPULocalKriging, [{...props, solver: 'direct'}])).toThrow(
    /^local-kriging solver must be/
  );
  const getChunks = <Format extends 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    backing: typeof supports | typeof output.values | typeof output.status
  ) =>
    createVectorView(
      name,
      format,
      [0, backing.rowByteLength].map(byteOffset =>
        graph.createDataView(backing.buffer, {format, length: 1, byteOffset})
      )
    );
  const contributor = new GPULocalKriging({
    ...props,
    supports: getChunks('supports', 'float32x2', supports),
    output: {
      values: getChunks('results', 'float32x4', output.values),
      status: getChunks('statuses', 'uint32', output.status)
    },
    neighborCount: 48,
    solver: 'tiled'
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const solves = nodes.filter(node => node.workload?.variant === 'ordinary-tiled');
  expect(solves.map(solve => solve.workload?.maximumWorkgroupCount)).toEqual([1, 1]);
  const kernels = getGPUCommandNodeKernelSources(solves);
  expect(kernels).toHaveLength(2);
  expect(kernels[0].configurationKey).toBe(kernels[1].configurationKey);
  const {source} = kernels[0];
  expect(source).toContain('var<workgroup> matrix: array<f32, 2401>');
  expect(source).toContain('workgroupUniformLoad(&systemSize)');
  expect(source).toContain('workgroupUniformLoad(&solveSucceeded)');
  expect(source).toContain('column + 1u + lane');
  expect(getWorkgroupMemoryBytes(kernels[0])).toBe(10_064);
  expect(getTiledEquilibratedSolveStorageBytes(49)).toBe(10_064);
  expect(getTiledEquilibratedSolveStorageBytes(56)).toBe(13_024);
});

it('validates global RBF limits and bounds the published PCG graph', () => {
  const graph = new GPUCommandGraph(device);
  const props = createGlobalRBFProps(graph);
  expect(() => Reflect.construct(GPUGlobalRBF, [{...props, kernel: 'cubic'}])).toThrow(
    /^global-rbf kernel must be/
  );
  for (const maximumIterations of [0, 129, 1.5])
    expect(() => new GPUGlobalRBF({...props, maximumIterations})).toThrow(
      /^global-rbf maximumIterations.*\[1, 128\]/
    );
  expect(() => new GPUGlobalRBF({...props, toleranceSquared: -1})).toThrow(
    /^global-rbf toleranceSquared/
  );
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        positions: createTransientView(graph, 'too-many', 'float32x2', 1025)
      })
  ).toThrow(/^global-rbf positions.length.*\[1, 1024\]/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        positions: createTransientView(graph, 'empty', 'float32x2', 0)
      })
  ).toThrow(/^global-rbf positions.length.*\[1, 1024\]/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        values: createTransientView(graph, 'short-values', 'float32', 1)
      })
  ).toThrow(/^global-rbf values must have 2 rows/);
  expect(() =>
    Reflect.construct(GPUGlobalRBF, [
      {
        ...props,
        values: createTransientView(graph, 'wrong-values-type', 'uint32', 2)
      }
    ])
  ).toThrow(/^global-rbf values must.*float32/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        mask: createTransientView(graph, 'short-mask', 'uint32', 1)
      })
  ).toThrow(/^global-rbf mask must have 2 rows/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        parameters: createTransientView(graph, 'bad-parameters', 'float32', 1)
      })
  ).toThrow(/^global-rbf parameters must have 2 rows/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: props.output.validity}}
      })
  ).toThrow(/^global-rbf output.status.complete must have 1 rows/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        output: {...props.output, validity: props.output.status.code}
      })
  ).toThrow(/^global-rbf output.validity must cover queries.length/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        output: {...props.output, values: props.values}
      })
  ).toThrow(/^global-rbf outputs must not share buffers with inputs/);
  expect(
    () =>
      new GPUGlobalRBF({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, iterationCount: props.output.status.code}
        }
      } as typeof props)
  ).toThrow(/^global-rbf output.status.iterationCount/);
  expect(() => getGPUGlobalRBFParameterValues({epsilon: 0})).toThrow(/^global-rbf epsilon/);
  expect(() => getGPUGlobalRBFParameterValues({smoothing: -1})).toThrow(/^global-rbf smoothing/);
  expect([...getGPUGlobalRBFParameterValues()]).toEqual([1, 0]);
  expect([...getGPUGlobalRBFParameterValues({smoothing: 0})]).toEqual([1, 0]);
  expect([...getGPUGlobalRBFParameterValues({epsilon: 0.5, smoothing: 0.25})]).toEqual([0.5, 0.25]);
  const contributor = new GPUGlobalRBF({...props, maximumIterations: 2});
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.some(node => node.id.startsWith('global-rbf-pcg-iteration-1-'))).toBe(true);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
});

it('publishes the staged recursive residual as the PCG stopping test', () => {
  const storedCoefficient = Math.fround(64 / 3);
  expect(64 - Math.fround(3 * storedCoefficient)).toBe(0);
  expect((64 - 3 * storedCoefficient) ** 2).toBe(2 ** -38);
  expect(2 ** -38).toBeGreaterThan(1e-12);
  const graph = new GPUCommandGraph(device);
  const nodes = new GPUGlobalRBF({
    ...createGlobalRBFProps(graph),
    maximumIterations: 1
  }).getCommandNodes(graph);
  const recorded = getGPUCommandNodeKernelSources(
    nodes.filter(node =>
      ['stage-solver-diagnostics', 'solver-status'].includes(node.workload?.variant ?? '')
    )
  );
  expect(recorded).toHaveLength(2);
  expect(recorded[0].source).toContain('bitcast<u32>(residualSquared[residualSquaredOffset])');
  expect(recorded[1].source).toContain('recursiveResidualSquared <= ');
  expect(recorded[1].source).not.toContain('var<storage, read> residualSquared:');
});
