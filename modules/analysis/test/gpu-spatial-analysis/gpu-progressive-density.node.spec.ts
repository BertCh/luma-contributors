// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUPointDensity} from '../../src/gpu-spatial-analysis/point-density/gpu-point-density';
import {
  GPUProgressiveDensity,
  getGPUProgressiveDensityBatchParameterValues,
  type GPUProgressiveDensityProps
} from '../../src/gpu-spatial-analysis/point-density/progressive-density/index';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {
  BATCH_ENDS,
  BOUNDS,
  GEOMETRIC_BOUNDARY_COUNTS,
  GRID_SIZE,
  MAXIMUM_CONTRIBUTION,
  POPULATION,
  ROUNDED_BOUNDARY_COUNTS,
  ROUNDING_BOUNDARY_GRID,
  ROUNDING_BOUNDARY_ROW,
  computeDensityCensus,
  computeDensityInterval
} from './progressive-density-reference';

function createProps(graph: GPUCommandGraph, batchRowCount = 2): GPUProgressiveDensityProps {
  let sequence = 0;
  const integers = (length: number) =>
    createTransientView(graph, `integer-${sequence++}`, 'uint32', length);
  const floats = (length: number) =>
    createTransientView(graph, `float-${sequence++}`, 'float32', length);
  const retained = (id: string, length: number) =>
    graph.createDataView(
      graph.importBuffer({
        id,
        byteLength: length * Uint32Array.BYTES_PER_ELEMENT,
        usage: Buffer.STORAGE
      }),
      {format: 'uint32', length}
    );
  const positions = createTransientView(graph, 'positions', 'float32x2', batchRowCount);
  const weights = floats(batchRowCount);
  return {
    id: 'bounded-grid',
    populationRowCount: POPULATION.length,
    bounds: [...BOUNDS],
    gridSize: [...GRID_SIZE],
    positions:
      batchRowCount > 0
        ? positions
        : graph.createDataView(positions.buffer, {
            format: 'float32x2',
            length: 0,
            byteOffset: positions.buffer.byteLength
          }),
    weights:
      batchRowCount > 0
        ? weights
        : graph.createDataView(weights.buffer, {
            format: 'float32',
            length: 0,
            byteOffset: weights.buffer.byteLength
          }),
    parameters: integers(3),
    state: {progress: retained('retained-progress', 3), sum: retained('retained-sum', 6)},
    output: {
      values: floats(6),
      upperBound: floats(6),
      rowCount: integers(1),
      coverage: floats(1),
      status: {complete: integers(1), approximation: integers(1), invalidCount: integers(1)}
    }
  };
}

it.each([
  [
    {populationRowCount: 2 ** 24 + 1},
    /bounded-grid populationRowCount must be an integer in \[0, 16777216\]/
  ],
  [{populationRowCount: 1}, /bounded-grid positions.length must be an integer in \[0, 1\]/],
  [
    {gridSize: [3] as unknown as typeof GRID_SIZE},
    /bounded-grid gridSize must contain two integers/
  ],
  [{gridSize: [0, 2] as const}, /bounded-grid gridSize\[0\] must be an integer in \[1, 16777216\]/],
  [
    {gridSize: [3, 1.5] as const},
    /bounded-grid gridSize\[1\] must be an integer in \[1, 16777216\]/
  ],
  [
    {gridSize: [2 ** 16, 2 ** 9] as const},
    /bounded-grid gridSize\[0\] \* gridSize\[1\] must be at most 16777216/
  ],
  [
    {bounds: [0, 0, 6] as unknown as typeof BOUNDS},
    /bounded-grid bounds must contain four literal endpoints/
  ],
  [{bounds: [7, 0, 6, 2] as const}, /bounded-grid bounds must be ordered finite float32 endpoints/],
  [
    {bounds: [0, 0, NaN, 2] as const},
    /bounded-grid bounds must be ordered finite float32 endpoints/
  ],
  [
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'} as const},
    /bounded-grid does not support longitude-latitude coordinates/
  ]
] as const)('rejects invalid construction options %j', (overrides, message) => {
  const device = createNullWebGPUDevice();
  try {
    const props = createProps(new GPUCommandGraph(device));
    expect(() => new GPUProgressiveDensity({...props, ...overrides})).toThrow(message);
  } finally {
    device.destroy();
  }
});

it('rejects bad port layouts, unsupported status and buffer aliasing', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const {positions, parameters, state, output} = props;
    const missing = undefined as never;
    const construct = (overrides: Partial<GPUProgressiveDensityProps>) => () =>
      new GPUProgressiveDensity({...props, ...overrides});
    const shortFloat = createTransientView(graph, 'short-float', 'float32', 1);
    const shortInteger = createTransientView(graph, 'short-integer', 'uint32', 1);
    const stridedPositions = graph.createDataView(
      createTransientView(graph, 'wide', 'float32x2', 4).buffer,
      {format: 'float32x2', length: 2, byteStride: 16}
    );
    expect(construct({positions: missing})).toThrow(
      /bounded-grid positions must be one packed view/
    );
    expect(construct({positions: stridedPositions})).toThrow(
      /bounded-grid positions must be packed/
    );
    expect(construct({weights: positions as never})).toThrow(/bounded-grid weights must be packed/);
    expect(construct({weights: shortFloat})).toThrow(/bounded-grid weights must have 2 rows/);
    expect(construct({parameters: shortInteger})).toThrow(
      /bounded-grid parameters must have 3 rows/
    );
    expect(construct({state: missing})).toThrow(/bounded-grid state must be a map of packed views/);
    expect(construct({output: missing})).toThrow(
      /bounded-grid output must be a map of packed views/
    );
    expect(construct({output: {...output, status: missing}})).toThrow(
      /bounded-grid output.status must be a map of one-row uint32 views/
    );
    expect(construct({state: {...state, progress: shortInteger}})).toThrow(
      /bounded-grid state.progress must have 3 rows/
    );
    expect(construct({state: {...state, sum: shortInteger}})).toThrow(
      /bounded-grid state.sum must have 6 rows/
    );
    for (const name of ['values', 'upperBound'] as const) {
      expect(construct({output: {...output, [name]: shortFloat}})).toThrow(
        new RegExp(`bounded-grid output\\.${name} must have 6 rows`)
      );
    }
    for (const name of ['rowCount', 'coverage'] as const) {
      const format = output[name].format;
      const long = createTransientView(graph, `long-${name}`, format, 2);
      expect(construct({output: {...output, [name]: long}})).toThrow(
        new RegExp(`bounded-grid output\\.${name} must have 1 rows`)
      );
    }
    for (const name of ['complete', 'approximation', 'invalidCount'] as const) {
      expect(
        construct({output: {...output, status: {...output.status, [name]: parameters}}})
      ).toThrow(new RegExp(`bounded-grid output\\.status\\.${name} must have 1 rows`));
    }
    const unsupportedStatus = {...output.status, overflow: shortInteger};
    expect(construct({output: {...output, status: unsupportedStatus}})).toThrow(
      /bounded-grid output.status.overflow has no writer/
    );
    expect(construct({parameters: state.progress})).toThrow(
      /bounded-grid outputs must not share buffers with inputs: state.progress conflicts with parameters/
    );
    const statusOnProgress = graph.createDataView(state.progress.buffer, {
      format: 'uint32',
      length: 1
    });
    expect(construct({output: {...output, rowCount: statusOnProgress}})).toThrow(
      /bounded-grid outputs must not share buffers with inputs: output.rowCount conflicts with state.progress/
    );
    expect(construct({output: {...output, upperBound: output.values}})).toThrow(
      /bounded-grid .*output\.(values|upperBound)/
    );
  } finally {
    device.destroy();
  }
});

it('refuses either retained state view when its buffer is graph scratch', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    for (const field of ['progress', 'sum'] as const) {
      const transient = createTransientView(
        graph,
        `transient-${field}`,
        'uint32',
        props.state[field].length
      );
      expect(
        () => new GPUProgressiveDensity({...props, state: {...props.state, [field]: transient}})
      ).toThrow(`bounded-grid state.${field} must use a non-transient buffer`);
    }
  } finally {
    device.destroy();
  }
});

it('packs runtime declaration words in order and refuses values that would wrap', () => {
  const declaration = {rowOffset: 2, remainingRowCount: 4, maximumContribution: 5};
  expect(getGPUProgressiveDensityBatchParameterValues(declaration)).toEqual(
    Uint32Array.of(2, 4, 5)
  );
  for (const [name, value] of [
    ['rowOffset', -1],
    ['remainingRowCount', 2 ** 32],
    ['maximumContribution', 1.5]
  ] as const) {
    expect(() =>
      getGPUProgressiveDensityBatchParameterValues({...declaration, [name]: value})
    ).toThrow(new RegExp(`progressive-density ${name} must be an integer in \\[0, 16777216\\]`));
  }
});

it.each([
  [0, false, 3, false],
  [0, true, 3, false],
  [2, false, 7, false],
  [2, true, 10, false],
  [2, true, 11, true]
] as const)('declares the fixed budget for %i rows with weights %s', (rowCount, weighted, nodeCount, viewBounds) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createProps(graph, rowCount);
    if (!weighted) props.weights = undefined;
    if (viewBounds) props.bounds = [0, 0, 1e22, 2];
    const parameters = props.parameters;
    const complete = props.output.status.complete;
    const contributor = new GPUProgressiveDensity(props);
    Object.assign(props.bounds, [10, 10, 12, 12]);
    Object.assign(props.gridSize, [1, 1]);
    props.parameters = props.state.progress;
    props.output.status.complete = props.output.status.approximation;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(nodeCount);
    expect(contributor.estimatedCommandNodeCount).toBe(rowCount === 0 ? 3 : weighted ? 11 : 8);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const prepare = getWGSLKernelNodeRecord(graph, 'bounded-grid-prepare-batch');
    expect(prepare?.bindings[0].view).toBe(parameters);
    expect(prepare?.source).toContain(
      'remainingRowCount != POPULATION_ROW_COUNT - rowOffset - BATCH_ROW_COUNT'
    );
    const progress = getWGSLKernelNodeRecord(graph, 'bounded-grid-publish-progress');
    expect(progress?.bindings.find(binding => binding.name === 'complete')?.view).toBe(complete);
    const interval = getWGSLKernelNodeRecord(graph, 'bounded-grid-publish-interval');
    expect(interval?.invocationCount).toBe(6);
    expect(interval?.source).toContain('f32(observed + unseenBudget)');
    const bounds = getWGSLKernelNodeRecord(graph, 'bounded-grid-batch-density-grid-bounds');
    if (viewBounds) {
      expect(bounds?.source).toContain(`array<f32, 4>(0.0, 0.0, ${Math.fround(1e22)}, 2.0)`);
    } else {
      expect(bounds).toBeUndefined();
    }
    const sanitize = getWGSLKernelNodeRecord(graph, 'bounded-grid-sanitize-positions');
    if (rowCount > 0) {
      expect(sanitize?.bindings.map(binding => binding.type)).toEqual(['u32', 'u32']);
      expect(sanitize?.source).toContain('isFiniteValueBits(xWord) && isFiniteValueBits(yWord)');
      expect(sanitize?.source).toContain(
        'finiteWords[destination + 1u] = select(outsideWord, yWord, isFinitePosition)'
      );
      for (const statistic of weighted ? ['counts', 'sums'] : ['counts']) {
        const gridNodes = nodes.filter(node =>
          node.id.startsWith(`bounded-grid-batch-density-${statistic}`)
        );
        expect(
          gridNodes.some(node =>
            node.resources?.some(
              resource => 'buffer' in resource && resource.buffer === sanitize?.bindings[1].view
            )
          )
        ).toBe(true);
        expect(
          gridNodes.some(node =>
            node.resources?.some(
              resource => 'buffer' in resource && resource.buffer === props.positions
            )
          )
        ).toBe(false);
      }
    } else {
      expect(sanitize).toBeUndefined();
      expect(props.positions.byteOffset).toBe(props.positions.buffer.byteLength);
      if (props.weights) expect(props.weights.byteOffset).toBe(props.weights.buffer.byteLength);
    }
    const weights = getWGSLKernelNodeRecord(graph, 'bounded-grid-validate-weights');
    if (weighted && rowCount > 0) {
      expect(weights?.source).toContain('atomicAdd(&progress[progressOffset + 1u], 1u)');
    } else {
      expect(weights).toBeUndefined();
    }
  } finally {
    device.destroy();
  }
});

it.each([
  ['last plain-decimal integer', 1e21 - 2 ** 17, false, false],
  ['first exponent-form integer', 1e21, true, false],
  ['last narrow float32 endpoint', 2 ** 125 - 2 ** 101, true, false],
  ['endpoint that rounds up to wide', 2 ** 125 - 2 ** 100, false, true],
  ['first wide float32 endpoint', 2 ** 125, false, true]
] as const)('shares ordinary density routing at the %s', (_label, endpoint, usesBoundsView, wide) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createProps(graph);
    const bounds = [0, 0, endpoint, 2] as const;
    const ordinary = new GPUPointDensity({
      id: 'ordinary-grid',
      positions: props.positions,
      bounds,
      gridSize: props.gridSize,
      output: {values: props.output.values}
    });
    const ordinaryNodes = ordinary.getCommandNodes(graph);
    expect(ordinaryNodes.some(node => node.id === 'ordinary-grid-grid-bounds')).toBe(
      usesBoundsView
    );
    expect(ordinaryNodes.some(node => node.id.includes('-grid-keys-'))).toBe(wide);
    const progressiveProps = {...props, bounds, weights: undefined};
    if (wide) {
      expect(() => new GPUProgressiveDensity(progressiveProps)).toThrow(
        'bounded-grid bounds must stay below the ordinary point density wide-bound threshold'
      );
    } else {
      const progressive = new GPUProgressiveDensity(progressiveProps);
      const progressiveNodes = progressive.getCommandNodes(graph);
      expect(
        progressiveNodes.some(node => node.id === 'bounded-grid-batch-density-grid-bounds')
      ).toBe(usesBoundsView);
      expect(progressiveNodes.some(node => node.id.includes('-grid-keys-'))).toBe(false);
    }
  } finally {
    device.destroy();
  }
});

it('distinguishes exact edge membership from round-to-nearest float32 assignment', () => {
  const position = ROUNDING_BOUNDARY_ROW[0];
  const minimum = ROUNDING_BOUNDARY_GRID.bounds[0];
  const midpoint = 0;
  expect(position).toBeLessThan(midpoint);
  expect(position - minimum).toBeLessThan(1);
  expect(Math.fround(position - minimum)).toBe(1);
  expect([Number(position < midpoint), Number(position >= midpoint)]).toEqual(
    GEOMETRIC_BOUNDARY_COUNTS
  );
  const roundedColumn = Math.floor(Math.fround(position - minimum));
  expect([Number(roundedColumn === 0), Number(roundedColumn === 1)]).toEqual(
    ROUNDED_BOUNDARY_COUNTS
  );
});

it('finds hand-checkable counts, weighted totals and tight adversarial intervals', () => {
  expect(computeDensityCensus(POPULATION, false)).toEqual([2, 1, 0, 0, 0, 3]);
  const census = computeDensityCensus(POPULATION, true);
  expect(census).toEqual([3, 0, 0, 0, 0, 15]);
  for (const end of BATCH_ENDS) {
    const interval = computeDensityInterval(
      POPULATION.slice(0, end),
      POPULATION.length - end,
      true,
      MAXIMUM_CONTRIBUTION
    );
    for (const [cell, total] of census.entries()) {
      expect(interval.values[cell]).toBeLessThanOrEqual(total);
      expect(interval.upperBound[cell]).toBeGreaterThanOrEqual(total);
    }
  }
  expect(computeDensityInterval(POPULATION.slice(0, 5), 3, true, 5)).toEqual({
    values: [3, 0, 0, 0, 0, 0],
    upperBound: [18, 15, 15, 15, 15, 15]
  });
  expect(computeDensityInterval(POPULATION, 0, true, 5)).toEqual({
    values: census,
    upperBound: census
  });
});
