// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {createOperationTestViewGetter} from '../../utils/statistics-dynamics-operation-test-utils';
import {
  computeTerrainStreamOrderOnCPU,
  CPUTerrainStreamOrderOperation
} from '../../../src/gpu-terrain/hydrology/cpu-terrain-stream-order-operation';
import {
  GPUTerrainStreamOrderOperation,
  type TerrainStreamOrderOperationProps
} from '../../../src/gpu-terrain/hydrology/gpu-terrain-stream-order-operation';

const GRID = {
  width: 7,
  height: 3,
  pixelInterpretation: 'area' as const,
  affine: [1, 0, 0, 0, -1, 0] as const
};
const NONE = 0xffffffff;

it('recovers a hand-drawn balanced order-three tree', () => {
  const directions = new Uint32Array(21);
  const streams = new Uint32Array(21);
  // Four order-one leaves merge pairwise at 8 and 12, then at 17.
  for (const [cell, code] of [
    [0, 2],
    [2, 8],
    [4, 2],
    [6, 8],
    [8, 2],
    [12, 8],
    [16, 1],
    [18, 16],
    [17, 0]
  ]) {
    directions[cell] = code;
    streams[cell] = 1;
  }
  const result = computeTerrainStreamOrderOnCPU(directions, streams, {grid: GRID});
  const expected = new Uint32Array(21);
  for (const cell of [0, 2, 4, 6]) expected[cell] = 1;
  for (const cell of [8, 12, 16, 18]) expected[cell] = 2;
  expected[17] = 3;
  expect(result.streamOrder).toEqual(expected);
  expect(Array.from(result.converged)).toEqual([1]);
  expect(Array.from(result.iterationLimitReached)).toEqual([0]);
  expect(Array.from(result.iterationCount)).toEqual([0]);
});

it('propagates unknown donors, possible unknown-direction donors, invalid cells and cycles', () => {
  const grid = {...GRID, width: 5, height: 1};
  const directions = new Uint32Array([1, 1, 0, 16, NONE]);
  const result = computeTerrainStreamOrderOnCPU(directions, new Uint32Array([NONE, 1, 1, 1, 1]), {
    grid
  });
  expect(Array.from(result.streamOrder)).toEqual([NONE, NONE, NONE, 1, 0]);
  expect(result.converged[0]).toBe(1);
  const unknownDirection = computeTerrainStreamOrderOnCPU(
    new Uint32Array([0xfffffffe, 1, 0, 16, NONE]),
    new Uint32Array([1, 1, 1, 1, 1]),
    {grid}
  );
  expect(Array.from(unknownDirection.streamOrder)).toEqual([NONE, NONE, NONE, 1, 0]);
  const cycle = computeTerrainStreamOrderOnCPU(
    new Uint32Array([1, 1, 16, 16, NONE]),
    new Uint32Array([1, 1, 1, 1, 1]),
    {grid}
  );
  expect(Array.from(cycle.streamOrder)).toEqual([NONE, NONE, NONE, NONE, 0]);
  expect(cycle.converged[0]).toBe(0);
  expect(cycle.iterationLimitReached[0]).toBe(0);
  expect(
    Array.from(computeTerrainStreamOrderOnCPU(directions, new Uint32Array(5), {grid}).streamOrder)
  ).toEqual([0, 0, 0, 0, 0]);
});

it('validates both declarations, CPU static options, and inconsistent arrays', () => {
  const props: TerrainStreamOrderOperationProps = {
    id: 'order-validation',
    grid: GRID,
    flowDirections: 'directions',
    streams: 'streams',
    output: {streamOrder: 'order'}
  };
  for (const Operation of [GPUTerrainStreamOrderOperation, CPUTerrainStreamOrderOperation]) {
    expect(() => new Operation({...props, grid: {...GRID, width: 0}})).toThrow(/^order-validation/);
    expect(() => new Operation({...props, output: {streamOrder: 'streams'}})).toThrow(
      /^order-validation/
    );
  }
  expect(() => new CPUTerrainStreamOrderOperation({...props, maximumIterations: 0})).toThrow(
    /order-validation.*maximumIterations/
  );
  expect(
    () => new CPUTerrainStreamOrderOperation({...props, maximumIterations: 2000})
  ).not.toThrow();
  expect(() =>
    computeTerrainStreamOrderOnCPU(new Uint32Array(20), new Uint32Array(21), {grid: GRID})
  ).toThrow(/flowDirections/);
  expect(() =>
    computeTerrainStreamOrderOnCPU(new Uint32Array(21), new Uint32Array(20), {grid: GRID})
  ).toThrow(/streams/);
});

it('rejects unknown stream-order output and status keys in both operation forms', () => {
  const props = {
    id: 'order-validation',
    grid: GRID,
    flowDirections: 'directions',
    streams: 'streams',
    output: {streamOrder: 'order', status: {converged: 'converged', audit: 'audit'}}
  };
  for (const Operation of [GPUTerrainStreamOrderOperation, CPUTerrainStreamOrderOperation]) {
    expect(() => new Operation(props)).toThrow(
      'order-validation output.status.audit is not an output of this operation (known: converged, iterationLimitReached, iterationCount)'
    );
    const status = {...props.output.status, audit: undefined};
    expect(() => new Operation({...props, output: {...props.output, status}})).toThrow(
      /order-validation output\.status\.audit/
    );
    for (const audit of ['audit', undefined]) {
      const output = {streamOrder: 'order', status: {converged: 'converged'}, audit};
      expect(() => new Operation({...props, output})).toThrow(
        'order-validation output.audit is not an output of this operation (known: streamOrder, status)'
      );
    }
  }
});

it('keeps the selected stream-order ports and grid after construction', async () => {
  const datum = {name: 'Original datum'};
  const grid = {
    ...GRID,
    width: 2,
    height: 1,
    coordinateReferenceSystem: {projectionJson: {datum}}
  };
  const props: TerrainStreamOrderOperationProps = {
    grid,
    flowDirections: 'directions',
    streams: 'streams',
    output: {
      streamOrder: 'order',
      status: {iterationCount: 'rounds', iterationLimitReached: undefined, converged: 'done'}
    }
  };
  const gpu = new GPUTerrainStreamOrderOperation(props);
  const cpu = new CPUTerrainStreamOrderOperation(props);
  grid.width = 3;
  datum.name = 'Edited datum';
  props.output.status = {iterationLimitReached: 'limited'};
  expect(Object.keys(gpu.outputs)).toEqual(['streamOrder', 'iterationCount', 'converged']);

  const device = createNullWebGPUDevice();
  try {
    const getView = createOperationTestViewGetter(new GPUCommandGraph(device), {
      flowDirections: {format: 'uint32', length: 2},
      streams: {format: 'uint32', length: 2},
      ...gpu.outputs
    });
    expect(gpu.createContributor(getView)).toMatchObject({
      props: {
        grid: {
          width: 2,
          height: 1,
          coordinateReferenceSystem: {projectionJson: {datum: {name: 'Original datum'}}}
        },
        output: {
          status: {converged: getView('converged'), iterationCount: getView('iterationCount')}
        }
      }
    });
    await expect(
      runOperationGraph(device, {
        inputs: {
          directions: {format: 'uint32', values: Uint32Array.of(1, 0)},
          streams: {format: 'uint32', values: Uint32Array.of(1, 1)}
        },
        operations: [cpu],
        outputs: ['order', 'rounds', 'done']
      })
    ).resolves.toEqual({
      order: Uint32Array.of(1, 1),
      rounds: Uint32Array.of(0),
      done: Uint32Array.of(1)
    });
  } finally {
    gpu.destroy();
    device.destroy();
  }
});

it('captures all three getter-backed stream-order status destinations in both forms', async () => {
  class StatusDestinations {
    get converged() {
      return 'done';
    }

    get iterationCount() {
      return 'rounds';
    }

    get iterationLimitReached() {
      return 'limited';
    }
  }

  const props: TerrainStreamOrderOperationProps = {
    grid: {...GRID, width: 1, height: 1},
    flowDirections: 'directions',
    streams: 'streams',
    output: {streamOrder: 'order', status: new StatusDestinations()}
  };
  const gpu = new GPUTerrainStreamOrderOperation(props);
  const cpu = new CPUTerrainStreamOrderOperation(props);
  const device = createNullWebGPUDevice();
  try {
    expect(gpu.outputs).toMatchObject({
      converged: {value: 'done'},
      iterationCount: {value: 'rounds'},
      iterationLimitReached: {value: 'limited'}
    });
    const getView = createOperationTestViewGetter(new GPUCommandGraph(device), {
      flowDirections: {format: 'uint32', length: 1},
      streams: {format: 'uint32', length: 1},
      ...gpu.outputs
    });
    expect(gpu.createContributor(getView)).toMatchObject({
      props: {
        output: {
          status: {
            converged: getView('converged'),
            iterationCount: getView('iterationCount'),
            iterationLimitReached: getView('iterationLimitReached')
          }
        }
      }
    });
    await expect(
      runOperationGraph(device, {
        inputs: {
          directions: {format: 'uint32', values: Uint32Array.of(0)},
          streams: {format: 'uint32', values: Uint32Array.of(1)}
        },
        operations: [cpu],
        outputs: ['order', 'done', 'rounds', 'limited']
      })
    ).resolves.toEqual({
      order: Uint32Array.of(1),
      done: Uint32Array.of(1),
      rounds: Uint32Array.of(0),
      limited: Uint32Array.of(0)
    });
  } finally {
    gpu.destroy();
    device.destroy();
  }
});
