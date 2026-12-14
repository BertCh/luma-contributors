// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterFireSpread,
  type GPURasterFireSpreadProps
} from '../../../src/raster-analysis/fire-spread/gpu-raster-fire-spread';
import {GPURasterFireSpreadEnsemble} from '../../../src/raster-analysis/fire-spread/scenario-ensemble/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {computeFireFrontierRounds, foldFireDeadlineOnCPU} from './fire-frontier-reference';
import {createParallelWorldsExample} from './parallel-worlds-example';

function declareTestProps(width = 5) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width, height: 1, cellSize: [1, 1]});
  const rate = createTransientView(graph, 'rate', 'float32', width);
  const rateValidity = createTransientView(graph, 'validity', 'uint32', width);
  const props = {
    id: 'fire',
    grid,
    headRate: {
      id: 'band',
      format: 'float32',
      storage: {kind: 'buffer', values: rate},
      validity: rateValidity
    },
    ignitionMask: createTransientView(graph, 'ignitions', 'uint32', width),
    parameters: createTransientView(graph, 'parameters', 'float32', 6),
    maximumIterations: 3,
    dispatchMode: 'active-set',
    frontierCapacity: width - 1,
    output: {
      arrivalTime: createTransientView(graph, 'arrival', 'float32', width),
      spreadDirection: createTransientView(graph, 'direction', 'float32x2', width),
      status: {
        iterationCount: createTransientView(graph, 'rounds', 'uint32', 1),
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'limit', 'uint32', 1),
        candidateOverflow: createTransientView(graph, 'loss', 'uint32', 1)
      }
    }
  } satisfies GPURasterFireSpreadProps;
  return {device, graph, props};
}

it('validates active-set mode, frontier capacity and loss views at construction', () => {
  const {graph, props} = declareTestProps();
  const build = (changes: Partial<GPURasterFireSpreadProps>) =>
    new GPURasterFireSpread({...props, ...changes});
  expect(() => build({dispatchMode: 'adaptive' as 'active-set'})).toThrow(
    'fire dispatchMode must be whole-grid or active-set'
  );
  expect(() => build({dispatchMode: 'whole-grid'})).toThrow(
    'fire frontierCapacity requires dispatchMode active-set'
  );
  for (const frontierCapacity of [0, 6, 1.5, Infinity]) {
    expect(() => build({frontierCapacity})).toThrow(
      /fire frontierCapacity must be an integer in \[1, 5\]/
    );
  }
  expect(() => build({grid: {...props.grid, width: 1_048_577}})).toThrow(
    /fire active-set grid cell count must be at most 1048576/
  );
  const status = props.output.status;
  const setLoss = (candidateOverflow?: GraphDataView<'uint32'>) =>
    build({output: {...props.output, status: {...status, candidateOverflow}}});
  expect(() => setLoss()).toThrow(
    'fire output.status.candidateOverflow must provide one uint32 row'
  );
  expect(() => setLoss(createTransientView(graph, 'short', 'uint32', 2))).toThrow(
    /fire output.status.candidateOverflow must have 1 rows/
  );
  expect(() =>
    setLoss(
      createTransientView(graph, 'wrong-format', 'float32', 1) as unknown as GraphDataView<'uint32'>
    )
  ).toThrow(/fire output.status.candidateOverflow must be packed, uint32-aligned uint32/);
  expect(() => setLoss(status.converged)).toThrow(
    'fire output.status.candidateOverflow must use a buffer distinct from output.status.converged'
  );
});

it('checks the published device cap before declaring active-set nodes', () => {
  const {device, graph, props} = declareTestProps(66);
  Object.defineProperty(device.limits, 'maxComputeWorkgroupsPerDimension', {value: 1});
  const contributor = new GPURasterFireSpread(props);
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    'fire frontierCapacity must be at most 64'
  );
});

it('expands deduplicated destinations then gathers and commits under the declared node budget', () => {
  const {graph, props} = declareTestProps();
  const contributor = new GPURasterFireSpread(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const configurations = getParsedKernelSources(nodes).configurations;
  const byId = new Map(configurations.map(kernel => [kernel.id, kernel.source]));
  expect(byId.get('fire-frontier-0-expand')).toContain(
    'atomicExchange(&stamps[stampsOffset + cell], stamp)'
  );
  expect(byId.get('fire-frontier-0-gather')).toContain('isEarlier(candidate, bestTime)');
  expect(byId.get('fire-frontier-0-commit')).toContain(
    'atomicAdd(&sourceCount[sourceCountOffset], 1u)'
  );
  expect(configurations.every(kernel => getStorageBindingCount(kernel.source) <= 8)).toBe(true);
  const indirect = nodes.filter(node => node.condition?.source === 'gpu');
  expect(indirect.map(node => node.id)).toEqual(
    Array.from({length: 3}, (_, round) =>
      ['expand', 'gather', 'commit'].map(phase => `fire-frontier-${round}-${phase}`)
    ).flat()
  );
});

it('declares seed admission and frontier finalization even with no relaxation rounds', () => {
  const {graph, props} = declareTestProps(2);
  const contributor = new GPURasterFireSpread({...props, maximumIterations: 0});
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.startsWith('fire-compact-seeds-'))).toBe(true);
  expect(nodes.some(node => node.condition?.source === 'gpu')).toBe(false);
  const configurations = getParsedKernelSources(nodes).configurations;
  expect(configurations.find(kernel => kernel.id === 'fire-finalize')?.source).toContain(
    'candidateOverflow[candidateOverflowOffset] = lost;'
  );
});

it('derives equal east/west arrivals and distinguishes a two-round budget from a fixed point', () => {
  const tie = computeFireFrontierRounds(
    {
      width: 5,
      height: 1,
      headRate: new Float32Array(5).fill(1),
      ignitionMask: Uint32Array.of(0, 1, 0, 1, 0)
    },
    2
  );
  expect([...tie.times]).toEqual([1, 0, 1, 0, 1]);
  expect([...tie.directions]).toEqual([-1, 0, 0, 0, 1, 0, 0, 0, 1, 0]);
  expect(tie).toMatchObject({converged: 1, iterationCount: 2});
  const short = computeFireFrontierRounds(
    {
      width: 4,
      height: 1,
      headRate: new Float32Array(4).fill(1),
      ignitionMask: Uint32Array.of(1, 0, 0, 0)
    },
    2
  );
  expect([...short.times]).toEqual([0, 1, 2, Infinity]);
  expect(short).toMatchObject({converged: 0, iterationCount: 2});
  expect(
    foldFireDeadlineOnCPU(
      [
        {times: [0, Infinity], converged: 1},
        {times: [1, 2], converged: 1},
        {times: [0, 0], converged: 0}
      ],
      2,
      1
    )
  ).toEqual({validCount: [2, 2], probability: [1, 0]});
});

it('distinguishes float64 near-tie directions from rounded endpoint costs', () => {
  const leftRate = 2 - 2 ** -22;
  const rightRate = 2 - 2 ** -23;
  const expected = computeFireFrontierRounds(
    {
      width: 3,
      height: 1,
      headRate: Float32Array.of(leftRate, 1, rightRate),
      ignitionMask: Uint32Array.of(1, 0, 1)
    },
    2
  );
  expect(expected.times[1]).toBe(0.5 + 0.5 / rightRate);
  expect([...expected.directions.slice(2, 4)]).toEqual([-1, 0]);
  const roundedHalfCell = 0.25 + 2 ** -25;
  expect(Math.fround(0.5 / leftRate)).toBe(roundedHalfCell);
  expect(Math.fround(0.5 / rightRate)).toBe(roundedHalfCell);
});

it('rejects malformed worlds, buffers and cross-world output aliases', () => {
  const device = createNullWebGPUDevice();
  const example = createParallelWorldsExample(device, {
    grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: [1, 1]}),
    headRate: Float32Array.of(1, 1),
    barrierMask: Uint32Array.of(0, 0),
    arrivalDeadline: 1,
    worlds: [
      {ignitionMask: Uint32Array.of(1, 0), settings: {}},
      {ignitionMask: Uint32Array.of(0, 1), settings: {}}
    ]
  });
  try {
    const {props} = example;
    const [first, second] = props.worlds;
    expect(() => new GPURasterFireSpreadEnsemble({...props, worlds: undefined!})).toThrow(
      'parallel-worlds worlds must be an array'
    );
    expect(() => new GPURasterFireSpreadEnsemble({...props, shared: undefined!})).toThrow(
      'parallel-worlds shared must provide the fire input buffers'
    );
    expect(() => new GPURasterFireSpreadEnsemble({...props, worlds: [undefined!, second]})).toThrow(
      'parallel-worlds worlds[0] must supply parameters, ignitionMask and output'
    );
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          worlds: [{...first, output: undefined!}, second]
        })
    ).toThrow('parallel-worlds worlds[0].output must supply the world result buffers');
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          worlds: [{...first, output: {...first.output, status: undefined!}}, second]
        })
    ).toThrow('parallel-worlds worlds[0].output.status must supply all four fire status buffers');
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          worlds: [first, {...second, parameters: second.ignitionMask}]
        })
    ).toThrow('parallel-worlds batches[1].parameters must hold at least 24 bytes');
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          worlds: [
            first,
            {...second, output: {...second.output, arrivalTime: first.output.arrivalTime}}
          ]
        })
    ).toThrow(
      'parallel-worlds batches[1].state.arrivalTime must not alias batches[0].state.arrivalTime'
    );
  } finally {
    example.destroy();
  }
});

it('refuses a world status destination with no writer and rejects parameter aliases', () => {
  const device = createNullWebGPUDevice();
  const example = createParallelWorldsExample(device, {
    grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: [1, 1]}),
    headRate: Float32Array.of(1, 1),
    barrierMask: Uint32Array.of(0, 0),
    arrivalDeadline: 1,
    frontierCapacity: 1,
    worlds: [
      {ignitionMask: Uint32Array.of(1, 0), settings: {}},
      {ignitionMask: Uint32Array.of(1, 1), settings: {lengthToBreadth: 2}}
    ]
  });
  const complete = createInputBuffer(device, Uint32Array.of(1));
  try {
    const {props} = example;
    const [first, second] = props.worlds;
    const status = {...second.output.status, complete};
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          worlds: [first, {...second, output: {...second.output, status}}]
        })
    ).toThrow('parallel-worlds worlds[1].output.status.complete has no writer');
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          worlds: [first, {...second, parameters: first.parameters}]
        })
    ).toThrow('parallel-worlds worlds[1].parameters must not alias worlds[0].parameters');
    expect(
      () =>
        new GPURasterFireSpreadEnsemble({
          ...props,
          shared: {...props.shared, headRate: first.parameters}
        })
    ).toThrow('parallel-worlds worlds[0].parameters must not alias shared.headRate');

    // Different luma wrappers can refer to the same native buffer.
    const handle = {};
    Object.defineProperty(first.parameters, 'handle', {value: handle});
    Object.defineProperty(second.parameters, 'handle', {value: handle});
    expect(() => new GPURasterFireSpreadEnsemble(props)).toThrow(
      'parallel-worlds worlds[1].parameters must not alias worlds[0].parameters'
    );
  } finally {
    complete.destroy();
    example.destroy();
  }
});
