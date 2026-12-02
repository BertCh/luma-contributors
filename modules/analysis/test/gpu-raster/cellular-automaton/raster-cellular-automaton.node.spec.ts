// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPURasterCellularAutomatonParameterValues,
  MAXIMUM_CELLULAR_AUTOMATON_STATES,
  MAXIMUM_CELLULAR_AUTOMATON_STEPS,
  type GPURasterCellularAutomatonParameterOptions
} from '../../../src/raster-analysis/cellular-automaton/cellular-automaton-parameters';
import {
  GPURasterCellularAutomaton,
  type GPURasterCellularAutomatonProps
} from '../../../src/raster-analysis/cellular-automaton/gpu-raster-cellular-automaton';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  FOREST_GENERATION,
  FOREST_INITIAL,
  GOSPER_GUN_AFTER_PERIOD,
  GOSPER_GUN_GRID,
  GOSPER_GUN_INITIAL,
  GOSPER_GUN_PERIOD,
  MODULO_SUM_EXPECTED,
  MODULO_SUM_INITIAL,
  MODULO_SUM_RULE,
  makeBinaryRaster,
  makeForestRule,
  makeLifeRule,
  makeNeighborCountRule,
  runCellularAutomatonReference
} from './cellular-automaton-reference';

const ID = 'raster-cellular-automaton';

function setup(stateCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number,
    byteStride = 4
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id: `view-${serial++}`,
        byteLength: length * byteStride,
        usage: Buffer.STORAGE
      }),
      {format, length, byteStride}
    );
  const props: GPURasterCellularAutomatonProps = {
    grid: {width: 5, height: 3, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    state: {id: 'state', format: 'uint32', storage: {kind: 'buffer', values: view('uint32', 15)}},
    scratch: view('uint32', 15),
    generation: view('uint32', 1),
    parameters: view('uint32', 4 + stateCount * 9),
    stateCount,
    output: {
      changeCount: view('uint32', 1),
      status: {
        iterationCount: view('uint32', 1),
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

it('refuses invalid compile-time grid, state count, step budget and modes with named bounds', () => {
  const {device, props} = setup();
  const cases: [Partial<GPURasterCellularAutomatonProps>, string][] = [
    [{grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers'],
    [
      {grid: {...props.grid, affine: [1, 0, 0, 0, Infinity, 0]}},
      'grid affine must be six finite values'
    ],
    [
      {grid: {...props.grid, width: 0x80000000, height: 1}},
      'grid.width must be an integer in [1, 2147483647]'
    ],
    [
      {grid: {...props.grid, width: 1, height: 0x80000000}},
      'grid.height must be an integer in [1, 2147483647]'
    ],
    [
      {grid: {...props.grid, width: 16384, height: 4096}, maximumSteps: 128},
      'grid cell count for maximumSteps must be an integer in [1, 33554431]'
    ],
    [{stateCount: 17}, 'stateCount must be an integer in [1, 16]'],
    [{maximumSteps: 129}, 'maximumSteps must be an integer in [0, 128]'],
    [{neighborhood: 'diagonal' as never}, "neighborhood must be 'moore' or 'von-neumann'"],
    [{neighborAggregation: 'mean' as never}, "neighborAggregation must be 'count' or 'sum'"],
    [{boundaryMode: 'reflect' as never}, 'boundaryMode must be fixed or wrap or clamp']
  ];
  try {
    for (const [override, message] of cases) {
      expect(() => new GPURasterCellularAutomaton({...props, ...override})).toThrow(
        `${ID} ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('refuses calibrated bands, no-data sentinels, malformed ports and aliased destinations', () => {
  const {device, graph, props, view} = setup();
  const cases: [Partial<GPURasterCellularAutomatonProps>, string][] = [
    [{state: {...props.state, format: 'float32' as never}}, 'state must be a uint32 buffer band'],
    [{state: {...props.state, scale: 2}}, 'state.scale must be 1'],
    [{state: {...props.state, offset: 1}}, 'state.offset must be 0'],
    [
      {state: {...props.state, noDataValue: 9}},
      'state.noDataValue must be omitted; use state.validity'
    ],
    [
      {state: {...props.state, storage: {...props.state.storage, values: view('uint32', 14)}}},
      'state.storage.values must have 15 rows'
    ],
    [{state: {...props.state, validity: view('uint32', 14)}}, 'state.validity must have 15 rows'],
    [{scratch: view('uint32', 14)}, 'scratch must have 15 rows'],
    [{scratch: view('uint32', 15, 8)}, 'scratch must be packed'],
    [{generation: view('uint32', 2)}, 'generation must have 1 rows'],
    [{parameters: view('uint32', 21)}, 'parameters must have 22 rows'],
    [
      {parameters: view('float32', 22) as never},
      'parameters must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {output: {...props.output, changeCount: view('uint32', 2)}},
      'output.changeCount must have 1 rows'
    ],
    [
      {
        output: {...props.output, status: {...props.output.status, invalidCount: view('uint32', 2)}}
      },
      'output.status.invalidCount must have 1 rows'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, iterationCount: undefined as never}
        }
      },
      'output.status.iterationCount must be'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: view('float32', 1) as never}
        }
      },
      'output.status.complete must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, converged: view('uint32', 1)} as never
        }
      },
      'output.status must contain only iterationCount, invalidCount and complete'
    ],
    [
      {scratch: createTransientView(graph, 'ephemeral', 'uint32', 15)},
      'scratch must be imported persistent storage'
    ],
    [
      {scratch: props.state.storage.values},
      'scratch must use a different buffer from state.storage.values'
    ],
    [
      {output: {...props.output, changeCount: props.generation}},
      'output.changeCount must use a different buffer from generation'
    ]
  ];
  try {
    for (const [override, message] of cases) {
      expect(() => new GPURasterCellularAutomaton({...props, ...override})).toThrow(
        `${ID} ${message}`
      );
    }
    const wrongGraph = new GPUCommandGraph(device);
    expect(() => new GPURasterCellularAutomaton(props).getCommandNodes(wrongGraph)).toThrow(
      `${ID} views must belong to the target graph`
    );
  } finally {
    device.destroy();
  }
});

it('refuses missing containers with contributor and property names at the JavaScript boundary', () => {
  const {device, props} = setup();
  const cases: [unknown, string][] = [
    [undefined, 'props must supply the automaton configuration'],
    [{...props, grid: undefined}, 'grid must supply raster metadata'],
    [{...props, grid: {...props.grid, affine: undefined}}, 'grid affine must be six finite values'],
    [{...props, state: undefined}, 'state must be a uint32 buffer band'],
    [
      {...props, state: {...props.state, storage: undefined}},
      'state.storage must supply a uint32 buffer view'
    ],
    [{...props, output: undefined}, 'output must supply changeCount and status'],
    [
      {...props, output: {...props.output, status: undefined}},
      'output.status must contain only iterationCount, invalidCount and complete'
    ]
  ];
  try {
    for (const [input, message] of cases) {
      expect(
        () => new GPURasterCellularAutomaton(input as GPURasterCellularAutomatonProps)
      ).toThrow(`${ID} ${message}`);
    }
  } finally {
    device.destroy();
  }
});

it('refuses unsupported prototype getters and non-enumerable status words before snapshotting', () => {
  const {device, props, view} = setup();
  const stale = view('uint32', 1);
  let getterCalls = 0;
  class StatusWithConvergence {
    get converged() {
      getterCalls++;
      return stale;
    }
  }
  const inherited = Object.assign(new StatusWithConvergence(), props.output.status);
  const hidden = Object.defineProperty({...props.output.status}, 'overflow', {value: stale});
  const hiddenCustom = Object.defineProperty({...props.output.status}, 'unknownWord', {
    value: stale
  });
  try {
    for (const status of [inherited, hidden, hiddenCustom]) {
      expect(
        () => new GPURasterCellularAutomaton({...props, output: {...props.output, status}})
      ).toThrow(`${ID} output.status must contain only iterationCount, invalidCount and complete`);
    }
    expect(getterCalls).toBe(0);
  } finally {
    device.destroy();
  }
});

it('packs all nine columns for three-state von Neumann sums and rejects count-shaped tables', () => {
  const packed = getGPURasterCellularAutomatonParameterValues({...MODULO_SUM_RULE, stepCount: 1});
  expect(packed.length).toBe(4 + 3 * 9);
  expect(Array.from(packed.slice(4, 13), word => word % 16)).toEqual([0, 1, 2, 0, 1, 2, 0, 1, 2]);
  const shortRows = MODULO_SUM_RULE.transitions.map(row => row.slice(0, 5));
  expect(() =>
    getGPURasterCellularAutomatonParameterValues({
      ...MODULO_SUM_RULE,
      transitions: shortRows,
      stepCount: 1
    })
  ).toThrow(`${ID} transitions[0] must contain 9 neighbor-sum entries`);
  const {device, props, view} = setup(3);
  const parameters = view('uint32', 4 + 3 * 5);
  try {
    expect(
      () =>
        new GPURasterCellularAutomaton({
          ...props,
          parameters,
          neighborhood: 'von-neumann',
          neighborAggregation: 'sum'
        })
    ).toThrow(`${ID} parameters must have 31 rows`);
  } finally {
    device.destroy();
  }
});

it('validates parameter rows, state IDs, probabilities and the uint32 seed before packing', () => {
  const life = makeLifeRule();
  const options = {...life, stepCount: 4};
  const cases: [Partial<GPURasterCellularAutomatonParameterOptions>, string][] = [
    [{stepCount: -1}, 'stepCount must be an integer in [0, 128]'],
    [{seed: 2 ** 32}, 'seed must be an integer in [0, 4294967295]'],
    [{countedState: 2}, 'countedState must be an integer in [0, 1]'],
    [{fixedState: -1}, 'fixedState must be an integer in [0, 1]'],
    [{transitions: [life.transitions[0]]}, 'transitions must contain 2 state rows'],
    [
      {transitions: [[{nextState: 0}], life.transitions[1]]},
      'transitions[0] must contain 9 neighbor-count entries'
    ],
    [{transitions: [Array(9), life.transitions[1]]}, 'transitions[0][0] must supply a transition'],
    [
      {transitions: [[{nextState: 2}, ...life.transitions[0].slice(1)], life.transitions[1]]},
      'transitions[0][0].nextState must be an integer in [0, 1]'
    ],
    [
      {
        transitions: [
          [{nextState: 1, probability: NaN}, ...life.transitions[0].slice(1)],
          life.transitions[1]
        ]
      },
      'transitions[0][0].probability must be finite in [0, 1]'
    ]
  ];
  for (const [override, message] of cases) {
    expect(() => getGPURasterCellularAutomatonParameterValues({...options, ...override})).toThrow(
      `${ID} ${message}`
    );
  }
  const packed = getGPURasterCellularAutomatonParameterValues({
    stateCount: 1,
    neighborhood: 'von-neumann',
    stepCount: 0,
    transitions: [
      [0, 0.25, 1, 2 ** -25, undefined].map(probability => ({nextState: 0, probability}))
    ]
  });
  expect([...packed]).toEqual([0, 0, 0, 0, 0, 2 ** 26, 2 ** 28, 16, 2 ** 28]);
});

it('captures layouts and declares a bounded, GPU-gated graph with a shared step shader', () => {
  const {device, graph, props, view} = setup(MAXIMUM_CELLULAR_AUTOMATON_STATES);
  try {
    props.maximumSteps = MAXIMUM_CELLULAR_AUTOMATON_STEPS;
    props.neighborAggregation = 'sum';
    props.parameters = view('uint32', 4 + 16 * 121);
    props.state.validity = view('uint32', 15);
    const contributor = new GPURasterCellularAutomaton(props);
    props.grid.width = 9;
    props.stateCount = 3;
    props.maximumSteps = 1;
    props.boundaryMode = 'wrap';
    props.neighborAggregation = 'count';
    props.output.status.complete = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    const indirectNodes = nodes.filter(node => node.condition?.source === 'gpu');
    const expectedIds = Array.from(
      {length: MAXIMUM_CELLULAR_AUTOMATON_STEPS},
      (_, step) => `${ID}-step-${step}`
    );
    expectedIds.push(`${ID}-copy-odd-result`);
    expect(indirectNodes.map(node => node.id)).toEqual(expectedIds);
    for (const [slot, node] of indirectNodes.entries()) {
      expect(node.condition).toMatchObject({
        source: 'gpu',
        mode: 'indirect',
        buffer: {id: `${ID}-dispatch`},
        byteOffset: slot * 12
      });
    }
    const ungatedNames = nodes.filter(node => !node.condition).map(node => node.id);
    expect(ungatedNames.filter(name => !name.startsWith(`${ID}-sum-`))).toEqual([
      `${ID}-init-run`,
      `${ID}-init-cells`,
      `${ID}-publish`
    ]);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(contributor.estimatedCommandNodeCount).toBe(142);
    const sources = getParsedKernelSources(nodes);
    const [init] = sources.getConfigurations(`${ID}-init-run`);
    expect(init.source).toContain('entry < 1936u');
    expect(init.source).toContain('stepIndex = steps; stepIndex < 128u');
    expect(init.source).toContain('dispatch[dispatchOffset + 3u * stepIndex] = 0u;');
    expect(init.source).toContain('dispatch[dispatchOffset + 384u] = 0u;');
    const [first] = sources.getConfigurations(`${ID}-step-0`);
    const [last] = sources.getConfigurations(`${ID}-step-127`);
    expect(first.source).toBe(last.source);
    expect(first.source).toContain('const WIDTH = 5i;');
    expect(first.source).toContain('const STATE_COUNT = 16u;');
    expect(first.source).toContain('return sampleState;');
    expect(first.source).toContain('previousState * 121u + neighborAggregate');
    expect(first.source).toContain('source[sourceOffset + neighborIndex]');
    expect(first.source).toContain('generation[generationOffset] + STEP_INDEX');
    expect(first.constants).toMatchObject({STEP_INDEX: 0});
    expect(last.constants).toMatchObject({STEP_INDEX: 127});
    for (const {source} of sources.configurations)
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
  } finally {
    device.destroy();
  }
});

it('the Life reference returns the blinker after two steps and translates the glider after four', () => {
  const blinker = makeBinaryRaster(5, 5, [11, 12, 13]);
  const life = {...makeLifeRule(), width: 5, height: 5};
  const first = runCellularAutomatonReference(blinker, {...life, stepCount: 1});
  expect(first.values).toEqual(makeBinaryRaster(5, 5, [7, 12, 17]));
  expect(first.changeCount).toBe(4);
  const second = runCellularAutomatonReference(blinker, {...life, stepCount: 2});
  expect(second.values).toEqual(blinker);
  expect(second.changeCount).toBe(8);

  const glider = makeBinaryRaster(7, 7, [9, 17, 22, 23, 24]);
  const expected = makeBinaryRaster(7, 7, [17, 25, 30, 31, 32]);
  expect(
    runCellularAutomatonReference(glider, {...life, width: 7, height: 7, stepCount: 4}).values
  ).toEqual(expected);
});

it('the Life reference restores the Gosper gun and emits a glider after one period', () => {
  const options = {...makeLifeRule(), ...GOSPER_GUN_GRID};
  expect(
    runCellularAutomatonReference(GOSPER_GUN_INITIAL, {...options, stepCount: GOSPER_GUN_PERIOD})
  ).toEqual({
    values: GOSPER_GUN_AFTER_PERIOD,
    changeCount: 1165,
    generation: GOSPER_GUN_PERIOD,
    iterationCount: GOSPER_GUN_PERIOD,
    invalidCount: 0,
    complete: 1
  });
});

it('the seeded forest reference crosses uint32 generation wrap with the pinned output', () => {
  const result = runCellularAutomatonReference(FOREST_INITIAL, {
    ...makeForestRule(),
    generation: FOREST_GENERATION,
    width: 4,
    height: 3,
    stepCount: 5,
    boundaryMode: 'wrap'
  });
  expect(result).toEqual({
    values: [0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 2],
    changeCount: 23,
    iterationCount: 5,
    invalidCount: 0,
    complete: 1,
    generation: 3
  });
});

it.each([
  ['fixed', 'moore', [5, 5, 6, 6, 5, 5]],
  ['wrap', 'moore', [2, 3, 3, 3, 3, 2]],
  ['clamp', 'moore', [3, 3, 2, 2, 3, 3]],
  ['fixed', 'von-neumann', [2, 2, 3, 3, 2, 2]],
  ['wrap', 'von-neumann', [0, 1, 3, 3, 1, 0]],
  ['clamp', 'von-neumann', [2, 1, 1, 1, 1, 2]]
] as const)('the %s %s reference counts the expected offset samples', (boundaryMode, neighborhood, expected) => {
  expect(
    runCellularAutomatonReference([1, 0, 0, 0, 0, 1], {
      ...makeNeighborCountRule(neighborhood),
      width: 3,
      height: 2,
      stepCount: 1,
      boundaryMode,
      fixedState: 1
    }).values
  ).toEqual(expected);
});

it('independently pins three-state modulo sums for zero and label-2 neighbors', () => {
  const actual = runCellularAutomatonReference(MODULO_SUM_INITIAL, {
    ...MODULO_SUM_RULE,
    stepCount: 1
  });
  expect(actual.values).toEqual(MODULO_SUM_EXPECTED);
  // Both centers start at zero and have zero label-1 neighbors. One has a label-2 neighbor.
  expect([actual.values[6], actual.values[7]]).toEqual([0, 2]);
  expect(actual.changeCount).toBe(5);
});
