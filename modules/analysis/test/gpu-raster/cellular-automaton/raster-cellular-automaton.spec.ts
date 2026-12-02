// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPURasterCellularAutomatonParameterValues,
  type GPURasterCellularAutomatonParameterOptions
} from '../../../src/raster-analysis/cellular-automaton/cellular-automaton-parameters';
import {
  GPURasterCellularAutomaton,
  type GPURasterCellularAutomatonProps
} from '../../../src/raster-analysis/cellular-automaton/gpu-raster-cellular-automaton';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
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

const PREFIX = [0xcdabcd12, 0xfedcba98, 0xabcdef12];
const TRAILING = 0xf000beef;

type SimulationOptions = Omit<GPURasterCellularAutomatonParameterOptions, 'stepCount'> & {
  width: number;
  height: number;
  maximumSteps: number;
  boundaryMode?: GPURasterCellularAutomatonProps['boundaryMode'];
  validity?: readonly number[];
  generation?: number;
};

function createSimulation(device: Device, initial: readonly number[], options: SimulationOptions) {
  const {
    width,
    height,
    stateCount,
    maximumSteps,
    neighborhood,
    neighborAggregation,
    boundaryMode,
    validity
  } = options;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const createView = (name: string, values: readonly number[] | Uint32Array) => {
    const buffer = createOutputBuffer(device, values.length + PREFIX.length + 1);
    buffers.push(buffer);
    buffer.write(Uint32Array.from([...PREFIX, ...values, TRAILING]));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format: 'uint32',
      length: values.length,
      byteOffset: PREFIX.length * 4
    });
    return {buffer, view};
  };
  const state = createView('state', initial);
  const scratch = createView(
    'scratch',
    initial.map(() => 777)
  );
  const generation = createView('generation', [options.generation ?? 0]);
  const parameters = createView(
    'parameters',
    getGPURasterCellularAutomatonParameterValues({
      ...options,
      stepCount: 0
    })
  );
  const changeCount = createView('change-count', [77]);
  const invalidCount = createView('invalid-count', [77]);
  const iterationCount = createView('iteration-count', [77]);
  const complete = createView('complete', [77]);
  const validityView = validity ? createView('validity', validity).view : undefined;
  let compiled: ReturnType<typeof graph.compile>;
  try {
    graph.add(
      new GPURasterCellularAutomaton({
        grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
        state: {
          id: 'state',
          format: 'uint32',
          storage: {kind: 'buffer', values: state.view},
          validity: validityView
        },
        scratch: scratch.view,
        generation: generation.view,
        parameters: parameters.view,
        stateCount,
        maximumSteps,
        neighborhood,
        neighborAggregation,
        boundaryMode,
        output: {
          changeCount: changeCount.view,
          status: {
            invalidCount: invalidCount.view,
            iterationCount: iterationCount.view,
            complete: complete.view
          }
        }
      })
    );
    compiled = graph.compile();
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }

  const readView = async (buffer: Buffer) => {
    const words = await readUint32(buffer);
    expect(words.slice(0, PREFIX.length)).toEqual(PREFIX);
    expect(words.at(-1)).toBe(TRAILING);
    return words.slice(PREFIX.length, -1);
  };
  return {
    async run(stepCount: number, mutatePacked?: (values: Uint32Array) => void) {
      const packed = getGPURasterCellularAutomatonParameterValues({...options, stepCount});
      mutatePacked?.(packed);
      parameters.buffer.write(packed, PREFIX.length * 4);
      submitGraph(device, compiled);
      const [values, [changes], [invalid], [iterations], [isComplete], [currentGeneration]] =
        await Promise.all([
          readView(state.buffer),
          readView(changeCount.buffer),
          readView(invalidCount.buffer),
          readView(iterationCount.buffer),
          readView(complete.buffer),
          readView(generation.buffer)
        ]);
      await readView(scratch.buffer); // Verify both writable planes preserve surrounding bytes.
      return {
        values,
        changeCount: changes,
        invalidCount: invalid,
        iterationCount: iterations,
        complete: isComplete,
        generation: currentGeneration
      };
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('matches Conway glider translation and keeps a stable front buffer across odd, even and zero runs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = makeBinaryRaster(7, 7, [9, 17, 22, 23, 24]);
  const options = {...makeLifeRule(), width: 7, height: 7, maximumSteps: 4};
  const simulation = createSimulation(device, initial, options);
  try {
    const zero = runCellularAutomatonReference(initial, {...options, stepCount: 0});
    expect(await simulation.run(5)).toEqual({...zero, complete: 0});
    let values = initial;
    let generation = 0;
    for (const stepCount of [1, 0, 3, 4, 2]) {
      const expected = runCellularAutomatonReference(values, {...options, generation, stepCount});
      expect(await simulation.run(stepCount)).toEqual(expected);
      ({values, generation} = expected);
      if (generation === 4) expect(values).toEqual(makeBinaryRaster(7, 7, [17, 25, 30, 31, 32]));
    }
    const transitions = [
      Array.from({length: 9}, () => ({nextState: 1, probability: 0})),
      Array.from({length: 9}, () => ({nextState: 1}))
    ];
    const packed = getGPURasterCellularAutomatonParameterValues({
      ...options,
      transitions,
      stepCount: 1
    });
    const expected = runCellularAutomatonReference(values, {
      ...options,
      transitions,
      generation,
      stepCount: 1
    });
    expect(await simulation.run(1, parameters => parameters.set(packed))).toEqual(expected);
  } finally {
    simulation.destroy();
  }
});

it('restores the Gosper gun and emits a glider in one submission or a split replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {...makeLifeRule(), ...GOSPER_GUN_GRID, maximumSteps: 32};
  const simulation = createSimulation(device, GOSPER_GUN_INITIAL, options);
  let singleResult: Awaited<ReturnType<typeof simulation.run>>;
  try {
    singleResult = await simulation.run(GOSPER_GUN_PERIOD);
    expect(singleResult.values).toEqual(GOSPER_GUN_AFTER_PERIOD);
    expect(singleResult).toEqual(
      runCellularAutomatonReference(GOSPER_GUN_INITIAL, {...options, stepCount: GOSPER_GUN_PERIOD})
    );
  } finally {
    simulation.destroy();
  }

  const replay = createSimulation(device, GOSPER_GUN_INITIAL, options);
  try {
    const firstStepCount = 13;
    const secondStepCount = GOSPER_GUN_PERIOD - firstStepCount;
    const first = await replay.run(firstStepCount);
    expect(first).toEqual(
      runCellularAutomatonReference(GOSPER_GUN_INITIAL, {...options, stepCount: firstStepCount})
    );
    const second = await replay.run(secondStepCount);
    expect(second).toEqual({
      ...singleResult,
      iterationCount: secondStepCount,
      changeCount: singleResult.changeCount - first.changeCount
    });
  } finally {
    replay.destroy();
  }
});

it('matches the stochastic forest across split submissions and uint32 generation wrap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    ...makeForestRule(),
    width: 4,
    height: 3,
    maximumSteps: 5,
    boundaryMode: 'wrap',
    generation: FOREST_GENERATION
  } as const;
  const simulation = createSimulation(device, FOREST_INITIAL, options);
  try {
    const first = runCellularAutomatonReference(FOREST_INITIAL, {...options, stepCount: 2});
    expect(await simulation.run(2)).toEqual(first);
    const second = runCellularAutomatonReference(first.values, {
      ...options,
      generation: first.generation,
      stepCount: 3
    });
    expect(await simulation.run(3)).toEqual(second);
    const whole = runCellularAutomatonReference(FOREST_INITIAL, {...options, stepCount: 5});
    expect(second.values).toEqual(whole.values);
    expect(first.changeCount + second.changeCount).toBe(whole.changeCount);

    const nextSeed = 41612;
    const replay = runCellularAutomatonReference(second.values, {
      ...options,
      generation: second.generation,
      seed: nextSeed,
      stepCount: 2
    });
    expect(
      await simulation.run(2, parameters => {
        parameters[1] = nextSeed;
      })
    ).toEqual(replay);
  } finally {
    simulation.destroy();
  }
});

it.each([
  ['fixed', 'moore'],
  ['wrap', 'moore'],
  ['clamp', 'moore'],
  ['fixed', 'von-neumann'],
  ['wrap', 'von-neumann'],
  ['clamp', 'von-neumann']
] as const)('matches %s boundaries with a %s neighborhood', async (boundaryMode, neighborhood) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [1, 0, 0, 0, 0, 1];
  const options = {
    ...makeNeighborCountRule(neighborhood),
    width: 3,
    height: 2,
    maximumSteps: 1,
    fixedState: 1,
    boundaryMode
  };
  const simulation = createSimulation(device, initial, options);
  try {
    expect(await simulation.run(1)).toEqual(
      runCellularAutomatonReference(initial, {...options, stepCount: 1})
    );
  } finally {
    simulation.destroy();
  }
});

it('freezes invalid and masked cells and counts only invalid active cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [0, 1, 42, 1, 0, 99];
  const options = {
    ...makeLifeRule(),
    width: 3,
    height: 2,
    maximumSteps: 2,
    validity: [1, 0, 1, 5, 1, 0]
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const first = runCellularAutomatonReference(initial, {...options, stepCount: 1});
    expect(await simulation.run(1)).toEqual(first);
    expect(first.values).toEqual([0, 1, 42, 0, 0, 99]);
    expect(first.invalidCount).toBe(1);
    expect(await simulation.run(2)).toEqual(
      runCellularAutomatonReference(first.values, {
        ...options,
        generation: first.generation,
        stepCount: 2
      })
    );
  } finally {
    simulation.destroy();
  }
});

it('distinguishes zero and label-2 neighbors with the three-state von Neumann sum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = createSimulation(device, MODULO_SUM_INITIAL, {
    ...MODULO_SUM_RULE,
    maximumSteps: 1
  });
  try {
    const actual = await simulation.run(1);
    expect(actual).toEqual(
      runCellularAutomatonReference(MODULO_SUM_INITIAL, {...MODULO_SUM_RULE, stepCount: 1})
    );
    expect(actual.values).toEqual(MODULO_SUM_EXPECTED);
    expect([actual.values[6], actual.values[7]]).toEqual([0, 2]);
  } finally {
    simulation.destroy();
  }
});

it('uses all eight fixed-boundary values and the highest sum column', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    width: 1,
    height: 1,
    stateCount: 16,
    maximumSteps: 1,
    fixedState: 15,
    neighborAggregation: 'sum',
    transitions: Array.from({length: 16}, () =>
      Array.from({length: 121}, (_, sum) => ({nextState: sum % 16}))
    )
  } as const;
  const simulation = createSimulation(device, [0], options);
  try {
    const actual = await simulation.run(1);
    expect(actual).toEqual(runCellularAutomatonReference([0], {...options, stepCount: 1}));
    expect(actual.values).toEqual([8]); // Eight neighbors of value 15, so 120 modulo 16.
  } finally {
    simulation.destroy();
  }
});

it('keeps an active dead center from being born when its third live neighbor is masked', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [1, 1, 1, 0, 0, 0, 0, 0, 0];
  const options = {
    ...makeLifeRule(),
    width: 3,
    height: 3,
    maximumSteps: 1,
    validity: [1, 0, 1, 1, 1, 1, 1, 1, 1]
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const actual = await simulation.run(1);
    expect(actual).toEqual(runCellularAutomatonReference(initial, {...options, stepCount: 1}));
    expect(actual.values).toEqual([0, 1, 0, 0, 0, 0, 0, 0, 0]);
    expect(actual.values[4]).toBe(0);
  } finally {
    simulation.destroy();
  }
});

it('rejects each malformed parameter independently after a successful replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = makeBinaryRaster(5, 5, [11, 12, 13]);
  const options = {...makeLifeRule(), width: 5, height: 5, maximumSteps: 2};
  const simulation = createSimulation(device, initial, options);
  const malformed: [string, (parameters: Uint32Array) => void][] = [
    [
      'target only',
      parameters => {
        parameters[parameters.length - 1] = 2;
      }
    ],
    [
      'threshold only',
      parameters => {
        parameters[parameters.length - 1] = (2 ** 24 + 1) * 16;
      }
    ],
    [
      'counted state',
      parameters => {
        parameters[2] = 2;
      }
    ],
    [
      'fixed state',
      parameters => {
        parameters[3] = 2;
      }
    ]
  ];
  try {
    let values = initial;
    let generation = 0;
    for (const [name, mutate] of malformed) {
      const successful = runCellularAutomatonReference(values, {
        ...options,
        generation,
        stepCount: 1
      });
      expect(await simulation.run(1)).toEqual(successful);
      expect(successful).toMatchObject({
        changeCount: 4,
        iterationCount: 1,
        invalidCount: 0,
        complete: 1
      });
      ({values, generation} = successful);
      expect(await simulation.run(1, mutate), name).toEqual({
        values,
        generation,
        changeCount: 0,
        iterationCount: 0,
        invalidCount: 0,
        complete: 0
      });
    }
    const recovered = runCellularAutomatonReference(values, {...options, generation, stepCount: 1});
    expect(await simulation.run(1)).toEqual(recovered);
  } finally {
    simulation.destroy();
  }
});

it('sums repeated changes across multiple workgroups even when the final state equals the input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 23;
  const height = 17;
  const initial = Array.from({length: width * height}, (_, index) => index % 2);
  const options = {
    width,
    height,
    stateCount: 2,
    maximumSteps: 2,
    transitions: [1, 0].map(nextState => Array.from({length: 9}, () => ({nextState})))
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const expected = runCellularAutomatonReference(initial, {...options, stepCount: 2});
    expect(expected.values).toEqual(initial);
    expect(expected.changeCount).toBe(782);
    expect(await simulation.run(2)).toEqual(expected);
  } finally {
    simulation.destroy();
  }
});
