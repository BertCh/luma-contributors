// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUNeuralCellularAutomaton} from '../../../src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton';
import {
  getGPUNeuralCellularAutomatonNetworkLayout,
  getGPUNeuralCellularAutomatonParameterValues,
  type GPUNeuralCellularAutomatonParameterOptions
} from '../../../src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  makeBiasModel,
  makeIdentityFeatureModel,
  makeNotebookUpdateFixture,
  stepReference,
  type ReferenceAutomatonOptions
} from './neural-cellular-automaton-reference';

const PREFIX_WORDS = 67;
const PREFIX_PATTERN = 0x12345678;
const SUFFIX_PATTERN = 0xabcdef12;

type SimulationOptions = Omit<ReferenceAutomatonOptions, 'stepCount'> & {
  maximumSteps: number;
  channelNames?: readonly string[];
};

function createSimulation(device: Device, initial: Float32Array, options: SimulationOptions) {
  const {width, height, channelCount, hiddenWidth, maximumSteps} = options;
  const layout = getGPUNeuralCellularAutomatonNetworkLayout(
    options.channelNames ?? channelCount,
    hiddenWidth
  );
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const createView = <Format extends 'uint32' | 'float32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createOutputBuffer(device, values.length + PREFIX_WORDS + 1);
    buffers.push(buffer);
    const words = new Uint32Array(values.length + PREFIX_WORDS + 1);
    words.fill(PREFIX_PATTERN, 0, PREFIX_WORDS);
    words.set(new Uint32Array(values.buffer, values.byteOffset, values.length), PREFIX_WORDS);
    words[words.length - 1] = SUFFIX_PATTERN;
    buffer.write(words);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format,
      length: values.length,
      byteOffset: PREFIX_WORDS * 4
    });
    return {buffer, view};
  };

  try {
    const state = createView('state', 'float32', initial);
    const generation = createView('generation', 'uint32', Uint32Array.of(options.generation ?? 0));
    const modelParameters = createView('model', 'float32', options.modelParameters);
    const parameters = createView(
      'parameters',
      'uint32',
      getGPUNeuralCellularAutomatonParameterValues(layout, {
        ...options,
        stepCount: 0
      })
    );
    const iterationCount = createView('iterations', 'uint32', Uint32Array.of(77));
    const complete = createView('complete', 'uint32', Uint32Array.of(77));

    graph.add(
      new GPUNeuralCellularAutomaton({
        grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
        state: state.view,
        generation: generation.view,
        modelParameters: modelParameters.view,
        parameters: parameters.view,
        channelCount,
        hiddenWidth,
        maximumSteps,
        output: {status: {iterationCount: iterationCount.view, complete: complete.view}}
      })
    );
    const compiled = graph.compile();

    const readView = async (buffer: Buffer) => {
      const words = await readUint32(buffer);
      expect(words.slice(0, PREFIX_WORDS)).toEqual(Array(PREFIX_WORDS).fill(PREFIX_PATTERN));
      expect(words.at(-1)).toBe(SUFFIX_PATTERN);
      return Uint32Array.from(words.slice(PREFIX_WORDS, -1));
    };
    return {
      setModel(values: Float32Array) {
        modelParameters.buffer.write(values, PREFIX_WORDS * 4);
      },
      async run(
        stepCount: number,
        overrides: Partial<GPUNeuralCellularAutomatonParameterOptions> = {},
        mutatePacked?: (values: Uint32Array) => void
      ) {
        const packed = getGPUNeuralCellularAutomatonParameterValues(layout, {
          ...options,
          stepCount,
          ...overrides
        });
        mutatePacked?.(packed);
        parameters.buffer.write(packed, PREFIX_WORDS * 4);
        submitGraph(device, compiled);
        const [values, [currentGeneration], [iterations], [isComplete]] = await Promise.all([
          readView(state.buffer),
          readView(generation.buffer),
          readView(iterationCount.buffer),
          readView(complete.buffer)
        ]);
        return {
          state: new Float32Array(values.buffer),
          generation: currentGeneration,
          iterationCount: iterations,
          complete: isComplete
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          for (const buffer of buffers) buffer.destroy();
        }
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

it('matches an independent update derived from the published Growing NCA notebook', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {initial, options, expected} = makeNotebookUpdateFixture();
  const simulation = createSimulation(device, initial, {...options, maximumSteps: 1});
  try {
    expect(await simulation.run(1)).toEqual(expected);
  } finally {
    simulation.destroy();
  }
});

it('applies the ReLU cutoff and recomputes learned perception on the next step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = Float32Array.of(-1, 1, 1, 1);
  const options = {
    width: 2,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    updateProbability: 1,
    maximumSteps: 2,
    modelParameters: makeIdentityFeatureModel()
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const expected = {
      state: Float32Array.of(-1, 1, 4, 1),
      generation: 2,
      iterationCount: 2,
      complete: 1
    };
    expect(stepReference(initial, {...options, stepCount: 2})).toEqual(expected);
    expect(await simulation.run(2)).toEqual(expected);
  } finally {
    simulation.destroy();
  }
});

it('compares ordinary nonexact weights with a float32 tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {initial, options} = makeNotebookUpdateFixture();
  const state = initial.map((value, index) => (index % 2 === 0 ? value * 0.11 + 0.07 : value));
  options.modelParameters[3] = 0.31;
  options.modelParameters[7] = -0.23;
  options.modelParameters[11] = 0.37;
  options.modelParameters[21] = 0.29;
  options.modelParameters[23] = -0.51;
  options.modelParameters[25] = 0.17;
  const simulation = createSimulation(device, state, {...options, maximumSteps: 3});
  try {
    const {state: actualState, ...actualStatus} = await simulation.run(3);
    const {state: expectedState, ...expectedStatus} = stepReference(state, {
      ...options,
      stepCount: 3
    });
    expect(actualStatus).toEqual(expectedStatus);
    expect(actualState).toHaveLength(expectedState.length);
    actualState.forEach((value, index) => {
      expect(Number.isFinite(value)).toBe(true);
      const expected = expectedState[index];
      expect(Math.abs(value - expected)).toBeLessThanOrEqual(1e-6 + 2e-6 * Math.abs(expected));
    });
  } finally {
    simulation.destroy();
  }
});

it('matches stochastic growth on replay, with cell-wide masks, generation wrap and inactive rounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = new Float32Array(4 * 3 * 2);
  initial[5 * 2 + 1] = 1;
  const options = {
    width: 4,
    height: 3,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    modelParameters: makeBiasModel([0.25, 0.5]),
    maximumSteps: 5,
    generation: 0xffffffff,
    seed: 47
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const first = stepReference(initial, {...options, stepCount: 1});
    expect(first.generation).toBe(0);
    expect(
      Array.from(first.state).flatMap((value, index) =>
        index % 2 === 1 && value > 0 ? [(index - 1) / 2] : []
      )
    ).toEqual([2, 4, 5, 9]);
    expect(await simulation.run(1)).toEqual(first);
    expect(await simulation.run(0)).toEqual({...first, iterationCount: 0});
    const next = stepReference(first.state, {...options, stepCount: 4, generation: 0});
    expect(await simulation.run(4)).toEqual(next);
    expect(next.state).toEqual(stepReference(initial, {...options, stepCount: 5}).state);
    const noUpdates = {
      ...options,
      generation: next.generation,
      seed: 100,
      updateProbability: 0,
      stepCount: 1
    };
    expect(await simulation.run(1, noUpdates)).toEqual(stepReference(next.state, noUpdates));
  } finally {
    simulation.destroy();
  }
});

it('applies strict alpha and post-update death even when the update introduces hidden activity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = Float32Array.of(3, 0.5, 4, 0, 5, 1, 6, 0, 7, 0);
  const options = {
    width: 5,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    modelParameters: makeBiasModel([2, -0.5]),
    maximumSteps: 1,
    updateProbability: 1,
    aliveThreshold: 0.5
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const expected = stepReference(initial, {...options, stepCount: 1});
    expect(expected.state).toEqual(new Float32Array(initial.length));
    expect(await simulation.run(1)).toEqual(expected);
  } finally {
    simulation.destroy();
  }
});

it('discards the failing step and resets the dispatch schedule on each request', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = Float32Array.of(0, 1);
  const options = {
    width: 1,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    modelParameters: makeBiasModel([2e38, 0]),
    maximumSteps: 5,
    updateProbability: 1
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const expected = stepReference(initial, {...options, stepCount: 5});
    expect(expected).toEqual({
      state: Float32Array.of(2e38, 1),
      generation: 1,
      iterationCount: 1,
      complete: 0
    });
    expect(await simulation.run(5)).toEqual(expected);
    const invalid = {...expected, iterationCount: 0};
    expect(await simulation.run(6)).toEqual(invalid);
    expect(
      await simulation.run(1, {}, words => {
        words[2] = 0xffffffff;
      })
    ).toEqual(invalid);
    expect(
      await simulation.run(1, {}, words => {
        words[3] = 0x7fc00000;
      })
    ).toEqual(invalid);

    simulation.setModel(makeBiasModel([NaN, 0]));
    expect(await simulation.run(1)).toEqual(invalid);
    expect(await simulation.run(0)).toEqual({...invalid, complete: 1});
    simulation.setModel(makeBiasModel([0, 0]));
    const resumed = {...expected, generation: 6, iterationCount: 5, complete: 1};
    expect(await simulation.run(5)).toEqual(resumed);
    expect(await simulation.run(0)).toEqual({...resumed, iterationCount: 0});
    expect(await simulation.run(1)).toEqual({...resumed, generation: 7, iterationCount: 1});
  } finally {
    simulation.destroy();
  }
});

it.each([1, -1])('guards the float32 residual midpoint for sign %d before adding', async sign => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [largestFinite, addToLargestFinite, belowMidpoint] = new Float32Array(
    Uint32Array.of(0x7f7fffff, 0x7efffffe, 0x72ffffff).buffer
  );
  const initial = Float32Array.of(sign * 2 ** 127, 1);
  const saturated = Float32Array.of(sign * largestFinite, 1);
  const options = {
    width: 1,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    modelParameters: makeBiasModel([sign * addToLargestFinite, 0]),
    maximumSteps: 1,
    updateProbability: 1
  };
  const simulation = createSimulation(device, initial, options);
  try {
    const finite = {state: saturated, generation: 1, iterationCount: 1, complete: 1};
    expect(stepReference(initial, {...options, stepCount: 1})).toEqual(finite);
    expect(await simulation.run(1)).toEqual(finite);

    simulation.setModel(makeBiasModel([sign * belowMidpoint, 0]));
    expect(await simulation.run(1)).toEqual({...finite, generation: 2});

    const modelParameters = makeBiasModel([sign * 2 ** 103, 0]);
    const failed = {state: saturated, generation: 2, iterationCount: 0, complete: 0};
    expect(
      stepReference(saturated, {...options, modelParameters, stepCount: 1, generation: 2})
    ).toEqual(failed);
    simulation.setModel(modelParameters);
    expect(await simulation.run(1)).toEqual(failed);
  } finally {
    simulation.destroy();
  }
});

it('discards a step when a hidden product or accumulation overflows before ReLU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = Float32Array.of(2, 1);
  const options = {
    width: 1,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    updateProbability: 1,
    maximumSteps: 1,
    modelParameters: makeIdentityFeatureModel(-3e38)
  };
  const accumulationOverflow = makeIdentityFeatureModel(-1e38);
  accumulationOverflow[3] = -2e38; // Both products are finite, but their sum is not.
  const simulation = createSimulation(device, initial, options);
  try {
    const rejected = {state: initial, generation: 0, iterationCount: 0, complete: 0};
    for (const modelParameters of [options.modelParameters, accumulationOverflow]) {
      expect(stepReference(initial, {...options, modelParameters, stepCount: 1})).toEqual(rejected);
      simulation.setModel(modelParameters);
      expect(await simulation.run(1)).toEqual(rejected);
    }

    simulation.setModel(makeIdentityFeatureModel(-1.5e38));
    expect(await simulation.run(1)).toEqual({
      state: initial,
      generation: 1,
      iterationCount: 1,
      complete: 1
    });
  } finally {
    simulation.destroy();
  }
});

it('switches the named alpha channel on one compiled graph and refuses an out-of-range word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = Float32Array.of(0, 1);
  const options = {
    width: 1,
    height: 1,
    channelCount: 2,
    alphaChannel: 1,
    hiddenWidth: 1,
    channelNames: ['empty', 'alpha'],
    modelParameters: makeBiasModel([0, 0]),
    maximumSteps: 1,
    updateProbability: 1
  };
  const simulation = createSimulation(device, initial, options);
  try {
    expect(await simulation.run(1, {alphaChannel: 'alpha'})).toEqual({
      state: initial,
      generation: 1,
      iterationCount: 1,
      complete: 1
    });
    expect(
      await simulation.run(1, {}, words => {
        words[4] = 2;
      })
    ).toEqual({
      state: initial,
      generation: 1,
      iterationCount: 0,
      complete: 0
    });
    expect(await simulation.run(1, {alphaChannel: 'empty'})).toEqual({
      state: Float32Array.of(0, 0),
      generation: 2,
      iterationCount: 1,
      complete: 1
    });
  } finally {
    simulation.destroy();
  }
});
