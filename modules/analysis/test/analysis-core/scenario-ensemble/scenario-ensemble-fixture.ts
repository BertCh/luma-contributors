// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUScenarioEnsembleProps} from '../../../src/analysis-core/scenario-ensemble/gpu-scenario-ensemble';
import {SCENARIO_ENSEMBLE_RANDOM_WGSL} from '../../../src/analysis-core/scenario-ensemble/scenario-ensemble-kernels';
import type {GPUScenarioEnsembleModel} from '../../../src/analysis-core/scenario-ensemble/scenario-ensemble-parameters';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldPercentileValues,
  getGPUEnsembleFoldStateLengths
} from '../../../src/analysis-core/ensemble-fold/ensemble-fold-parameters';
import {createOutputBuffer} from '../../utils/gpu-contributor-test-utils';

export const CELL_COUNT = 3;
export const SCENARIO_COUNT = 5;
export const SCENARIO_OFFSET = 101;
export const SEED = 0x30e5bd25;
export const TERRAIN = [0, 2, 4] as const;
export const HISTOGRAM_RANGE = [0, 64] as const;
export const BIN_COUNT = 16;
export const THRESHOLDS = [12, 28] as const;
export const PERCENTILES = [0, 0.5, 1] as const;
export const UNTOUCHED_VALUE = -91;
const PARAMETER_COUNT = 2;

export function getFixtureInitialState(scenario: number): number[] {
  return [scenario, scenario + 1, scenario + 2];
}

export function getFixtureParameters(scenario: number, deltaShift = 0): readonly [number, number] {
  return [1 + 2 * scenario + deltaShift, scenario % 3 === 0 ? 1 : 2];
}

const addModelNodes: GPUScenarioEnsembleModel = ({
  graph,
  cellCount,
  scenariosPerBatch,
  batch,
  seed,
  parameters,
  shared,
  state,
  output
}) => [
  createWGSLKernelNode(graph, {
    id: 'fixture-model',
    operation: 'GPUScenarioEnsembleFixture',
    bindings: [
      {name: 'batch', view: batch, type: 'u32', access: 'read'},
      {name: 'seed', view: seed, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'terrain', view: shared['terrain'], type: 'f32', access: 'read'},
      {name: 'modelState', view: state['height'], type: 'f32', access: 'read_write'},
      {name: 'values', view: output.values, type: 'f32', access: 'read_write'},
      ...(output.validity
        ? [{name: 'validity', view: output.validity, type: 'u32', access: 'read_write'} as const]
        : [])
    ],
    invocationCount: cellCount * scenariosPerBatch,
    declarations: /* wgsl */ `
${SCENARIO_ENSEMBLE_RANDOM_WGSL}
override CELL_COUNT: u32;`,
    constants: {CELL_COUNT: cellCount},
    body: /* wgsl */ `
  let lane = index / CELL_COUNT;
  if (lane >= batch[batchOffset + 1u]) { return; }
  let cell = index % CELL_COUNT;
  let firstScenario = batch[batchOffset];
  let low = counterRandomUint32(scenarioEnsembleRandomKey(seed[seedOffset], firstScenario, lane, cell, 0u, 0u)) & 3u;
  let laterStep = counterRandomUint32(scenarioEnsembleRandomKey(seed[seedOffset], firstScenario, lane, cell, 1u, 0u));
  let laterDraw = counterRandomUint32(scenarioEnsembleRandomKey(seed[seedOffset], firstScenario, lane, cell, 0u, 1u));
  let high = (laterStep ^ laterDraw) & 3u;
  let parameterOffset = parametersOffset + lane * 2u;
  let nextValue = modelState[modelStateOffset + index] + terrain[terrainOffset + cell]
    + parameters[parameterOffset] + f32(low + 4u * high);
  modelState[modelStateOffset + index] = nextValue;
  values[valuesOffset + index] = nextValue;
  ${output.validity ? 'validity[validityOffset + index] = select(0u, 7u, cell != u32(parameters[parameterOffset + 1u]) && cell != 2u);' : ''}
`
  })
];

export function createScenarioFixture(
  device: Device,
  scenariosPerBatch = 2,
  withValidity = true,
  withQueries = true
) {
  const resources: Buffer[] = [];
  function allocate(length: number): Buffer {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return buffer;
  }
  function upload(values: Float32Array | Uint32Array): Buffer {
    const buffer = allocate(values.length);
    buffer.write(values);
    return buffer;
  }

  const batchCount = Math.ceil(SCENARIO_COUNT / scenariosPerBatch);
  const configuration = {
    cellCount: CELL_COUNT,
    maximumIterations: SCENARIO_COUNT,
    binCount: BIN_COUNT,
    thresholdCount: withQueries ? THRESHOLDS.length : 0
  };
  const lengths = getGPUEnsembleFoldStateLengths(configuration);
  const parameters = upload(
    getGPUEnsembleFoldParameterValues(configuration, {
      histogramRange: HISTOGRAM_RANGE,
      momentUnitExponent: 0,
      thresholds: withQueries ? THRESHOLDS.map(value => ({name: String(value), value})) : []
    })
  );
  const percentileParameters = withQueries
    ? upload(getGPUEnsembleFoldPercentileValues(PERCENTILES))
    : undefined;
  const seed = upload(Uint32Array.of(SEED));
  const terrain = upload(Float32Array.from(TERRAIN));
  const batches = Array.from({length: batchCount}, (_, batchIndex) => {
    const initial = new Float32Array(CELL_COUNT * scenariosPerBatch).fill(UNTOUCHED_VALUE);
    for (let lane = 0; lane < scenariosPerBatch; lane++) {
      const scenario = batchIndex * scenariosPerBatch + lane;
      if (scenario < SCENARIO_COUNT)
        initial.set(getFixtureInitialState(scenario), lane * CELL_COUNT);
    }
    return {
      parameters: allocate(PARAMETER_COUNT * scenariosPerBatch),
      state: {height: upload(initial)}
    };
  });
  const batchLength = scenariosPerBatch * CELL_COUNT;
  const values = batches.map(() => upload(new Float32Array(batchLength + 1).fill(UNTOUCHED_VALUE)));
  const validity = withValidity
    ? batches.map(() => upload(new Uint32Array(batchLength + 1).fill(15)))
    : undefined;
  const status = {
    iterationCount: allocate(1),
    iterationLimitReached: allocate(1),
    complete: allocate(1),
    approximation: allocate(1)
  };
  const props = {
    device,
    cellCount: CELL_COUNT,
    scenarioCount: SCENARIO_COUNT,
    scenarioOffset: SCENARIO_OFFSET,
    scenariosPerBatch,
    parameterCount: PARAMETER_COUNT,
    maximumModelCommandNodes: 1,
    seed,
    shared: {terrain: {format: 'float32', length: CELL_COUNT, buffer: terrain}},
    stateLayout: {height: {format: 'float32', length: CELL_COUNT}},
    batches,
    addModelNodes,
    fold: {
      ...configuration,
      parameters,
      percentileParameters,
      state: {
        moments: allocate(lengths.moments),
        histogram: allocate(lengths.histogram),
        exceedanceCounts: withQueries ? allocate(lengths.exceedanceCounts) : undefined,
        control: allocate(lengths.control),
        parameters: allocate(lengths.parameters)
      }
    },
    output: {
      values,
      validity,
      summary: {
        validCount: allocate(CELL_COUNT),
        validity: allocate(CELL_COUNT),
        minimum: allocate(CELL_COUNT),
        maximum: allocate(CELL_COUNT),
        mean: allocate(CELL_COUNT),
        variance: allocate(CELL_COUNT),
        standardDeviation: allocate(CELL_COUNT),
        exceedanceProbability: withQueries ? allocate(CELL_COUNT * THRESHOLDS.length) : undefined,
        percentiles: withQueries ? allocate(CELL_COUNT * PERCENTILES.length) : undefined,
        status
      }
    }
  } satisfies GPUScenarioEnsembleProps;

  function writeModelParameters(deltaShift = 0, randomSeed = SEED) {
    seed.write(Uint32Array.of(randomSeed));
    for (const [batchIndex, batch] of batches.entries()) {
      const words = new Float32Array(PARAMETER_COUNT * scenariosPerBatch).fill(33);
      for (let lane = 0; lane < scenariosPerBatch; lane++) {
        const scenario = batchIndex * scenariosPerBatch + lane;
        if (scenario < SCENARIO_COUNT) {
          words.set(getFixtureParameters(scenario, deltaShift), PARAMETER_COUNT * lane);
        }
      }
      batch.parameters.write(words);
    }
  }
  writeModelParameters();
  return {
    props,
    writeModelParameters,
    destroy: () => {
      for (const resource of resources.reverse()) resource.destroy();
    }
  };
}
