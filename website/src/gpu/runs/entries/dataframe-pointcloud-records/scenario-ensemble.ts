// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  GPUScenarioEnsemble,
  SCENARIO_ENSEMBLE_RANDOM_WGSL,
  type GPUScenarioEnsembleModel
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldPercentileValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './scenario-ensemble.parameters';

const COLUMNS = 48;
const ROWS = 28;
const CELL_COUNT = COLUMNS * ROWS;
const SCENARIO_COUNT = 11;
const SCENARIOS_PER_BATCH = 4;
const CONFIGURATION = {
  cellCount: CELL_COUNT,
  maximumIterations: SCENARIO_COUNT,
  binCount: 48,
  thresholdCount: 1
};

function createInputs({seed, world}: {seed: number; world: {width: number}}) {
  const bounds = [0, 0, world.width, 1] as const;
  const positions = new Float32Array(2 * CELL_COUNT);
  const barrier = new Float32Array(CELL_COUNT);
  const elevation = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
    const column = cell % COLUMNS;
    const row = Math.floor(cell / COLUMNS);
    positions.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), 2 * cell);
    const x = (column + 0.5) / COLUMNS;
    const y = (row + 0.5) / ROWS;
    const river = 0.5 + 0.14 * Math.sin(6.3 * y + 0.4);
    const bank = Math.abs(x - river);
    barrier[cell] = Math.exp(-(((x - river - 0.18) / 0.13) ** 2) - ((y - 0.5) / 0.43) ** 4);
    return 0.13 + 2.6 * bank + 0.21 * Math.sin(12 * x + 7 * y) ** 2 + 0.18 * y;
  });
  return {seed, bounds, positions, elevation, barrier};
}

// One illustrative forward step, with the same lane and cell addressing as the GPU fixture.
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
    id: 'flood-depth-model',
    operation: 'ScenarioEnsembleFloodDepth',
    bindings: [
      {name: 'batch', type: 'u32', view: batch, access: 'read'},
      {name: 'seed', type: 'u32', view: seed, access: 'read'},
      {name: 'parameters', type: 'f32', view: parameters, access: 'read'},
      {name: 'elevation', type: 'f32', view: shared.elevation, access: 'read'},
      {name: 'barrier', type: 'f32', view: shared.barrier, access: 'read'},
      {name: 'depth', type: 'f32', view: state.depth, access: 'read_write'},
      {name: 'values', type: 'f32', view: output.values, access: 'read_write'}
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
  let key = scenarioEnsembleRandomKey(seed[seedOffset], batch[batchOffset], lane, cell, 0u, 0u);
  let perturbation = f32(counterRandomUint32(key) & 255u) * (0.12 / 255.0) - 0.06;
  let parameterIndex = parametersOffset + 2u * lane;
  let waterLevel = parameters[parameterIndex];
  let protection = parameters[parameterIndex + 1u] * barrier[barrierOffset + cell];
  let waterDepth = max(0.0, depth[depthOffset + index] + waterLevel + perturbation
    - elevation[elevationOffset + cell] - protection);
  depth[depthOffset + index] = waterDepth;
  values[valuesOffset + index] = waterDepth;
`
  })
];

type Inputs = ReturnType<typeof createInputs>;
type Outputs = {
  elevation: RunBuffer<'float32'>;
  positions: RunBuffer<'float32x2'>;
  probabilities: RunBuffer<'float32'>;
  percentile: RunBuffer<'float32'>;
};

export default defineOperationRun<Inputs, Outputs>({
  parameters,
  createInputs,
  caption:
    'Synthetic flood depths for 11 water levels and protection settings. Shading shows percentile depth and dots show exceedance chance.',
  build(builder, inputs) {
    const lengths = getGPUEnsembleFoldStateLengths(CONFIGURATION);
    const elevation = builder.upload('surface-elevation', 'float32', inputs.elevation);
    const barrier = builder.upload('protection-footprint', 'float32', inputs.barrier);
    const seed = builder.upload('scenario-seed', 'uint32', Uint32Array.of(inputs.seed));
    const foldParameters = builder.allocate('fold-settings', 'uint32', lengths.parameters);
    const percentileParameters = builder.allocate('percentile-settings', 'uint32', 1);
    const probabilities = builder.allocate('exceedance-probability', 'float32', CELL_COUNT);
    const percentile = builder.allocate('percentile-depth', 'float32', CELL_COUNT);
    const allocateUint32 = (id: string, length: number) =>
      builder.allocate(id, 'uint32', length).buffer;
    const initialDepth = new Float32Array(CELL_COUNT * SCENARIOS_PER_BATCH);
    const batches = Array.from(
      {length: Math.ceil(SCENARIO_COUNT / SCENARIOS_PER_BATCH)},
      (_, batchIndex) => {
        const modelParameters = new Float32Array(2 * SCENARIOS_PER_BATCH);
        for (let lane = 0; lane < SCENARIOS_PER_BATCH; lane++) {
          const scenario = batchIndex * SCENARIOS_PER_BATCH + lane;
          modelParameters.set([0.64 + 0.108 * scenario, 0.18 * (scenario % 4)], 2 * lane);
        }
        return {
          parameters: builder.upload(`parameters-${batchIndex}`, 'float32', modelParameters).buffer,
          depth: builder.allocate(`depth-${batchIndex}`, 'float32', initialDepth.length),
          values: builder.allocate(`values-${batchIndex}`, 'float32', initialDepth.length).buffer
        };
      }
    );
    builder.graph.add(
      builder.own(
        new GPUScenarioEnsemble({
          device: builder.device,
          cellCount: CELL_COUNT,
          scenarioCount: SCENARIO_COUNT,
          scenariosPerBatch: SCENARIOS_PER_BATCH,
          parameterCount: 2,
          maximumModelCommandNodes: 1,
          seed: seed.buffer,
          shared: {
            elevation: {format: 'float32', length: CELL_COUNT, buffer: elevation.buffer},
            barrier: {format: 'float32', length: CELL_COUNT, buffer: barrier.buffer}
          },
          stateLayout: {depth: {format: 'float32', length: CELL_COUNT}},
          batches: batches.map(({parameters, depth}) => ({
            parameters,
            state: {depth: depth.buffer}
          })),
          addModelNodes,
          fold: {
            ...CONFIGURATION,
            parameters: foldParameters.buffer,
            percentileParameters: percentileParameters.buffer,
            state: {
              moments: allocateUint32('moments', lengths.moments),
              histogram: allocateUint32('histogram', lengths.histogram),
              exceedanceCounts: allocateUint32('exceedance-counts', lengths.exceedanceCounts),
              control: allocateUint32('control', lengths.control),
              parameters: allocateUint32('packed-settings', lengths.parameters)
            }
          },
          output: {
            values: batches.map(batch => batch.values),
            summary: {
              validCount: allocateUint32('valid-count', CELL_COUNT),
              validity: allocateUint32('summary-validity', CELL_COUNT),
              minimum: builder.allocate('minimum', 'float32', CELL_COUNT).buffer,
              maximum: builder.allocate('maximum', 'float32', CELL_COUNT).buffer,
              mean: builder.allocate('mean', 'float32', CELL_COUNT).buffer,
              variance: builder.allocate('variance', 'float32', CELL_COUNT).buffer,
              standardDeviation: builder.allocate('standard-deviation', 'float32', CELL_COUNT)
                .buffer,
              exceedanceProbability: probabilities.buffer,
              percentiles: percentile.buffer,
              status: {
                iterationCount: allocateUint32('iteration-count', 1),
                iterationLimitReached: allocateUint32('iteration-limit-reached', 1),
                complete: allocateUint32('complete', 1),
                approximation: allocateUint32('approximation', 1)
              }
            }
          }
        })
      )
    );
    return {
      outputs: {
        elevation,
        positions: builder.upload('cell-centers', 'float32x2', inputs.positions),
        probabilities,
        percentile
      },
      update(values) {
        for (const {depth} of batches) depth.write(initialDepth);
        foldParameters.write(
          getGPUEnsembleFoldParameterValues(CONFIGURATION, {
            histogramRange: [0, 2],
            momentUnitExponent: -10,
            thresholds: [{name: 'flood depth', value: values.threshold}]
          })
        );
        percentileParameters.write(getGPUEnsembleFoldPercentileValues([values.percentile / 100]));
      }
    };
  },
  interaction: bindAxes<Inputs, Outputs>(parameters, {
    kind: 'pad',
    hint: 'explore flood risk',
    x: 'threshold',
    y: 'percentile',
    decorate(values, pointer, {inputs, outputs, peek}) {
      const {column, row, index} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const probability = peek(outputs.probabilities)?.[index];
      const percentile = peek(outputs.percentile)?.[index];
      const chance = probability === undefined ? '…' : `${Math.round(100 * probability)}%`;
      const depth = percentile === undefined ? '…' : `${percentile.toFixed(2)} m`;
      return {
        glyphs: [
          {shape: 'crosshair', at: getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row)}
        ],
        readout: `>${values.threshold.toFixed(2)} m ${chance} · P${values.percentile} ${depth}`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 2]
    },
    {
      layer: 'raster',
      values: outputs.percentile,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1.55],
      ramp: 'grey',
      smoothing: true
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.probabilities,
      radius: 2.4,
      range: [0, 1],
      fade: true,
      sizeByValue: true
    }
  ]
});
