// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUMPPIController,
  GPU_MPPI_CONTROLLER_PARAMETER_LENGTH,
  getGPUMPPIControllerParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './mppi-controller.parameters';

const COLUMNS = 8;
const ROWS = 7;
const WEST = 10;
const NORTH = 8;
const WIDTH = 2 * COLUMNS;
const SOUTH = NORTH - ROWS;
const STEP_COUNT = 5;
const ROLLOUT_COUNT = 257;
const INITIAL_POSITION = [11.25, 4.375] as const;
const DEFAULT_GOAL: readonly [number, number] = [20.5, 5.375];

export default defineOperationRun({
  parameters,
  createInputs({world, seed}) {
    // The headless obstacle course, including its masked, no-data and low-clearance cells.
    const clearance = Float32Array.from(
      {length: COLUMNS * ROWS},
      (_, index) => 1 + (index % 5) * 0.25
    );
    const validity = new Uint32Array(clearance.length).fill(1);
    clearance[3 * COLUMNS + 2] = 0;
    clearance[4 * COLUMNS + 2] = -99;
    clearance[2 * COLUMNS + 4] = 10;
    validity[2 * COLUMNS + 4] = 0;
    clearance[3 * COLUMNS + 4] = NaN;
    const display = clearance.map((value, index) =>
      validity[index] && Number.isFinite(value) && value !== -99 ? 0.5 * value + 0.125 : 0
    );
    return {world, seed, clearance, validity, display, goalPosition: DEFAULT_GOAL};
  },
  build(builder, inputs) {
    const field = builder.upload('clearance', 'float32', inputs.clearance);
    const validity = builder.upload('validity', 'uint32', inputs.validity);
    const nominal = builder.upload(
      'nominal',
      'float32x2',
      Float32Array.of(2, 0, 2, 0, 2, 0, 2, 0, 2, 0)
    );
    const settings = builder.allocate('settings', 'uint32', GPU_MPPI_CONTROLLER_PARAMETER_LENGTH);
    const display = builder.upload('display-clearance', 'float32', inputs.display);
    const controls = builder.allocate('updated-controls', 'float32x2', STEP_COUNT);
    const weights = builder.allocate('weights', 'float32', ROLLOUT_COUNT);
    const trajectories = builder.allocate(
      'trajectories',
      'float32x2',
      ROLLOUT_COUNT * (STEP_COUNT + 1)
    );
    const support = builder.allocate('effective-support', 'float32', 1);
    const complete = builder.allocate('complete', 'uint32', 1);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    builder.graph.add(
      new GPUMPPIController({
        grid: {
          width: COLUMNS,
          height: ROWS,
          affine: [2, 0, WEST, 0, -1, NORTH],
          pixelInterpretation: 'area'
        },
        field: {
          id: 'clearance',
          format: 'float32',
          storage: {kind: 'buffer', values: field.view},
          validity: validity.view,
          scale: 0.5,
          offset: 0.125,
          noDataValue: -99
        },
        fieldMode: 'distance',
        stepCount: STEP_COUNT,
        rolloutCount: ROLLOUT_COUNT,
        controls: nominal.view,
        parameters: settings.view,
        output: {
          controls: controls.view,
          weights: weights.view,
          effectiveSupport: support.view,
          trajectories: trajectories.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            approximation: approximation.view
          }
        }
      })
    );
    return {
      outputs: {display, weights, trajectories, support, complete},
      update: ({temperature, noiseStandardDeviation}) =>
        settings.write(
          getGPUMPPIControllerParameterValues({
            initialPosition: INITIAL_POSITION,
            goalPosition: inputs.goalPosition,
            timeStep: 0.75,
            maximumVelocity: 2.5,
            noiseStandardDeviation,
            temperature,
            minimumClearance: 0.25,
            preferredClearance: 1,
            fieldWeight: 0.75,
            goalWeight: 0.375,
            seed: inputs.seed >>> 0,
            scenario: 0x89abcdef
          })
        )
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [positionBytes, weightBytes] = await Promise.all([
      read(outputs.trajectories),
      read(outputs.weights)
    ]);
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      2 * ROLLOUT_COUNT * (STEP_COUNT + 1)
    );
    const weights = new Float32Array(weightBytes.buffer, weightBytes.byteOffset, ROLLOUT_COUNT);
    const segments: number[] = [];
    const segmentWeights: number[] = [];
    for (let rollout = 0; rollout < ROLLOUT_COUNT; rollout++) {
      const firstPosition = 2 * rollout * (STEP_COUNT + 1);
      for (let step = 0; step < STEP_COUNT; step++) {
        const previous = firstPosition + 2 * step;
        const next = previous + 2;
        if (!Number.isFinite(positions[previous]) || !Number.isFinite(positions[next])) break;
        segments.push(
          ((positions[previous] - WEST) / WIDTH) * inputs.world.width,
          ((positions[previous + 1] - SOUTH) / ROWS) * inputs.world.height,
          ((positions[next] - WEST) / WIDTH) * inputs.world.width,
          ((positions[next + 1] - SOUTH) / ROWS) * inputs.world.height
        );
        segmentWeights.push(weights[rollout]);
      }
    }
    return segments.length === 0
      ? null
      : {
          segments: upload('rollout-segments', 'float32x4', Float32Array.from(segments)),
          weights: upload('segment-weights', 'float32', Float32Array.from(segmentWeights))
        };
  },
  draw: ({outputs, extra}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.display,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1.25]
    },
    ...(extra
      ? [
          {layer: 'lines' as const, segments: extra.segments, alpha: 0.14, radius: 0.7},
          {
            layer: 'lines' as const,
            segments: extra.segments,
            segmentValues: extra.weights,
            range: [0, 0.04] as [number, number],
            fade: true,
            radius: 1.25
          }
        ]
      : [])
  ],
  interaction: {
    kind: 'place',
    hint: 'move the goal',
    rest: [(DEFAULT_GOAL[0] - WEST) / WIDTH, (NORTH - DEFAULT_GOAL[1]) / ROWS],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const goalPosition = [WEST + pointer.unitX * WIDTH, NORTH - pointer.unitY * ROWS] as const;
      const rerun =
        goalPosition[0] !== inputs.goalPosition[0] || goalPosition[1] !== inputs.goalPosition[1];
      inputs.goalPosition = goalPosition;
      const complete = peek(outputs.complete)?.[0];
      const support = peek(outputs.support)?.[0];
      return {
        rerun,
        glyphs: [
          {
            shape: 'dot',
            at: [
              ((INITIAL_POSITION[0] - WEST) / WIDTH) * world.width,
              ((INITIAL_POSITION[1] - SOUTH) / ROWS) * world.height
            ]
          },
          {shape: 'crosshair', at: [pointer.x, pointer.y]}
        ],
        readout:
          complete === 0
            ? 'No admissible rollout'
            : support === undefined
              ? 'goalPosition'
              : `Effective support ${support.toFixed(1)}`
      };
    }
  },
  caption: 'Brighter paths carry more weight. Faint paths include rejected prefixes.'
});
