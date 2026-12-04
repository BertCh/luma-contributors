// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDistanceFieldParameterValues,
  getGPUSplineTrajectoryFitParameterValues,
  GPUDistanceField,
  GPUSplineTrajectoryFit,
  GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {parameters} from './spline-trajectory-fit.parameters';

const ROWS = 24;
const SAMPLES_PER_SPAN = 16;
const SAMPLE_COUNT = SAMPLES_PER_SPAN + 1;

export default defineOperationRun({
  parameters,
  caption: 'Drag a seed control in the synthetic corridor. Dots mark sampled clearance deficits.',
  createInputs: ({world}) => {
    const columns = clamp(Math.round(ROWS * world.width), 4, 48);
    const horizontalCellSize = world.width / columns;
    const verticalCellSize = world.height / ROWS;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: ROWS,
      cellSize: [horizontalCellSize, verticalCellSize],
      origin: [0, world.height]
    });
    const seedControls = Float32Array.of(
      world.width * 0.14,
      0.53,
      world.width * 0.37,
      0.06,
      world.width * 0.63,
      0.06,
      world.width * 0.86,
      0.53
    );
    return {
      grid,
      horizontalCellSize,
      verticalCellSize,
      seedControls,
      restControl: [seedControls[2], seedControls[3]] as const
    };
  },
  build(builder, {grid, seedControls}) {
    const cellCount = grid.width * grid.height;
    const wallSeeds = Uint32Array.from({length: cellCount}, (_, index) =>
      Number(index < grid.width || index >= cellCount - grid.width)
    );
    const clearance = builder.allocate('clearance', 'float32', cellCount);
    builder.graph.add(
      new GPUDistanceField({
        grid,
        seedMask: builder.upload('wall-seeds', 'uint32', wallSeeds).view,
        parameters: builder.upload(
          'distance-settings',
          'float32',
          getGPUDistanceFieldParameterValues({}, grid)
        ).view,
        output: {distances: clearance.view}
      })
    );
    const initialControls = builder.upload('initial-controls', 'float32x2', seedControls);
    const settings = builder.allocate(
      'fit-settings',
      'float32',
      GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH
    );
    const positions = builder.allocate('positions', 'float32x2', SAMPLE_COUNT);
    const residuals = builder.allocate('residuals', 'float32', SAMPLE_COUNT);
    const unresolvedCount = builder.allocate('unresolved-count', 'uint32', 1);
    const pathIds = builder.upload(
      'path-ids',
      'uint32',
      Uint32Array.from({length: SAMPLE_COUNT}, (_, index) => index)
    );
    builder.graph.add(
      new GPUSplineTrajectoryFit({
        grid,
        clearance: {
          id: 'wall-clearance',
          format: 'float32',
          storage: {kind: 'buffer', values: clearance.view}
        },
        initialControlPoints: initialControls.view,
        parameters: settings.view,
        samplesPerSpan: SAMPLES_PER_SPAN,
        maximumIterations: 20,
        output: {
          controlPoints: builder.allocate('fitted-controls', 'float32x2', initialControls.length)
            .view,
          positions: positions.view,
          derivatives: builder.allocate('derivatives', 'float32x2', SAMPLE_COUNT).view,
          secondDerivatives: builder.allocate('second-derivatives', 'float32x2', SAMPLE_COUNT).view,
          constraintResiduals: residuals.view,
          validity: builder.allocate('sample-validity', 'uint32', SAMPLE_COUNT).view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit', 'uint32', 1).view,
            unresolvedCount: unresolvedCount.view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {clearance, initialControls, positions, residuals, unresolvedCount, pathIds},
      update({minimumClearance, smoothnessWeight}) {
        initialControls.write(seedControls);
        settings.write(
          getGPUSplineTrajectoryFitParameterValues(
            {minimumClearance, smoothnessWeight, stepSize: 0.22},
            grid
          )
        );
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'drag a control',
    rest: ({inputs, toUnit}) => toUnit(inputs.restControl),
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {seedControls, horizontalCellSize, verticalCellSize} = inputs;
      const x = Math.fround(
        clamp(pointer.x, horizontalCellSize / 2, world.width - horizontalCellSize / 2)
      );
      const y = Math.fround(
        clamp(pointer.y, verticalCellSize / 2, world.height - verticalCellSize / 2)
      );
      const moved = seedControls[2] !== x || seedControls[3] !== y;
      seedControls[2] = x;
      seedControls[3] = y;
      const unresolved = peek(outputs.unresolvedCount)?.[0];
      return {
        rerun: moved,
        glyphs: [{shape: 'crosshair', at: [x, y]}],
        readout:
          moved || unresolved === undefined
            ? 'Checking corridor clearance'
            : `${unresolved} unresolved intervals`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.clearance,
      columns: inputs.grid.width,
      rows: ROWS,
      range: [0, 0.5],
      bands: 10
    },
    {layer: 'dots', context: true, positions: outputs.initialControls, radius: 3},
    {
      layer: 'paths',
      nodes: outputs.positions,
      ids: outputs.pathIds,
      count: SAMPLE_COUNT,
      radius: 3,
      color: [1, 0.9, 0.46, 1]
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.residuals,
      range: [0, 0.22],
      fade: true,
      radius: 5
    }
  ]
});
