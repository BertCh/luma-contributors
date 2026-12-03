// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudClothGroundParameterValues,
  getGPUPointCloudGridParameterValues,
  GPUPointCloudClothGround,
  GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './pointcloud-cloth-ground.parameters';

const GRID = {width: 24, height: 14, rowDirection: 'south'} as const;

export default defineOperationRun({
  parameters,
  caption:
    'A synthetic slope with a roof and missing cells. The raster shows the cloth surface. Points show GPU ground labels, which are provisional if the sweep budget is reached.',
  createInputs({world}) {
    const positions: number[] = [];
    const footprints: number[] = [];
    const addReturn = (x: number, y: number, elevation: number) => {
      positions.push(x, y, elevation);
      footprints.push((x / GRID.width) * world.width, y / GRID.height);
    };
    for (let row = 0; row < GRID.height; row++) {
      for (let column = 0; column < GRID.width; column++) {
        if (column >= 8 && column <= 9 && row >= 4 && row <= 10) continue;
        const elevation = 0.12 + 0.029 * column + 0.006 * (row - 6) ** 2;
        const roof = column >= 14 && column <= 18 && row >= 6 && row <= 9;
        if (roof) {
          addReturn(column + 0.5, row + 0.5, 1.42);
        } else {
          addReturn(column + 0.25, row + 0.35, elevation);
          if ((column + 2 * row) % 3 === 0) {
            addReturn(column + 0.76, row + 0.65, elevation + 0.08 + 0.05 * ((row + column) % 9));
          }
        }
      }
    }
    return {positions: Float32Array.from(positions), footprints: Float32Array.from(footprints)};
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x3', inputs.positions);
    const footprints = builder.upload('footprints', 'float32x2', inputs.footprints);
    const gridParameters = builder.upload(
      'grid-parameters',
      'float32',
      getGPUPointCloudGridParameterValues({origin: [0, 0], cellSize: 1})
    );
    const clothParameters = builder.allocate(
      'cloth-parameters',
      'float32',
      GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH
    );
    const groundSurface = builder.allocate('ground-surface', 'float32', GRID.width * GRID.height);
    const groundMask = builder.allocate('ground-mask', 'uint32', positions.length);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    const iterationLimitReached = builder.allocate('iteration-limit-reached', 'uint32', 1);
    builder.graph.add(
      new GPUPointCloudClothGround({
        grid: GRID,
        gridParameters: gridParameters.view,
        parameters: clothParameters.view,
        positions: positions.view,
        maximumIterations: 24,
        output: {
          groundSurface: groundSurface.view,
          groundMask: groundMask.view,
          validity: builder.allocate('validity', 'uint32', positions.length).view,
          status: {
            iterationCount: iterationCount.view,
            iterationLimitReached: iterationLimitReached.view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {footprints, groundSurface, groundMask, iterationCount, iterationLimitReached},
      update: ({threshold, gravityStep}) =>
        clothParameters.write(getGPUPointCloudClothGroundParameterValues({threshold, gravityStep}))
    };
  },
  interaction: bindAxes<
    unknown,
    {iterationCount: RunBuffer<'uint32'>; iterationLimitReached: RunBuffer<'uint32'>}
  >(parameters, {
    kind: 'pad',
    hint: 'threshold and gravity',
    x: 'threshold',
    y: 'gravityStep',
    decorate({threshold, gravityStep}, pointer, {outputs, peek}) {
      const sweeps = peek(outputs.iterationCount)?.[0];
      const exhausted = peek(outputs.iterationLimitReached)?.[0];
      const status = exhausted ? ' · budget reached' : '';
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `threshold ${threshold.toFixed(2)} m · gravityStep ${gravityStep.toFixed(3)} m · ${sweeps ?? '…'} sweeps${status}`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.footprints, radius: 2},
    {
      layer: 'raster',
      values: outputs.groundSurface,
      columns: GRID.width,
      rows: GRID.height,
      range: [0.1, 1.15],
      smoothing: true,
      hillshade: 0.55
    },
    {
      layer: 'dots',
      positions: outputs.footprints,
      values: outputs.groundMask,
      radius: 2.5,
      ramp: 'categorical',
      categories: [
        [84 / 255, 153 / 255, 214 / 255],
        [239 / 255, 159 / 255, 67 / 255]
      ]
    }
  ]
});
