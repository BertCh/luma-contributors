// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVirtualDepthCameraParameterValues,
  GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH,
  GPUVirtualDepthCamera
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './virtual-depth-camera.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Optical-axis depth over synthetic terrain and buildings. Probe a pixel for incidence.',
  createInputs({aspect, seed}) {
    const side = 72;
    const cellSize = 2;
    const grid = makeGPURasterMetadata({
      width: side,
      height: side,
      cellSize,
      origin: [0, side * cellSize]
    });
    const elevation = new Float32Array(side * side);
    const buildingHeights = new Float32Array(elevation.length);
    for (let index = 0; index < elevation.length; index++) {
      const column = (index % side) / side;
      const row = Math.floor(index / side) / side;
      const ridge = (column - 0.7 + 0.13 * Math.sin(row * 5)) / 0.17;
      elevation[index] = 7 + 28 * Math.exp(-(ridge ** 2)) + 5 * Math.sin(row * 8 + column * 4);
      if (column > 0.31 && column < 0.43 && row > 0.41 && row < 0.54) {
        buildingHeights[index] = 22;
      } else if (column > 0.47 && column < 0.58 && row > 0.57 && row < 0.69) {
        buildingHeights[index] = 16;
      }
    }
    const imageHeight = 48;
    const imageWidth = Math.max(16, Math.min(144, Math.round(imageHeight * aspect)));
    return {grid, elevation, buildingHeights, imageWidth, imageHeight, seed};
  },
  build(builder, {grid, elevation, buildingHeights, imageWidth, imageHeight, seed}) {
    const camera = builder.allocate('camera', 'uint32', GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH);
    const pixelCount = imageWidth * imageHeight;
    const depth = builder.allocate('depth', 'float32', pixelCount);
    const incidenceAngle = builder.allocate('incidence-angle', 'float32', pixelCount);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUVirtualDepthCamera({
        grid,
        imageWidth,
        imageHeight,
        elevation: makeGPURasterBand(builder.upload('elevation', 'float32', elevation).view, grid),
        buildingHeights: makeGPURasterBand(
          builder.upload('building-heights', 'float32', buildingHeights).view,
          grid
        ),
        parameters: camera.view,
        output: {
          depth: depth.view,
          incidenceAngle: incidenceAngle.view,
          validity: builder.allocate('validity', 'uint32', pixelCount).view,
          status: {
            complete: statusWord('complete'),
            converged: statusWord('converged'),
            iterationCount: statusWord('iteration-count'),
            iterationLimitReached: statusWord('iteration-limit-reached')
          }
        }
      })
    );
    const focalLength = Math.max(imageWidth, imageHeight) * 0.95;
    return {
      outputs: {depth, incidenceAngle},
      update: ({depthSigmaSlope, depthResolution}) =>
        camera.write(
          getGPUVirtualDepthCameraParameterValues({
            grid,
            focalLength: [focalLength, focalLength],
            principalPoint: [imageWidth / 2, imageHeight / 2],
            cameraPosition: [70, 63, 92],
            cameraForward: [0, 0.19, -1],
            cameraUp: [0, 1, 0],
            maximumDepth: 140,
            depthSigmaSlope,
            depthResolution,
            seed
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a pixel',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek, world}) {
      const {imageWidth, imageHeight} = inputs;
      const bounds = [0, 0, world.width, world.height] as const;
      const {index, column, row} = getRasterCell(
        imageWidth,
        imageHeight,
        bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(imageWidth, imageHeight, bounds, column, row);
      const depth = peek(outputs.depth)?.[index];
      const angle = peek(outputs.incidenceAngle)?.[index];
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout:
          depth === undefined || angle === undefined
            ? 'Reading pixel…'
            : Number.isFinite(depth)
              ? `Depth ${depth.toFixed(1)} m · incidence ${((angle * 180) / Math.PI).toFixed(0)}°`
              : 'No return'
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      values: outputs.depth,
      columns: inputs.imageWidth,
      rows: inputs.imageHeight,
      range: [40, 104]
    }
  ]
});
