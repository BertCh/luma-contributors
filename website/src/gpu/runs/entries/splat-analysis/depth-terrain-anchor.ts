// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUDepthTerrainAnchor,
  GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH,
  GPU_DEPTH_TERRAIN_PIXEL_CLASS,
  getGPUDepthTerrainAnchorParameterValues,
  type GPUDepthTerrainAnchorSettings
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {getSplatPixel} from './_lib/display';
import {categories, parameters} from './depth-terrain-anchor.parameters';

const WIDTH = 96;
const HEIGHT = 54;
const BIN_COUNT = 12;
const STRIDE = 2;
const PIXEL_CLASSES = Object.keys(GPU_DEPTH_TERRAIN_PIXEL_CLASS);
const RANGE = [18, 155] as const;
const SETTINGS = {
  intrinsics: [84, 0, WIDTH / 2, 0, 84, HEIGHT / 2, 0, 0, 1],
  cameraToEnu: [1, 0, 0, 0, 0, 1, 0, -1, 0],
  eye: [0, 0, 20],
  minimumTerrainRange: 15,
  maximumTerrainRange: 180,
  correctionSigma: 2,
  maximumCorrectionLogResidual: 0.14,
  edgeRatio: 0
} satisfies GPUDepthTerrainAnchorSettings;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic ridge. Corrected range on the left, classified pixels on the right.',
  createInputs() {
    const predictedDepth = new Float32Array(WIDTH * HEIGHT);
    const terrainRange = new Float32Array(WIDTH * HEIGHT).fill(NaN);
    const modelValidity = new Uint32Array(WIDTH * HEIGHT);
    const skyMask = new Uint32Array(WIDTH * HEIGHT);
    for (let index = 0; index < predictedDepth.length; index++) {
      const column = (index % WIDTH) + 0.5;
      const row = Math.floor(index / WIDTH) + 0.5;
      const x = column / WIDTH;
      const y = row / HEIGHT;
      const skyline = 0.33 - 0.17 * Math.exp(-((x - 0.63) ** 2) / 0.036) + 0.04 * Math.sin(21 * x);
      if (y < skyline) {
        skyMask[index] = 1;
        continue;
      }
      const slope = (y - skyline) / (1 - skyline);
      const ground = 24 + 118 * (1 - slope) ** 1.35 + 8 * Math.sin(17 * x + 6 * y);
      const localScale = 1 + 0.08 * Math.sin(9 * x) * Math.cos(12 * y);
      const foreground =
        0.38 * Math.exp(-(((x - 0.72) / 0.09) ** 2 + ((y - 0.62) / 0.15) ** 2)) +
        0.29 * Math.exp(-(((x - 0.34) / 0.08) ** 2 + ((y - 0.74) / 0.1) ** 2));
      const modelRay = (ground / (2 * localScale)) ** (2 / 3) * (1 - foreground);
      const rayLength = Math.hypot((column - WIDTH / 2) / 84, (row - HEIGHT / 2) / 84, 1);
      predictedDepth[index] = modelRay / rayLength;
      terrainRange[index] = ground;
      modelValidity[index] = 1;
    }
    return {predictedDepth, terrainRange, modelValidity, skyMask};
  },
  build(builder, inputs) {
    const pixelCount = WIDTH * HEIGHT;
    const splatCount = Math.floor(WIDTH / STRIDE) * Math.floor(HEIGHT / STRIDE);
    const terrainRange = builder.upload('terrain-range', 'float32', inputs.terrainRange);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH
    );
    const range = builder.allocate('corrected-range', 'float32', pixelCount);
    const pixelClasses = builder.allocate('pixel-classes', 'uint32', pixelCount);
    builder.graph.add(
      new GPUDepthTerrainAnchor({
        device: builder.device,
        width: WIDTH,
        height: HEIGHT,
        binCount: BIN_COUNT,
        correctionRadius: 6,
        stride: STRIDE,
        predictedDepth: builder.upload('camera-depth', 'float32', inputs.predictedDepth).view,
        modelValidity: builder.upload('model-validity', 'uint32', inputs.modelValidity).view,
        terrainRange: terrainRange.view,
        skyMask: builder.upload('sky-mask', 'uint32', inputs.skyMask).view,
        parameters: settings.view,
        output: {
          curve: builder.allocate('curve', 'float32x2', BIN_COUNT).view,
          range: range.view,
          correction: builder.allocate('correction', 'float32', pixelCount).view,
          validity: builder.allocate('range-validity', 'uint32', pixelCount).view,
          pixelClasses: pixelClasses.view,
          splats: {
            positions: builder.allocate('positions', 'float32x3', splatCount).view,
            scales: builder.allocate('scales', 'float32x3', splatCount).view,
            rotations: builder.allocate('rotations', 'float32x4', splatCount).view,
            opacities: builder.allocate('opacities', 'float32', splatCount).view,
            colors: builder.allocate('colors', 'float32x4', splatCount).view,
            semanticIds: builder.allocate('semantic-ids', 'uint32', splatCount).view,
            mask: builder.allocate('splat-mask', 'uint32', splatCount).view
          },
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {terrainRange, range, pixelClasses},
      update: ({nearRadius, objectMargin}) =>
        settings.write(
          getGPUDepthTerrainAnchorParameterValues({...SETTINGS, nearRadius, objectMargin})
        )
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare range and class',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {index} = getSplatPixel({width: WIDTH, height: HEIGHT}, world, pointer.x, pointer.y);
      const range = peek(outputs.range)?.[index];
      const pixelClass = peek(outputs.pixelClasses)?.[index];
      const distance =
        range !== undefined && Number.isFinite(range) ? `${range.toFixed(1)} m` : '—';
      return {
        curtain: pointer.x,
        glyphs: [
          {shape: 'curtain', x: pointer.x},
          {shape: 'dot', at: [pointer.x, pointer.y]}
        ],
        readout: `${pixelClass === undefined ? '…' : PIXEL_CLASSES[pixelClass]} · ${distance}`
      };
    }
  },
  draw: ({outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? world.width / 2;
    const grid = {layer: 'raster' as const, columns: WIDTH, rows: HEIGHT};
    return [
      {...grid, values: outputs.terrainRange, context: true, range: RANGE},
      {
        ...grid,
        values: outputs.range,
        range: RANGE,
        smoothing: true,
        clip: {side: 'left', x: curtain}
      },
      {...grid, values: outputs.pixelClasses, categories, clip: {side: 'right', x: curtain}}
    ];
  }
});
