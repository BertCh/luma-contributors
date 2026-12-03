// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVolumeSplatFitParameterValues,
  GPUVolumeSplatFit,
  GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH,
  GPU_VOLUME_SPLAT_FIT_TILE_SIZE
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell} from '../../pick';
import {addSplatDisplayKernel} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './volume-splat-fit.parameters';

const DIMENSIONS = [20, 12, 8] as const;
const [COLUMNS, ROWS, LAYERS] = DIMENSIONS;
const SLICE_LAYER = 4;
const SPLAT_COUNT = 4;
const SOURCE_GAUSSIANS = [
  {center: [6, 6.5, 3.5], sigma: [2.6, 1.6, 1.4], amplitude: 1},
  {center: [14, 4.25, 5.25], sigma: [1.6, 2.7, 1.9], amplitude: 0.8}
];
const DENSITY_RANGE = [0, 1] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic density on the left, fitted density on the right. Swipe to compare the same voxel slice.',
  createInputs({seed}) {
    // As in the headless minibatch fixture, sample a known sum of two Gaussians at voxel centres.
    const density = Float32Array.from({length: COLUMNS * ROWS * LAYERS}, (_, voxel) => {
      const column = voxel % COLUMNS;
      const row = Math.floor(voxel / COLUMNS) % ROWS;
      const layer = Math.floor(voxel / (COLUMNS * ROWS));
      return SOURCE_GAUSSIANS.reduce((sum, {center, sigma, amplitude}) => {
        const deltaX = (column + 0.5 - center[0]) / sigma[0];
        const deltaY = (row + 0.5 - center[1]) / sigma[1];
        const deltaZ = (layer + 0.5 - center[2]) / sigma[2];
        return sum + amplitude * Math.exp(-0.5 * (deltaX ** 2 + deltaY ** 2 + deltaZ ** 2));
      }, 0);
    });
    const slice = Float32Array.from({length: COLUMNS * ROWS}, (_, index) => {
      const column = index % COLUMNS;
      const row = ROWS - 1 - Math.floor(index / COLUMNS);
      return density[column + COLUMNS * (row + ROWS * SLICE_LAYER)];
    });
    return {density, slice, seed};
  },
  build(builder, inputs) {
    const volume = builder.upload('density', 'float32', inputs.density);
    const source = builder.upload('source-slice', 'float32', inputs.slice);
    const settings = builder.allocate(
      'fit-settings',
      'float32',
      GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH
    );
    const positions = builder.allocate('positions', 'float32x3', SPLAT_COUNT);
    const scales = builder.allocate('scales', 'float32x3', SPLAT_COUNT);
    const rotations = builder.allocate('rotations', 'float32x4', SPLAT_COUNT);
    const opacities = builder.allocate('opacities', 'float32', SPLAT_COUNT);
    const densityScale = builder.allocate('density-scale', 'float32', 1);
    const tileCount = DIMENSIONS.reduce(
      (count, size) => count * Math.ceil(size / GPU_VOLUME_SPLAT_FIT_TILE_SIZE),
      1
    );
    const rootMeanSquaredError = builder.allocate('root-mean-squared-error', 'float32', tileCount);
    const status = allocateSplatStatus(builder, 'fit', [
      'validity',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'approximation'
    ]);
    builder.graph.add(
      new GPUVolumeSplatFit({
        search: 'exhaustive',
        dimensions: DIMENSIONS,
        volume: {values: volume.view},
        splatCount: SPLAT_COUNT,
        batchSize: 128,
        maximumIterations: 18,
        parameters: settings.view,
        output: {
          splats: {
            positions: positions.view,
            scales: scales.view,
            rotations: rotations.view,
            opacities: opacities.view
          },
          densityScale: densityScale.view,
          error: {
            maximumAbsoluteError: builder.allocate('maximum-absolute-error', 'float32', tileCount)
              .view,
            rootMeanSquaredError: rootMeanSquaredError.view,
            peakSignalToNoiseRatio: builder.allocate(
              'peak-signal-to-noise-ratio',
              'float32',
              tileCount
            ).view,
            validCount: builder.allocate('valid-count', 'uint32', tileCount).view,
            precisionLimited: builder.allocate('precision-limited', 'uint32', tileCount).view
          },
          status: status.views
        }
      })
    );

    const fitted = builder.allocate('fitted-slice', 'float32', inputs.slice.length);
    addSplatDisplayKernel(builder, {
      id: 'volume-splat-fit-slice',
      count: fitted.length,
      bindings: {
        positions: {buffer: positions, type: 'f32', access: 'read'},
        scales: {buffer: scales, type: 'f32', access: 'read'},
        opacities: {buffer: opacities, type: 'f32', access: 'read'},
        densityScale: {buffer: densityScale, type: 'f32', access: 'read'},
        fitted: {buffer: fitted, type: 'f32', access: 'read_write'}
      },
      body: `
let samplePoint = vec3f(f32(index % ${COLUMNS}u) + 0.5,
                        f32(${ROWS - 1}u - index / ${COLUMNS}u) + 0.5, ${SLICE_LAYER}.5);
var density = 0.0;
for (var splat = 0u; splat < ${SPLAT_COUNT}u; splat += 1u) {
  let positionWord = positionsOffset + 3u * splat;
  let scaleWord = scalesOffset + 3u * splat;
  let center = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let sigma = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
  let normalized = (samplePoint - center) / sigma;
  density += opacities[opacitiesOffset + splat] * exp(-0.5 * dot(normalized, normalized));
}
fitted[fittedOffset + index] = density * densityScale[densityScaleOffset];`
    });
    return {
      outputs: {source, fitted, rootMeanSquaredError},
      update: ({initialSigma, learningRate}) =>
        settings.write(
          getGPUVolumeSplatFitParameterValues({initialSigma, learningRate, seed: inputs.seed})
        )
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare density slices',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {column, row} = getRasterCell(
        COLUMNS,
        ROWS,
        [0, 0, world.width, world.height],
        pointer.x,
        pointer.y
      );
      const tileSize = GPU_VOLUME_SPLAT_FIT_TILE_SIZE;
      const tileColumns = Math.ceil(COLUMNS / tileSize);
      const tileRows = Math.ceil(ROWS / tileSize);
      const tile =
        Math.floor(column / tileSize) +
        tileColumns *
          (Math.floor((ROWS - 1 - row) / tileSize) + tileRows * Math.floor(SLICE_LAYER / tileSize));
      const error = peek(outputs.rootMeanSquaredError)?.[tile];
      return {
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout: `Tile RMSE ${error === undefined ? '…' : Number.isFinite(error) ? error.toFixed(3) : 'unavailable'}`
      };
    }
  },
  draw: ({outputs, interaction, world}) => {
    const x = interaction.curtain ?? world.width / 2;
    const raster = {
      layer: 'raster' as const,
      columns: COLUMNS,
      rows: ROWS,
      range: DENSITY_RANGE,
      smoothing: true
    };
    return [
      {...raster, values: outputs.source, context: true, clip: {side: 'left', x}},
      {...raster, values: outputs.fitted, clip: {side: 'right', x}}
    ];
  }
});
