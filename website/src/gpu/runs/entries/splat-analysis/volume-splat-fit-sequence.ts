// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVolumeSplatFitParameterValues,
  GPUVolumeSplatFitSequence,
  GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH,
  GPU_VOLUME_SPLAT_FIT_TILE_SIZE
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {addSplatDisplayKernel, DISPLAY_NO_DATA} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './volume-splat-fit-sequence.parameters';

const DIMENSIONS = [12, 7, 3] as const;
const [COLUMNS, ROWS, LAYERS] = DIMENSIONS;
const VOXEL_COUNT = COLUMNS * ROWS * LAYERS;
const SLICE_LAYER = 1;
const CENTRES = [3.5, 4.5, 5.5, 6.5];
const DEFAULT_FRAME = 1;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic density at left, fitted density at right. Scrub four frames to see the fit resume after a fully masked third frame.',
  createInputs() {
    return CENTRES.map((centre, frameIndex) => {
      // As in the translated Gaussian fixture, seed the first fit at its exact peak.
      const density = Float32Array.from({length: VOXEL_COUNT}, (_, voxel) => {
        const deltaX = (voxel % COLUMNS) + 0.5 - centre;
        const deltaY = (Math.floor(voxel / COLUMNS) % ROWS) + 0.5 - 3.5;
        const deltaZ = Math.floor(voxel / (COLUMNS * ROWS)) - SLICE_LAYER;
        return Math.exp(-(deltaX ** 2 + deltaY ** 2 + deltaZ ** 2) / (2 * 1.5 ** 2));
      });
      const validity = new Uint32Array(VOXEL_COUNT);
      if (frameIndex === 0) validity[3 + COLUMNS * (3 + ROWS * SLICE_LAYER)] = 1;
      else if (frameIndex !== 2) validity.fill(1);
      const slice = Float32Array.from({length: COLUMNS * ROWS}, (_, index) => {
        const row = ROWS - 1 - Math.floor(index / COLUMNS);
        return density[(index % COLUMNS) + COLUMNS * (row + ROWS * SLICE_LAYER)];
      });
      return {density, validity, slice};
    });
  },
  build(builder, inputs) {
    const settings = builder.allocate(
      'fit-settings',
      'float32',
      GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH
    );
    const tileCount = DIMENSIONS.reduce(
      (count, size) => count * Math.ceil(size / GPU_VOLUME_SPLAT_FIT_TILE_SIZE),
      1
    );
    const frames = inputs.map(({density, validity, slice}, frameIndex) => {
      const id = `frame-${frameIndex}`;
      const positions = builder.allocate(`${id}-positions`, 'float32x3', 1);
      const scales = builder.allocate(`${id}-scales`, 'float32x3', 1);
      const opacities = builder.allocate(`${id}-opacities`, 'float32', 1);
      const densityScale = builder.allocate(`${id}-density-scale`, 'float32', 1);
      const status = allocateSplatStatus(builder, id, [
        'validity',
        'iterationCount',
        'converged',
        'iterationLimitReached',
        'invalidCount',
        'approximation'
      ]);
      const allocateError = (name: string, count: number) => {
        const rootMeanSquaredError = builder.allocate(`${id}-${name}-rmse`, 'float32', count);
        return {
          rootMeanSquaredError,
          views: {
            maximumAbsoluteError: builder.allocate(`${id}-${name}-max-error`, 'float32', count)
              .view,
            rootMeanSquaredError: rootMeanSquaredError.view,
            peakSignalToNoiseRatio: builder.allocate(`${id}-${name}-psnr`, 'float32', count).view,
            validCount: builder.allocate(`${id}-${name}-valid-count`, 'uint32', count).view,
            precisionLimited: builder.allocate(`${id}-${name}-precision-limited`, 'uint32', count)
              .view
          }
        };
      };
      const source = builder.upload(`${id}-source-slice`, 'float32', slice);
      const fitted = builder.allocate(`${id}-fitted-slice`, 'float32', slice.length);
      const frameError = allocateError('volume', 1);
      const frame = {
        volume: {
          values: builder.upload(`${id}-density`, 'float32', density).view,
          validity: builder.upload(`${id}-volume-validity`, 'uint32', validity).view
        },
        output: {
          splats: {
            positions: positions.view,
            scales: scales.view,
            rotations: builder.allocate(`${id}-rotations`, 'float32x4', 1).view,
            opacities: opacities.view
          },
          densityScale: densityScale.view,
          error: allocateError('tile', tileCount).views,
          frameError: frameError.views,
          status: status.views
        }
      };
      return {
        id,
        frame,
        positions,
        scales,
        opacities,
        densityScale,
        status,
        source,
        fitted,
        rootMeanSquaredError: frameError.rootMeanSquaredError
      };
    });

    builder.graph.add(
      new GPUVolumeSplatFitSequence({
        dimensions: DIMENSIONS,
        search: 'exhaustive',
        splatCount: 1,
        batchSize: VOXEL_COUNT,
        maximumIterations: 24,
        parameters: settings.view,
        frames: frames.map(({frame}) => frame)
      })
    );
    const outputs = frames.map(
      ({
        id,
        positions,
        scales,
        opacities,
        densityScale,
        status,
        source,
        fitted,
        rootMeanSquaredError
      }) => {
        addSplatDisplayKernel(builder, {
          id: `${id}-decode-slice`,
          count: fitted.length,
          bindings: {
            positions: {buffer: positions, type: 'f32', access: 'read'},
            scales: {buffer: scales, type: 'f32', access: 'read'},
            opacities: {buffer: opacities, type: 'f32', access: 'read'},
            densityScale: {buffer: densityScale, type: 'f32', access: 'read'},
            validity: {buffer: status.buffers.validity, type: 'u32', access: 'read'},
            fitted: {buffer: fitted, type: 'f32', access: 'read_write'}
          },
          body: `var fittedDensity = ${DISPLAY_NO_DATA};
if (validity[validityOffset] != 0u) {
  let samplePoint = vec3f(f32(index % ${COLUMNS}u) + 0.5,
                          f32(${ROWS - 1}u - index / ${COLUMNS}u) + 0.5, ${SLICE_LAYER}.5);
  let centre = vec3f(positions[positionsOffset], positions[positionsOffset + 1u], positions[positionsOffset + 2u]);
  let sigma = vec3f(scales[scalesOffset], scales[scalesOffset + 1u], scales[scalesOffset + 2u]);
  let normalized = (samplePoint - centre) / sigma;
  fittedDensity = (opacities[opacitiesOffset] * exp(-0.5 * dot(normalized, normalized))) * densityScale[densityScaleOffset];
}
fitted[fittedOffset + index] = fittedDensity;`
        });
        return {source, fitted, rootMeanSquaredError, validity: status.buffers.validity};
      }
    );
    return {
      outputs,
      update: ({initialSigma, learningRate}) =>
        settings.write(getGPUVolumeSplatFitParameterValues({initialSigma, learningRate}))
    };
  },
  interaction: {
    kind: 'time',
    hint: 'scrub volume frames',
    rest: [(DEFAULT_FRAME + 0.5) / CENTRES.length, 0.1],
    resolve(pointer, {outputs, world, peek}) {
      const frameIndex = Math.min(CENTRES.length - 1, Math.floor(pointer.unitX * CENTRES.length));
      const frame = outputs[frameIndex];
      const validity = peek(frame.validity)?.[0];
      const error = peek(frame.rootMeanSquaredError)?.[0];
      const prefix = `Frame ${frameIndex + 1}`;
      return {
        focus: frameIndex,
        glyphs: [{shape: 'dot', at: [(world.width * (frameIndex + 0.5)) / CENTRES.length, 0.9]}],
        readout:
          validity === 0
            ? `${prefix} · masked`
            : `${prefix} · RMSE ${error === undefined ? '…' : Number.isFinite(error) ? error.toFixed(3) : 'unavailable'}`
      };
    }
  },
  draw: ({outputs, interaction}) => {
    const frameIndex = typeof interaction.focus === 'number' ? interaction.focus : DEFAULT_FRAME;
    const {source, fitted} = outputs[frameIndex];
    const raster = {
      layer: 'raster' as const,
      columns: COLUMNS,
      rows: ROWS,
      smoothing: true,
      range: [0, 1] as const
    };
    return [
      {...raster, values: source, panel: [0.03, 0.18, 0.49, 0.84], context: true},
      {...raster, values: fitted, panel: [0.51, 0.18, 0.97, 0.84]}
    ];
  }
});
