// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTensorFieldEigenParameterValues,
  GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS,
  GPUTensorFieldEigen
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './tensor-field-eigen.parameters';

const ROW_COUNT = 36;
const GLYPH_STRIDE = 3;
const GLYPH_SEGMENTS = 12;
const REST = [0.53, 0.48] as const;
const CONVERGED_MASK =
  GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS.validity | GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS.converged;

export default defineOperationRun({
  parameters,
  rebuildOn: ['gradient.smoothingRadius', 'maximumIterations'],
  buildCache: 5,
  caption:
    'Color shows fractional anisotropy for converged cells. Ellipse axes follow the GPU eigenvectors and semiaxes.',
  createInputs({world}) {
    const width = Math.max(12, Math.min(96, Math.round(ROW_COUNT * world.width)));
    const grid: GPURasterMetadata = {
      width,
      height: ROW_COUNT,
      affine: [world.width / width, 0, 0, 0, -1 / ROW_COUNT, 1],
      pixelInterpretation: 'area'
    };
    const bounds = [0, 0, world.width, 1] as const;
    const center = getRasterCell(width, ROW_COUNT, bounds, REST[0] * world.width, 1 - REST[1]);
    return {grid, bounds, center};
  },
  build(builder, inputs, values) {
    const {grid, bounds} = inputs;
    const cellCount = grid.width * grid.height;
    const column = builder.allocate('column', 'float32', cellCount);
    const row = builder.allocate('row', 'float32', cellCount);
    const magnitude = builder.allocate('gradient-magnitude', 'float32', cellCount);
    const eigenvectors = builder.allocate('eigenvectors', 'float32', 4 * cellCount);
    const axes = builder.allocate('axes', 'float32', 2 * cellCount);
    const anisotropy = builder.allocate('anisotropy', 'float32x4', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const tolerance = builder.upload(
      'parameters',
      'float32',
      getGPUTensorFieldEigenParameterValues()
    );
    builder.graph.add(
      new GPUTensorFieldEigen({
        dimension: 2,
        maximumIterations: values['maximumIterations'],
        gradient: {
          grid,
          smoothingRadius: values['gradient.smoothingRadius'],
          column: {id: 'column', format: 'float32', storage: {kind: 'buffer', values: column.view}},
          row: {id: 'row', format: 'float32', storage: {kind: 'buffer', values: row.view}}
        },
        parameters: tolerance.view,
        output: {
          eigenvalues: builder.allocate('eigenvalues', 'float32', 2 * cellCount).view,
          eigenvectors: eigenvectors.view,
          axes: axes.view,
          anisotropy: anisotropy.view,
          superquadric: builder.allocate('superquadric', 'float32x4', cellCount).view,
          validity: validity.view
        }
      })
    );
    const columnValues = new Float32Array(cellCount);
    const rowValues = new Float32Array(cellCount);
    const magnitudes = new Float32Array(cellCount);
    return {
      outputs: {magnitude, eigenvectors, axes, anisotropy, validity},
      update() {
        const [centerX, centerY] = getRasterCellCenter(
          grid.width,
          grid.height,
          bounds,
          inputs.center.column,
          inputs.center.row
        );
        const [columnStep, , originX, , rowStep, originY] = grid.affine;
        for (let index = 0; index < cellCount; index++) {
          const x = originX + ((index % grid.width) + 0.5) * columnStep;
          const y = originY + (Math.floor(index / grid.width) + 0.5) * rowStep;
          const offsetX = x - centerX;
          const offsetY = y - centerY;
          const distance = Math.hypot(offsetX, offsetY);
          // Derivatives of a circular ripple crossed by diagonal bands, in world x/y units.
          const radialGradient = distance ? -Math.sin(28 * distance) / distance : 0;
          const diagonalGradient = 0.42 * Math.cos(14 * x + 19 * y);
          columnValues[index] = radialGradient * offsetX + diagonalGradient;
          rowValues[index] = radialGradient * offsetY + diagonalGradient * (19 / 14);
          magnitudes[index] = Math.hypot(columnValues[index], rowValues[index]);
        }
        column.write(columnValues);
        row.write(rowValues);
        magnitude.write(magnitudes);
      }
    };
  },
  async afterRun({inputs: {grid, bounds}, outputs, upload}) {
    const [vectorBytes, axisBytes, anisotropyBytes, validityBytes] = await Promise.all([
      outputs.eigenvectors.buffer.readAsync(),
      outputs.axes.buffer.readAsync(),
      outputs.anisotropy.buffer.readAsync(),
      outputs.validity.buffer.readAsync()
    ]);
    const cellCount = grid.width * grid.height;
    const vectors = new Float32Array(vectorBytes.buffer, vectorBytes.byteOffset, 4 * cellCount);
    const axes = new Float32Array(axisBytes.buffer, axisBytes.byteOffset, 2 * cellCount);
    const anisotropy = new Float32Array(
      anisotropyBytes.buffer,
      anisotropyBytes.byteOffset,
      4 * cellCount
    );
    const validity = new Uint32Array(validityBytes.buffer, validityBytes.byteOffset, cellCount);
    const fractionalAnisotropy = Float32Array.from(validity, (status, index) =>
      (status & CONVERGED_MASK) === CONVERGED_MASK ? anisotropy[4 * index] : NaN
    );
    const segments: number[] = [];
    const glyphScale = 1.45 * Math.min(grid.affine[0], Math.abs(grid.affine[4]));
    for (let row = 1; row < grid.height; row += GLYPH_STRIDE) {
      for (let column = 1; column < grid.width; column += GLYPH_STRIDE) {
        const index = row * grid.width + column;
        if ((validity[index] & CONVERGED_MASK) !== CONVERGED_MASK) continue;
        const [centerX, centerY] = getRasterCellCenter(
          grid.width,
          grid.height,
          bounds,
          column,
          row
        );
        const major = axes[2 * index];
        const minor = axes[2 * index + 1];
        const scale = glyphScale / (1 + Math.hypot(major, minor));
        const firstX = vectors[4 * index] * major * scale;
        const firstY = vectors[4 * index + 1] * major * scale;
        const secondX = vectors[4 * index + 2] * minor * scale;
        const secondY = vectors[4 * index + 3] * minor * scale;
        let previousX = centerX + firstX;
        let previousY = centerY + firstY;
        for (let segment = 1; segment <= GLYPH_SEGMENTS; segment++) {
          const angle = (segment * 2 * Math.PI) / GLYPH_SEGMENTS;
          const x = centerX + firstX * Math.cos(angle) + secondX * Math.sin(angle);
          const y = centerY + firstY * Math.cos(angle) + secondY * Math.sin(angle);
          segments.push(previousX, previousY, x, y);
          previousX = x;
          previousY = y;
        }
      }
    }
    return {
      anisotropy: upload('fractional-anisotropy', 'float32', fractionalAnisotropy),
      glyphs: segments.length
        ? upload('eigen-ellipses', 'float32x4', Float32Array.from(segments))
        : null
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move ripple center',
    rest: REST,
    resolve(pointer, {inputs, values}) {
      const {grid, bounds} = inputs;
      const center = getRasterCell(grid.width, grid.height, bounds, pointer.x, pointer.y);
      const changed = center.index !== inputs.center.index;
      inputs.center = center;
      return {
        rerun: changed,
        glyphs: [
          {
            shape: 'ring',
            at: getRasterCellCenter(grid.width, grid.height, bounds, center.column, center.row),
            radius: (values['gradient.smoothingRadius'] + 0.5) / grid.height
          }
        ],
        readout: `ripple cell ${center.column + 1}, ${center.row + 1}`
      };
    }
  },
  draw: ({inputs: {grid}, outputs, extra}) => [
    {
      layer: 'raster',
      values: outputs.magnitude,
      columns: grid.width,
      rows: grid.height,
      range: [0, 1.7],
      context: true
    },
    ...(extra
      ? [
          {
            layer: 'raster' as const,
            values: extra.anisotropy,
            columns: grid.width,
            rows: grid.height,
            range: [0, 1] as const,
            smoothing: true
          },
          ...(extra.glyphs ? [{layer: 'lines' as const, segments: extra.glyphs}] : [])
        ]
      : [])
  ]
});
