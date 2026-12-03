// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUVariationalHyperbolicLCSParameterValues,
  GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH,
  GPUVariationalHyperbolicLCS
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {readFloats, readUints} from '../categories-cells-tests/_lib/readback';
import {parameters} from './variational-hyperbolic-lcs.parameters';

const COLUMNS = 45;
const ROWS = 37;
const CELL_COUNT = COLUMNS * ROWS;
const CELL_SIZE = 0.2;
const HALF_WIDTH = (CELL_SIZE * COLUMNS) / 2;
const HALF_HEIGHT = (CELL_SIZE * ROWS) / 2;
const GRID = {
  width: COLUMNS,
  height: ROWS,
  affine: [CELL_SIZE, 0, -HALF_WIDTH, 0, -CELL_SIZE, HALF_HEIGHT],
  pixelInterpretation: 'area'
} as const satisfies GPURasterMetadata;
const RIDGE_SPACING = 3.2;
const MAXIMUM_ITERATIONS = 18;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic flow map. Teal marks eligible cells and lines show traced candidates.',
  createInputs({world}) {
    const endpoints = new Float32Array(2 * CELL_COUNT);
    const displacement = new Float32Array(CELL_COUNT);
    const frequency = (2 * Math.PI) / RIDGE_SPACING;
    // Repeat the headless ridge fixture's stretch maximum and add its turning and tangential
    // perturbations so the traces and their eligible neighborhoods vary across the picture.
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const horizontal = GRID.affine[2] + (0.5 + (cell % COLUMNS)) * GRID.affine[0];
      const vertical = GRID.affine[5] + (0.5 + Math.floor(cell / COLUMNS)) * GRID.affine[4];
      const finalHorizontal =
        (2.1 + 0.12 * vertical) * horizontal +
        (0.65 / frequency) * Math.sin(frequency * horizontal) +
        0.045 * vertical ** 2;
      const finalVertical = 0.55 * vertical;
      endpoints.set([finalHorizontal, finalVertical], 2 * cell);
      displacement[cell] = Math.hypot(finalHorizontal - horizontal, finalVertical - vertical);
    }
    return {
      endpoints,
      displacement,
      seeds: Float32Array.of(-RIDGE_SPACING, 0, 0, 0, RIDGE_SPACING, 0),
      world
    };
  },
  build(builder, {endpoints, displacement, seeds}) {
    const positions = builder.upload('flow-endpoints', 'float32x2', endpoints);
    const motion = builder.upload('displacement', 'float32', displacement);
    const startPoints = builder.upload('seeds', 'float32x2', seeds);
    const lineCapacity = startPoints.length;
    const vertexCapacity = lineCapacity * (2 * MAXIMUM_ITERATIONS + 1);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH
    );
    const conditionMask = builder.allocate('condition-mask', 'uint32', CELL_COUNT);
    const vertices = builder.allocate('vertices', 'float32x2', vertexCapacity);
    const offsets = builder.allocate('line-offsets', 'uint32', lineCapacity + 1);
    const count = builder.allocate('count', 'uint32', 1);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUVariationalHyperbolicLCS({
        grid: GRID,
        maximumIterations: MAXIMUM_ITERATIONS,
        positions: positions.view,
        seeds: startPoints.view,
        parameters: controls.view,
        output: {
          eigenvalues: builder.allocate('eigenvalues', 'float32x2', CELL_COUNT).view,
          eigenvectors: builder.allocate('eigenvectors', 'float32x4', CELL_COUNT).view,
          conditionMask: conditionMask.view,
          validity: builder.allocate('condition-validity', 'uint32', CELL_COUNT).view,
          lines: {
            positions: vertices.view,
            offsets: offsets.view,
            sourceFeatureRows: builder.allocate('source-feature-rows', 'uint32', lineCapacity).view
          },
          status: {
            count: count.view,
            requiredCount: statusWord('required-count'),
            overflow: statusWord('overflow'),
            vertexCount: statusWord('vertex-count'),
            requiredVertexCount: statusWord('required-vertex-count'),
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached'),
            approximation: statusWord('approximation'),
            validity: statusWord('settings-validity')
          }
        }
      })
    );
    return {
      outputs: {motion, conditionMask, vertices, offsets, count},
      update: ({normalGradientTolerance, stepLength}) =>
        controls.write(
          getGPUVariationalHyperbolicLCSParameterValues({normalGradientTolerance, stepLength}, GRID)
        )
    };
  },
  async afterRun({inputs: {world}, outputs, upload}) {
    const [[lineCount], offsets, vertices] = await Promise.all([
      readUints(outputs.count),
      readUints(outputs.offsets),
      readFloats(outputs.vertices)
    ]);
    if (lineCount === 0) return null;
    const segments = new Float32Array(4 * (offsets[lineCount] - lineCount));
    let segment = 0;
    for (let line = 0; line < lineCount; line++) {
      for (let vertex = offsets[line]; vertex + 1 < offsets[line + 1]; vertex++) {
        for (let endpoint = 0; endpoint < 2; endpoint++) {
          const coordinate = 2 * (vertex + endpoint);
          segments[segment++] = (0.5 + vertices[coordinate] / (2 * HALF_WIDTH)) * world.width;
          segments[segment++] = (0.5 + vertices[coordinate + 1] / (2 * HALF_HEIGHT)) * world.height;
        }
      }
    }
    return upload('candidate-segments', 'float32x4', segments);
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust ridge tracing',
    x: 'normalGradientTolerance',
    y: 'stepLength',
    decorate: ({normalGradientTolerance, stepLength}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `stepLength ${stepLength.toFixed(3)} · normalGradientTolerance ${normalGradientTolerance.toFixed(2)}`
    })
  }),
  draw: ({outputs, extra, theme}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.motion,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 8],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.conditionMask,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1],
      categories: [
        [0, 0, 0, 0],
        [0.02, 0.57, 0.51, 0.8]
      ]
    },
    ...(extra
      ? [{layer: 'lines' as const, segments: extra, color: [...theme.ink, 1] as const, radius: 1.5}]
      : [])
  ]
});
