// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterEmbeddingTrajectoryParameterValues,
  GPURasterEmbeddingTrajectory,
  GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {getPixelBox} from './_lib/embedding';
import {parameters} from './raster-embedding-trajectory.parameters';

const DIMENSIONS = 2;
// Extend the headless fixture's returning rotation across seven synthetic years.
const RETURNING_TURN = [0, 0.2, 0.7, 1, 0.55, 0.12, 0];

export default defineOperationRun({
  parameters,
  rebuildOn: ['yearCount'],
  caption:
    'Synthetic annual embeddings. Color shows net angle. Probe a pixel for total turn and the end year of its biggest step.',
  createInputs({aspect, world}) {
    const rows = 20;
    const columns = Math.max(20, Math.min(68, Math.round(rows * aspect)));
    const pixelCount = columns * rows;
    const initialAngle = new Float32Array(pixelCount);
    const annualAngles = RETURNING_TURN.map(() => new Float32Array(pixelCount));
    const missingYear = new Uint8Array(pixelCount);
    const cellCenters = new Float32Array(2 * pixelCount);
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      const x = ((pixel % columns) + 0.5) / columns;
      const y = (Math.floor(pixel / columns) + 0.5) / rows;
      cellCenters[2 * pixel] = x * world.width;
      cellCenters[2 * pixel + 1] = (1 - y) * world.height;
      const returning = Math.max(0, 1 - Math.hypot((x - 0.71) / 0.28, (y - 0.53) / 0.43));
      const abrupt = Math.max(0, 1 - Math.hypot((x - 0.3) / 0.29, (y - 0.42) / 0.38));
      const drift = Math.max(0, y - 0.58) * (0.6 + 0.4 * Math.sin(14 * x));
      initialAngle[pixel] = 0.35 * Math.sin(19 * x + 5 * y) + 0.23 * Math.cos(23 * y - 3 * x);
      const stepYear = y < 0.43 + 0.08 * Math.sin(24 * x) ? 2 : 4;
      missingYear[pixel] = Number(Math.hypot(x - 0.46, y - 0.27) < 0.055);
      for (const [yearIndex, turn] of RETURNING_TURN.entries()) {
        annualAngles[yearIndex][pixel] =
          initialAngle[pixel] +
          2.4 * returning * turn +
          2.2 * abrupt * Number(yearIndex >= stepYear) +
          drift * yearIndex;
      }
    }
    return {
      rows,
      columns,
      pixelCount,
      initialAngle,
      annualAngles,
      missingYear,
      cellIndex: createPointIndex(cellCenters),
      probePixel: -1
    };
  },
  build(builder, {pixelCount, initialAngle, annualAngles, missingYear}, {yearCount}) {
    const pixelYearCount = pixelCount * yearCount;
    const vectors = new Float32Array(pixelYearCount * DIMENSIONS);
    const mask = new Uint32Array(pixelYearCount).fill(1);
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      for (let yearIndex = 0; yearIndex < yearCount; yearIndex++) {
        const pixelYear = pixel * yearCount + yearIndex;
        const angle = annualAngles[yearIndex][pixel];
        vectors[pixelYear * DIMENSIONS] = Math.cos(angle);
        vectors[pixelYear * DIMENSIONS + 1] = Math.sin(angle);
        if (yearIndex === 2 && missingYear[pixel]) mask[pixelYear] = 0;
      }
    }
    const parameterBuffer = builder.allocate(
      'base-year',
      'uint32',
      GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH
    );
    const outputs = {
      initialAngle: builder.upload('initial-angle', 'float32', initialAngle),
      netAngle: builder.allocate('net-angle', 'float32', pixelCount),
      cumulativeAngle: builder.allocate('cumulative-angle', 'float32', pixelCount),
      largestStepYearIndex: builder.allocate('largest-step-year', 'uint32', pixelCount)
    };
    builder.graph.add(
      new GPURasterEmbeddingTrajectory({
        pixelCount,
        yearCount,
        dimensions: DIMENSIONS,
        vectors: builder.upload('vectors', 'float32', vectors).view,
        mask: builder.upload('mask', 'uint32', mask).view,
        parameters: parameterBuffer.view,
        output: {
          similarity: builder.allocate('similarity', 'float32', pixelYearCount).view,
          similarityValidity: builder.allocate('similarity-validity', 'uint32', pixelYearCount)
            .view,
          netAngle: outputs.netAngle.view,
          largestStepYearIndex: outputs.largestStepYearIndex.view,
          largestStepAngle: builder.allocate('largest-step-angle', 'float32', pixelCount).view,
          cumulativeAngle: outputs.cumulativeAngle.view,
          validity: builder.allocate('validity', 'uint32', pixelCount).view
        }
      })
    );
    return {
      outputs,
      update: ({baseYearIndex}) =>
        parameterBuffer.write(
          getGPURasterEmbeddingTrajectoryParameterValues(baseYearIndex, yearCount)
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a pixel',
    rest: [0.71, 0.53],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const index = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.probePixel);
      inputs.probePixel = index;
      const netAngle = peek(outputs.netAngle)?.[index];
      const cumulativeAngle = peek(outputs.cumulativeAngle)?.[index];
      const stepYear = peek(outputs.largestStepYearIndex)?.[index];
      const net = `Net ${Number.isFinite(netAngle) ? `${netAngle?.toFixed(2)} rad` : 'unavailable'}`;
      const path = Number.isFinite(cumulativeAngle)
        ? `total ${cumulativeAngle?.toFixed(2)} rad${stepYear === undefined ? '' : ` · step → ${stepYear}`}`
        : 'path unavailable';
      return {glyphs: [getPixelBox(inputs, world, index)], readout: `${net} · ${path}`};
    }
  },
  draw: ({inputs: {columns, rows}, outputs}) => [
    {layer: 'raster', values: outputs.initialAngle, columns, rows, context: true, ramp: 'grey'},
    {
      layer: 'raster',
      values: outputs.netAngle,
      columns,
      rows,
      ramp: 'sequential',
      range: [0, 2.2]
    }
  ]
});
