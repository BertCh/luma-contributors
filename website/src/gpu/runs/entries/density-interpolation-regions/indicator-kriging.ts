// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPUIndicatorKriging} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './indicator-kriging.parameters';
import {createRunGrid} from './support/grid';

const THRESHOLDS = [0, 1, 2];
const DISPLAY_THRESHOLD_INDEX = 1;

function getVariograms(range: number) {
  return [0.2, range, 2].map(modelRange => ({
    model: 'spherical' as const,
    range: modelRange,
    sill: 1
  }));
}

export default defineOperationRun({
  parameters,
  caption: 'Corrected probability of exceeding 1 from three synthetic observations.',
  createInputs({world}) {
    const grid = createRunGrid(world, 32);
    const originX = 0.1 * world.width;
    const originY = 0.52 * world.height;
    const sampleSpacing = 0.32 * world.width;
    // The headless overshoot fixture uses samples (0, 0), (1, 0), (2, 0) with values 2, 0, 2.
    // Map the surrounding grid into those coordinates, using the same scale on both axes.
    return {
      grid,
      queries: grid.centers.map(
        (coordinate, index) => (coordinate - (index % 2 === 0 ? originX : originY)) / sampleSpacing
      ),
      samplePositions: Float32Array.of(0, 0, 1, 0, 2, 0),
      drawingPositions: Float32Array.of(
        originX,
        originY,
        originX + sampleSpacing,
        originY,
        originX + 2 * sampleSpacing,
        originY
      ),
      observations: Float32Array.of(2, 0, 2)
    };
  },
  build(builder, inputs, {range, neighborCount}) {
    const queryCount = inputs.grid.columns * inputs.grid.rows;
    const outputLength = queryCount * THRESHOLDS.length;
    const observations = builder.upload('observations', 'float32', inputs.observations);
    const raw = builder.allocate('raw-probabilities', 'float32', outputLength);
    const corrected = builder.allocate('corrected-probabilities', 'float32', outputLength);
    const exceedance = builder.allocate('exceedance', 'float32', queryCount);
    const kriging = new GPUIndicatorKriging({
      positions: builder.upload('sample-positions', 'float32x2', inputs.samplePositions).view,
      observations: observations.view,
      queries: builder.upload('query-positions', 'float32x2', inputs.queries).view,
      thresholds: THRESHOLDS,
      covariance: getVariograms(range),
      neighborCount,
      output: {
        rawProbabilities: raw.view,
        values: corrected.view,
        validity: builder.allocate('validity', 'uint32', outputLength).view
      }
    });
    builder.graph.add(kriging);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-exceedance',
          operation: 'indicator-kriging-display',
          invocationCount: queryCount,
          bindings: [
            {name: 'packedProbabilities', view: corrected.view, type: 'f32', access: 'read'},
            {name: 'exceedanceSurface', view: exceedance.view, type: 'f32', access: 'read_write'}
          ],
          body: `let lane = index * ${THRESHOLDS.length}u + ${DISPLAY_THRESHOLD_INDEX}u;
let probability = packedProbabilities[packedProbabilitiesOffset + lane];
exceedanceSurface[exceedanceSurfaceOffset + index] = 1.0 - probability;`
        })
      ]
    });
    let currentRange = range;
    return {
      outputs: {
        raw,
        exceedance,
        observations,
        positions: builder.upload('drawing-positions', 'float32x2', inputs.drawingPositions)
      },
      update({range: nextRange}) {
        if (currentRange !== nextRange) {
          kriging.setThresholdModels(THRESHOLDS, getVariograms(nextRange));
          currentRange = nextRange;
        }
      }
    };
  },
  rebuildOn: ['neighborCount'],
  interaction: {
    kind: 'probe',
    hint: 'compare a cell',
    rest: [0.9, 0.48],
    resolve(pointer, {inputs: {grid}, outputs, peek}) {
      const cell = getRasterCell(grid.columns, grid.rows, grid.window, pointer.x, pointer.y);
      const at = getRasterCellCenter(grid.columns, grid.rows, grid.window, cell.column, cell.row);
      const raw = peek(outputs.raw)?.[cell.index * THRESHOLDS.length + DISPLAY_THRESHOLD_INDEX];
      const corrected = peek(outputs.exceedance)?.[cell.index];
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout:
          raw === undefined || corrected === undefined
            ? 'P(Z > 1) · reading cell'
            : Number.isFinite(raw) && Number.isFinite(corrected)
              ? `P(Z > 1) · ${(1 - raw).toFixed(2)} → ${corrected.toFixed(2)}`
              : 'P(Z > 1) · invalid solve'
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      values: outputs.exceedance,
      columns: inputs.grid.columns,
      rows: inputs.grid.rows,
      range: [0, 1],
      smoothing: true
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.positions,
      values: outputs.observations,
      range: [0, 2],
      radius: 5
    }
  ]
});
