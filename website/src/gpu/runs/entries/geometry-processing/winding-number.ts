// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUWindingNumber,
  getGPUWindingNumberParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createRingEdges} from './shared/polygon-set';
import {parameters} from './winding-number.parameters';

const COLUMNS = 56;
const ROWS = 32;
const QUERY_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption: 'Color shows winding. Dots mark queries that meet the threshold.',
  createInputs({world}) {
    // Adapt the opposite orientations and tile seam of the headless ring fixtures.
    // The first ring fills one tile. The second ring adds winding and the third cancels it locally.
    const rings = [
      {center: [0.34, 0.53], radius: [0.27, 0.35], count: 64, direction: 1},
      {center: [0.63, 0.46], radius: [0.26, 0.32], count: 40, direction: 1},
      {center: [0.25, 0.56], radius: [0.075, 0.1], count: 24, direction: -1}
    ];
    const offsets = [0];
    const coordinates: number[] = [];
    for (const {center, radius, count, direction} of rings) {
      for (let vertex = 0; vertex < count; vertex++) {
        const angle = (direction * 2 * Math.PI * vertex) / count;
        coordinates.push(
          (center[0] + radius[0] * Math.cos(angle)) * world.width,
          (center[1] + radius[1] * Math.sin(angle)) * world.height
        );
      }
      offsets.push(offsets[offsets.length - 1] + count);
    }
    const ringOffsets = Uint32Array.from(offsets);
    const bounds = [0, 0, world.width, world.height] as const;
    const queries = new Float32Array(QUERY_COUNT * 2);
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        queries.set(
          getRasterCellCenter(COLUMNS, ROWS, bounds, column, row),
          (row * COLUMNS + column) * 2
        );
      }
    }
    return {bounds, queries, positions: Float32Array.from(coordinates), ringOffsets};
  },
  build(builder, inputs, values) {
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const queries = builder.upload('queries', 'float32x2', inputs.queries);
    const ringOffsets = builder.upload('ring-offsets', 'uint32', inputs.ringOffsets);
    const edges = builder.upload('ring-edges', 'uint32x2', createRingEdges(inputs.ringOffsets));
    const threshold = builder.allocate('threshold', 'float32', 1);
    const windingNumber = builder.allocate('winding', 'float32', QUERY_COUNT);
    const inside = builder.allocate('inside', 'uint32', QUERY_COUNT);
    const validity = builder.allocate('validity', 'uint32', QUERY_COUNT);
    builder.graph.add(
      new GPUWindingNumber({
        kind: 'polygon-rings',
        positions: positions.view,
        queries: queries.view,
        ringOffsets: ringOffsets.view,
        parameters: threshold.view,
        maximumIterations: values.maximumIterations,
        output: {
          windingNumber: windingNumber.view,
          inside: inside.view,
          validity: validity.view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {positions, edges, queries, windingNumber, inside},
      update: current => threshold.write(getGPUWindingNumberParameterValues(current.threshold))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe signed winding',
    rest: [0.48, 0.5],
    resolve(pointer, {inputs, outputs, peek, values}) {
      const cell = getRasterCell(COLUMNS, ROWS, inputs.bounds, pointer.x, pointer.y);
      const at = getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, cell.column, cell.row);
      const winding = peek(outputs.windingNumber)?.[cell.index];
      const inside = peek(outputs.inside)?.[cell.index];
      const prefix = values.maximumIterations === 1 ? 'Partial · ' : '';
      const readout =
        winding === undefined || inside === undefined
          ? 'Winding …'
          : Number.isFinite(winding)
            ? `${prefix}Winding ${winding.toFixed(2)} · ${inside ? 'inside' : 'outside'}`
            : 'Winding undefined';
      return {glyphs: [{shape: 'crosshair', at}], readout};
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.windingNumber,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'diverging',
      range: [-2, 2],
      alpha: 0.8
    },
    {
      layer: 'segments',
      context: true,
      nodes: outputs.positions,
      edges: outputs.edges,
      radius: 2
    },
    {
      layer: 'dots',
      positions: outputs.queries,
      values: outputs.inside,
      ramp: 'sequential',
      range: [0, 1],
      fade: true,
      radius: 2.5
    }
  ]
});
