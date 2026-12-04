// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPolygonRasterizationParameterValues,
  GPUPolygonAttributeBurn,
  GPUPolygonRasterization,
  type GPUPolygonAttributeBurnSource
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './polygon-attribute-burn.parameters';

const GRID: GPURasterMetadata = {
  width: 35,
  height: 20,
  affine: [0.2, 0, 10, 0, -0.2, 24],
  pixelInterpretation: 'area'
};
const CELL_COUNT = GRID.width * GRID.height;
const CROSSING_CAPACITY = 512;
const HEIGHT_RANGE = [0, 25] as const;

// Enlarge the north-up rectangle fixture, keeping its hole, overlap and valid zero.
const RINGS = [
  [0, 0, 5, 4],
  [1, 1, 3, 3],
  [6, 0, 7, 1],
  [2.5, 1, 5.5, 4],
  [5.5, 2, 7, 4],
  [5, 0, 5.4, 2],
  [4, 0.4, 6.2, 3]
] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['overlapPolicy'],
  caption:
    'Burn synthetic building heights. Probe the overlap, the courtyard and the 0 m footprint.',
  createInputs({world}) {
    const positions: number[] = [];
    const outline: number[] = [];
    for (const [left, bottom, right, top] of RINGS) {
      positions.push(
        10 + left,
        20 + bottom,
        10 + right,
        20 + bottom,
        10 + right,
        20 + top,
        10 + left,
        20 + top
      );
      const west = (left / 7) * world.width;
      const east = (right / 7) * world.width;
      const south = (bottom / 4) * world.height;
      const north = (top / 4) * world.height;
      outline.push(west, south, east, south);
      outline.push(east, south, east, north);
      outline.push(east, north, west, north);
      outline.push(west, north, west, south);
    }
    return {positions: Float32Array.from(positions), outline: Float32Array.from(outline)};
  },
  build(builder, inputs, controls) {
    const attributes = builder.upload(
      'attributes',
      'float32',
      Float32Array.of(6, 12, 0, Infinity, 25)
    );
    const mask = builder.allocate('mask', 'uint32', attributes.length);
    const polygons = {
      positions: builder.upload('positions', 'float32x2', inputs.positions).view,
      featureOffsets: builder.upload('feature-offsets', 'uint32', Uint32Array.of(0, 2, 3, 4, 5, 6))
        .view,
      polygonOffsets: builder.upload(
        'polygon-offsets',
        'uint32',
        Uint32Array.of(0, 2, 3, 4, 5, 6, 7)
      ).view,
      ringOffsets: builder.upload(
        'ring-offsets',
        'uint32',
        Uint32Array.of(0, 4, 8, 12, 16, 20, 24, 28)
      ).view
    };
    const placement = builder.upload(
      'placement',
      'float32',
      getGPUPolygonRasterizationParameterValues(GRID)
    );
    const outline = builder.upload('outline', 'float32x4', inputs.outline);
    const values = builder.allocate('values', 'float32', CELL_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const complete = builder.allocate('complete', 'uint32', 1);
    const candidateOverflow = builder.allocate('candidate-overflow', 'uint32', 1);
    const output = {
      values: values.view,
      validity: validity.view,
      status: {complete: complete.view, candidateOverflow: candidateOverflow.view}
    };
    const coverage = {parameters: placement.view, crossingCapacity: CROSSING_CAPACITY};
    let source: GPUPolygonAttributeBurnSource = {overlapPolicy: 'maximum', polygons, ...coverage};
    if (controls.overlapPolicy === 0) {
      const rasterization = {
        zones: builder.allocate('zones', 'uint32', CELL_COUNT).view,
        status: {overflow: builder.allocate('zone-overflow', 'uint32', 1).view}
      };
      builder.graph.add(
        new GPUPolygonRasterization({
          grid: GRID,
          ...polygons,
          ...coverage,
          intersectionCoordinates: 'raster-local',
          output: rasterization
        })
      );
      source = {overlapPolicy: 'lowest-feature-row', rasterization};
    }
    builder.graph.add(
      new GPUPolygonAttributeBurn({
        grid: GRID,
        attributes: attributes.view,
        mask: mask.view,
        source,
        output
      })
    );
    return {
      outputs: {values, validity, complete, outline},
      update: current => mask.write(Uint32Array.of(1, 1, 1, 1, current.mask))
    };
  },
  async afterRun({outputs, read, upload}) {
    const [valueBytes, validityBytes, completeBytes] = await Promise.all([
      read(outputs.values),
      read(outputs.validity),
      read(outputs.complete)
    ]);
    const heights = new Float32Array(valueBytes.buffer, valueBytes.byteOffset, CELL_COUNT);
    const validity = new Uint32Array(validityBytes.buffer, validityBytes.byteOffset, CELL_COUNT);
    const complete = new Uint32Array(completeBytes.buffer, completeBytes.byteOffset, 1)[0] === 1;
    const displayValues = Float32Array.from(heights, (height, cell) =>
      validity[cell] === 1 ? height : NaN
    );
    return {complete, displayValues, display: upload('valid-heights', 'float32', displayValues)};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a cell',
    rest: [0.52, 0.34],
    resolveAfterRun: true,
    resolve(pointer, {world, extra}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(
        GRID.width,
        GRID.height,
        bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(GRID.width, GRID.height, bounds, column, row);
      const glyphs = [{shape: 'crosshair' as const, at}];
      if (!extra) return {glyphs, readout: 'Reading cell'};
      if (!extra.complete) return {glyphs, readout: 'Burn incomplete'};
      const height = extra.displayValues[index];
      return {glyphs, readout: Number.isFinite(height) ? `${height} m` : 'No valid height'};
    }
  },
  draw: ({outputs, extra, theme}) => [
    ...(extra
      ? [
          {
            layer: 'raster' as const,
            values: extra.display,
            columns: GRID.width,
            rows: GRID.height,
            range: HEIGHT_RANGE
          }
        ]
      : []),
    {layer: 'lines', context: true, segments: outputs.outline, color: [...theme.ink, 0.75]}
  ]
});
