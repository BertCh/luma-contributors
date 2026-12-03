// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterMaskPolygonsParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  GPURasterMaskPolygons,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-mask-polygons.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';
import {readFloat32, readUint32} from './support/labels';

// Based on the GPU spec's nested island and diagonal contact fixtures.
const MASK = [
  '...........',
  '.111111.33.',
  '.122211.33.',
  '.121211....',
  '.1222.33...',
  '.1111133...',
  '.111111.33.',
  '........33.',
  '...........'
];
const NO_DATA_VALUES = [undefined, 2, 3] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['connectivity'],
  buildCache: 2,
  caption: 'Outlines follow cell edges. Each polygon has one highlighted source cell.',
  createInputs({world}) {
    const columns = MASK[0].length;
    const rows = MASK.length;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const classes = Uint32Array.from(MASK.join(''), value =>
      value === '.' ? 0xffffffff : Number(value)
    );
    const maskedCell = Math.floor(rows / 2) * columns + Math.floor(columns / 2);
    return {columns, rows, grid, classes, maskedCell};
  },
  build(builder, inputs, values) {
    const {grid} = inputs;
    const cellCount = inputs.classes.length;
    const classes = builder.upload('classes', 'uint32', inputs.classes);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const validityValues = new Uint32Array(cellCount);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
    );
    const positions = builder.allocate('positions', 'float32x2', 5 * cellCount);
    const ringOffsets = builder.allocate('ring-offsets', 'uint32', cellCount + 1);
    const sourceFeatureRows = builder.allocate('source-feature-rows', 'uint32', cellCount);
    const count = builder.allocate('count', 'uint32', 1);
    const ringCount = builder.allocate('ring-count', 'uint32', 1);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;

    builder.graph.add(
      new GPURasterMaskPolygons({
        grid,
        input: makeGPURasterBand(classes.view, grid, {id: 'classes', validity: validity.view}),
        connectivity: values.connectivity === 0 ? 4 : 8,
        parameters: controls.view,
        output: {
          positions: positions.view,
          ringOffsets: ringOffsets.view,
          polygonOffsets: builder.allocate('polygon-offsets', 'uint32', cellCount + 1).view,
          polygonClassValue: builder.allocate('polygon-class-values', 'uint32', cellCount).view,
          polygonArea: builder.allocate('polygon-area', 'float32', cellCount).view,
          sourceFeatureRows: sourceFeatureRows.view,
          status: {
            count: count.view,
            ringCount: ringCount.view,
            vertexCount: scalar('vertex-count'),
            requiredCount: scalar('required-count'),
            requiredRingCount: scalar('required-ring-count'),
            requiredVertexCount: scalar('required-vertex-count'),
            overflow: scalar('overflow'),
            complete: scalar('complete')
          }
        }
      })
    );

    return {
      outputs: {classes, positions, ringOffsets, sourceFeatureRows, count, ringCount},
      update(current) {
        validityValues.fill(1);
        validityValues[inputs.maskedCell] = 0;
        validity.write(validityValues);
        controls.write(
          getGPURasterMaskPolygonsParameterValues(
            {noDataValue: NO_DATA_VALUES[current.noDataValue]},
            grid
          )
        );
      }
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const [positions, ringOffsets, sourceRows, [count], [ringCount]] = await Promise.all([
      readFloat32(outputs.positions),
      readUint32(outputs.ringOffsets),
      readUint32(outputs.sourceFeatureRows),
      readUint32(outputs.count),
      readUint32(outputs.ringCount)
    ]);
    if (count === 0) return undefined;

    // The GPU emits closed rings. Copy consecutive XY pairs to the line layer.
    const segments = new Float32Array(4 * (ringOffsets[ringCount] - ringCount));
    let segmentOffset = 0;
    for (let ring = 0; ring < ringCount; ring++) {
      for (let vertex = ringOffsets[ring]; vertex + 1 < ringOffsets[ring + 1]; vertex++) {
        segments.set(positions.subarray(2 * vertex, 2 * vertex + 4), segmentOffset);
        segmentOffset += 4;
      }
    }
    const markers = new Uint32Array(inputs.classes.length);
    for (const cell of sourceRows.subarray(0, count)) markers[cell] = 1;
    return {
      lines: upload('ring-segments', 'float32x4', segments),
      markers: upload('polygon-markers', 'uint32', markers)
    };
  },
  interaction: {
    kind: 'place',
    hint: 'mask one cell',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {column, row, index} = getCellAt(inputs, world, pointer);
      const rerun = inputs.maskedCell !== index;
      inputs.maskedCell = index;
      const count = peek(outputs.count)?.[0];
      return {
        rerun,
        glyphs: [getCellBox(inputs, world, column, row)],
        readout: `Masked cell (${column + 1}, ${row + 1})${count === undefined ? '' : ` · ${count} polygons`}`
      };
    }
  },
  draw: ({inputs, outputs, theme, extra}) => [
    drawRaster(inputs, outputs.classes, {context: true}),
    ...(extra
      ? [
          drawRaster(inputs, extra.markers, {
            categories: [
              [0, 0, 0, 0],
              [theme.ink[0], theme.ink[1], theme.ink[2], 0.42]
            ]
          }),
          {layer: 'lines' as const, segments: extra.lines, radius: 1.6}
        ]
      : [])
  ]
});
