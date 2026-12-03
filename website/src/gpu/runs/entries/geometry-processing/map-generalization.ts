// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUMapGeneralization,
  GPU_MAP_GENERALIZATION_PARAMETER_LENGTH,
  getGPUMapGeneralizationParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {findParameter, snapToParameter} from '../../interaction';
import {parameters} from './map-generalization.parameters';
import {addKernel} from './shared/shape-segments';

const MODES = ['typification', 'aggregation', 'collapse'] as const;
const SCALE = findParameter(parameters, 'targetScale');
const REFERENCE_SCALE = SCALE.default;

// The headless collapse and building-group fixtures: a small triangle, a narrow rectangle,
// and ordinary rectangular footprints, arranged with short and long gaps.
const BUILDINGS = [
  [
    [-4, -2],
    [-2, -2],
    [-4, 0]
  ],
  [
    [-1.2, -2],
    [3.8, -2],
    [3.8, -0.6],
    [-1.2, -0.6]
  ],
  [
    [-4, 0.85],
    [-1.8, 0.85],
    [-1.8, 2.85],
    [-4, 2.85]
  ],
  [
    [-0.75, 0.25],
    [3.4, 0.25],
    [3.4, 3.15],
    [-0.75, 3.15]
  ]
] as const;

function addDisplayGeometry(
  builder: RunBuilder,
  positions: RunBuffer<'float32x2'>,
  geometryOffsets: RunBuffer<'uint32'>,
  geometryTypes: RunBuffer<'uint32'>,
  count: RunBuffer<'uint32'>
) {
  const lines = builder.allocate('display-lines', 'float32x4', positions.length);
  const points = builder.allocate('display-points', 'float32x2', geometryTypes.length);
  const lineCount = builder.allocate('display-line-count', 'uint32', 1);
  addKernel(builder, {
    id: 'draw-generalized-geometry',
    invocationCount: 1,
    bindings: [
      {name: 'positions', buffer: positions, access: 'read'},
      {name: 'offsets', buffer: geometryOffsets, access: 'read'},
      {name: 'kinds', buffer: geometryTypes, access: 'read'},
      {name: 'published', buffer: count, access: 'read'},
      {name: 'lines', buffer: lines, access: 'read_write'},
      {name: 'points', buffer: points, access: 'read_write'},
      {name: 'lineCounts', buffer: lineCount, access: 'read_write'}
    ],
    body: `
      var lineRow = 0u;
      var pointRow = 0u;
      for (var row = 0u; row < published[publishedOffset]; row++) {
        let first = offsets[offsetsOffset + row];
        let end = offsets[offsetsOffset + row + 1u];
        let kind = kinds[kindsOffset + row];
        if (kind == 1u) {
          let inputBase = positionsOffset + 2u * first;
          let outputBase = pointsOffset + 2u * pointRow;
          points[outputBase] = positions[inputBase];
          points[outputBase + 1u] = positions[inputBase + 1u];
          pointRow++;
        } else {
          let edgeEnd = select(first + 1u, end, kind == 3u);
          for (var vertex = first; vertex < edgeEnd; vertex++) {
            let next = select(vertex + 1u, first, vertex + 1u == end);
            let startBase = positionsOffset + 2u * vertex;
            let nextBase = positionsOffset + 2u * next;
            let outputBase = linesOffset + 4u * lineRow;
            lines[outputBase] = positions[startBase];
            lines[outputBase + 1u] = positions[startBase + 1u];
            lines[outputBase + 2u] = positions[nextBase];
            lines[outputBase + 3u] = positions[nextBase + 1u];
            lineRow++;
          }
        }
      }
      lineCounts[lineCountsOffset] = lineRow;
      // The dots layer draws every row, so move unused slots outside the viewport on every replay.
      for (var row = pointRow; row < ${points.length}u; row++) {
        let outputBase = pointsOffset + 2u * row;
        points[outputBase] = -4.0;
        points[outputBase + 1u] = -4.0;
      }`
  });
  return {lines, points, lineCount};
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic footprints in grey. Bright outlines, centerlines and dots are GPU results.',
  createInputs({world}) {
    const columns = world.width >= world.height ? 3 : 2;
    const rows = 6 / columns;
    const unit = Math.min(world.width / columns, world.height / rows) * 0.1;
    const positions: number[] = [];
    const ringOffsets = [0];
    const outline: number[] = [];
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const centerX = ((column + 0.5) / columns) * world.width;
        const centerY = ((row + 0.5) / rows) * world.height;
        const blockUnit = unit * (0.85 + 0.06 * (row * columns + column));
        for (const building of BUILDINGS) {
          const ring = building.map(([x, y]) => [centerX + x * blockUnit, centerY + y * blockUnit]);
          for (const [vertex, point] of ring.entries()) {
            positions.push(...point);
            outline.push(...point, ...ring[(vertex + 1) % ring.length]);
          }
          ringOffsets.push(positions.length / 2);
        }
      }
    }
    const anchor = [world.width * 0.34, world.height * 0.55] as const;
    const furthest = [world.width, 0] as const;
    return {
      unit,
      positions: Float32Array.from(positions),
      ringOffsets: Uint32Array.from(ringOffsets),
      outline: Float32Array.from(outline),
      anchor,
      furthest,
      reach: Math.hypot(furthest[0] - anchor[0], furthest[1] - anchor[1])
    };
  },
  rebuildOn: ['mode'],
  buildCache: MODES.length,
  build(builder, inputs, values) {
    const source = builder.upload('source-positions', 'float32x2', inputs.positions);
    const ringOffsets = builder.upload('ring-offsets', 'uint32', inputs.ringOffsets);
    const outline = builder.upload('source-outline', 'float32x4', inputs.outline);
    const featureCount = ringOffsets.length - 1;
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_MAP_GENERALIZATION_PARAMETER_LENGTH
    );
    const positions = builder.allocate('positions', 'float32x2', source.length);
    const geometryOffsets = builder.allocate('geometry-offsets', 'uint32', featureCount + 1);
    const geometryTypes = builder.allocate('geometry-types', 'uint32', featureCount);
    const count = builder.allocate('count', 'uint32', 1);
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUMapGeneralization({
        mode: MODES[values.mode],
        positions: source.view,
        ringOffsets: ringOffsets.view,
        parameters: controls.view,
        output: {
          positions: positions.view,
          geometryOffsets: geometryOffsets.view,
          geometryTypes: geometryTypes.view,
          sourceFeatureRows: builder.allocate('source-rows', 'uint32', featureCount).view,
          representativeRows: builder.allocate('representative-rows', 'uint32', featureCount).view,
          status: {
            count: count.view,
            requiredCount: statusView('required-count'),
            overflow: statusView('overflow'),
            invalidCount: statusView('invalid-count'),
            unresolvedCount: statusView('unresolved-count'),
            approximation: statusView('approximation'),
            complete: statusView('complete')
          }
        }
      })
    );
    const display = addDisplayGeometry(builder, positions, geometryOffsets, geometryTypes, count);
    const mapUnit = inputs.unit / REFERENCE_SCALE;
    return {
      outputs: {outline, count, ...display},
      update: ({targetScale}) =>
        controls.write(
          getGPUMapGeneralizationParameterValues({
            targetScale,
            targetFeatureCount: 12,
            minimumArea: 4 * mapUnit ** 2,
            minimumWidth: 2.5 * mapUnit,
            minimumSeparation: 0.4 * mapUnit,
            aggregationDistance: 1.1 * mapUnit
          })
        )
    };
  },
  interaction: {
    kind: 'reach',
    hint: 'stretch map scale',
    rest: ({inputs, toUnit}) => {
      const {anchor, furthest} = inputs;
      const fraction = (SCALE.default - SCALE.min) / (SCALE.max - SCALE.min);
      return toUnit([
        anchor[0] + fraction * (furthest[0] - anchor[0]),
        anchor[1] + fraction * (furthest[1] - anchor[1])
      ]);
    },
    resolve(pointer, {inputs, outputs, peek}) {
      const distance = Math.hypot(pointer.x - inputs.anchor[0], pointer.y - inputs.anchor[1]);
      const targetScale = snapToParameter(
        SCALE,
        SCALE.min + (distance / inputs.reach) * (SCALE.max - SCALE.min)
      );
      const count = peek(outputs.count)?.[0];
      return {
        values: {targetScale},
        glyphs: [
          {shape: 'dot', at: inputs.anchor},
          {shape: 'line', from: inputs.anchor, to: [pointer.x, pointer.y], dashed: true}
        ],
        readout: count === undefined ? `1:${targetScale}` : `1:${targetScale} · ${count} features`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'lines', context: true, segments: outputs.outline, radius: 1},
    {
      layer: 'lines',
      segments: outputs.lines,
      count: outputs.lineCount,
      color: [...theme.categories[1], 1],
      radius: 2.4
    },
    {
      layer: 'dots',
      positions: outputs.points,
      color: [...theme.categories[1], 1],
      radius: 6
    }
  ]
});
