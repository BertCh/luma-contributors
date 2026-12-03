// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUPolygonOverlayWithMembership} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {HIGHLIGHT_COLOR, OUTPUT_COLOR} from './shared/lines';
import {
  addPolygonDrawing,
  allocateOverlayOutput,
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  uploadPolygonSet
} from './shared/polygons';
import {parameters} from './polygon-overlay-with-membership.parameters';

type Point = [number, number];
type Rectangle = readonly [number, number, number, number];
const LEFT: readonly Rectangle[] = [
  [0, 0, 5, 4],
  [10, 0, 15, 4]
];
const RIGHT: readonly Rectangle[] = [
  [12, 2, 17, 6],
  [2, -2, 7, 2]
];
const OPERATIONS = ['intersection', 'union'] as const;

function packRectangles(rectangles: readonly Rectangle[], offset: Point = [0, 0]) {
  const builder = new PolygonBuilder();
  for (const [left, bottom, right, top] of rectangles) {
    const [minimumX, minimumY, maximumX, maximumY] = [
      left + offset[0],
      bottom + offset[1],
      right + offset[0],
      top + offset[1]
    ];
    builder.addFeature([
      [
        [minimumX, minimumY],
        [maximumX, minimumY],
        [maximumX, maximumY],
        [minimumX, maximumY]
      ]
    ]);
  }
  return builder.build();
}

function allocateMembership(builder: RunBuilder, id: string) {
  const leftRows = builder.allocate(`${id}-output-rows`, 'uint32', 8);
  const rightRows = builder.allocate(`${id}-source-rows`, 'uint32', 8);
  const scalar = (name: string) => builder.allocate(`${id}-${name}`, 'uint32', 1);
  const count = scalar('count');
  const complete = scalar('complete');
  return {
    leftRows,
    rightRows,
    count,
    complete,
    port: {
      leftRows: leftRows.view,
      rightRows: rightRows.view,
      status: {
        count: count.view,
        complete: complete.view,
        requiredCount: scalar('required-count').view,
        overflow: scalar('overflow').view,
        candidateOverflow: scalar('candidate-overflow').view,
        uncertainCount: scalar('uncertain-count').view
      }
    }
  };
}

async function readUint32(buffer: RunBuffer<'uint32'>) {
  const bytes = await buffer.buffer.readAsync();
  return new Uint32Array(bytes.buffer, bytes.byteOffset, buffer.length);
}

export default defineOperationRun({
  parameters,
  caption: 'Thick outlines show overlay polygons. Blue and orange links trace their source rows.',
  createInputs({world}) {
    const scale: Point = [world.width / 25, world.height / 14];
    const offset: Point = [3 * scale[0], 6 * scale[1]];
    const project = ([x, y]: Point): Point => [x * scale[0] + offset[0], y * scale[1] + offset[1]];
    return {left: packRectangles(LEFT), drag: [0, 0] as Point, scale, offset, project};
  },
  build(builder, inputs, values) {
    const left = uploadPolygonSet(builder, 'left', inputs.left);
    const right = uploadPolygonSet(builder, 'right', packRectangles(RIGHT));
    // The two overlapping pairs stay separate across the shift and drag ranges.
    // Budget for 16 input edges plus splits at their crossings and coincident endpoints.
    const result = allocateOverlayOutput(builder, 'overlay', {
      vertices: 32,
      rings: 2,
      boundary: 32
    });
    const leftMembership = allocateMembership(builder, 'left-membership');
    const rightMembership = allocateMembership(builder, 'right-membership');
    builder.graph.add(
      new GPUPolygonOverlayWithMembership({
        left: getPolygonPort(left),
        right: getPolygonPort(right),
        operation: OPERATIONS[values.operation],
        vertexTolerance: 1 / 64,
        capacity: {intersections: 16, nodedSegments: 32},
        output: {
          ...result.output,
          membership: {left: leftMembership.port, right: rightMembership.port}
        }
      })
    );
    const drawing = addPolygonDrawing(builder, 'overlay', result.polygons, result.count, {
      status: result.output.status,
      transform: {scale: inputs.scale, offset: inputs.offset}
    });
    const projectOutlines = (polygons: ReturnType<PolygonBuilder['build']>) =>
      createRingSegments(polygons).map(
        (value, index) => value * inputs.scale[index % 2] + inputs.offset[index % 2]
      );
    const leftOutline = builder.upload('left-outline', 'float32x4', projectOutlines(inputs.left));
    const rightOutline = builder.allocate('right-outline', 'float32x4', right.positions.length);
    return {
      outputs: {
        leftOutline,
        rightOutline,
        drawing,
        polygons: result.polygons,
        rightPositions: right.positions,
        leftMembership,
        rightMembership
      },
      update({shift}) {
        const polygons = packRectangles(RIGHT, [shift + inputs.drag[0], inputs.drag[1]]);
        right.positions.write(polygons.positions);
        rightOutline.write(projectOutlines(polygons));
      }
    };
  },
  rebuildOn: ['operation'],
  buildCache: OPERATIONS.length,
  async afterRun({inputs, outputs, upload}) {
    const {positions, featureOffsets, polygonOffsets, ringOffsets} = outputs.polygons;
    const readMembership = (relation: ReturnType<typeof allocateMembership>) =>
      Promise.all(
        [relation.count, relation.complete, relation.leftRows, relation.rightRows].map(readUint32)
      );
    const [bytes, features, polygons, rings, rightBytes, leftPairs, rightPairs] = await Promise.all(
      [
        positions.buffer.readAsync(),
        readUint32(featureOffsets),
        readUint32(polygonOffsets),
        readUint32(ringOffsets),
        outputs.rightPositions.buffer.readAsync(),
        readMembership(outputs.leftMembership),
        readMembership(outputs.rightMembership)
      ]
    );
    const coordinates = new Float32Array(bytes.buffer, bytes.byteOffset, positions.length * 2);
    const rightPositions = new Float32Array(
      rightBytes.buffer,
      rightBytes.byteOffset,
      outputs.rightPositions.length * 2
    );
    const segments = (
      id: string,
      [count, complete, outputRows, sourceRows]: Uint32Array[],
      sourcePositions: Float32Array
    ) => {
      const lines: number[] = [];
      for (let pair = 0; complete[0] && pair < count[0]; pair++) {
        const vertex = rings[polygons[features[outputRows[pair]]]];
        const first = sourceRows[pair] * 8; // Four packed corners per source rectangle.
        lines.push(
          ...inputs.project([coordinates[2 * vertex], coordinates[2 * vertex + 1]]),
          ...inputs.project([
            (sourcePositions[first] + sourcePositions[first + 4]) / 2,
            (sourcePositions[first + 1] + sourcePositions[first + 5]) / 2
          ])
        );
      }
      return lines.length ? upload(id, 'float32x4', Float32Array.from(lines)) : null;
    };
    return {
      leftLinks: segments('left-links', leftPairs, inputs.left.positions),
      rightLinks: segments('right-links', rightPairs, rightPositions)
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move right polygons',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const drag: Point = [1.5 * (pointer.unitX - 0.5), 2 * (0.5 - pointer.unitY)];
      const changed = drag[0] !== inputs.drag[0] || drag[1] !== inputs.drag[1];
      inputs.drag = drag;
      const leftCount = peek(outputs.leftMembership.count)?.[0];
      const rightCount = peek(outputs.rightMembership.count)?.[0];
      const leftComplete = peek(outputs.leftMembership.complete)?.[0];
      const rightComplete = peek(outputs.rightMembership.complete)?.[0];
      return {
        rerun: changed,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          leftComplete === 0 || rightComplete === 0
            ? 'Source links incomplete'
            : [leftCount, rightCount, leftComplete, rightComplete].includes(undefined)
              ? 'Reading source rows'
              : `Source links · ${leftCount} left / ${rightCount} right`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'lines', context: true, segments: outputs.leftOutline, radius: 1.25},
    {
      layer: 'lines',
      context: true,
      segments: outputs.rightOutline,
      radius: 1.25,
      color: HIGHLIGHT_COLOR
    },
    {layer: 'lines', segments: outputs.drawing.segments, radius: 5, color: OUTPUT_COLOR},
    ...(extra?.leftLinks
      ? [{layer: 'lines' as const, segments: extra.leftLinks, radius: 1.6, color: OUTPUT_COLOR}]
      : []),
    ...(extra?.rightLinks
      ? [{layer: 'lines' as const, segments: extra.rightLinks, radius: 1.6, color: HIGHLIGHT_COLOR}]
      : [])
  ]
});
