// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUBufferSurfaceWithMembership,
  getGPUOffsetCurveParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './buffer-surface-with-membership.parameters';
import {HIGHLIGHT_COLOR, OUTPUT_COLOR} from './shared/lines';
import {
  addPolygonDrawing,
  allocateOverlayOutput,
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  uploadPolygonSet
} from './shared/polygons';

// Four sources from the GPU spec, including an inset and a source inside the dissolved buffer.
const RECTANGLES = [
  [0, 0, 4, 4],
  [5, 0, 7, 2],
  [13, 0, 17, 4],
  [1, 1, 2, 2]
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Adjust the first rectangle’s distance. Orange links show the matching sources.',
  createInputs({world}) {
    const polygons = new PolygonBuilder();
    for (const [west, south, east, north] of RECTANGLES) {
      polygons.addFeature([
        [
          [west, south],
          [east, south],
          [east, north],
          [west, north]
        ]
      ]);
    }
    const scale = [world.width / 23, world.height / 12] as const;
    const offset = [3.75 * scale[0], 4.75 * scale[1]] as const;
    const project = (x: number, y: number): [number, number] => [
      x * scale[0] + offset[0],
      y * scale[1] + offset[1]
    ];
    const packed = polygons.build();
    const outlines = createRingSegments(packed).map(
      (value, index) => value * scale[index % 2] + offset[index % 2]
    );
    const centers = RECTANGLES.map(([west, south, east, north]) =>
      project((west + east) / 2, (south + north) / 2)
    );
    return {packed, outlines, centers, project, transform: {scale, offset}};
  },
  build(builder, inputs, values) {
    const geometry = getPolygonPort(uploadPolygonSet(builder, 'source', inputs.packed));
    const distances = builder.allocate('distances', 'float32', inputs.packed.featureCount);
    const parameterBuffer = builder.upload(
      'buffer-parameters',
      'float32',
      getGPUOffsetCurveParameterValues({distance: 1})
    );
    const result = allocateOverlayOutput(builder, 'buffer', {
      vertices: 128,
      rings: 8,
      boundary: 128
    });
    const outputRows = builder.allocate('membership-output-rows', 'uint32', 16);
    const sourceRows = builder.allocate('membership-source-rows', 'uint32', 16);
    const scalar = (name: string) => builder.allocate(`membership-${name}`, 'uint32', 1);
    const pairCount = scalar('count');
    const complete = scalar('complete');
    builder.graph.add(
      new GPUBufferSurfaceWithMembership({
        geometry,
        parameters: parameterBuffer.view,
        distances: distances.view,
        dissolve: values.dissolve === 1,
        joinStyle: 'mitre',
        vertexTolerance: 1 / 64,
        capacity: {intersections: 256, nodedSegments: 512},
        output: {
          ...result.output,
          membership: {
            leftRows: outputRows.view,
            rightRows: sourceRows.view,
            status: {
              count: pairCount.view,
              requiredCount: scalar('required-count').view,
              overflow: scalar('overflow').view,
              candidateOverflow: scalar('candidate-overflow').view,
              uncertainCount: scalar('uncertain-count').view,
              complete: complete.view
            }
          }
        }
      })
    );
    const drawing = addPolygonDrawing(builder, 'buffer', result.polygons, result.count, {
      status: result.output.status,
      transform: inputs.transform
    });
    return {
      outputs: {
        outlines: builder.upload('source-outlines', 'float32x4', inputs.outlines),
        drawing,
        polygons: result.polygons,
        outputRows,
        sourceRows,
        pairCount,
        complete
      },
      update: current => distances.write(Float32Array.of(current.distances, 2, -1, 0))
    };
  },
  rebuildOn: ['dissolve'],
  async afterRun({inputs, outputs, read, upload}) {
    const {positions, featureOffsets, polygonOffsets, ringOffsets} = outputs.polygons;
    const [positionBytes, ...wordBuffers] = await Promise.all([
      read(positions),
      read(featureOffsets),
      read(polygonOffsets),
      read(ringOffsets),
      read(outputs.outputRows),
      read(outputs.sourceRows),
      read(outputs.pairCount),
      read(outputs.complete)
    ]);
    const [features, polygons, rings, outputRows, sourceRows, pairCount, complete] =
      wordBuffers.map(
        bytes => new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
      );
    if (!complete[0] || !pairCount[0]) return null;
    const coordinates = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      positions.length * 2
    );
    const links = new Float32Array(4 * pairCount[0]);
    for (let pair = 0; pair < pairCount[0]; pair++) {
      const vertex = rings[polygons[features[outputRows[pair]]]];
      links.set(inputs.project(coordinates[2 * vertex], coordinates[2 * vertex + 1]), 4 * pair);
      links.set(inputs.centers[sourceRows[pair]], 4 * pair + 2);
    }
    return upload('source-links', 'float32x4', links);
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set first distance',
    x: 'distances',
    decorate({distances}, pointer, {outputs, peek}) {
      const count = peek(outputs.pairCount)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const status = complete === 0 ? 'incomplete' : complete === 1 ? `${count ?? '…'} links` : '…';
      return {
        glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}],
        readout: `distances ${distances} · ${status}`
      };
    }
  }),
  draw: ({outputs, extra}) => [
    {layer: 'lines', context: true, segments: outputs.outlines, radius: 1.5},
    {layer: 'lines', segments: outputs.drawing.segments, radius: 3, color: OUTPUT_COLOR},
    ...(extra
      ? [{layer: 'lines' as const, segments: extra, radius: 1.5, color: HIGHLIGHT_COLOR}]
      : [])
  ]
});
