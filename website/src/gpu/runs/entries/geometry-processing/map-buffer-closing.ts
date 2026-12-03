// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUMapBufferClosing,
  GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH,
  getGPUMapBufferClosingParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {
  addPolygonDrawing,
  allocatePolygonOutput,
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  uploadPolygonSet
} from '../geometry-construction-overlay/shared/polygons';
import {parameters} from './map-buffer-closing.parameters';

const RING_CAPACITY = 8;
const VERTEX_CAPACITY = 256;

export default defineOperationRun({
  parameters,
  caption: 'Grey shows the source footprints. The colored outlines show the GPU closing result.',
  createInputs({world}) {
    // Adapt the narrow-gap and concave L fixtures, keeping one native unit between the facing edges.
    const source = new PolygonBuilder();
    source.addFeature([
      [
        [0, 0],
        [4, 0],
        [4, 6],
        [0, 6]
      ]
    ]);
    source.addFeature([
      [
        [5, 0],
        [9, 0],
        [9, 2.5],
        [7, 2.5],
        [7, 6],
        [5, 6]
      ]
    ]);
    const unit = Math.min(world.width / 11, world.height / 9);
    const scale: [number, number] = [unit, unit];
    const offset: [number, number] = [(world.width - 9 * unit) / 2, (world.height - 6 * unit) / 2];
    return {source: source.build(), scale, offset};
  },
  rebuildOn: ['quadSegments'],
  build(builder, {source, scale, offset}, values) {
    const input = uploadPolygonSet(builder, 'source', source);
    const result = allocatePolygonOutput(builder, 'closed', VERTEX_CAPACITY, RING_CAPACITY);
    const controls = builder.allocate('radius', 'float32', GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1);
    const featureCount = scalar('closed-feature-count');
    const pairCapacity = RING_CAPACITY * source.featureCount;
    const status = {
      count: featureCount.view,
      ringCount: scalar('closed-ring-count').view,
      requiredRingCount: scalar('closed-required-ring-count').view,
      overflow: scalar('closed-overflow').view,
      candidateOverflow: scalar('closed-candidate-overflow').view,
      unresolvedCount: scalar('closed-unresolved-count').view,
      approximation: scalar('closed-approximation').view,
      complete: scalar('closed-complete').view
    };
    const overlayCapacity = {intersections: 1024, nodedSegments: 1024};
    builder.graph.add(
      new GPUMapBufferClosing({
        geometry: getPolygonPort(input),
        parameters: controls.view,
        quadSegments: values.quadSegments,
        vertexTolerance: 2 ** -16,
        capacity: {
          expansion: {...overlayCapacity, vertices: VERTEX_CAPACITY, rings: RING_CAPACITY},
          contraction: overlayCapacity
        },
        output: {
          geometry: getPolygonPort(result),
          membership: {
            leftRows: builder.allocate('closed-pair-result-rows', 'uint32', pairCapacity).view,
            rightRows: builder.allocate('closed-pair-source-rows', 'uint32', pairCapacity).view,
            status: {
              count: scalar('pairs-count').view,
              requiredCount: scalar('pairs-required-count').view,
              overflow: scalar('pairs-overflow').view,
              candidateOverflow: scalar('pairs-candidate-overflow').view,
              unresolvedCount: scalar('pairs-unresolved-count').view,
              complete: scalar('pairs-complete').view
            }
          },
          status
        }
      })
    );
    const drawing = addPolygonDrawing(builder, 'closing-drawing', result, featureCount, {
      status,
      transform: {scale, offset}
    });
    const outline = createRingSegments(source).map(
      (value, index) => value * scale[index % 2] + offset[index % 2]
    );
    return {
      outputs: {drawing, outline: builder.upload('source-outline', 'float32x4', outline)},
      update: current =>
        controls.write(getGPUMapBufferClosingParameterValues({radius: current.radius}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'reach',
    hint: 'change closing radius',
    x: 'radius',
    decorate: (values, _pointer, {world}) => ({
      glyphs: [
        {
          shape: 'ring',
          at: [world.width / 2, world.height / 2],
          radius: values.radius * Math.min(world.width / 11, world.height / 9),
          dashed: true
        }
      ]
    })
  }),
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.outline, radius: 2},
    {
      layer: 'segments',
      nodes: outputs.drawing.points,
      edges: outputs.drawing.edges,
      values: outputs.drawing.lineIds,
      radius: 3
    }
  ]
});
