// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSplatToTriplet} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatDisplayKernel, DISPLAY_NO_DATA} from './_lib/display';
import {parameters} from './splat-to-triplet.parameters';

// One synthetic row with an omitted Z scale and a local-to-scene rotation about Z.
const ROTATION = Float32Array.of(Math.cos(Math.PI / 16), 0, 0, Math.sin(Math.PI / 16));

export default defineOperationRun({
  parameters,
  caption: 'One flat Gaussian becomes its centre and two oriented one-sigma endpoints.',
  createInputs({world}) {
    return {centre: [world.width * 0.42, 0.38], scale: Math.min(world.width, 1) * 0.48};
  },
  build(builder, {centre: [centreX, centreY], scale}) {
    const sourceCentre = builder.upload('centre', 'float32x3', Float32Array.of(0, 0, 0));
    const scales = builder.allocate('scales', 'float32x3', 1);
    const rotations = builder.upload('rotations', 'float32x4', ROTATION);
    const materialIds = builder.upload('materials', 'uint32', Uint32Array.of(7));
    const sourceIds = builder.upload('sources', 'uint32', Uint32Array.of(42));
    const positions = builder.allocate('triplet', 'float32x3', 3);
    const validity = builder.allocate('validity', 'uint32', 1);
    builder.graph.add(
      new GPUSplatToTriplet({
        scene: {
          positions: sourceCentre.view,
          scales: scales.view,
          rotations: rotations.view,
          materialIds: materialIds.view,
          sourceIds: sourceIds.view
        },
        output: {
          positions: positions.view,
          validity: validity.view,
          materialIds: builder.allocate('triplet-materials', 'uint32', 1).view,
          sourceIds: builder.allocate('triplet-sources', 'uint32', 1).view,
          status: {invalidCount: builder.allocate('invalid-count', 'uint32', 1).view}
        }
      })
    );
    const centre = builder.upload('display-centre', 'float32x2', Float32Array.of(centreX, centreY));
    const vertices = builder.allocate('display-vertices', 'float32x2', 3);
    const edges = builder.upload('display-edges', 'uint32x2', Uint32Array.of(0, 1, 0, 2, 1, 2));
    addSplatDisplayKernel(builder, {
      id: 'display-xy-triplet',
      count: 3,
      bindings: {
        points: {buffer: positions, type: 'f32', access: 'read'},
        validRows: {buffer: validity, type: 'u32', access: 'read'},
        vertices: {buffer: vertices, type: 'f32', access: 'read_write'}
      },
      body: `
  let pointIndex = pointsOffset + 3u * index;
  let vertexIndex = verticesOffset + 2u * index;
  let noData = ${DISPLAY_NO_DATA};
  let usable = validRows[validRowsOffset] != 0u;
  vertices[vertexIndex] = select(noData, ${centreX} + ${scale} * points[pointIndex], usable);
  vertices[vertexIndex + 1u] = select(noData, ${centreY} + ${scale} * points[pointIndex + 1u], usable);
`
    });
    return {
      outputs: {centre, vertices, edges},
      update: values =>
        scales.write(Float32Array.of(values['scene.scales.x'], values['scene.scales.y'], 0))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'resize the axes',
    x: 'scene.scales.x',
    y: 'scene.scales.y'
  }),
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.centre, radius: 8},
    {
      layer: 'segments',
      nodes: outputs.vertices,
      edges: outputs.edges,
      color: [...theme.categories[4], 1],
      radius: 1.5
    },
    {layer: 'dots', positions: outputs.vertices, color: [...theme.ink, 1], radius: 4}
  ]
});
