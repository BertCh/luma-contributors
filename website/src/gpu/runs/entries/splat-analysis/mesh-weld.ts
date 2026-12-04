// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMeshWeldParameterValues,
  GPUMeshWeld,
  GPU_MESH_WELD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './mesh-weld.parameters';

export const MESH_PREVIEW_FRAME = {
  id: 'local-mesh-preview',
  axes: ['x', 'y', 'z'],
  units: ['m', 'm', 'm']
} as const;

export const MESH_PREVIEW_RING = [
  [1, 0],
  [0.7, 0.7],
  [0, 1],
  [-0.7, 0.7],
  [-1, 0],
  [-0.7, -0.7],
  [0, -1],
  [0.7, -0.7]
] as const;

const TRIANGLE_COUNT = MESH_PREVIEW_RING.length;
const CORNER_COUNT = 3 * TRIANGLE_COUNT;
const SOUP_INDICES = Uint32Array.from({length: CORNER_COUNT}, (_, corner) => corner);

export function projectMeshPreview(positions: Float32Array, width: number): Float32Array {
  const projected = new Float32Array(2 * (positions.length / 3));
  for (let row = 0; row < positions.length / 3; row++) {
    projected[2 * row] = width * (0.5 + 0.32 * positions[3 * row]);
    projected[2 * row + 1] = 0.5 + 0.34 * positions[3 * row + 1];
  }
  return projected;
}

export default defineOperationRun({
  parameters,
  caption:
    'Faint edges show the source soup. Bright points mark the original corners chosen as representatives.',
  createInputs({world}) {
    // As in the replay fixture, coincident and nearby corners occur in independent face rows.
    const soup = new Float32Array(3 * CORNER_COUNT);
    for (let face = 0; face < TRIANGLE_COUNT; face++) {
      const [startX, startY] = MESH_PREVIEW_RING[face];
      const [endX, endY] = MESH_PREVIEW_RING[(face + 1) % TRIANGLE_COUNT];
      const shiftX = face % 2 === 0 ? 0.06 : -0.06;
      const shiftY = face % 4 < 2 ? 0.055 : -0.055;
      soup.set([shiftX, shiftY, 0, startX, startY, 0, endX + shiftX, endY + shiftY, 0], 9 * face);
    }
    return {soup, width: world.width};
  },
  build(builder, {soup, width}) {
    const sourceCount = builder.allocate('source-count', 'uint32', 1);
    const sourceRequiredCount = builder.allocate('source-required-count', 'uint32', 1);
    const word = (name: string) => builder.allocate(name, 'uint32', 1);
    const settings = builder.allocate('weld-parameters', 'float32', GPU_MESH_WELD_PARAMETER_LENGTH);
    const positions = builder.allocate('welded-positions', 'float32x3', CORNER_COUNT);
    const triangles = builder.allocate('welded-triangles', 'uint32x3', TRIANGLE_COUNT);
    const count = word('welded-count');
    const vertexCount = word('welded-vertex-count');
    builder.graph.add(
      new GPUMeshWeld({
        input: {
          positions: builder.upload('source-positions', 'float32x3', soup).view,
          status: {
            count: sourceCount.view,
            requiredCount: sourceRequiredCount.view,
            overflow: word('source-overflow').view
          }
        },
        frame: MESH_PREVIEW_FRAME,
        parameters: settings.view,
        output: {
          positions: positions.view,
          triangles: triangles.view,
          vertexSourceRows: builder.allocate('vertex-source-rows', 'uint32', CORNER_COUNT).view,
          triangleSourceRows: builder.allocate('triangle-source-rows', 'uint32', TRIANGLE_COUNT)
            .view,
          status: {
            count: count.view,
            requiredCount: word('required-count').view,
            vertexCount: vertexCount.view,
            requiredVertexCount: word('required-vertex-count').view,
            overflow: word('overflow').view,
            complete: word('complete').view,
            invalidCount: word('invalid-count').view,
            approximation: word('approximation').view
          }
        }
      })
    );
    const sourcePositions = builder.upload(
      'source-projected',
      'float32x2',
      projectMeshPreview(soup, width)
    );
    const sourceTriangles = builder.upload('source-triangles', 'uint32x3', SOUP_INDICES);
    return {
      outputs: {sourcePositions, sourceTriangles, positions, triangles, count, vertexCount},
      update(values) {
        const sourceCounts = Uint32Array.of(values['input.status.count']);
        sourceCount.write(sourceCounts);
        sourceRequiredCount.write(sourceCounts);
        settings.write(getGPUMeshWeldParameterValues(values.weldTolerance));
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [positionBytes, triangleBytes, countBytes, vertexCountBytes] = await Promise.all([
      read(outputs.positions),
      read(outputs.triangles),
      read(outputs.count),
      read(outputs.vertexCount)
    ]);
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      positionBytes.byteLength / 4
    );
    const triangles = new Uint32Array(
      triangleBytes.buffer,
      triangleBytes.byteOffset,
      triangleBytes.byteLength / 4
    );
    return {
      positions: upload(
        'welded-projected',
        'float32x2',
        projectMeshPreview(positions, inputs.width)
      ),
      triangles: upload('welded-display-triangles', 'uint32x3', triangles),
      count: new DataView(countBytes.buffer, countBytes.byteOffset).getUint32(0, true),
      vertexCount: new DataView(vertexCountBytes.buffer, vertexCountBytes.byteOffset).getUint32(
        0,
        true
      )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'sweep weld spacing',
    x: 'weldTolerance',
    y: 'input.status.count'
  }),
  draw: ({outputs, extra, values}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.sourcePositions,
      triangles: outputs.sourceTriangles,
      count: values['input.status.count'],
      alpha: 0.55
    },
    ...(extra
      ? [
          {
            layer: 'triangles' as const,
            positions: extra.positions,
            triangles: extra.triangles,
            count: extra.count
          },
          {layer: 'dots' as const, positions: extra.positions, count: extra.vertexCount, radius: 4}
        ]
      : [])
  ]
});
