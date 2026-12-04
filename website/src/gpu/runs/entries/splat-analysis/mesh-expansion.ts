// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUMeshExpansion} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './mesh-expansion.parameters';
import {MESH_PREVIEW_FRAME, MESH_PREVIEW_RING, projectMeshPreview} from './mesh-weld';

const TRIANGLE_COUNT = MESH_PREVIEW_RING.length;
const POSITIONS = Float32Array.of(0, 0, 0, ...MESH_PREVIEW_RING.flatMap(([x, y]) => [x, y, 0]));
const TRIANGLES = Uint32Array.from(
  MESH_PREVIEW_RING.flatMap((_, face) => [0, face + 1, ((face + 1) % TRIANGLE_COUNT) + 1])
);
const SOUP_INDICES = Uint32Array.from({length: 3 * TRIANGLE_COUNT}, (_, corner) => corner);

export default defineOperationRun({
  parameters,
  caption:
    'The live vertex prefix can exclude whole faces. The display separates the emitted faces to show their corners.',
  createInputs: ({world}) => ({width: world.width}),
  build(builder, {width}) {
    const sourcePositions = builder.upload('source-positions', 'float32x3', POSITIONS);
    const sourceTriangles = builder.upload('source-triangles', 'uint32x3', TRIANGLES);
    const word = (name: string) => builder.allocate(name, 'uint32', 1);
    const sourceCount = word('source-count');
    const sourceRequiredCount = word('source-required-count');
    const sourceVertexCount = word('source-vertex-count');
    const sourceRequiredVertexCount = word('source-required-vertex-count');
    const positions = builder.allocate('expanded-corners', 'float32x3', 3 * TRIANGLE_COUNT);
    const count = word('expanded-count');
    builder.graph.add(
      new GPUMeshExpansion({
        input: {
          frame: MESH_PREVIEW_FRAME,
          positions: sourcePositions.view,
          triangles: sourceTriangles.view,
          status: {
            count: sourceCount.view,
            requiredCount: sourceRequiredCount.view,
            vertexCount: sourceVertexCount.view,
            requiredVertexCount: sourceRequiredVertexCount.view,
            overflow: word('source-overflow').view,
            complete: builder.upload('source-complete', 'uint32', Uint32Array.of(1)).view
          }
        },
        output: {
          positions: positions.view,
          triangleSourceRows: builder.allocate('triangle-source-rows', 'uint32', TRIANGLE_COUNT)
            .view,
          status: {
            count: count.view,
            requiredCount: word('required-count').view,
            overflow: word('overflow').view,
            complete: word('complete').view,
            invalidCount: word('invalid-count').view
          }
        }
      })
    );
    const sourceProjected = builder.upload(
      'source-projected',
      'float32x2',
      projectMeshPreview(POSITIONS, width)
    );
    const soupIndices = builder.upload('display-corner-indices', 'uint32x3', SOUP_INDICES);
    return {
      outputs: {sourceProjected, sourceTriangles, soupIndices, positions, count},
      update(values) {
        const faceCounts = Uint32Array.of(values['input.status.count']);
        const vertexCounts = Uint32Array.of(values['input.status.vertexCount']);
        sourceCount.write(faceCounts);
        sourceRequiredCount.write(faceCounts);
        sourceVertexCount.write(vertexCounts);
        sourceRequiredVertexCount.write(vertexCounts);
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [positionBytes, countBytes] = await Promise.all([
      read(outputs.positions),
      read(outputs.count)
    ]);
    const count = new DataView(countBytes.buffer, countBytes.byteOffset).getUint32(0, true);
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      positionBytes.byteLength / 4
    );
    const projected = projectMeshPreview(positions, inputs.width);
    for (let face = 0; face < count; face++) {
      const first = 6 * face;
      const centerX = (projected[first] + projected[first + 2] + projected[first + 4]) / 3;
      const centerY = (projected[first + 1] + projected[first + 3] + projected[first + 5]) / 3;
      // Inset the rendered corners only. The packed positions still contain the original words.
      for (let corner = first; corner < first + 6; corner += 2) {
        projected[corner] += 0.16 * (centerX - projected[corner]);
        projected[corner + 1] += 0.16 * (centerY - projected[corner + 1]);
      }
    }
    return {positions: upload('expanded-projected', 'float32x2', projected), count};
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'change the live prefixes',
    x: 'input.status.count',
    y: 'input.status.vertexCount'
  }),
  draw: ({outputs, extra, values}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.sourceProjected,
      triangles: outputs.sourceTriangles,
      count: values['input.status.count'],
      alpha: 0.55
    },
    ...(extra
      ? [
          {
            layer: 'triangles' as const,
            positions: extra.positions,
            triangles: outputs.soupIndices,
            count: extra.count
          }
        ]
      : [])
  ]
});
