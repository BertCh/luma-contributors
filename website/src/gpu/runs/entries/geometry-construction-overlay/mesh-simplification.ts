// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMeshSimplificationParameterValues,
  GPUMeshSimplification,
  GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './mesh-simplification.parameters';

// Planar and folded headless fixtures, with the fold scaled by 1.5 and translated.
const POSITIONS = Float32Array.of(
  0,
  0,
  0,
  2,
  0,
  0,
  0,
  2,
  0,
  2,
  2,
  0,
  6,
  0,
  0,
  3,
  0,
  0,
  3,
  3,
  0,
  3,
  0,
  3,
  3,
  3,
  3
);
const TRIANGLES = Uint32Array.of(0, 1, 2, 1, 3, 2, 4, 5, 6, 5, 7, 6, 7, 8, 6);
const VERTEX_COUNT = POSITIONS.length / 3;
const TRIANGLE_COUNT = TRIANGLES.length / 3;

function projectPositions(positions: Float32Array, worldWidth: number): Float32Array {
  const projected = new Float32Array((positions.length / 3) * 2);
  for (let row = 0; row < positions.length / 3; row++) {
    const [east, north, height] = positions.subarray(3 * row, 3 * row + 3);
    projected[2 * row] = worldWidth * (0.1 + (0.8 * (east + 0.65 * height)) / 6);
    projected[2 * row + 1] = 0.19 + 0.16 * (north + 0.35 * height);
  }
  return projected;
}

export default defineOperationRun({
  parameters,
  caption: 'One collapse round on synthetic planar and folded patches. Faint edges show the input.',
  createInputs: ({world}) => ({worldWidth: world.width}),
  build(builder, {worldWidth}) {
    const inputPositions = builder.upload('mesh-input-positions', 'float32x3', POSITIONS);
    const inputTriangles = builder.upload('mesh-input-triangles', 'uint32x3', TRIANGLES);
    const inputWord = (name: string, value: number) =>
      builder.upload(`mesh-input-${name}`, 'uint32', Uint32Array.of(value)).view;
    const outputWord = (name: string) => builder.allocate(`mesh-output-${name}`, 'uint32', 1);
    const positions = builder.allocate('mesh-positions', 'float32x3', VERTEX_COUNT);
    const triangles = builder.allocate('mesh-triangles', 'uint32x3', TRIANGLE_COUNT);
    const triangleCount = outputWord('count');
    const settings = builder.allocate(
      'mesh-parameters',
      'float32',
      GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPUMeshSimplification({
        input: {
          frame: {
            id: 'collapse-preview',
            axes: ['x', 'y', 'z'],
            units: ['native', 'native', 'native']
          },
          positions: inputPositions.view,
          triangles: inputTriangles.view,
          status: {
            vertexCount: inputWord('vertex-count', VERTEX_COUNT),
            requiredVertexCount: inputWord('required-vertex-count', VERTEX_COUNT),
            count: inputWord('count', TRIANGLE_COUNT),
            requiredCount: inputWord('required-count', TRIANGLE_COUNT),
            overflow: inputWord('overflow', 0),
            complete: inputWord('complete', 1)
          }
        },
        parameters: settings.view,
        output: {
          positions: positions.view,
          triangles: triangles.view,
          vertexSourceRows: builder.allocate('vertex-source-rows', 'uint32', VERTEX_COUNT).view,
          triangleSourceRows: builder.allocate('triangle-source-rows', 'uint32', TRIANGLE_COUNT)
            .view,
          remap: builder.allocate('vertex-remap', 'uint32', VERTEX_COUNT).view,
          maximumDisplacement: builder.allocate('maximum-displacement', 'float32', 1).view,
          status: {
            vertexCount: outputWord('vertex-count').view,
            requiredVertexCount: outputWord('required-vertex-count').view,
            count: triangleCount.view,
            requiredCount: outputWord('required-count').view,
            overflow: outputWord('overflow').view,
            complete: outputWord('complete').view,
            candidateOverflow: outputWord('candidate-overflow').view,
            inputIncomplete: outputWord('input-incomplete').view,
            invalidCount: outputWord('invalid-count').view,
            approximation: outputWord('approximation').view,
            collapseCount: outputWord('collapse-count').view,
            errorLimitReached: outputWord('error-limit-reached').view
          }
        }
      })
    );
    const inputProjected = builder.upload(
      'mesh-input-projected',
      'float32x2',
      projectPositions(POSITIONS, worldWidth)
    );
    return {
      outputs: {inputProjected, inputTriangles, positions, triangles, triangleCount},
      update: ({maximumError}) =>
        settings.write(getGPUMeshSimplificationParameterValues(maximumError))
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [positionBytes, triangleBytes, countBytes] = await Promise.all([
      read(outputs.positions),
      read(outputs.triangles),
      read(outputs.triangleCount)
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
    const count = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1)[0];
    return {
      positions: upload(
        'mesh-output-projected',
        'float32x2',
        projectPositions(positions, inputs.worldWidth)
      ),
      triangles: upload('mesh-output-indices', 'uint32x3', triangles),
      count
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'reach',
    hint: 'set error limit',
    x: 'maximumError',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs, extra}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.inputProjected,
      triangles: outputs.inputTriangles,
      count: TRIANGLE_COUNT,
      alpha: 0.55
    },
    ...(extra
      ? [
          {
            layer: 'triangles' as const,
            positions: extra.positions,
            triangles: extra.triangles,
            count: extra.count
          }
        ]
      : [])
  ]
});
