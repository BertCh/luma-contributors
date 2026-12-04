// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUMeshSamplingParameterValues,
  GPUMeshSampling,
  GPU_MESH_SAMPLING_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './mesh-sampling.parameters';

// The headless fixture's horizontal and vertical faces, translated closer together for display.
// Its three live degenerate rows and two spare rows still exercise the live-prefix contract.
const VERTICES = Float32Array.of(
  0,
  0,
  0,
  2,
  0,
  0,
  0,
  1,
  0,
  3,
  0,
  0,
  3,
  0,
  4,
  3,
  2,
  0,
  500,
  500,
  500
);
const TRIANGLES = Uint32Array.of(0, 0, 0, 0, 1, 2, 0, 2, 2, 3, 4, 5, 4, 4, 3, 0, 4, 5, 0, 1, 6);
const LIVE_VERTEX_COUNT = 6;
const LIVE_TRIANGLE_COUNT = 5;
const DEPTH_TO_X = 0.65;
const DEPTH_TO_Y = 0.22;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic triangles with a 1:4 surface-area ratio. Color shows the source face.',
  createInputs: ({world}) => ({worldWidth: world.width}),
  rebuildOn: ['sampleCount'],
  build(builder, {worldWidth}, {sampleCount}) {
    const vertexPositions = builder.upload('mesh-positions', 'float32x3', VERTICES);
    const triangles = builder.upload('mesh-triangles', 'uint32x3', TRIANGLES);
    const inputWord = (name: string, value: number) =>
      builder.upload(`mesh-${name}`, 'uint32', Uint32Array.of(value)).view;
    const statusWord = (name: string) => builder.allocate(`sample-${name}`, 'uint32', 1).view;
    const settings = builder.allocate(
      'sample-parameters',
      'uint32',
      GPU_MESH_SAMPLING_PARAMETER_LENGTH
    );
    const sampledPositions = builder.allocate('sample-positions', 'float32x3', sampleCount);
    const sourceTriangleRows = builder.allocate('sample-triangle-rows', 'uint32', sampleCount);
    const validity = builder.allocate('sample-validity', 'uint32', sampleCount);
    builder.graph.add(
      new GPUMeshSampling({
        mesh: {
          frame: {
            id: 'mesh-sampling-preview',
            axes: ['x', 'y', 'z'],
            units: ['meters', 'meters', 'meters']
          },
          positions: vertexPositions.view,
          triangles: triangles.view,
          status: {
            count: inputWord('count', LIVE_TRIANGLE_COUNT),
            requiredCount: inputWord('required-count', LIVE_TRIANGLE_COUNT),
            vertexCount: inputWord('vertex-count', LIVE_VERTEX_COUNT),
            requiredVertexCount: inputWord('required-vertex-count', LIVE_VERTEX_COUNT),
            overflow: inputWord('overflow', 0),
            complete: inputWord('complete', 1)
          }
        },
        parameters: settings.view,
        sampleCount,
        output: {
          ids: builder.allocate('sample-ids', 'uint32', sampleCount).view,
          positions: sampledPositions.view,
          sourceTriangleRows: sourceTriangleRows.view,
          barycentricCoordinates: builder.allocate('sample-barycentrics', 'float32x3', sampleCount)
            .view,
          validity: validity.view,
          status: {
            count: statusWord('count'),
            requiredCount: statusWord('required-count'),
            overflow: statusWord('overflow'),
            complete: statusWord('complete'),
            inputIncomplete: statusWord('input-incomplete'),
            invalidCount: statusWord('invalid-count'),
            approximation: statusWord('approximation'),
            unresolvedCount: statusWord('unresolved-count')
          }
        }
      })
    );

    // Oblique display projection keeps the vertical face visible without changing its sampled area.
    const scaleX = (0.8 * worldWidth) / 5.6;
    const originX = 0.1 * worldWidth;
    const scaleY = 0.32;
    const originY = 0.23;
    const outline = new Float32Array(2 * LIVE_VERTEX_COUNT);
    for (let vertex = 0; vertex < LIVE_VERTEX_COUNT; vertex++) {
      const [east, north, elevation] = VERTICES.subarray(3 * vertex, 3 * vertex + 3);
      outline[2 * vertex] = originX + scaleX * (east + DEPTH_TO_X * elevation);
      outline[2 * vertex + 1] = originY + scaleY * (north + DEPTH_TO_Y * elevation);
    }
    const outlinePositions = builder.upload('outline-positions', 'float32x2', outline);
    const outlineTriangles = builder.upload(
      'outline-triangles',
      'uint32x3',
      Uint32Array.of(0, 1, 2, 3, 4, 5)
    );
    const projected = builder.allocate('sample-projection', 'float32x2', sampleCount);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'mesh-sampling-display',
          operation: 'MeshSamplingPreview',
          invocationCount: sampleCount,
          bindings: [
            {name: 'sampledPositions', view: sampledPositions.view, type: 'f32', access: 'read'},
            {name: 'sampleValidity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'projected', view: projected.view, type: 'f32', access: 'read_write'}
          ],
          body: /* wgsl */ `
  var worldPosition = vec2f(-1.0);
  if (sampleValidity[sampleValidityOffset + index] != 0u) {
    let sourceIndex = sampledPositionsOffset + 3u * index;
    let east = sampledPositions[sourceIndex];
    let north = sampledPositions[sourceIndex + 1u];
    let elevation = sampledPositions[sourceIndex + 2u];
    worldPosition = vec2f(
      f32(${originX}) + f32(${scaleX}) * (east + ${DEPTH_TO_X} * elevation),
      ${originY} + ${scaleY} * (north + ${DEPTH_TO_Y} * elevation)
    );
  }
  let targetIndex = projectedOffset + 2u * index;
  projected[targetIndex] = worldPosition.x;
  projected[targetIndex + 1u] = worldPosition.y;`
        })
      ]
    });
    return {
      outputs: {outlinePositions, outlineTriangles, projected, sourceTriangleRows},
      update: ({seed, sampleIdOffset}) =>
        settings.write(getGPUMeshSamplingParameterValues(seed, 0, sampleIdOffset))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'resample the mesh',
    x: 'seed',
    y: 'sampleIdOffset',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'triangles',
      context: true,
      positions: outputs.outlinePositions,
      triangles: outputs.outlineTriangles,
      count: outputs.outlineTriangles.length,
      alpha: 0.65
    },
    {
      layer: 'dots',
      positions: outputs.projected,
      values: outputs.sourceTriangleRows,
      ramp: 'categorical',
      range: [0, 7],
      radius: 2.4,
      alpha: 0.8
    }
  ]
});
