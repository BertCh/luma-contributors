// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatVoxelGrid} from '@luma-contributors/analysis/splat-analysis';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importBufferView} from '../../../../demos/kit';
import type {RunBuffer, RunBuilder, RunFormat} from '../../../define-run';
import {addSplatDisplayKernel, formatFloat} from './display';
import {createSplatSceneData, SPLAT_CLASS} from './scene';

const MESH_DIMENSIONS = [38, 26, 24] as const;

export function createMeshScene(aspect: number) {
  const data = createSplatSceneData(aspect);
  const scales = data.scales.slice();
  for (let row = 0; row < data.count; row++) {
    const landCover = data.semanticIds[row];
    const normalScale = row * 3 + 2;
    // Widen the terrain discs through their thin axis so the coarse grid can resolve the ground.
    if (landCover <= SPLAT_CLASS.snow && scales[normalScale] === Math.fround(1.3)) {
      scales[normalScale] = 8;
    }
  }
  return {...data, scales};
}

export function getMeshGrid(cellSize: number): GPUSplatVoxelGrid {
  return {
    origin: [(-MESH_DIMENSIONS[0] * cellSize) / 2, (-MESH_DIMENSIONS[1] * cellSize) / 2, -12],
    cellSize,
    dimensions: MESH_DIMENSIONS
  };
}

/** Project the mesh after extraction, or independently when only the camera moves. */
export function addMeshProjection(
  builder: RunBuilder,
  vertices: RunBuffer<'float32x3'>,
  count: RunBuffer<'uint32'>,
  camera: RunBuffer<'float32'>,
  image: {width: number; height: number},
  world: {width: number; height: number}
) {
  const positions = builder.allocate('mesh-projected', 'float32x2', vertices.length);
  addProjectionKernel(builder, vertices, count, camera, positions, image, world);

  const {device} = builder;
  const graph = new GPUCommandGraph<void>(device, {id: 'mesh-orbit'});
  const borrow = <Format extends RunFormat>(buffer: RunBuffer<Format>): RunBuffer<Format> => ({
    ...buffer,
    view: importBufferView(graph, buffer.id, buffer.buffer, buffer.format, buffer.length)
  });
  addProjectionKernel(
    {...builder, graph},
    borrow(vertices),
    borrow(count),
    borrow(camera),
    borrow(positions),
    image,
    world
  );
  const compiled = builder.own(graph.compile());
  return {
    positions,
    project() {
      const encoder = device.createCommandEncoder({id: 'mesh-orbit-encoder'});
      try {
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
      } finally {
        encoder.destroy();
      }
    }
  };
}

function addProjectionKernel(
  builder: RunBuilder,
  vertices: RunBuffer<'float32x3'>,
  count: RunBuffer<'uint32'>,
  camera: RunBuffer<'float32'>,
  positions: RunBuffer<'float32x2'>,
  image: {width: number; height: number},
  world: {width: number; height: number}
): void {
  addSplatDisplayKernel(builder, {
    id: 'mesh-wireframe-display',
    count: vertices.length / 3,
    bindings: {
      vertices: {buffer: vertices, type: 'f32', access: 'read'},
      count: {buffer: count, type: 'u32', access: 'read'},
      camera: {buffer: camera, type: 'f32', access: 'read'},
      positions: {buffer: positions, type: 'f32', access: 'read_write'}
    },
    body: `
if (index >= count[countOffset]) { return; }
for (var corner = 0u; corner < 3u; corner++) {
  let vertex = index * 3u + corner;
  let word = verticesOffset + vertex * 3u;
  let point = vec3f(vertices[word], vertices[word + 1u], vertices[word + 2u]);
  let view = mat3x3f(
    vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]),
    vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u], camera[cameraOffset + 6u]),
    vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u], camera[cameraOffset + 10u])
  ) * point + vec3f(
    camera[cameraOffset + 12u], camera[cameraOffset + 13u], camera[cameraOffset + 14u]
  );
  let column = camera[cameraOffset + 16u] * view.x / view.z + camera[cameraOffset + 18u];
  let row = camera[cameraOffset + 17u] * view.y / view.z + camera[cameraOffset + 19u];
  positions[positionsOffset + vertex * 2u] = column * ${formatFloat(world.width / image.width)};
  positions[positionsOffset + vertex * 2u + 1u] =
    ${formatFloat(world.height)} - row * ${formatFloat(world.height / image.height)};
}`
  });
}
