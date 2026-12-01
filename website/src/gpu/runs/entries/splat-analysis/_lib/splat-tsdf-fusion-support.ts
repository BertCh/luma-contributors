// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatDepth,
  type GPUSplatDepthRasterPort,
  type GPUSplatPerspectiveCamera,
  type GPUSplatScene,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel, DISPLAY_NO_DATA} from './display';
import {addSplatFrame, allocateSplatStatus, type SplatImageSize} from './graph';

/** Capture one camera-z observation of the nearest surface that reaches the opacity threshold. */
export function addTSDFObservation(
  builder: RunBuilder,
  id: string,
  scene: GPUSplatScene,
  size: SplatImageSize,
  camera: GPUSplatPerspectiveCamera
): GPUSplatDepthRasterPort<'firstSurface'> {
  const frame = addSplatFrame(builder, {
    id: `${id}-frame`,
    scene,
    cameraKind: 'perspective',
    pairsPerRow: 4,
    ...size
  });
  frame.writeCamera(camera);
  const pixelCount = size.width * size.height;
  const depth = builder.allocate(`${id}-depth`, 'float32', pixelCount);
  const validity = builder.allocate(`${id}-validity`, 'uint32', pixelCount);
  const status = allocateSplatStatus(builder, id, ['candidateOverflow', 'precisionCullCount']);
  const observation = new GPUSplatDepth({
    id,
    frame: frame.port,
    output: {firstSurface: {depth: depth.view, validity: validity.view}, status: status.views}
  });
  builder.graph.add(observation);
  return observation.port.firstSurface;
}

/** Mask the packed field once for the probe and extract east–up rasters from it. */
export function addTSDFSections(
  builder: RunBuilder,
  grid: GPUSplatVoxelGrid,
  rasterColumns: number,
  distances: RunBuffer<'float32'>,
  weights: RunBuffer<'float32'>
): {sections: RunBuffer<'float32'>[]; maskedField: RunBuffer<'float32'>} {
  const [columns, sliceCount, rows] = grid.dimensions;
  const maskedField = builder.allocate('tsdf-masked-field', 'float32', distances.length);
  addSplatDisplayKernel(builder, {
    id: 'tsdf-mask-unobserved',
    count: maskedField.length,
    bindings: {
      distances: {buffer: distances, type: 'f32', access: 'read'},
      weights: {buffer: weights, type: 'f32', access: 'read'},
      maskedField: {buffer: maskedField, type: 'f32', access: 'read_write'}
    },
    body: /* wgsl */ `
maskedField[maskedFieldOffset + index] = select(
  ${DISPLAY_NO_DATA}, distances[distancesOffset + index], weights[weightsOffset + index] > 0.0
);`
  });
  const sections = Array.from({length: sliceCount}, (_, sliceIndex) => {
    const id = `tsdf-section-${sliceIndex}`;
    const section = builder.allocate(id, 'float32', rasterColumns * rows);
    addSplatDisplayKernel(builder, {
      id: `${id}-display`,
      count: section.length,
      bindings: {
        maskedField: {buffer: maskedField, type: 'f32', access: 'read'},
        section: {buffer: section, type: 'f32', access: 'read_write'}
      },
      // Raster rows start at the top. Pad the right-hand track with blank pixels.
      body: /* wgsl */ `
let column = index % ${rasterColumns}u;
var value = ${DISPLAY_NO_DATA};
if (column < ${columns}u) {
  let elevationRow = ${rows - 1}u - index / ${rasterColumns}u;
  let voxel = column + ${columns}u * (${sliceIndex}u + ${sliceCount}u * elevationRow);
  value = maskedField[maskedFieldOffset + voxel];
}
section[sectionOffset + index] = value;`
    });
    return section;
  });
  return {sections, maskedField};
}
