// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel} from './display';
import type {SplatSceneData} from './scene';

const GROUND_SPACING_METRES = 10;

/** Thin the regular ground grid and keep every crown, cliff needle, hut, and mast splat. */
export function createSplatSamplingMask(data: SplatSceneData) {
  // The scene starts with a row-major ground grid of 10 m cells.
  const columns = Math.round((2 * data.extent.halfEast) / GROUND_SPACING_METRES);
  const rows = Math.round((2 * data.extent.halfNorth) / GROUND_SPACING_METRES);
  const groundCount = columns * rows;
  const mask = new Uint32Array(data.count);
  mask.fill(1, groundCount);
  let selectedCount = data.count - groundCount;
  for (let row = 0; row < rows; row += 2) {
    for (let column = 0; column < columns; column += 2) {
      mask[row * columns + column] = 1;
      selectedCount++;
    }
  }
  return {mask, selectedCount};
}

/** Lookup the original scene class through the sampler's written source-row indices. */
export function addSplatSampleClasses(
  builder: RunBuilder,
  sourceRows: RunBuffer<'uint32'>,
  sceneClasses: RunBuffer<'uint32'>
) {
  const classes = builder.allocate('sample-classes', 'uint32', sourceRows.length);
  addSplatDisplayKernel(builder, {
    id: 'sample-class-lookup',
    count: sourceRows.length,
    bindings: {
      sourceRows: {buffer: sourceRows, type: 'u32', access: 'read'},
      sceneClasses: {buffer: sceneClasses, type: 'u32', access: 'read'},
      classes: {buffer: classes, type: 'u32', access: 'read_write'}
    },
    body: `let sourceRow = sourceRows[sourceRowsOffset + index];
var landCover = 0xffffffffu;
if (sourceRow < ${sceneClasses.length}u) {
  landCover = sceneClasses[sceneClassesOffset + sourceRow];
}
classes[classesOffset + index] = landCover;`
  });
  return classes;
}
