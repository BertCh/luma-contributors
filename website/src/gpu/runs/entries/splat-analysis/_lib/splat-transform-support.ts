// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel} from './display';
import {SPLAT_CLASS, type SplatSceneData} from './scene';

/** Pick one source row each at the western hut, northeast forest patch and summit mast. */
export function getSplatTransformLandmarkRows(data: SplatSceneData): Uint32Array {
  const landmarks = [
    {landCover: SPLAT_CLASS.building, location: data.huts[0]},
    {landCover: SPLAT_CLASS.forest, location: data.forests[3]},
    {landCover: SPLAT_CLASS.mast, location: data.summit}
  ];
  return Uint32Array.from(landmarks, ({landCover, location: [east, north]}) => {
    let nearestRow = -1;
    let nearestDistanceSquared = Infinity;
    for (let row = 0; row < data.count; row++) {
      if (data.semanticIds[row] !== landCover) continue;
      const distanceSquared =
        (data.positions[row * 3] - east) ** 2 + (data.positions[row * 3 + 1] - north) ** 2;
      if (distanceSquared < nearestDistanceSquared) {
        nearestRow = row;
        nearestDistanceSquared = distanceSquared;
      }
    }
    if (nearestRow < 0) throw new Error(`Splat transform landmark class ${landCover} is missing`);
    return nearestRow;
  });
}

/** Copy matching projected rows into a segment and its two endpoint marks. */
export function addSplatTransformLandmarks(
  builder: RunBuilder,
  rows: Uint32Array,
  original: RunBuffer<'float32x2'>,
  transformed: RunBuffer<'float32x2'>
) {
  const landmarkRows = builder.upload('landmark-rows', 'uint32', rows);
  const links = builder.allocate('landmark-links', 'float32x4', rows.length);
  const starts = builder.allocate('landmark-starts', 'float32x2', rows.length);
  const ends = builder.allocate('landmark-ends', 'float32x2', rows.length);
  addSplatDisplayKernel(builder, {
    id: 'link-landmarks',
    count: rows.length,
    bindings: {
      landmarkRows: {buffer: landmarkRows, type: 'u32', access: 'read'},
      original: {buffer: original, type: 'f32', access: 'read'},
      transformed: {buffer: transformed, type: 'f32', access: 'read'},
      links: {buffer: links, type: 'f32', access: 'read_write'},
      starts: {buffer: starts, type: 'f32', access: 'read_write'},
      ends: {buffer: ends, type: 'f32', access: 'read_write'}
    },
    body: `let pointWord = 2u * landmarkRows[landmarkRowsOffset + index];
let linkWord = linksOffset + 4u * index;
let startEast = original[originalOffset + pointWord];
let startNorth = original[originalOffset + pointWord + 1u];
let endEast = transformed[transformedOffset + pointWord];
let endNorth = transformed[transformedOffset + pointWord + 1u];
links[linkWord] = startEast;
links[linkWord + 1u] = startNorth;
links[linkWord + 2u] = endEast;
links[linkWord + 3u] = endNorth;
starts[startsOffset + 2u * index] = startEast;
starts[startsOffset + 2u * index + 1u] = startNorth;
ends[endsOffset + 2u * index] = endEast;
ends[endsOffset + 2u * index + 1u] = endNorth;`
  });
  return {links, starts, ends};
}
