// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MolmoBox3D} from '../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/index';
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {createAP3DGravityFrame} from './src/ap3d-box-adapter';

export function createAP3DBoxFixture() {
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const backing = new Uint32Array(2 * layout.strideWords + 2);
  const records = backing.subarray(1, backing.length - 1);
  records[layout.status] = GPU_OBJECT_BOX_STATUS.degenerate;
  const rowIndex = 1;
  records[layout.strideWords + layout.status] = GPU_OBJECT_BOX_STATUS.partial;
  const fitted = new Float32Array(
    records.buffer,
    records.byteOffset + layout.strideBytes,
    layout.strideWords
  );
  fitted.set([3, -1, 7], layout.center);
  fitted.set([4, 2, 1], layout.size);
  fitted.set([0, -1, 0], layout.up);
  fitted[layout.yaw] = Math.PI / 4;

  // World +X is camera A's right, and world +Y is its forward. In camera B,
  // world +X is backward and world +Y is right. The offsets are different as well.
  const fitterFrame = createAP3DGravityFrame([0, -1, 0], [1, 2, 3]);
  const referenceFrame = createAP3DGravityFrame([0, -1, 0], [8, 1, 10], [0, 0, -1]);
  const diagonal = Math.SQRT1_2;
  const reference: MolmoBox3D = {
    mm_ix: 0,
    center_2d: [5, 4],
    camera_center: [12, -2, 8],
    depth: 8,
    size: [4, 2, 1],
    rotation: [
      [diagonal, 0, diagonal],
      [0, 1, 0],
      [-diagonal, 0, diagonal]
    ]
  };
  // The shared center is [2, 4, 3]. Both camera-space headings point along
  // (1,1) in the common horizontal plane, so both outputs round to pi/4.
  const expected = {centerYaw: [2, 4, 3, Math.fround(Math.PI / 4)], size: [4, 1, 2]};
  return {records, rowIndex, fitterFrame, referenceFrame, reference, expected};
}

/** Binary-fraction inputs isolate the signed axis permutation from trigonometric rounding. */
export function createSeededAP3DBoxRows() {
  let seed = 0x135acde5;
  const draw = (limit: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % limit;
  };
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const cases = 24;
  const records = new Uint32Array((cases + 6) * layout.strideWords);
  const values = new Float32Array(records.buffer);
  const frame = createAP3DGravityFrame([0, -1, 0], [1.25, -0.75, 2.5], [0, 0, 1]);
  const expected = Array.from({length: cases}, (_, row) => {
    const offset = row * layout.strideWords;
    const x = (draw(121) - 60) / 8;
    const y = (draw(97) - 48) / 8;
    const z = 3 + draw(89) / 8;
    const width = 1 + draw(24) / 8;
    const height = 0.5 + draw(13) / 8;
    const length = 2 + draw(27) / 8;
    const yaw = (draw(95) - 47) / 64;
    const confidence = draw(17) / 16;
    records[offset + layout.status] = GPU_OBJECT_BOX_STATUS.ok;
    values.set([x, y, z], offset + layout.center);
    values.set([width, height, length], offset + layout.size);
    values.set([0, -1, 0], offset + layout.up);
    values[offset + layout.yaw] = yaw;
    values[offset + layout.confidence] = confidence;
    return {
      // Basis rows are +Z, −X, −Y. Heading advances about −Y starting from camera +X.
      centerYaw: [z - 2.5, 1.25 - x, -0.75 - y, yaw - Math.PI / 2],
      size: [width, length, height],
      confidence
    };
  });
  for (let row = cases; row < cases + 6; row++) {
    records.set(records.subarray(0, layout.strideWords), row * layout.strideWords);
  }
  values[cases * layout.strideWords + layout.yaw] = 2;
  values[(cases + 1) * layout.strideWords + layout.confidence] = NaN;
  values[(cases + 2) * layout.strideWords + layout.center] = Infinity;
  values[(cases + 3) * layout.strideWords + layout.size] = 0;
  records[(cases + 4) * layout.strideWords + layout.status] = GPU_OBJECT_BOX_STATUS.degenerate;
  values.set([0, 0, 1], (cases + 5) * layout.strideWords + layout.up);
  return {records, frame, expected};
}

/** An origin exactly representable in binary32, with a 3-4-5 gravity direction. */
export function createObliqueOriginAP3DFixture() {
  const origin = [0, -3 * 2 ** 20, 4 * 2 ** 20] as const;
  const frame = createAP3DGravityFrame([0, -3, 4], origin);
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const records = new Uint32Array(layout.strideWords);
  records[layout.status] = GPU_OBJECT_BOX_STATUS.ok;
  const values = new Float32Array(records.buffer);
  values.set(origin, layout.center);
  values.set([0.125, 0.125, 0.125], layout.size);
  values.set([0, -3, 4], layout.up);
  values[layout.confidence] = 0.75;
  const reference: MolmoBox3D = {
    mm_ix: 0,
    depth: origin[2],
    center_2d: [1, 1],
    camera_center: origin,
    size: [0.125, 0.125, 0.125],
    rotation: [
      [1, 0, 0],
      [0, -3 / 5, -4 / 5],
      [0, 4 / 5, -3 / 5]
    ]
  };
  return {frame, records, reference};
}

/** Nonzero displacements in the oblique frame give (dx, (4dy+3dz)/5, (-3dy+4dz)/5). */
export function createDisplacedAP3DFixture() {
  const {frame: gravity, records: source, reference} = createObliqueOriginAP3DFixture();
  const frame = {...gravity, origin: [1, -2, 1] as const};
  const centers = [
    [2, -5, 5],
    [2, 2, 4],
    [2, 3, 6]
  ] as const;
  const expected = [
    [1, 0, 5],
    [1, 5, 0],
    [1, 7, 1]
  ] as const;
  const {strideWords, center, size} = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const records = new Uint32Array(centers.length * strideWords);
  const floats = new Float32Array(records.buffer);
  for (const [row, cameraCenter] of centers.entries()) {
    const offset = row * strideWords;
    records.set(source, offset);
    floats.set(cameraCenter, offset + center);
    floats.set([1, 1, 1], offset + size);
  }
  return {
    frame,
    records,
    expected,
    references: centers.map(cameraCenter => ({
      ...reference,
      camera_center: cameraCenter,
      depth: cameraCenter[2],
      size: [1, 1, 1] as const
    }))
  };
}

/** Float32 words on either side of the positive half-open boundary and at the negative endpoint. */
export const V1_YAW_BOUNDARY = Array.from(
  new Float32Array(Uint32Array.of(0x3fc90fda, 0x3fc90fdb, 0xbfc90fdb).buffer)
);
