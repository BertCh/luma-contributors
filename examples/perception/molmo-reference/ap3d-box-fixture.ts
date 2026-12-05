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
