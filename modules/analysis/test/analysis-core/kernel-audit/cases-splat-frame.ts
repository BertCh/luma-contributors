// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatFrame,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  getSplatTileLayout,
  type GPUSplatFrameProps
} from '@luma-contributors/analysis/splat-analysis';
import {
  GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
  GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT
} from '../../../src/splat-analysis/operations/splat-frame-nodes';
import {
  getDeclaredNodes,
  type KernelAuditCase,
  type KernelAuditContext
} from './kernel-audit-context';

type FrameAuditShape = {
  width: number;
  height: number;
  tileSize: number;
  rowCount: number;
  pairCapacity: number;
};

const maximumShape: FrameAuditShape = {
  width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE,
  rowCount: GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
  pairCapacity: GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT
};

/** Makes graph views of the requested shape without allocating typed arrays. */
export function createSplatFrameAuditProps(
  {view}: Pick<KernelAuditContext, 'view'>,
  {width, height, tileSize, rowCount, pairCapacity}: FrameAuditShape
): GPUSplatFrameProps {
  return {
    cameraKind: 'perspective',
    cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    parameters: view('float32', GPU_SPLAT_FRAME_PARAMETER_LENGTH),
    width,
    height,
    tileSize,
    scene: {
      positions: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      scales: view('float32x3', rowCount),
      opacities: view('float32', rowCount),
      mask: view('uint32', rowCount)
    },
    output: {
      records: view('float32', rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: view('uint32', getSplatTileLayout(width, height, tileSize).tileCount + 1),
      sceneRows: view('uint32', pairCapacity),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
}

function makeCase(name: string, shape: Partial<FrameAuditShape> = {}): KernelAuditCase {
  return {
    exportName: 'GPUSplatFrame',
    name,
    build(context) {
      const props = createSplatFrameAuditProps(context, {...maximumShape, ...shape});
      const frame = context.construct(GPUSplatFrame, props);
      context.graph.add(frame);
      const nodeCount = getDeclaredNodes(context).length;
      if (nodeCount > frame.estimatedCommandNodeCount) {
        throw new Error(
          `${frame.id} declared ${nodeCount} command nodes, above the estimate ${frame.estimatedCommandNodeCount}`
        );
      }
    }
  };
}

/** Maximum packed shapes and above-limit companions for frame projection and binning. */
export const SPLAT_FRAME_CASES: KernelAuditCase[] = [
  makeCase('maximum-image-rows-pairs-and-tile-edge'),
  // 8190 * 4097 = 33554430, one below the binding cap. The cap itself has no grid factorization.
  makeCase('maximum-tile-grid', {width: 8190, height: 4097, tileSize: 1}),
  makeCase('width-above-maximum', {width: maximumShape.width + 1}),
  makeCase('height-above-maximum', {height: maximumShape.height + 1}),
  makeCase('tileSize-above-maximum', {tileSize: maximumShape.tileSize + 1}),
  makeCase('tileCount-above-maximum', {width: 8192, height: 4096, tileSize: 1}),
  makeCase('rowCount-above-maximum', {rowCount: maximumShape.rowCount + 1}),
  makeCase('pairCapacity-above-maximum', {pairCapacity: maximumShape.pairCapacity + 1})
];
