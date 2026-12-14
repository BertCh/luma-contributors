// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Sprint-local entry points. The lead will add these exports to the public family barrels.
import {
  getGPUObjectBoxAxes,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS,
  GPUObjectBoxes3D
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {GPUObjectRelations} from '../../../../modules/analysis/src/pointcloud-analysis/object-relations/index';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import type {GeometryFrame, ImageSize, Vector} from './room';
import type {SceneBuffers} from './scene-buffers';

export type SceneClasses = Readonly<Record<number, string>>;
export type SceneBox = {
  objectId: number;
  classId: number;
  center: Vector;
  size: Vector;
  up: Vector;
  yaw: number;
  confidence: number;
  partial: boolean;
  supportPixelCount: number;
};

export const BOX_LAYOUT = GPU_OBJECT_BOX_RECORD_LAYOUT;
export const BOX_STATUS = GPU_OBJECT_BOX_STATUS;
/** The demo keeps query selections and inspected records below eight object slots. */
export const SCENE_OBJECT_CAPACITY = 8;

export function addObjectScene(
  buffers: SceneBuffers,
  frame: GeometryFrame,
  size: ImageSize,
  classIds: GraphDataView<'uint32'>,
  inputComplete?: GraphDataView<'uint32'>
) {
  const objectCount = classIds.length;
  validateCapacity('ask-the-scene', 'objectCount', objectCount, 0, SCENE_OBJECT_CAPACITY);
  const boxes = buffers.view('box-records', 'uint32', objectCount * BOX_LAYOUT.strideWords);
  const pairCount = objectCount ** 2;
  const relations = {
    flags: buffers.view('relation-flags', 'uint32', pairCount),
    distance: buffers.view('relation-distance', 'float32', pairCount),
    nearestRows: buffers.view('relation-nearest', 'uint32', pairCount),
    visibility: buffers.view('object-visibility', 'uint32', objectCount),
    status: buffers.status('relations', 'complete', 'invalidCount', 'unresolvedCount')
  };

  if (objectCount > 0)
    buffers.graph.add(
      new GPUObjectBoxes3D({
        id: 'fit-object-boxes',
        grid: size,
        objectCount,
        labels: frame.labels,
        pointMap: frame.pointMap,
        validity: frame.validity,
        up: [0, -1, 0],
        lowerPercentile: 0,
        upperPercentile: 1,
        classIds,
        output: {boxes}
      })
    );
  buffers.graph.add(
    new GPUObjectRelations({
      id: 'compute-relations',
      boxes,
      inputComplete,
      cameraRight: [1, 0, 0],
      cameraForward: [0, 0, 1],
      spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
      contactTolerance: 0.035,
      output: relations
    })
  );
  return {boxes, relations, objectCount, inputComplete};
}

export type ObjectScene = ReturnType<typeof addObjectScene>;

export function isObservedSceneBox(words: Uint32Array, row: number): boolean {
  return (
    (words[row * BOX_LAYOUT.strideWords + BOX_LAYOUT.flags] & GPU_OBJECT_BOX_FLAGS.occupied) !== 0
  );
}

export function readSceneBoxes(words: Uint32Array): SceneBox[] {
  const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
  const boxes: SceneBox[] = [];
  for (let offset = 0; offset < words.length; offset += BOX_LAYOUT.strideWords) {
    const status = words[offset + BOX_LAYOUT.status];
    if (status !== BOX_STATUS.ok && status !== BOX_STATUS.partial) continue;
    const vector = (start: number): Vector => [
      floats[offset + start],
      floats[offset + start + 1],
      floats[offset + start + 2]
    ];
    const center = vector(BOX_LAYOUT.center);
    const size = vector(BOX_LAYOUT.size);
    const up = vector(BOX_LAYOUT.up);
    const yaw = floats[offset + BOX_LAYOUT.yaw];
    if (![...center, ...size, ...up, yaw].every(Number.isFinite)) continue;
    boxes.push({
      objectId: words[offset + BOX_LAYOUT.objectId],
      classId: words[offset + BOX_LAYOUT.classId],
      center,
      size,
      up,
      yaw,
      confidence: floats[offset + BOX_LAYOUT.confidence],
      partial: status === BOX_STATUS.partial,
      supportPixelCount: words[offset + BOX_LAYOUT.supportPixelCount]
    });
  }
  return boxes;
}

export function getBoxAxes(box: SceneBox): ReturnType<typeof getGPUObjectBoxAxes> {
  return getGPUObjectBoxAxes(box.up, box.yaw);
}
