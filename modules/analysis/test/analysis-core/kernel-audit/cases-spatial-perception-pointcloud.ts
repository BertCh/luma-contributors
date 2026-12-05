// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  getGPUMultiCameraAssociationTrackStateWordCount,
  GPUMultiCameraAssociation,
  GPU_MULTI_CAMERA_DETECTION_LAYOUT,
  GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT,
  GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT,
  GPU_MULTI_CAMERA_MAXIMUM_EMBEDDING_DIMENSION,
  GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT,
  GPU_MULTI_CAMERA_PARAMETER_LAYOUT,
  GPU_MULTI_CAMERA_TRACK_LAYOUT
} from '../../../src/pointcloud-analysis/multi-camera-association/index';
import {
  GPUObjectBoxTransform,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS,
  GPU_OBJECT_BOX_TRANSFORM_PARAMETER_LENGTH
} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {
  GPUObjectBoxes3D,
  GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS,
  GPU_OBJECT_BOXES_3D_PARAMETER_LENGTH,
  GPU_OBJECT_BOX_RECORD_LAYOUT
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {
  GPUObjectRelations,
  GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
  GPU_OBJECT_RELATIONS_PARAMETER_LENGTH
} from '../../../src/pointcloud-analysis/object-relations/index';
import {
  GPUObjectTracks3D,
  GPUPointTrackPixelCentres,
  MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT
} from '../../../src/pointcloud-analysis/object-tracks-3d/index';
import {
  GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH,
  GPUPerceptionBoxRecordAdapter
} from '../../../src/pointcloud-analysis/perception-metrics-adapters/index';
import {MAXIMUM_PERCEPTION_METRIC_INSTANCES} from '../../../src/raster-analysis/perception-metrics/index';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const auditCases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']): void {
  auditCases.push({exportName, name, build});
}

function makeObjectBoxProps(
  {view}: KernelAuditContext,
  route: 'plane' | 'normals',
  objectCount = GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS
): ConstructorParameters<typeof GPUObjectBoxes3D>[0] {
  const grid = {width: 2048, height: 1024};
  const pixelCount = grid.width * grid.height;
  return {
    grid,
    objectCount,
    labels: view('uint32', pixelCount),
    pointMap: view('float32x3', pixelCount),
    validity: view('uint32', pixelCount),
    classIds: view('uint32', objectCount),
    objectIds: view('uint32', objectCount),
    labelEncoding: 'object-id',
    parameters: view('float32', GPU_OBJECT_BOXES_3D_PARAMETER_LENGTH),
    ...(route === 'plane'
      ? {plane: {coefficients: view('float32x4', 1), validity: view('uint32', 1)}}
      : {normals: view('float32x3', pixelCount)}),
    output: {boxes: view('uint32', objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords)}
  };
}

for (const route of ['plane', 'normals'] as const) {
  add('GPUObjectBoxes3D', `maximum box and pixel counts with ${route} up`, context => {
    context.graph.add(new GPUObjectBoxes3D(makeObjectBoxProps(context, route)));
  });
}
add('GPUObjectBoxes3D', 'object count above the maximum', context => {
  context.construct(GPUObjectBoxes3D, {
    ...makeObjectBoxProps(context, 'plane'),
    objectCount: GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS + 1
  });
});
add('GPUObjectBoxes3D', 'pixel count above the maximum', context => {
  const props = makeObjectBoxProps(context, 'normals');
  context.construct(GPUObjectBoxes3D, {...props, grid: {width: 2048, height: 1025}});
});

function makeRelationsProps(
  {view}: KernelAuditContext,
  objectCount: number,
  runtimeParameters: boolean
): ConstructorParameters<typeof GPUObjectRelations>[0] {
  const pairCount = objectCount ** 2;
  return {
    boxes: view('uint32', objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
    ...(runtimeParameters
      ? {
          parameters: view('float32', GPU_OBJECT_RELATIONS_PARAMETER_LENGTH),
          inputComplete: view('uint32', 1)
        }
      : {}),
    output: {
      flags: view('uint32', pairCount),
      distance: view('float32', pairCount),
      nearestRows: view('uint32', pairCount),
      visibility: view('uint32', objectCount),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      }
    }
  };
}
for (const runtimeParameters of [true, false]) {
  add(
    'GPUObjectRelations',
    runtimeParameters ? 'maximum rows with named inputs' : 'literal parameters',
    context => {
      context.graph.add(
        new GPUObjectRelations(
          makeRelationsProps(context, GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT, runtimeParameters)
        )
      );
    }
  );
}
add('GPUObjectRelations', 'empty scene', context => {
  context.graph.add(new GPUObjectRelations(makeRelationsProps(context, 0, false)));
});
add('GPUObjectRelations', 'object count above the maximum', context => {
  context.construct(
    GPUObjectRelations,
    makeRelationsProps(context, GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT + 1, true)
  );
});

function makeTracksProps(
  {view}: KernelAuditContext,
  useDepth: boolean,
  queryCount = 128
): ConstructorParameters<typeof GPUObjectTracks3D>[0] {
  const frameCount = MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT;
  const objectCount = MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT;
  const grid = {width: 127, height: 128};
  const pixelCount = grid.width * grid.height * frameCount;
  const queryRows = queryCount * frameCount;
  const rowCount = frameCount * objectCount;
  return {
    grid,
    frameCount,
    objectIds: view('uint32', objectCount),
    frameStamps: view('uint32', frameCount * GPU_FRAME_STAMP_LAYOUT.wordCount),
    labels: view('uint32', pixelCount),
    labelSlotObjectIds: view('uint32', rowCount),
    geometry: useDepth
      ? {
          kind: 'depth',
          depth: view('float32', pixelCount),
          intrinsics: view('float32x4', frameCount),
          validity: view('uint32', pixelCount)
        }
      : {
          kind: 'point-map',
          pointMap: view('float32x3', pixelCount),
          validity: view('uint32', pixelCount)
        },
    pointTracks: {
      queryCount,
      positions: view('float32', 2 * queryRows),
      occlusion: view('float32', queryRows),
      validity: view('uint32', queryRows),
      objectIds: view('uint32', queryCount)
    },
    cameraToWorld: {
      transform: view('float32', frameCount * GPU_POSE_RECORD_LAYOUT.wordCount),
      validity: view('uint32', frameCount)
    },
    inputComplete: view('uint32', 1),
    output: {
      frameStamps: view('uint32', rowCount * GPU_FRAME_STAMP_LAYOUT.wordCount),
      objectId: view('uint32', rowCount),
      xyz: view('float32x3', rowCount),
      velocity: view('float32x3', rowCount),
      velocityValidity: view('uint32', rowCount),
      validity: view('uint32', rowCount),
      gap: view('uint32', rowCount),
      occlusion: view('uint32', rowCount),
      pointCount: view('uint32', rowCount),
      status: {complete: view('uint32', 1)}
    }
  };
}
for (const useDepth of [true, false]) {
  add(
    'GPUObjectTracks3D',
    useDepth ? 'maximum hybrid depth samples' : 'maximum hybrid point-map samples',
    context => {
      context.graph.add(new GPUObjectTracks3D(makeTracksProps(context, useDepth)));
    }
  );
}
add('GPUObjectTracks3D', 'frame count above the maximum', context => {
  context.construct(GPUObjectTracks3D, {
    ...makeTracksProps(context, true),
    frameCount: MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT + 1
  });
});
add('GPUObjectTracks3D', 'sample count above the maximum', context => {
  context.construct(GPUObjectTracks3D, makeTracksProps(context, true, 129));
});

function makeBoxTransformProps(
  {view}: KernelAuditContext,
  merge: boolean
): ConstructorParameters<typeof GPUObjectBoxTransform>[0] {
  const objectCount = merge
    ? GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS
    : GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS;
  const outputCapacity = merge ? objectCount / 2 : objectCount;
  return {
    objectCount,
    merge,
    boxes: view('uint32', objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
    sourceToTarget: view('float32', (merge ? objectCount : 1) * GPU_POSE_RECORD_LAYOUT.wordCount),
    ...(merge ? {poseIndices: view('uint32', objectCount)} : {}),
    parameters: view('float32', GPU_OBJECT_BOX_TRANSFORM_PARAMETER_LENGTH),
    output: {
      boxes: view('uint32', outputCapacity * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
      ...(merge
        ? {
            sourceRows: view('uint32', outputCapacity),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        : {})
    }
  };
}
for (const merge of [true, false]) {
  add(
    'GPUObjectBoxTransform',
    merge
      ? 'maximum indexed merge with reduced output capacity'
      : 'maximum rows with one shared pose',
    context => {
      context.graph.add(new GPUObjectBoxTransform(makeBoxTransformProps(context, merge)));
    }
  );
}
add('GPUObjectBoxTransform', 'merge count above the maximum', context => {
  context.construct(GPUObjectBoxTransform, {
    ...makeBoxTransformProps(context, true),
    objectCount: GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS + 1
  });
});

function makeAssociationProps(
  {graph, view}: KernelAuditContext,
  optionalPorts: boolean
): ConstructorParameters<typeof GPUMultiCameraAssociation>[0] {
  const cameraCount = GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT;
  const detectionCount = GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT;
  const trackCapacity = GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT;
  const embeddingDimension = optionalPorts ? GPU_MULTI_CAMERA_MAXIMUM_EMBEDDING_DIMENSION : 0;
  const detectionsPerCamera = detectionCount / cameraCount;
  const stateWordCount = getGPUMultiCameraAssociationTrackStateWordCount(
    trackCapacity,
    embeddingDimension
  );
  return {
    cameras: Array.from({length: cameraCount}, () => ({
      width: 8,
      height: 8,
      detections: view(
        'uint32',
        detectionsPerCamera * GPU_MULTI_CAMERA_DETECTION_LAYOUT.strideWords
      ),
      ...(optionalPorts
        ? {
            objectBoxes: view(
              'uint32',
              detectionsPerCamera * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
            ),
            embeddings: view('float32', detectionsPerCamera * embeddingDimension),
            occlusionDepth: view('float32', 64)
          }
        : {})
    })),
    cameraToRig: view('float32', cameraCount * GPU_POSE_RECORD_LAYOUT.wordCount),
    intrinsics: view('float32x4', cameraCount),
    cameraValidity: view('uint32', cameraCount),
    frameStamp: view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    parameters: view('uint32', GPU_MULTI_CAMERA_PARAMETER_LAYOUT.wordCount),
    trackCapacity,
    embeddingDimension,
    inputComplete: optionalPorts ? view('uint32', 1) : undefined,
    trackState: graph.createDataView(
      graph.importBuffer({
        id: 'association-track-state',
        byteLength: stateWordCount * 4,
        usage: Buffer.STORAGE
      }),
      {format: 'uint32', length: stateWordCount}
    ),
    output: {
      objectIds: view('uint32', detectionCount),
      validity: view('uint32', detectionCount),
      tracks: view('uint32', trackCapacity * GPU_MULTI_CAMERA_TRACK_LAYOUT.strideWords),
      membership: view('uint32', trackCapacity * cameraCount),
      visibility: view('uint32', trackCapacity * cameraCount),
      ...(optionalPorts
        ? {boxes: view('uint32', trackCapacity * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords)}
        : {}),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        candidateOverflow: view('uint32', 1)
      }
    }
  };
}
for (const optionalPorts of [true, false]) {
  add(
    'GPUMultiCameraAssociation',
    optionalPorts
      ? 'maximum rig with descriptors and fused boxes'
      : 'maximum rig with detections only',
    context => {
      context.graph.add(
        new GPUMultiCameraAssociation(makeAssociationProps(context, optionalPorts))
      );
    }
  );
}
add('GPUMultiCameraAssociation', 'track capacity above the maximum', context => {
  context.construct(GPUMultiCameraAssociation, {
    ...makeAssociationProps(context, true),
    trackCapacity: GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT + 1
  });
});

add(
  'GPUPerceptionBoxRecordAdapter',
  'maximum v1 box records in a shared metric frame',
  ({graph, view}) => {
    const count = MAXIMUM_PERCEPTION_METRIC_INSTANCES;
    graph.add(
      new GPUPerceptionBoxRecordAdapter({
        boxes: view('uint32', count * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
        parameters: view('float32', GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH),
        output: {
          centerYaw: view('float32x4', count),
          size: view('float32x3', count),
          confidence: view('float32', count),
          validity: view('uint32', count)
        }
      })
    );
  }
);

add('GPUPointTrackPixelCentres', 'maximum packed track pairs', ({graph, view}) => {
  const wordCount = 2 * MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT * MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT;
  graph.add(
    new GPUPointTrackPixelCentres({
      positions: view('float32', wordCount),
      output: view('float32', wordCount)
    })
  );
});

export const SPATIAL_PERCEPTION_POINTCLOUD_AUDIT_CASES: readonly KernelAuditCase[] = auditCases;
